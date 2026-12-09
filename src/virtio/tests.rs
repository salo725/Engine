//! Tests of the virtqueue ring walking and of the driver side of the
//! transport, written the way the Linux virtio_pci driver drives it.

use super::*;
use crate::devices::pci::{PciBus, COMMAND_BUS_MASTER, COMMAND_INTX_DISABLE, COMMAND_MEMORY};
use std::sync::atomic::AtomicU32;

/// Records every interrupt line change.
struct CountIrq(Mutex<Vec<(u32, bool)>>);

impl IrqChip for CountIrq {
    fn set_irq(&self, gsi: u32, level: bool) {
        self.0.lock().unwrap().push((gsi, level));
    }

    fn pulse_irq(&self, _gsi: u32) {}
}

impl CountIrq {
    fn log(&self) -> Vec<(u32, bool)> {
        self.0.lock().unwrap().clone()
    }
}

/// A device that copies what it reads into its first writable descriptor
/// and counts the requests it has seen.
struct Echo {
    requests: AtomicU32,
}

impl Echo {
    fn requests(&self) -> u32 {
        self.requests.load(Ordering::Relaxed)
    }
}

impl VirtioDevice for Echo {
    fn device_id(&self) -> u16 {
        DEVICE_ID_GPU
    }

    fn class_code(&self) -> u32 {
        0x038000
    }

    fn features(&self) -> u64 {
        1 << 60 | 1
    }

    fn config_len(&self) -> u32 {
        8
    }

    fn read_config(&self, off: u32, _size: u32) -> u64 {
        u64::from(off) + 0x100
    }

    fn handle_request(&self, mem: &GuestMemory, _queue: u16, chain: &DescChain) -> u32 {
        self.requests.fetch_add(1, Ordering::Relaxed);
        let mut buf = [0u8; 64];
        let n = chain.read(mem, &mut buf);
        for d in &chain.descs {
            if d.is_write() {
                let n = n.min(d.len as usize);
                return mem.write(d.addr, &buf[..n]) as u32;
            }
        }
        0
    }
}

/// A split ring laid out in guest RAM.
struct Ring {
    mem: Arc<GuestMemory>,
    desc: u64,
    avail: u64,
    used: u64,
    size: u16,
}

impl Ring {
    fn new(mem: Arc<GuestMemory>, size: u16) -> Ring {
        let r = Ring { mem, desc: 0x1_0000, avail: 0x2_0000, used: 0x3_0000, size };
        r.mem.write_u16(r.avail, 0); // flags
        r.mem.write_u16(r.avail + 2, 0); // idx
        r.mem.write_u16(r.event(), 0); // used_event
        r.mem.write_u16(r.used, 0); // flags
        r.mem.write_u16(r.used + 2, 0); // idx
        r
    }

    /// Address of the used event field of the available ring.
    fn event(&self) -> u64 {
        self.avail + 4 + 2 * u64::from(self.size)
    }

    /// Address of the avail event field of the used ring.
    fn avail_event(&self) -> u64 {
        self.used + 4 + 8 * u64::from(self.size)
    }

    fn desc(&self, i: u16, addr: u64, len: u32, flags: u8, next: u16) {
        let a = self.desc + u64::from(i) * 16;
        self.mem.write_u64(a, addr);
        self.mem.write_u32(a + 8, len);
        self.mem.write_u8(a + 12, flags);
        self.mem.write_u16(a + 13, next);
    }

    /// Publishes the head descriptor `head` in the available ring.
    fn avail(&self, head: u16) {
        let idx = self.mem.read_u16(self.avail + 2);
        let slot = self.avail + 4 + u64::from(idx % self.size) * 2;
        self.mem.write_u16(slot, head);
        self.mem.write_u16(self.avail + 2, idx.wrapping_add(1));
    }

    fn used(&self, i: u16) -> (u32, u32) {
        let a = self.used + 4 + u64::from(i % self.size) * 8;
        (self.mem.read_u32(a), self.mem.read_u32(a + 4))
    }

    fn queue(&self) -> QueueState {
        let mut q = QueueState::new(self.size);
        q.desc = self.desc;
        q.avail = self.avail;
        q.used = self.used;
        q.ready = true;
        q
    }
}

fn test_mem() -> Arc<GuestMemory> {
    let mut mem = GuestMemory::new();
    mem.add_area(0, 0x10_0000).unwrap();
    Arc::new(mem)
}

#[test]
fn split_ring_walk() {
    let mem = test_mem();
    let ring = Ring::new(mem.clone(), 8);
    let mut q = ring.queue();
    let mut chain = DescChain::default();

    // No request pending.
    assert_eq!(q.pop(&mem, true, &mut chain), Taken::Empty);

    // A direct chain of two descriptors: request (16 bytes) and response (32 bytes).
    ring.desc(0, 0x4_0000, 16, DESC_F_NEXT, 1);
    ring.desc(1, 0x4_1000, 32, DESC_F_WRITE, 0);
    mem.write_u32(0x4_0000, 0x0100_abcd);
    ring.avail(0);
    assert_eq!(q.pop(&mem, true, &mut chain), Taken::Complete);
    assert_eq!(chain.id, 0);
    assert_eq!(chain.descs.len(), 2);
    assert_eq!(chain.read_len(), 16);
    assert_eq!(chain.write_len(), 32);
    let mut buf = [0u8; 16];
    assert_eq!(chain.read(&mem, &mut buf), 16);
    assert_eq!(&buf[..4], &0x0100_abcd_u32.to_le_bytes());
    assert_eq!(chain.write(&mem, &[7u8; 40]), 32, "stops at the end of the writable part");
    assert_eq!(mem.read_u8(0x4_101f), 7);
    let mut small = [0u8; 4];
    assert_eq!(chain.read(&mem, &mut small), 4, "reads only what fits");
    assert_eq!(q.pop(&mem, true, &mut chain), Taken::Empty, "nothing more is pending");

    // Second request: the head descriptor points at an indirect table. The
    // entries of such a table are consecutive and their `next` fields are
    // unused; like the Linux driver, the test leaves them at any value.
    for i in 0..8 {
        ring.desc(i, 0, 0, 0, 0);
    }
    let table = 0x5_0000;
    ring.desc(0, table, 3 * 16, DESC_F_INDIRECT, 0);
    for (i, (addr, len, flags)) in [
        (0x6_0000, 8, DESC_F_NEXT),
        (0x6_1000, 4, DESC_F_WRITE | DESC_F_NEXT),
        (0x6_2000, 4, DESC_F_WRITE),
    ]
    .iter()
    .enumerate()
    {
        let a = table + i as u64 * 16;
        mem.write_u64(a, *addr);
        mem.write_u32(a + 8, *len);
        mem.write_u8(a + 12, *flags);
        mem.write_u16(a + 13, 0xbeef);
    }
    ring.avail(0);
    assert_eq!(q.pop(&mem, true, &mut chain), Taken::Complete);
    assert_eq!(chain.id, 0);
    assert_eq!(chain.descs.len(), 3);
    assert_eq!(chain.read_len(), 8);
    assert_eq!(chain.write_len(), 8);

    // Without the indirect feature the same head is a single descriptor.
    ring.avail(0);
    assert_eq!(q.pop(&mem, false, &mut chain), Taken::Complete);
    assert_eq!(chain.descs.len(), 1);
    assert_eq!(chain.descs[0].flags, DESC_F_INDIRECT);

    // A chain that leaves the descriptor table is dropped, as is a head
    // beyond the queue size; the trace names the reason.
    ring.desc(2, 0, 0, DESC_F_NEXT, 99);
    ring.avail(2);
    assert_eq!(q.pop(&mem, true, &mut chain), Taken::Malformed("the chain leaves the descriptor table"));
    ring.avail(8);
    assert_eq!(q.pop(&mem, true, &mut chain), Taken::Malformed("the head descriptor lies outside the descriptor table"));
    assert_eq!(q.last_avail_idx, 5, "dropped chains are consumed all the same");

    // An indirect chain that does not end inside its table is dropped too.
    mem.write_u8(table + 2 * 16 + 12, DESC_F_NEXT | DESC_F_WRITE);
    ring.desc(0, table, 3 * 16, DESC_F_INDIRECT, 0);
    ring.avail(0);
    assert_eq!(q.pop(&mem, true, &mut chain), Taken::Malformed("the chain leaves its indirect table"));
    assert_eq!(q.last_avail_idx, 6);

    // Completions.
    q.push_used(&mem, 0, 32);
    q.push_used(&mem, 1, 8);
    assert_eq!(mem.read_u16(ring.used + 2), 0, "the index is published by flush()");
    q.flush(&mem);
    assert_eq!(q.used_idx, 2);
    assert_eq!(ring.used(0), (0, 32));
    assert_eq!(ring.used(1), (1, 8));
    assert_eq!(mem.read_u16(ring.used + 2), 2);
    // A disabled queue takes no completions.
    q.ready = false;
    q.push_used(&mem, 2, 0);
    assert_eq!(q.used_idx, 2);
}

#[test]
fn interrupt_suppression_rules() {
    let mem = test_mem();
    let ring = Ring::new(mem.clone(), 8);
    let mut q = ring.queue();

    // Without the event index feature the available ring flags decide.
    assert!(q.needs_interrupt(&mem, false));
    mem.write_u16(ring.avail, AVAIL_F_NO_INTERRUPT);
    assert!(!q.needs_interrupt(&mem, false));
    mem.write_u16(ring.avail, 0);

    // With it, the driver names the used ring index it waits for; here 0,
    // the first completion.
    assert!(!q.needs_interrupt(&mem, true), "nothing completed yet");
    q.used_idx = 1;
    assert!(q.needs_interrupt(&mem, true), "the completion the driver waits for");
    q.signalled_used = 1;
    assert!(!q.needs_interrupt(&mem, true), "already signalled");
    q.used_idx = 2;
    assert!(!q.needs_interrupt(&mem, true), "the driver still waits for index 0");
    // The driver consumed both and waits for index 2: no interrupt until
    // the entry with that index has been written.
    mem.write_u16(ring.event(), 2);
    assert!(!q.needs_interrupt(&mem, true));
    q.used_idx = 3;
    assert!(q.needs_interrupt(&mem, true));

    // The rule is evaluated on wrapped 16-bit counters.
    assert!(vring_need_event(1, 2, 0));
    assert!(!vring_need_event(5, 2, 0));
    assert!(!vring_need_event(0xffff, 0, 0));
    assert!(vring_need_event(0xffff, 0, 1));
}

fn mmio(bus: &PciBus, off: u64, size: u32) -> u64 {
    bus.mmio_read(0xc000_0000 + off, size).unwrap()
}

fn mmio_write(bus: &PciBus, off: u64, val: u64, size: u32) {
    assert!(bus.mmio_write(0xc000_0000 + off, val, size));
}

/// Sets up queue 0 on `ring` the way the kernel's setup_vq() does.
fn setup_queue(bus: &PciBus, ring: &Ring) {
    mmio_write(bus, 0x16, 0, 2);
    mmio_write(bus, 0x18, u64::from(ring.size), 2);
    mmio_write(bus, 0x20, ring.desc, 4);
    mmio_write(bus, 0x24, 0, 4);
    mmio_write(bus, 0x28, ring.avail, 4);
    mmio_write(bus, 0x2c, 0, 4);
    mmio_write(bus, 0x30, ring.used, 4);
    mmio_write(bus, 0x34, 0, 4);
}

#[test]
fn linux_probe_sequence() {
    let mem = test_mem();
    let irq = Arc::new(CountIrq(Mutex::new(Vec::new())));
    let echo = Arc::new(Echo { requests: AtomicU32::new(0) });
    let mut bus = PciBus::new();
    let pci = Arc::new(VirtioPci::new(echo.clone(), mem.clone(), irq.clone(), 10));
    bus.attach(1, pci.clone(), 0xc000_0000);
    const BASE: u8 = STATUS_ACKNOWLEDGE | STATUS_DRIVER;

    // Configuration space: identifiers, class and the four capabilities.
    let dev = bus.slot(1).unwrap();
    {
        let cfg = dev.cfg.lock().unwrap();
        assert_eq!(cfg.get16(0x00), 0x1af4);
        assert_eq!(cfg.get16(0x02), 0x1050, "0x1040 + virtio GPU id 16");
        assert_eq!(cfg.get16(0x2c), 0x1af4, "subsystem vendor is the virtio vendor");
        assert_eq!(cfg.read(0x0b, 1), 0x03, "display controller");
        assert_eq!(cfg.get8(0x0a), 0x80, "display other subclass");
        assert_eq!(cfg.get8(0x3c), 10, "interrupt line matches the wiring");
        assert_eq!(cfg.get8(0x34), 0x40, "first capability");
        let mut pos = 0x40usize;
        let mut caps = Vec::new();
        while pos != 0 {
            assert_eq!(cfg.get8(pos), 9, "vendor-specific capability");
            assert_eq!(cfg.get8(pos + 2) as usize, if cfg.get8(pos + 3) == 2 { 20 } else { 16 });
            caps.push((cfg.get8(pos + 3), cfg.get8(pos + 4), cfg.get32(pos + 8), cfg.get32(pos + 12)));
            pos = usize::from(cfg.get8(pos + 1));
        }
        assert_eq!(
            caps,
            vec![(1, 0, 0x0000, 0x1000), (3, 0, 0x1000, 0x1000), (4, 0, 0x2000, 0x1000), (2, 0, 0x3000, 0x1000)]
        );
        assert_eq!(cfg.get32(0x70 + 16), 4, "notify offset multiplier");
    }
    assert_eq!(dev.intx_gsi(&dev.info()), Some(10));
    assert_eq!(pci.pci_device_id(), 0x1050);

    // Device features are read half by half.
    let offered = 1 << 60 | 1 | F_VERSION_1 | F_RING_INDIRECT_DESC | F_RING_EVENT_IDX;
    assert_eq!(mmio(&bus, 0x04, 4), (offered & 0xffff_ffff) as u64, "low half, selector 0 after reset");
    mmio_write(&bus, 0x00, 1, 4);
    assert_eq!(mmio(&bus, 0x04, 4), ((offered >> 32) & 0xffff_ffff) as u64, "high half");
    mmio_write(&bus, 0x00, 7, 4);
    assert_eq!(mmio(&bus, 0x04, 4), 0, "unknown feature half");
    assert_eq!(mmio(&bus, 0x12, 2), 1, "one queue");
    assert_eq!(mmio(&bus, 0x10, 2), 0xffff, "no MSI-X");
    assert_eq!(mmio(&bus, 0x18, 2), 256, "maximum queue size");
    assert_eq!(mmio(&bus, 0x1a, 2), 0xffff, "no MSI-X vector");
    assert_eq!(mmio(&bus, 0x1e, 2), 0, "notify offset of queue 0");
    mmio_write(&bus, 0x16, 1, 2);
    assert_eq!(mmio(&bus, 0x18, 2), 0, "queue 1 does not exist");
    assert_eq!(mmio(&bus, 0x2000, 4), 0x100, "device configuration");

    // The driver resets the device, then acknowledges it.
    mmio_write(&bus, 0x14, 0, 1);
    assert_eq!(mmio(&bus, 0x14, 1), 0, "writing zero resets");
    mmio_write(&bus, 0x14, u64::from(STATUS_FAILED), 1);
    assert_eq!(mmio(&bus, 0x14, 1), u64::from(STATUS_FAILED), "the driver may report that it gave up");
    mmio_write(&bus, 0x14, u64::from(STATUS_DEVICE_NEEDS_RESET), 1);
    assert_eq!(mmio(&bus, 0x14, 1), 0, "the driver cannot set the device's bit");
    mmio_write(&bus, 0x14, u64::from(BASE), 1);
    assert_eq!(mmio(&bus, 0x14, 1), u64::from(BASE));

    // Feature negotiation without the optional ring features.
    let accepted = 1 << 60 | 1 | F_VERSION_1;
    mmio_write(&bus, 0x08, 0, 4);
    mmio_write(&bus, 0x0c, (accepted & 0xffff_ffff) as u64, 4);
    mmio_write(&bus, 0x08, 1, 4);
    mmio_write(&bus, 0x0c, ((accepted >> 32) & 0xffff_ffff) as u64, 4);
    assert_eq!(mmio(&bus, 0x0c, 4), ((accepted >> 32) & 0xffff_ffff) as u64);
    mmio_write(&bus, 0x14, u64::from(BASE | STATUS_FEATURES_OK), 1);
    let status = mmio(&bus, 0x14, 1) as u8;
    assert_eq!(status & STATUS_FAILED, 0, "features accepted: {status:#x}");
    assert_eq!(status & STATUS_FEATURES_OK, STATUS_FEATURES_OK);

    // Queue setup and activation.
    let ring = Ring::new(mem.clone(), 256);
    setup_queue(&bus, &ring);
    assert_eq!(mmio(&bus, 0x1c, 2), 0, "not enabled yet");
    assert_eq!(mmio(&bus, 0x20, 8), ring.desc);
    mmio_write(&bus, 0x1c, 1, 2);
    assert_eq!(mmio(&bus, 0x1c, 2), 1, "queue enabled");
    mmio_write(&bus, 0x14, u64::from(BASE | STATUS_FEATURES_OK | STATUS_DRIVER_OK), 1);
    assert_eq!(pci.status() & STATUS_DRIVER_OK, STATUS_DRIVER_OK);

    // A request and its completion, with the interrupt that reports it.
    ring.desc(0, 0x4_0000, 16, DESC_F_NEXT, 1);
    ring.desc(1, 0x4_1000, 32, DESC_F_WRITE, 0);
    mem.write_u64(0x4_0000, 0x0123_4567_89ab_cdef);
    ring.avail(0);
    mmio_write(&bus, 0x3000, 0, 2);
    assert_eq!(echo.requests(), 1);
    assert_eq!(mem.read_u16(ring.used + 2), 1);
    assert_eq!(ring.used(0), (0, 16));
    assert_eq!(mem.read_u64(0x4_1000), 0x0123_4567_89ab_cdef, "the request was echoed");
    assert_eq!(mmio(&bus, 0x1000, 1), 1, "queue interrupt pending");
    assert_eq!(mmio(&bus, 0x1000, 1), 0, "reading the register clears it");
    assert_eq!(irq.log(), vec![(10, true), (10, false)]);

    // Two more requests complete before the driver looks again: one line
    // assertion for both, released when the status register is read.
    ring.avail(1);
    ring.avail(1);
    mmio_write(&bus, 0x3000, 0, 2);
    assert_eq!(echo.requests(), 3);
    assert_eq!(mem.read_u16(ring.used + 2), 3);
    assert_eq!(irq.log(), vec![(10, true), (10, false), (10, true)]);
    // A notification without pending requests changes nothing.
    mmio_write(&bus, 0x3000, 0, 2);
    assert_eq!(irq.log().len(), 3);
    assert_eq!(mmio(&bus, 0x1000, 1), 1);
    assert_eq!(irq.log().len(), 4);

    // With INTx# disabled the interrupt status is still kept, but no line
    // is driven; the driver polls.
    bus.pio_write(0xcf8, 0x8000_0000 | 1 << 11 | 4, 4);
    bus.pio_write(0xcfc, (COMMAND_MEMORY | COMMAND_BUS_MASTER | COMMAND_INTX_DISABLE) as u32, 2);
    assert_eq!(bus.pio_read(0xcfc, 2), (COMMAND_MEMORY | COMMAND_BUS_MASTER | COMMAND_INTX_DISABLE) as u32);
    ring.avail(0);
    mmio_write(&bus, 0x3000, 0, 2);
    assert_eq!(echo.requests(), 4);
    assert_eq!(mmio(&bus, 0x1000, 1), 1);
    assert_eq!(irq.log().len(), 4, "no interrupt was driven");

    // A status write of zero resets everything.
    mmio_write(&bus, 0x14, 0, 1);
    assert_eq!(mmio(&bus, 0x14, 1), 0);
    assert_eq!(mmio(&bus, 0x0c, 4), 0, "features cleared");
    assert_eq!(mmio(&bus, 0x00, 4), 0, "feature selectors cleared");
    mmio_write(&bus, 0x16, 0, 2);
    assert_eq!(mmio(&bus, 0x20, 8), 0, "ring addresses cleared");
    assert_eq!(mmio(&bus, 0x1c, 2), 0, "queue disabled");
    assert_eq!(mmio(&bus, 0x18, 2), 256, "size back to the maximum");

    // A queue whose used ring points outside RAM is not enabled.
    setup_queue(&bus, &ring);
    mmio_write(&bus, 0x34, 0x7fff, 4);
    mmio_write(&bus, 0x1c, 1, 2);
    assert_eq!(mmio(&bus, 0x1c, 2), 0, "queue stays disabled");
    mmio_write(&bus, 0x34, 0, 4);
    // Once enabled, the ring addresses and the size are fixed.
    mmio_write(&bus, 0x18, 512, 2);
    assert_eq!(mmio(&bus, 0x18, 2), 256, "larger than the maximum");
    mmio_write(&bus, 0x1c, 1, 2);
    assert_eq!(mmio(&bus, 0x1c, 2), 1);
    mmio_write(&bus, 0x30, 0x1234_0000, 4);
    assert_eq!(mmio(&bus, 0x20, 8), ring.desc);
    assert_eq!(mmio(&bus, 0x30, 8), ring.used);

    // Offering a feature the device does not have fails the device.
    mmio_write(&bus, 0x14, 0, 1);
    mmio_write(&bus, 0x14, u64::from(BASE), 1);
    mmio_write(&bus, 0x08, 1, 4);
    mmio_write(&bus, 0x0c, (F_VERSION_1 >> 32) | 1 << 31, 4);
    mmio_write(&bus, 0x14, u64::from(BASE | STATUS_FEATURES_OK | STATUS_DRIVER_OK), 1);
    let status = mmio(&bus, 0x14, 1) as u8;
    assert_eq!(status & STATUS_FAILED, STATUS_FAILED, "status {status:#x}");

    // Writes that straddle two fields, or to read-only fields, are ignored.
    mmio_write(&bus, 0x14, 0, 1);
    mmio_write(&bus, 0x17, 0xffff, 2);
    assert_eq!(mmio(&bus, 0x16, 2), 0);
    mmio_write(&bus, 0x04, 0xffff_ffff, 4);
    mmio_write(&bus, 0x00, 0, 4);
    assert_eq!(mmio(&bus, 0x04, 4), (offered & 0xffff_ffff) as u64);
    mmio_write(&bus, 0x04 + 1, 0, 3);
    assert_eq!(mmio(&bus, 0x04, 4), (offered & 0xffff_ffff) as u64);
    assert_eq!(mmio(&bus, 0x2000, 4), 0x100);
    assert_eq!(mmio(&bus, 0x2004, 2), 0x104, "device configuration offset");
    assert_eq!(bus.mmio_read(0xc000_3ffe, 2), Some(0), "end of the BAR reads as zero");
    assert_eq!(bus.mmio_read(0xc000_4000, 2), None, "outside of the BAR");

    // Now with the event index and indirect descriptor features negotiated;
    // the driver enables INTx# again.
    bus.pio_write(0xcf8, 0x8000_0000 | 1 << 11 | 4, 4);
    bus.pio_write(0xcfc, (COMMAND_MEMORY | COMMAND_BUS_MASTER) as u32, 2);
    assert_eq!(bus.pio_read(0xcfc, 2), (COMMAND_MEMORY | COMMAND_BUS_MASTER) as u32);
    mmio_write(&bus, 0x14, 0, 1);
    mmio_write(&bus, 0x14, u64::from(BASE), 1);
    mmio_write(&bus, 0x08, 0, 4);
    mmio_write(&bus, 0x0c, (offered & 0xffff_ffff) as u64, 4);
    mmio_write(&bus, 0x08, 1, 4);
    mmio_write(&bus, 0x0c, ((offered >> 32) & 0xffff_ffff) as u64, 4);
    mmio_write(&bus, 0x14, u64::from(BASE | STATUS_FEATURES_OK), 1);
    assert_eq!(mmio(&bus, 0x14, 1) as u8 & STATUS_FAILED, 0);
    // The driver shrinks the queue to 8 entries.
    let ring = Ring::new(mem.clone(), 8);
    setup_queue(&bus, &ring);
    mmio_write(&bus, 0x18, 8, 2);
    mmio_write(&bus, 0x1c, 1, 2);
    assert_eq!(mmio(&bus, 0x18, 2), 8, "the driver may shrink the queue");
    mmio_write(&bus, 0x14, u64::from(BASE | STATUS_FEATURES_OK | STATUS_DRIVER_OK), 1);
    let before = irq.log().len();

    // The driver waits for its first completion (index 0).
    ring.desc(0, 0x4_0000, 16, DESC_F_NEXT, 1);
    ring.desc(1, 0x4_1000, 32, DESC_F_WRITE, 0);
    ring.avail(0);
    mmio_write(&bus, 0x3000, 0, 2);
    assert_eq!(irq.log()[before..], vec![(10, true)]);
    assert_eq!(mmio(&bus, 0x1000, 1), 1);
    assert_eq!(mmio(&bus, 0x1000, 1), 0);
    assert_eq!(irq.log().len(), before + 2);

    // An indirect request completes, but the driver has not advanced its
    // event index, so no interrupt is due.
    let table = 0x5_0000;
    ring.desc(2, table, 2 * 16, DESC_F_INDIRECT, 0);
    mem.write_u64(table, 0x4_0000);
    mem.write_u32(table + 8, 16);
    mem.write_u8(table + 12, DESC_F_NEXT);
    mem.write_u16(table + 13, 1);
    mem.write_u64(table + 16, 0x4_2000);
    mem.write_u32(table + 24, 32);
    mem.write_u8(table + 28, DESC_F_WRITE);
    mem.write_u16(table + 36, 0);
    ring.avail(2);
    mmio_write(&bus, 0x3000, 0, 2);
    assert_eq!(echo.requests(), 6);
    assert_eq!(ring.used(1), (2, 16), "indirect chain handled");
    assert_eq!(mmio(&bus, 0x1000, 1), 0);
    assert_eq!(irq.log().len(), before + 2);

    // The driver consumed both completions and waits for index 2: the next
    // completion is reported.
    mem.write_u16(ring.event(), 2);
    ring.avail(0);
    mmio_write(&bus, 0x3000, 0, 2);
    assert_eq!(irq.log()[before + 2..], vec![(10, true)]);
    assert_eq!(mmio(&bus, 0x1000, 1), 1);

    // A notification for an unknown queue is harmless.
    mmio_write(&bus, 0x3004, 0, 2);
    assert_eq!(mmio(&bus, 0x3004, 2), 0, "notifications read as zero");
}

#[test]
fn the_device_publishes_how_far_it_has_come() {
    // With the event index feature the driver suppresses its kick when the
    // device is close enough to its position, as the `avail_event` field of
    // the used ring says. A device that never writes the field strands every
    // request after the first one: the Linux block driver offers its second
    // request, reads the stale field and never kicks.
    let mem = test_mem();
    let irq = Arc::new(CountIrq(Mutex::new(Vec::new())));
    let echo = Arc::new(Echo { requests: AtomicU32::new(0) });
    let mut bus = PciBus::new();
    let pci = Arc::new(VirtioPci::new(echo.clone(), mem.clone(), irq.clone(), 10));
    bus.attach(1, pci.clone(), 0xc000_0000);
    const BASE: u8 = STATUS_ACKNOWLEDGE | STATUS_DRIVER;

    // The event index feature is part of the offer; the driver takes it.
    let offered = 1 << 60 | 1 | F_VERSION_1 | F_RING_INDIRECT_DESC | F_RING_EVENT_IDX;
    assert_eq!(mmio(&bus, 0x04, 4), (offered & 0xffff_ffff) as u64);
    mmio_write(&bus, 0x14, 0, 1);
    mmio_write(&bus, 0x14, u64::from(BASE), 1);
    mmio_write(&bus, 0x08, 0, 4);
    mmio_write(&bus, 0x0c, (offered & 0xffff_ffff) as u64, 4);
    mmio_write(&bus, 0x08, 1, 4);
    mmio_write(&bus, 0x0c, ((offered >> 32) & 0xffff_ffff) as u64, 4);
    mmio_write(&bus, 0x14, u64::from(BASE | STATUS_FEATURES_OK | STATUS_DRIVER_OK), 1);
    assert_eq!(mmio(&bus, 0x14, 1) as u8 & STATUS_FEATURES_OK, STATUS_FEATURES_OK);

    // Queue setup and activation, the way the kernel's setup_vq() does it.
    let ring = Ring::new(mem.clone(), 8);
    setup_queue(&bus, &ring);
    mmio_write(&bus, 0x1c, 1, 2);
    // A stale field from an earlier run of the device is replaced: nothing
    // has been taken.
    assert_eq!(mem.read_u16(ring.avail_event()), 0);

    // One request is taken and completed; the field must say so.
    ring.desc(0, 0x4_0000, 16, DESC_F_NEXT, 1);
    ring.desc(1, 0x4_1000, 32, DESC_F_WRITE, 0);
    ring.avail(0);
    mmio_write(&bus, 0x3000, 0, 2);
    assert_eq!(echo.requests(), 1);
    assert_eq!(mem.read_u16(ring.avail_event()), 1, "one request has been taken");

    // The Linux rule for the second request: with the field at 1 and the
    // driver at 1, the kick is needed and the device takes the request.
    ring.avail(0);
    mmio_write(&bus, 0x3000, 0, 2);
    assert_eq!(echo.requests(), 2);
    assert_eq!(mem.read_u16(ring.avail_event()), 2);
    assert_eq!(mem.read_u16(ring.used + 2), 2);
}

#[test]
fn queue_report_names_what_waits() {
    let mem = test_mem();
    let irq = Arc::new(CountIrq(Mutex::new(Vec::new())));
    let echo = Arc::new(Echo { requests: AtomicU32::new(0) });
    let mut bus = PciBus::new();
    let pci = Arc::new(VirtioPci::new(echo.clone(), mem.clone(), irq.clone(), 10));
    bus.attach(1, pci.clone(), 0xc000_0000);

    // Nothing is set up yet.
    assert_eq!(
        pci.queue_report(),
        vec![
            "virtio-gpu: status 0x00, driver features 0x0000000000000000, interrupt status 0x00, the INTx line on GSI 10 is released, INTx is enabled",
            "virtio-gpu: queue 0 is not started",
        ]
    );

    // All features are negotiated and the queue started, as the driver does it.
    const BASE: u8 = STATUS_ACKNOWLEDGE | STATUS_DRIVER;
    let accepted = 1 << 60 | 1 | F_VERSION_1 | F_RING_INDIRECT_DESC | F_RING_EVENT_IDX;
    mmio_write(&bus, 0x14, u64::from(BASE), 1);
    mmio_write(&bus, 0x08, 0, 4);
    mmio_write(&bus, 0x0c, (accepted & 0xffff_ffff) as u64, 4);
    mmio_write(&bus, 0x08, 1, 4);
    mmio_write(&bus, 0x0c, ((accepted >> 32) & 0xffff_ffff) as u64, 4);
    mmio_write(&bus, 0x14, u64::from(BASE | STATUS_FEATURES_OK), 1);
    let ring = Ring::new(mem.clone(), 8);
    setup_queue(&bus, &ring);
    mmio_write(&bus, 0x18, 8, 2);
    mmio_write(&bus, 0x1c, 1, 2);
    mmio_write(&bus, 0x14, u64::from(BASE | STATUS_FEATURES_OK | STATUS_DRIVER_OK), 1);

    // The driver offers a request; the device has not been told.
    ring.desc(0, 0x4_0000, 16, DESC_F_NEXT, 1);
    ring.desc(1, 0x4_1000, 32, DESC_F_WRITE, 0);
    ring.avail(0);
    let report = pci.queue_report();
    assert!(report[0].starts_with("virtio-gpu: status 0x0f, driver features 0x1000000130000001, "), "{}", report[0]);
    assert!(report[0].ends_with("interrupt status 0x00, the INTx line on GSI 10 is released, INTx is enabled"), "{}", report[0]);
    assert_eq!(
        report[1],
        "virtio-gpu: queue 0 has 8 entries at desc 0x10000, avail 0x20000, used 0x30000; the driver offers up to 1, the device has taken 0 and completed 0, and the used ring in RAM says 0; the last interrupt was raised at 0; the available ring's flags are 0x0000, the driver asks to be interrupted at used index 0 and the device asks to be notified at available index 0"
    );
    assert_eq!(
        report[2..],
        vec![
            "virtio-gpu: waiting in slot 0: head 0, at 0x40000, 16 bytes, flags 0x1 (continues), next 1",
            "virtio-gpu:   descriptor 1: at 0x41000, 32 bytes, flags 0x2 (the device writes), next 0",
        ]
    );

    // The notification takes the request: nothing waits, and the interrupt
    // for the completion is pending.
    mmio_write(&bus, 0x3000, 0, 2);
    let report = pci.queue_report();
    assert!(report[0].ends_with("interrupt status 0x01, the INTx line on GSI 10 is asserted, INTx is enabled"), "{}", report[0]);
    assert!(report[1].contains("the driver offers up to 1, the device has taken 1 and completed 1, and the used ring in RAM says 1; the last interrupt was raised at 1;"), "{}", report[1]);
    assert_eq!(report.len(), 2);

    // An indirect request that waits shows the entries of its table.
    let table = 0x5_0000;
    ring.desc(2, table, 2 * 16, DESC_F_INDIRECT, 0);
    mem.write_u64(table, 0x4_0000);
    mem.write_u32(table + 8, 16);
    mem.write_u8(table + 12, DESC_F_NEXT);
    mem.write_u16(table + 13, 1);
    mem.write_u64(table + 16, 0x4_2000);
    mem.write_u32(table + 24, 32);
    mem.write_u8(table + 28, DESC_F_WRITE);
    mem.write_u16(table + 36, 0);
    ring.avail(2);
    assert_eq!(
        pci.queue_report()[2..],
        vec![
            "virtio-gpu: waiting in slot 1: head 2, at 0x50000, 32 bytes, flags 0x4 (indirect), next 0",
            "virtio-gpu:   indirect entry 0: at 0x40000, 16 bytes, flags 0x1 (continues), next 1",
            "virtio-gpu:   indirect entry 1: at 0x42000, 32 bytes, flags 0x2 (the device writes), next 0",
        ]
    );
}
