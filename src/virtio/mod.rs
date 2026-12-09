//! virtio: the modern (virtio 1.0) PCI transport and the split virtqueue.
//!
//! Each device exposes one 16 KiB memory BAR with the four regions the virtio
//! PCI specification names: the common configuration structure, the interrupt
//! status byte, the device specific configuration and the notification area.
//! Configuration accesses arrive as memory writes and are serialised by one
//! mutex per device; the rings themselves live in guest RAM and are read and
//! written in place, so a request costs no copy beyond what the device does.
//!
//! Requests are handled on the virtual CPU thread that notifies the queue.
//! That keeps the path from the guest's write to the response as short as
//! possible and needs no extra threads for the block and graphics devices.
//! A device that completes its work asynchronously (from another thread) gets
//! a function from the transport that raises the queue interrupt when it is
//! done.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::bus::{GuestMemory, IrqChip};
use crate::devices::pci::{ConfigInfo, PciDevice, VIRTIO_VENDOR_ID, COMMAND_INTX_DISABLE};
use crate::devices::{read_le, write_le};

// Transport feature bits.
pub const F_VERSION_1: u64 = 1 << 32;
pub const F_RING_INDIRECT_DESC: u64 = 1 << 28;
pub const F_RING_EVENT_IDX: u64 = 1 << 29;

// Device status byte.
pub const STATUS_ACKNOWLEDGE: u8 = 1 << 0;
pub const STATUS_DRIVER: u8 = 1 << 1;
pub const STATUS_DRIVER_OK: u8 = 1 << 2;
pub const STATUS_FEATURES_OK: u8 = 1 << 3;
pub const STATUS_DEVICE_NEEDS_RESET: u8 = 1 << 6;
pub const STATUS_FAILED: u8 = 1 << 7;

// virtio device ids.
pub const DEVICE_ID_BLOCK: u16 = 2;
pub const DEVICE_ID_GPU: u16 = 16;

// Descriptor and ring flags.
pub const DESC_F_NEXT: u8 = 1;
pub const DESC_F_WRITE: u8 = 2;
pub const DESC_F_INDIRECT: u8 = 4;
pub const AVAIL_F_NO_INTERRUPT: u16 = 1;
pub const USED_F_NO_NOTIFY: u16 = 1;

/// Longest descriptor chain the device follows. The Linux driver never builds
/// longer ones (its queues hold at most 1024 entries), so a chain that does
/// not end within this many descriptors is a driver bug and is dropped.
const MAX_CHAIN: u32 = 1024;

/// Interrupt status register bits.
const ISR_QUEUE_INTERRUPT: u8 = 1 << 0;
const ISR_CONFIG_INTERRUPT: u8 = 1 << 1;

// Vendor-specific capabilities, as numbered by the virtio PCI specification.
pub const VIRTIO_PCI_CAP_COMMON_CFG: u8 = 1;
pub const VIRTIO_PCI_CAP_NOTIFY_CFG: u8 = 2;
pub const VIRTIO_PCI_CAP_ISR_CFG: u8 = 3;
pub const VIRTIO_PCI_CAP_DEVICE_CFG: u8 = 4;

/// Size of the memory BAR of every virtio device.
pub const BAR_SIZE: u32 = 0x4000;
/// Offsets of the four regions inside the BAR.
const OFF_COMMON: u64 = 0x0000;
const OFF_ISR: u64 = 0x1000;
const OFF_DEVICE: u64 = 0x2000;
const OFF_NOTIFY: u64 = 0x3000;
const REGION_LEN: u32 = 0x1000;
/// Distance in bytes between the notification words of two queues.
const NOTIFY_MULTIPLIER: u32 = 4;
/// Size of the common configuration structure.
const COMMON_LEN: u64 = 56;

/// Function a device calls to have queue `q` checked for a pending interrupt.
pub type InterruptFn = Arc<dyn Fn(u16) + Send + Sync>;

/// A virtio device behind the PCI transport.
pub trait VirtioDevice: Send + Sync {
    /// virtio device id, for example 2 for block devices and 16 for GPUs.
    fn device_id(&self) -> u16;
    /// PCI class code: base class, subclass, programming interface.
    fn class_code(&self) -> u32;
    /// Features the device offers, without the transport features.
    fn features(&self) -> u64;
    /// Number of virtqueues.
    fn num_queues(&self) -> u16 {
        1
    }
    /// Longest queue the device supports (a power of two).
    fn queue_size(&self) -> u16 {
        256
    }
    /// Size of the device specific configuration space.
    fn config_len(&self) -> u32 {
        0
    }
    /// Reads the device specific configuration space.
    fn read_config(&self, off: u32, size: u32) -> u64;
    /// Writes the device specific configuration space.
    fn write_config(&self, _off: u32, _val: u64, _size: u32) {}
    /// Handles one request chain and returns the number of bytes written to
    /// device-writable descriptors, which the driver finds in the used ring.
    ///
    /// The chain has already been taken from the available ring; the
    /// transport adds it to the used ring and raises the interrupt.
    fn handle_request(&self, mem: &GuestMemory, queue: u16, chain: &DescChain) -> u32;
    /// Called after every change of the status byte, with the new status.
    fn status_changed(&self, _status: u8) {}
    /// Receives the function that raises the interrupt of a queue; a device
    /// whose requests complete on another thread calls it when they do.
    fn set_interrupt_fn(&self, _interrupt: InterruptFn) {}
}

/// One entry of a descriptor table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Desc {
    pub addr: u64,
    pub len: u32,
    pub flags: u8,
    pub next: u16,
}

impl Desc {
    /// True when the device writes to the buffer.
    pub fn is_write(&self) -> bool {
        self.flags & DESC_F_WRITE != 0
    }
}

/// A chain of descriptors taken from the available ring.
#[derive(Debug, Default)]
pub struct DescChain {
    /// Index of the head descriptor; the driver matches completions by it.
    pub id: u16,
    pub descs: Vec<Desc>,
}

impl DescChain {
    /// Total length of the device-readable descriptors.
    pub fn read_len(&self) -> u64 {
        self.descs.iter().filter(|d| !d.is_write()).map(|d| u64::from(d.len)).sum()
    }

    /// Total length of the device-writable descriptors.
    pub fn write_len(&self) -> u64 {
        self.descs.iter().filter(|d| d.is_write()).map(|d| u64::from(d.len)).sum()
    }

    /// Copies the contents of the device-readable descriptors, in order, into
    /// `buf` and returns the number of bytes copied.
    pub fn read(&self, mem: &GuestMemory, mut buf: &mut [u8]) -> usize {
        let mut done = 0;
        for d in &self.descs {
            if d.is_write() || d.len == 0 {
                continue;
            }
            let n = (d.len as usize).min(buf.len());
            if n == 0 {
                break;
            }
            let copied = mem.read(d.addr, &mut buf[..n]);
            done += copied;
            buf = &mut buf[n..];
            if copied < n {
                break;
            }
        }
        done
    }

    /// Copies `buf` into the device-writable descriptors, in order, and
    /// returns the number of bytes copied.
    pub fn write(&self, mem: &GuestMemory, mut buf: &[u8]) -> usize {
        let mut done = 0;
        for d in &self.descs {
            if !d.is_write() || d.len == 0 {
                continue;
            }
            let n = (d.len as usize).min(buf.len());
            if n == 0 {
                break;
            }
            let copied = mem.write(d.addr, &buf[..n]);
            done += copied;
            buf = &buf[n..];
            if copied < n {
                break;
            }
        }
        done
    }
}

/// Result of taking the next request from the available ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Taken {
    /// The driver has offered no request that the device has not taken yet.
    Empty,
    /// A complete descriptor chain was taken.
    Complete,
    /// An entry was consumed, but its descriptors do not form a chain the
    /// device can use. The entry is skipped; nothing is completed for it.
    Malformed(&'static str),
}

/// One split virtqueue: the addresses the driver chose and the device's
/// position in the rings.
#[derive(Debug, Clone)]
pub struct QueueState {
    /// Number of entries, a power of two.
    pub size: u16,
    /// Set when the driver has enabled the queue with valid addresses.
    pub ready: bool,
    pub desc: u64,
    pub avail: u64,
    pub used: u64,
    /// Number of available ring entries consumed so far (a free-running index).
    pub last_avail_idx: u16,
    /// Number of used ring entries written so far (a free-running index).
    pub used_idx: u16,
    /// `used_idx` at the last interrupt raised for this queue.
    pub signalled_used: u16,
}

impl QueueState {
    pub fn new(size: u16) -> QueueState {
        QueueState {
            size,
            ready: false,
            desc: 0,
            avail: 0,
            used: 0,
            last_avail_idx: 0,
            used_idx: 0,
            signalled_used: 0,
        }
    }

    /// Brings the queue back to its state after a device reset, keeping only
    /// the maximum size.
    pub fn reset(&mut self) {
        self.ready = false;
        self.desc = 0;
        self.avail = 0;
        self.used = 0;
        self.last_avail_idx = 0;
        self.used_idx = 0;
        self.signalled_used = 0;
    }

    fn read_desc(mem: &GuestMemory, addr: u64) -> Desc {
        Desc {
            addr: mem.read_u64(addr),
            len: mem.read_u32(addr + 8),
            flags: mem.read_u8(addr + 12),
            next: mem.read_u16(addr + 13),
        }
    }

    fn desc_at(&self, mem: &GuestMemory, i: u16) -> Option<Desc> {
        // A direct descriptor is indexed modulo the queue size.
        if i >= self.size {
            return None;
        }
        Some(Self::read_desc(mem, self.desc + u64::from(i) * 16))
    }

    /// Takes the next request chain from the available ring into `chain`.
    pub fn pop(&mut self, mem: &GuestMemory, indirect: bool, chain: &mut DescChain) -> Taken {
        if !self.ready || self.size == 0 {
            return Taken::Empty;
        }
        let idx = mem.read_u16(self.avail + 2);
        if idx == self.last_avail_idx {
            return Taken::Empty;
        }
        let slot = self.avail + 4 + u64::from(self.last_avail_idx % self.size) * 2;
        let head = mem.read_u16(slot);
        self.last_avail_idx = self.last_avail_idx.wrapping_add(1);
        chain.id = head;
        chain.descs.clear();

        let Some(first) = self.desc_at(mem, head) else {
            return Taken::Malformed("the head descriptor lies outside the descriptor table");
        };
        // The head descriptor may point at an indirect table that replaces
        // the rest of the chain.
        let (base, count, mut i, consecutive) = if indirect && first.flags & DESC_F_INDIRECT != 0 {
            (first.addr, (first.len / 16).min(MAX_CHAIN), 0, true)
        } else {
            chain.descs.push(first);
            if first.flags & DESC_F_NEXT == 0 {
                return Taken::Complete;
            }
            (self.desc, u32::from(self.size), first.next, false)
        };
        loop {
            if u32::from(i) >= count {
                return Taken::Malformed(if consecutive {
                    "the chain leaves its indirect table"
                } else {
                    "the chain leaves the descriptor table"
                });
            }
            let d = Self::read_desc(mem, base + u64::from(i) * 16);
            // Only a head descriptor may name an indirect table.
            if d.flags & DESC_F_INDIRECT != 0 {
                return Taken::Malformed("a descriptor that is not the head names an indirect table");
            }
            chain.descs.push(d);
            if d.flags & DESC_F_NEXT == 0 {
                return Taken::Complete;
            }
            if chain.descs.len() as u32 >= MAX_CHAIN {
                return Taken::Malformed("the chain is longer than the device follows");
            }
            // The entries of an indirect table are consecutive and their
            // `next` fields are unused (the Linux driver never writes them);
            // only a chain in the descriptor table is linked by `next`.
            i = if consecutive { i.wrapping_add(1) } else { d.next };
        }
    }

    /// Adds a completion to the used ring. `len` is the number of bytes the
    /// device wrote to the chain's writable descriptors.
    pub fn push_used(&mut self, mem: &GuestMemory, id: u16, len: u32) {
        if !self.ready || self.size == 0 {
            return;
        }
        let ring = self.used + 4 + u64::from(self.used_idx % self.size) * 8;
        mem.write_u32(ring, u32::from(id));
        mem.write_u32(ring + 4, len);
        self.used_idx = self.used_idx.wrapping_add(1);
    }

    /// Makes the completions written so far visible to the driver by
    /// publishing the used ring index; the entries themselves are already in
    /// guest RAM.
    pub fn flush(&self, mem: &GuestMemory) {
        mem.write_u16(self.used + 2, self.used_idx);
    }

    /// Publishes how far the device has come in the available ring. The
    /// driver reads this `avail_event` field after its kick to decide whether
    /// the next request still needs one; leaving it behind at the start makes
    /// it suppress every later kick, so the device waits forever for a
    /// notification that never comes.
    pub fn publish_avail_event(&self, mem: &GuestMemory) {
        if !self.ready || self.size == 0 {
            return;
        }
        mem.write_u16(self.used + 4 + u64::from(self.size) * 8, self.last_avail_idx);
    }

    fn avail_flags(&self, mem: &GuestMemory) -> u16 {
        mem.read_u16(self.avail)
    }

    /// The index up to which the driver has offered requests, as the
    /// available ring in guest RAM shows it.
    pub fn offered(&self, mem: &GuestMemory) -> u16 {
        mem.read_u16(self.avail + 2)
    }

    /// The index up to which the device's completions are visible to the
    /// driver, as the used ring in guest RAM shows it.
    pub fn completed(&self, mem: &GuestMemory) -> u16 {
        mem.read_u16(self.used + 2)
    }

    /// The index at which the device asks to be notified, when the event
    /// index feature is in use.
    pub fn avail_event(&self, mem: &GuestMemory) -> u16 {
        mem.read_u16(self.used + 4 + u64::from(self.size) * 8)
    }

    /// The index the driver asks to be interrupted at, when the event index
    /// feature is in use.
    fn used_event(&self, mem: &GuestMemory) -> u16 {
        mem.read_u16(self.avail + 4 + u64::from(self.size) * 2)
    }

    /// True when the driver wants an interrupt for the completions written
    /// since the last one. With the event index feature, the driver names the
    /// used ring index it is waiting for; without it, the available ring's
    /// no-interrupt flag decides.
    pub fn needs_interrupt(&self, mem: &GuestMemory, event_idx: bool) -> bool {
        if event_idx {
            vring_need_event(self.used_event(mem), self.used_idx, self.signalled_used)
        } else {
            self.avail_flags(mem) & AVAIL_F_NO_INTERRUPT == 0
        }
    }
}

/// Event suppression rule of the split ring: `new` is the used ring index the
/// device has reached, `old` the index it had reached at its last interrupt.
#[inline]
pub fn vring_need_event(event: u16, new: u16, old: u16) -> bool {
    new.wrapping_sub(event).wrapping_sub(1) < new.wrapping_sub(old)
}

/// The common configuration structure of one device.
struct CommonState {
    device_feature_select: u32,
    guest_feature_select: u32,
    guest_features: u64,
    status: u8,
    generation: u8,
    queue_select: u16,
    queue_max: u16,
    queues: Vec<QueueState>,
}

/// Interrupt status byte and the state of the INTx# line.
#[derive(Default)]
struct IsrState {
    bits: u8,
    asserted: bool,
}

/// The interrupt status register and the INTx# line of one device.
pub struct VirtioPci {
    dev: Arc<dyn VirtioDevice>,
    mem: Arc<GuestMemory>,
    irq: Arc<dyn IrqChip>,
    /// GSI the INTx# pin of this device is wired to.
    gsi: u32,
    common: Mutex<CommonState>,
    isr: Mutex<IsrState>,
    intx_disabled: AtomicBool,
    config_len: u32,
    /// Lines of the device trace written so far, for the events and for the
    /// single register accesses.
    trace: AtomicUsize,
    register_trace: AtomicUsize,
}

thread_local! {
    static SCRATCH: RefCell<DescChain> = RefCell::new(DescChain { id: 0, descs: Vec::new() });
    static IN_NOTIFY: Cell<bool> = const { Cell::new(false) };
}

/// How many lines of each kind the device trace holds.
const TRACE_EVENTS: usize = 150;
const TRACE_REGISTERS: usize = 160;

/// Marks the thread as processing a notification until dropped.
struct NotifyGuard;

impl Drop for NotifyGuard {
    fn drop(&mut self) {
        IN_NOTIFY.with(|f| f.set(false));
    }
}

/// Offset and size of every field of the common configuration structure.
const COMMON_FIELDS: [(u32, u32); 16] = [
    (0x00, 4), // device_feature_select
    (0x04, 4), // device_feature
    (0x08, 4), // guest_feature_select
    (0x0c, 4), // guest_feature
    (0x10, 2), // msix_config
    (0x12, 2), // num_queues
    (0x14, 1), // device_status
    (0x15, 1), // config_generation
    (0x16, 2), // queue_select
    (0x18, 2), // queue_size
    (0x1a, 2), // queue_msix_vector
    (0x1c, 2), // queue_enable
    (0x1e, 2), // queue_notify_off
    (0x20, 8), // queue_desc
    (0x28, 8), // queue_avail
    (0x30, 8), // queue_used
];

impl VirtioPci {
    pub fn new(
        dev: Arc<dyn VirtioDevice>,
        mem: Arc<GuestMemory>,
        irq: Arc<dyn IrqChip>,
        gsi: u32,
    ) -> VirtioPci {
        let num_queues = dev.num_queues();
        let queue_max = dev.queue_size();
        let config_len = dev.config_len();
        VirtioPci {
            dev,
            mem,
            irq,
            gsi,
            common: Mutex::new(CommonState {
                device_feature_select: 0,
                guest_feature_select: 0,
                guest_features: 0,
                status: 0,
                generation: 0,
                queue_select: 0,
                queue_max,
                queues: (0..num_queues).map(|_| QueueState::new(queue_max)).collect(),
            }),
            isr: Mutex::new(IsrState::default()),
            intx_disabled: AtomicBool::new(false),
            config_len,
            trace: AtomicUsize::new(0),
            register_trace: AtomicUsize::new(0),
        }
    }

    /// Name of the device in the device trace.
    fn label(&self) -> &'static str {
        match self.dev.device_id() {
            DEVICE_ID_BLOCK => "virtio-blk",
            DEVICE_ID_GPU => "virtio-gpu",
            _ => "virtio",
        }
    }

    /// One line of the device trace.
    fn traced(&self, text: std::fmt::Arguments<'_>) {
        crate::devices::report(&self.trace, TRACE_EVENTS, text);
    }

    /// One register access of the device trace.
    fn traced_register(&self, text: std::fmt::Arguments<'_>) {
        crate::devices::report(&self.register_trace, TRACE_REGISTERS, text);
    }

    /// PCI device id of the modern-only device: 0x1040 plus the virtio id.
    pub fn pci_device_id(&self) -> u16 {
        0x1040 + self.dev.device_id()
    }

    pub fn status(&self) -> u8 {
        self.common.lock().unwrap().status
    }

    /// The function asynchronous devices call with the number of a queue
    /// whose requests have completed on another thread.
    pub fn interrupt_fn(self: &Arc<Self>) -> InterruptFn {
        let weak = Arc::downgrade(self);
        Arc::new(move |queue: u16| {
            if let Some(pci) = weak.upgrade() {
                pci.queue_interrupt(queue);
            }
        })
    }

    /// Raises the interrupt of `queue` if its driver wants one for the
    /// completions written so far. Calls from inside `handle_request` are
    /// ignored, because the notification that called it checks afterwards.
    pub fn queue_interrupt(&self, queue: u16) {
        if IN_NOTIFY.with(|f| f.get()) {
            return;
        }
        let mut st = self.common.lock().unwrap();
        let event_idx = st.guest_features & F_RING_EVENT_IDX != 0;
        if let Some(q) = st.queues.get_mut(queue as usize) {
            if q.ready {
                self.signal(q, event_idx);
            }
        }
    }

    /// Announces a change of the device specific configuration.
    pub fn config_changed(&self) {
        let mut st = self.common.lock().unwrap();
        st.generation = st.generation.wrapping_add(1);
        self.set_isr(ISR_CONFIG_INTERRUPT);
    }

    /// Raises the interrupt of `q` for the completions written since its last
    /// one, if the driver asked for it, and remembers up to where it was raised.
    fn signal(&self, q: &mut QueueState, event_idx: bool) {
        q.flush(&self.mem);
        let wanted = q.needs_interrupt(&self.mem, event_idx);
        if crate::devices::tracing() {
            // The decision, with the values it was made from read back from
            // guest RAM.
            let idx_in_ram = self.mem.read_u16(q.used + 2);
            let asked = if event_idx {
                format!("the driver wants the next one at {} (last signalled {})", q.used_event(&self.mem), q.signalled_used)
            } else {
                format!("the available ring's flags are {:#06x} (last signalled {})", q.avail_flags(&self.mem), q.signalled_used)
            };
            self.traced(format_args!(
                "{}: completions up to {}; {asked}; the used ring in RAM says {}; interrupt {}",
                self.label(),
                q.used_idx,
                idx_in_ram,
                if wanted { "raised" } else { "not wanted" }
            ));
        }
        if wanted {
            q.signalled_used = q.used_idx;
            self.set_isr(ISR_QUEUE_INTERRUPT);
        }
    }

    /// Describes the queues as they stand: what the device remembers next to
    /// what the driver's rings say in guest RAM, with the requests that wait.
    /// At the end of a run this tells where a request stopped. An available
    /// ring ahead of the device's position holds requests that were offered
    /// without a notification reaching the device; a used ring behind the
    /// device's position holds completions the driver cannot see; a request
    /// the device took without completing it lies between the two.
    pub fn queue_report(&self) -> Vec<String> {
        let st = self.common.lock().unwrap();
        let isr = self.isr.lock().unwrap();
        let indirect = st.guest_features & F_RING_INDIRECT_DESC != 0;
        let label = self.label();
        let mut lines = vec![format!(
            "{label}: status {:#04x}, driver features {:#018x}, interrupt status {:#04x}, the INTx line on GSI {} is {}, INTx is {}",
            st.status,
            st.guest_features,
            isr.bits,
            self.gsi,
            if isr.asserted { "asserted" } else { "released" },
            if self.intx_disabled.load(Ordering::Acquire) { "disabled by the driver" } else { "enabled" }
        )];
        for (n, q) in st.queues.iter().enumerate() {
            lines.extend(self.describe_queue(label, n, q, indirect));
        }
        lines
    }

    /// One queue of the report, with up to four of the requests offered but
    /// not taken.
    fn describe_queue(&self, label: &str, n: usize, q: &QueueState, indirect: bool) -> Vec<String> {
        let mem = &self.mem;
        if !q.ready {
            return vec![format!("{label}: queue {n} is not started")];
        }
        let offered = q.offered(mem);
        let mut lines = vec![format!(
            "{label}: queue {n} has {} entries at desc {:#x}, avail {:#x}, used {:#x}; the driver offers up to {offered}, the device has taken {} and completed {}, and the used ring in RAM says {}; the last interrupt was raised at {}; the available ring's flags are {:#06x}, the driver asks to be interrupted at used index {} and the device asks to be notified at available index {}",
            q.size,
            q.desc,
            q.avail,
            q.used,
            q.last_avail_idx,
            q.used_idx,
            q.completed(mem),
            q.signalled_used,
            q.avail_flags(mem),
            q.used_event(mem),
            q.avail_event(mem)
        )];
        let waiting = offered.wrapping_sub(q.last_avail_idx);
        for k in 0..waiting.min(4) {
            let slot = q.last_avail_idx.wrapping_add(k) % q.size;
            let head = mem.read_u16(q.avail + 4 + u64::from(slot) * 2);
            lines.extend(self.describe_chain(label, q, indirect, slot, head));
        }
        lines
    }

    /// The descriptors of the request published in the available ring's
    /// `slot`, whose head descriptor is `head`.
    fn describe_chain(&self, label: &str, q: &QueueState, indirect: bool, slot: u16, head: u16) -> Vec<String> {
        let mem = &self.mem;
        let Some(first) = q.desc_at(mem, head) else {
            return vec![format!("{label}: waiting in slot {slot}: head {head}, which is not a descriptor of the queue")];
        };
        let mut lines = vec![format!("{label}: waiting in slot {slot}: head {head}, {}", show_desc(first))];
        // The head descriptor either names an indirect table or starts a
        // chain in the descriptor table; the entries of both are listed.
        let mut entries = Vec::new();
        if first.flags & DESC_F_INDIRECT != 0 {
            if indirect {
                let count = (first.len / 16).min(8);
                for i in 0..count {
                    let d = QueueState::read_desc(mem, first.addr + u64::from(i) * 16);
                    entries.push(format!("{label}:   indirect entry {i}: {}", show_desc(d)));
                }
            } else {
                entries.push(format!("{label}:   an indirect table, which was not negotiated"));
            }
        } else if first.flags & DESC_F_NEXT != 0 {
            let mut i = first.next;
            for _ in 0..8 {
                let Some(d) = q.desc_at(mem, i) else { break };
                entries.push(format!("{label}:   descriptor {i}: {}", show_desc(d)));
                if d.flags & DESC_F_NEXT == 0 {
                    break;
                }
                i = d.next;
            }
        }
        lines.extend(entries);
        lines
    }

    fn set_isr(&self, bits: u8) {
        let mut g = self.isr.lock().unwrap();
        g.bits |= bits;
        self.drive_intx(&mut g);
        self.traced(format_args!(
            "{}: interrupt status {:#04x}; the INTx line on GSI {} is now {}",
            self.label(),
            g.bits,
            self.gsi,
            if g.asserted { "asserted" } else { "released" }
        ));
    }

    /// Makes the INTx# line follow the interrupt status byte.
    fn drive_intx(&self, g: &mut IsrState) {
        let want = g.bits != 0 && !self.intx_disabled.load(Ordering::Acquire);
        if want != g.asserted {
            self.irq.set_irq(self.gsi, want);
            g.asserted = want;
        }
    }

    /// Reads the interrupt status register, which clears it.
    fn read_isr(&self) -> u64 {
        let mut g = self.isr.lock().unwrap();
        let v = g.bits;
        g.bits = 0;
        self.drive_intx(&mut g);
        self.traced(format_args!(
            "{}: the driver read the interrupt status ({v:#04x}); the INTx line on GSI {} is now {}",
            self.label(),
            self.gsi,
            if g.asserted { "asserted" } else { "released" }
        ));
        u64::from(v)
    }

    fn common_read(&self, off: u32, size: u32) -> u64 {
        let st = self.common.lock().unwrap();
        let mut b = [0u8; COMMON_LEN as usize];
        let features = self.dev.features() | F_VERSION_1 | F_RING_INDIRECT_DESC | F_RING_EVENT_IDX;
        write_le(&mut b, 0x00, u64::from(st.device_feature_select), 4);
        let selected = match st.device_feature_select {
            0 => features as u32,
            1 => (features >> 32) as u32,
            _ => 0,
        };
        write_le(&mut b, 0x04, u64::from(selected), 4);
        write_le(&mut b, 0x08, u64::from(st.guest_feature_select), 4);
        let selected = match st.guest_feature_select {
            0 => st.guest_features as u32,
            1 => (st.guest_features >> 32) as u32,
            _ => 0,
        };
        write_le(&mut b, 0x0c, u64::from(selected), 4);
        write_le(&mut b, 0x10, 0xffff, 2); // msix_config: no MSI-X vectors
        write_le(&mut b, 0x12, u64::from(st.queues.len() as u16), 2);
        write_le(&mut b, 0x14, u64::from(st.status), 1);
        write_le(&mut b, 0x15, u64::from(st.generation), 1);
        write_le(&mut b, 0x16, u64::from(st.queue_select), 2);
        if let Some(q) = st.queues.get(usize::from(st.queue_select)) {
            write_le(&mut b, 0x18, u64::from(q.size), 2);
            write_le(&mut b, 0x1a, 0xffff, 2); // queue_msix_vector
            write_le(&mut b, 0x1c, u64::from(q.ready), 2);
            write_le(&mut b, 0x1e, u64::from(st.queue_select), 2);
            write_le(&mut b, 0x20, q.desc, 8);
            write_le(&mut b, 0x28, q.avail, 8);
            write_le(&mut b, 0x30, q.used, 8);
        }
        read_le(&b, off as usize, size)
    }

    fn common_write(&self, off: u32, val: u64, size: u32) {
        let mut st = self.common.lock().unwrap();
        // The access must lie inside one field; the driver accesses each
        // field with its natural width (or the halves of a 64-bit address).
        let Some(&(base, _)) =
            COMMON_FIELDS.iter().find(|&&(o, w)| off >= o && off + size <= o + w)
        else {
            return;
        };
        let shift = (off - base) * 8;
        let old = self.field_read(&st, base);
        let v = (old & !(lane_mask(size) << shift)) | ((val & lane_mask(size)) << shift);
        self.field_write(&mut st, base, v);
    }

    fn field_read(&self, st: &CommonState, base: u32) -> u64 {
        let q = st.queues.get(usize::from(st.queue_select));
        match base {
            0x00 => u64::from(st.device_feature_select),
            0x08 => u64::from(st.guest_feature_select),
            0x0c => st.guest_features,
            0x14 => u64::from(st.status),
            0x16 => u64::from(st.queue_select),
            0x18 => q.map_or(0, |q| u64::from(q.size)),
            0x20 => q.map_or(0, |q| q.desc),
            0x28 => q.map_or(0, |q| q.avail),
            0x30 => q.map_or(0, |q| q.used),
            _ => 0,
        }
    }

    fn field_write(&self, st: &mut CommonState, base: u32, v: u64) {
        match base {
            0x00 => st.device_feature_select = v as u32,
            0x08 => st.guest_feature_select = v as u32,
            0x0c => {
                // Only the selected half of the 64-bit value is written.
                st.guest_features = match st.guest_feature_select {
                    0 => (st.guest_features & 0xffff_ffff_0000_0000) | (v & 0xffff_ffff),
                    1 => (st.guest_features & 0xffff_ffff) | (v & 0xffff_ffff) << 32,
                    _ => st.guest_features,
                };
            }
            0x14 => self.set_status(st, v as u8),
            0x16 => st.queue_select = v as u16,
            0x18 => {
                if let Some(q) = st.queues.get_mut(usize::from(st.queue_select)) {
                    let size = v as u16;
                    if !q.ready && size.is_power_of_two() && size <= st.queue_max {
                        q.size = size;
                    }
                }
            }
            0x1c => {
                // Writing 1 starts the queue with the addresses set before.
                if v & 1 != 0 {
                    self.enable_queue(st);
                }
            }
            0x20 => {
                if let Some(q) = st.queues.get_mut(usize::from(st.queue_select)) {
                    if !q.ready {
                        q.desc = v;
                    }
                }
            }
            0x28 => {
                if let Some(q) = st.queues.get_mut(usize::from(st.queue_select)) {
                    if !q.ready {
                        q.avail = v;
                    }
                }
            }
            0x30 => {
                if let Some(q) = st.queues.get_mut(usize::from(st.queue_select)) {
                    if !q.ready {
                        q.used = v;
                    }
                }
            }
            _ => {}
        }
    }

    fn set_status(&self, st: &mut CommonState, val: u8) {
        if val == 0 {
            self.traced(format_args!("{}: the driver resets the device", self.label()));
            st.device_feature_select = 0;
            st.guest_feature_select = 0;
            st.guest_features = 0;
            st.status = 0;
            st.queue_select = 0;
            for q in &mut st.queues {
                q.reset();
                q.size = st.queue_max;
            }
            let mut g = self.isr.lock().unwrap();
            g.bits = 0;
            self.drive_intx(&mut g);
            self.dev.status_changed(0);
            return;
        }
        let old = st.status;
        // The driver can neither set nor clear the device's own bits.
        let mut status = val & !(STATUS_DEVICE_NEEDS_RESET | STATUS_FAILED);
        if val & STATUS_FAILED != 0 {
            status |= STATUS_FAILED; // the driver gave up
        }
        // Offering features the device does not have is an error.
        if status & STATUS_FEATURES_OK != 0 && old & STATUS_FEATURES_OK == 0 {
            if st.guest_features & !(self.dev.features() | F_VERSION_1 | F_RING_INDIRECT_DESC | F_RING_EVENT_IDX) != 0 {
                status |= STATUS_FAILED;
            }
        }
        st.status = status | (old & STATUS_DEVICE_NEEDS_RESET);
        self.traced(format_args!(
            "{}: status {old:#04x} -> {:#04x}, driver features {:#018x}",
            self.label(),
            st.status,
            st.guest_features
        ));
        self.dev.status_changed(st.status);
    }

    fn enable_queue(&self, st: &mut CommonState) {
        let Some(q) = st.queues.get_mut(usize::from(st.queue_select)) else { return };
        // The three rings must lie in guest RAM: the descriptor table, the
        // available ring with its event index field, and the used ring with
        // its avail event field.
        let n = u64::from(q.size);
        let mem = &self.mem;
        q.ready = q.size > 0
            && mem.is_ram(q.desc, n * 16)
            && mem.is_ram(q.avail, 4 + 2 * n + 2)
            && mem.is_ram(q.used, 4 + 8 * n + 2);
        self.traced(format_args!(
            "{}: queue {} starts with {} entries at desc {:#x}, avail {:#x}, used {:#x}: {}",
            self.label(),
            st.queue_select,
            q.size,
            q.desc,
            q.avail,
            q.used,
            if q.ready { "ready" } else { "the rings are not in RAM, so it stays off" }
        ));
        // The ring in RAM may still hold the event index of an earlier run of
        // the device; the driver reads the field before its first kick, so it
        // must say that nothing has been taken yet.
        if q.ready {
            q.publish_avail_event(&self.mem);
        }
    }

    /// Handles the driver's notification for queue `q`: every pending request
    /// is handed to the device and one interrupt is raised at the end.
    fn notify(&self, queue: u16) {
        let mut st = self.common.lock().unwrap();
        let event_idx = st.guest_features & F_RING_EVENT_IDX != 0;
        let indirect = st.guest_features & F_RING_INDIRECT_DESC != 0;
        let Some(q) = st.queues.get_mut(usize::from(queue)) else { return };
        if !q.ready {
            self.traced(format_args!("{}: notification for queue {queue}, which is not started; ignored", self.label()));
            return;
        }
        let _guard = NotifyGuard;
        IN_NOTIFY.with(|f| f.set(true));
        let mem = self.mem.clone();
        let offered = mem.read_u16(q.avail + 2);
        let before = q.last_avail_idx;
        let mut handled = 0u32;
        let mut malformed = 0u32;
        SCRATCH.with(|scratch| {
            let mut chain = scratch.borrow_mut();
            loop {
                match q.pop(&mem, indirect, &mut chain) {
                    Taken::Empty => break,
                    Taken::Complete => {
                        let len = self.dev.handle_request(&mem, queue, &chain);
                        q.push_used(&mem, chain.id, len);
                        handled += 1;
                    }
                    Taken::Malformed(why) => {
                        // The chain is completed empty: a driver that waits
                        // for its request would wait forever otherwise. The
                        // trace names the reason and the descriptors read.
                        malformed += 1;
                        let descs: Vec<String> = chain.descs.iter().map(|d| show_desc(*d)).collect();
                        self.traced(format_args!(
                            "{}: request {} in queue {queue} is completed as malformed: {why}; descriptors read: [{}]",
                            self.label(),
                            chain.id,
                            descs.join("; ")
                        ));
                        q.push_used(&mem, chain.id, 0);
                    }
                }
            }
        });
        self.traced(format_args!(
            "{}: notification for queue {queue}: the driver offers up to {offered}, the device had taken {before}; {handled} request(s) handled, {malformed} dropped as malformed",
            self.label()
        ));
        // How far the device has come goes into the used ring before the
        // interrupt, so the driver that reads it on wake-up sees it.
        q.publish_avail_event(&mem);
        self.signal(q, event_idx);
    }
}

#[inline]
fn lane_mask(size: u32) -> u64 {
    if size >= 8 {
        !0
    } else {
        (1u64 << (8 * size)) - 1
    }
}

/// One descriptor in words, for the queue report.
fn show_desc(d: Desc) -> String {
    let mut flags = Vec::new();
    if d.flags & DESC_F_WRITE != 0 {
        flags.push("the device writes");
    }
    if d.flags & DESC_F_NEXT != 0 {
        flags.push("continues");
    }
    if d.flags & DESC_F_INDIRECT != 0 {
        flags.push("indirect");
    }
    let text = if flags.is_empty() { "none".to_owned() } else { flags.join(", ") };
    format!(
        "at {:#x}, {} bytes, flags {:#x} ({text}), next {}",
        d.addr,
        d.len,
        d.flags,
        d.next
    )
}

impl PciDevice for VirtioPci {
    fn vendor_id(&self) -> u16 {
        VIRTIO_VENDOR_ID
    }

    fn device_id(&self) -> u16 {
        self.pci_device_id()
    }

    fn class_code(&self) -> u32 {
        self.dev.class_code()
    }

    fn bar_sizes(&self) -> [u32; 6] {
        [BAR_SIZE, 0, 0, 0, 0, 0]
    }

    fn vendor_caps(&self) -> Vec<Vec<u8>> {
        let cap = |cfg_type: u8, offset: u64, extra: &[u8]| -> Vec<u8> {
            let mut c = Vec::with_capacity(16 + extra.len());
            c.extend_from_slice(&[9, 0, (16 + extra.len()) as u8, cfg_type, 0, 0, 0, 0]);
            c.extend_from_slice(&(offset as u32).to_le_bytes());
            c.extend_from_slice(&REGION_LEN.to_le_bytes());
            c.extend_from_slice(extra);
            c
        };
        vec![
            cap(VIRTIO_PCI_CAP_COMMON_CFG, OFF_COMMON, &[]),
            cap(VIRTIO_PCI_CAP_ISR_CFG, OFF_ISR, &[]),
            cap(VIRTIO_PCI_CAP_DEVICE_CFG, OFF_DEVICE, &[]),
            cap(VIRTIO_PCI_CAP_NOTIFY_CFG, OFF_NOTIFY, &NOTIFY_MULTIPLIER.to_le_bytes()),
        ]
    }

    fn bar_read(&self, _bar: u8, off: u64, size: u32) -> u64 {
        let value = match off {
            OFF_COMMON..OFF_ISR => self.common_read(off as u32, size),
            OFF_ISR => self.read_isr(),
            OFF_DEVICE..OFF_NOTIFY => self.dev.read_config((off - OFF_DEVICE) as u32, size),
            _ => 0,
        };
        self.traced_register(format_args!("{}: read {size} byte(s) at {off:#06x} -> {value:#x}", self.label()));
        value
    }

    fn bar_write(&self, _bar: u8, off: u64, val: u64, size: u32) {
        self.traced_register(format_args!("{}: write {size} byte(s) at {off:#06x} <- {val:#x}", self.label()));
        match off {
            OFF_COMMON..OFF_ISR => self.common_write(off as u32, val, size),
            OFF_DEVICE..OFF_NOTIFY => {
                self.dev.write_config((off - OFF_DEVICE) as u32, val, size)
            }
            OFF_NOTIFY.. => {
                let queue = ((off - OFF_NOTIFY) / u64::from(NOTIFY_MULTIPLIER)) as u16;
                self.notify(queue);
            }
            _ => {}
        }
    }

    fn config_changed(&self, info: ConfigInfo) {
        let disabled = info.command & COMMAND_INTX_DISABLE != 0;
        self.intx_disabled.store(disabled, Ordering::Release);
        let mut g = self.isr.lock().unwrap();
        self.drive_intx(&mut g);
        self.traced(format_args!(
            "{}: the PCI command register is {:#06x}; INTx is {}; the INTx line on GSI {} is now {}",
            self.label(),
            info.command,
            if disabled { "disabled by the driver" } else { "enabled" },
            self.gsi,
            if g.asserted { "asserted" } else { "released" }
        ));
    }
}

#[cfg(test)]
mod tests;

