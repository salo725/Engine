//! PCI bus: configuration mechanism #1 (ports 0xcf8/0xcfc) and the common
//! type 0 configuration space shared by every device.
//!
//! The bus keeps the configuration space image of each device and applies the
//! register rules of the PCI specification (read-only bits, write-one-to-clear
//! status bits, BAR sizing) generically, so a device model only supplies its
//! identifiers, BAR sizes and capability bytes. When the guest programs a BAR,
//! its new base address is published atomically for the memory dispatch.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use super::{read_le, write_le};

pub const PCI_CONFIG_ADDRESS: u16 = 0xcf8;
pub const PCI_CONFIG_DATA: u16 = 0xcfc;

/// Red Hat / virtio.
pub const VIRTIO_VENDOR_ID: u16 = 0x1af4;

/// The GSI each PCI interrupt link is wired to on this machine. Link A is
/// the first pin of device 1, link B of device 2 and so on. The routing is
/// fixed in the hardware model and published to the guest in the ACPI
/// `_PRT` table; the interrupt line register of the devices is set to match.
pub const INTX_LINK_GSI: [u32; 4] = [11, 10, 11, 10];

/// The GSI that carries INTx# `pin` (1 = INTA# .. 4 = INTD#) of the device
/// with number `device_number`, or `None` when the pin is not connected.
pub fn intx_gsi(device_number: u8, pin: u8) -> Option<u32> {
    if pin == 0 || pin > 4 {
        return None;
    }
    let link = (device_number as usize + pin as usize - 1) & 3;
    Some(INTX_LINK_GSI[link])
}

/// What a device needs to know after the guest wrote its configuration space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConfigInfo {
    /// The command register (0x04).
    pub command: u16,
    /// The interrupt line register (0x3c): kept for the guest's information;
    /// routing follows the wiring of the machine, see [`intx_gsi`].
    pub interrupt_line: u8,
}

pub const COMMAND_IO: u16 = 1 << 0;
pub const COMMAND_MEMORY: u16 = 1 << 1;
pub const COMMAND_BUS_MASTER: u16 = 1 << 2;
pub const COMMAND_INTX_DISABLE: u16 = 1 << 10;

/// A device on the PCI bus.
pub trait PciDevice: Send + Sync {
    fn vendor_id(&self) -> u16;
    fn device_id(&self) -> u16;
    /// Three bytes: class, subclass, programming interface.
    fn class_code(&self) -> u32;
    fn revision_id(&self) -> u8 {
        0
    }
    /// Size in bytes of each of the six BARs; 0 leaves the BAR unimplemented.
    /// BARs are 32-bit memory, non-prefetchable, so sizes are powers of two.
    fn bar_sizes(&self) -> [u32; 6];
    /// Vendor-specific capabilities, in order. Each starts with the capability
    /// ID (9), a placeholder for the next pointer, its length in bytes and
    /// then its body. The bus links them and lists the first at 0x40.
    fn vendor_caps(&self) -> Vec<Vec<u8>> {
        Vec::new()
    }
    fn bar_read(&self, bar: u8, off: u64, size: u32) -> u64;
    fn bar_write(&self, bar: u8, off: u64, val: u64, size: u32);
    /// Called after any configuration write.
    fn config_changed(&self, _info: ConfigInfo) {}
}

/// Configuration space image of one device.
pub struct PciConfig {
    raw: [u8; 256],
    /// Bits the guest may write.
    wmask: [u8; 256],
    /// Status bits cleared by writing 1.
    w1cmask: [u8; 256],
}

impl PciConfig {
    fn new(dev: &dyn PciDevice) -> PciConfig {
        let mut c = PciConfig { raw: [0; 256], wmask: [0; 256], w1cmask: [0; 256] };
        write_le(&mut c.raw, 0x00, dev.vendor_id() as u64, 2);
        write_le(&mut c.raw, 0x02, dev.device_id() as u64, 2);
        write_le(&mut c.raw, 0x08, u64::from((dev.class_code() << 8) | u32::from(dev.revision_id())), 4);
        // Status: medium device select timing.
        c.raw[0x07] = 0x02;
        // Command: I/O and memory space, bus master, SERR# (bit 8) and interrupt
        // disable (bit 10) are writable.
        c.wmask[0x04] = 0x47;
        c.wmask[0x05] = 0x04;
        // Status: master data parity error, target aborts, master abort,
        // system error and data parity error are write-1-to-clear.
        c.w1cmask[0x07] = 0xf9;
        // Cache line size and latency timer.
        c.wmask[0x0c] = 0xff;
        c.wmask[0x0d] = 0xff;
        for (i, &size) in dev.bar_sizes().iter().enumerate() {
            if size > 0 {
                debug_assert!(size.is_power_of_two() && size >= 16);
                // Writable: the address bits above the size. Type (32-bit) and
                // prefetchable bits read as zero.
                let m = !(size - 1) & !0x0f;
                write_le(&mut c.wmask, 0x10 + 4 * i, m as u64, 4);
            }
        }
        // Subsystem: virtio devices identify themselves again here.
        write_le(&mut c.raw, 0x2c, dev.vendor_id() as u64, 2);
        write_le(&mut c.raw, 0x2e, dev.device_id() as u64, 2);
        c.raw[0x3d] = 1; // INTA#
        c.wmask[0x3c] = 0xff;
        let caps = dev.vendor_caps();
        if !caps.is_empty() {
            c.raw[0x06] |= 1 << 4; // status: capabilities list
            c.raw[0x34] = 0x40;
            let mut next = 0x40usize;
            for (i, cap) in caps.iter().enumerate() {
                assert!(cap.len() >= 4 && cap[0] == 9 && cap[2] as usize == cap.len());
                assert!(next + cap.len() <= 256, "capabilities overflow the config space");
                c.raw[next..next + cap.len()].copy_from_slice(cap);
                c.raw[next + 1] = if i + 1 < caps.len() { (next + cap.len()) as u8 } else { 0 };
                next += cap.len();
                if next & 2 != 0 {
                    next += 2; // capabilities are 32-bit aligned
                }
            }
        }
        c
    }

    /// Reads `size` bytes at byte offset `off` (which may be unaligned).
    pub fn read(&self, off: u8, size: u32) -> u32 {
        read_le(&self.raw, off as usize, size) as u32
    }

    /// Writes `size` bytes at byte offset `off`, honouring the register rules.
    pub fn write(&mut self, off: u8, val: u32, size: u32) {
        for i in 0..size as usize {
            let a = off as usize + i;
            let v = (val >> (8 * i)) as u8;
            let wm = self.wmask[a];
            let w1c = self.w1cmask[a];
            self.raw[a] = ((self.raw[a] & !wm) | (v & wm)) & !w1c | (v & w1c);
        }
    }

    pub fn get16(&self, off: usize) -> u16 {
        read_le(&self.raw, off, 2) as u16
    }

    pub fn set16(&mut self, off: usize, v: u16) {
        write_le(&mut self.raw, off, v as u64, 2);
    }

    pub fn get32(&self, off: usize) -> u32 {
        read_le(&self.raw, off, 4) as u32
    }

    pub fn set32(&mut self, off: usize, v: u32) {
        write_le(&mut self.raw, off, v as u64, 4);
    }

    pub fn get8(&self, off: usize) -> u8 {
        self.raw[off]
    }

    pub fn set8(&mut self, off: usize, v: u8) {
        self.raw[off] = v;
    }

    /// Current base address of a BAR.
    pub fn bar_base(&self, bar: usize) -> u32 {
        self.get32(0x10 + 4 * bar) & !0x0f
    }

    pub fn info(&self) -> ConfigInfo {
        ConfigInfo { command: self.get16(4), interrupt_line: self.raw[0x3c] }
    }
}

/// A device number on the bus.
pub struct Slot {
    pub dev: Arc<dyn PciDevice>,
    pub cfg: Mutex<PciConfig>,
    /// Current base addresses of the implemented BARs (indexed by BAR).
    pub bars: [AtomicU64; 6],
    pub sizes: [u32; 6],
    pub device_number: u8,
    /// Interrupt pin register (0x3d): 1 for INTA#, 0 when the device has none.
    pub interrupt_pin: u8,
}

impl Slot {
    pub fn info(&self) -> ConfigInfo {
        self.cfg.lock().unwrap().info()
    }

    /// The GSI the device's INTx# pin is wired to, unless the guest disabled
    /// the interrupt. Routing is fixed by the wiring of the machine; what the
    /// guest wrote into the interrupt line register does not change it.
    pub fn intx_gsi(&self, info: &ConfigInfo) -> Option<u32> {
        if info.command & COMMAND_INTX_DISABLE != 0 {
            return None;
        }
        intx_gsi(self.device_number, self.interrupt_pin)
    }
}

/// The PCI bus with its devices (single bus, function 0 only).
pub struct PciBus {
    slots: Vec<Option<Arc<Slot>>>,
    /// Implemented BARs, for a quick dispatch of memory accesses.
    bars: Vec<(Arc<Slot>, u8, u32)>,
    addr: AtomicU32,
}

impl Default for PciBus {
    fn default() -> Self {
        Self::new()
    }
}

impl PciBus {
    pub fn new() -> PciBus {
        PciBus { slots: vec![None; 32], bars: Vec::new(), addr: AtomicU32::new(0) }
    }

    /// Attaches a device at `device_number` and initialises its BAR addresses
    /// to `base`, laid out consecutively in the order of the BARs.
    pub fn attach(&mut self, device_number: u8, dev: Arc<dyn PciDevice>, base: u64) -> Arc<Slot> {
        let n = device_number as usize;
        assert!(n < 32 && self.slots[n].is_none(), "PCI device number already used");
        let cfg = PciConfig::new(dev.as_ref());
        let sizes = dev.bar_sizes();
        let interrupt_pin = cfg.get8(0x3d);
        let slot = Arc::new(Slot {
            dev,
            cfg: Mutex::new(cfg),
            bars: Default::default(),
            sizes,
            device_number,
            interrupt_pin,
        });
        {
            let mut c = slot.cfg.lock().unwrap();
            // The line register names the GSI the pin is wired to, as a
            // firmware would have set it up.
            if let Some(gsi) = intx_gsi(device_number, interrupt_pin) {
                c.set8(0x3c, gsi as u8);
            }
            let mut next = base;
            for i in 0..6 {
                if sizes[i] > 0 {
                    c.set32(0x10 + 4 * i, next as u32);
                    slot.bars[i].store(next, Ordering::Release);
                    next += sizes[i] as u64;
                }
            }
            slot.dev.config_changed(c.info());
        }
        for i in 0..6 {
            if sizes[i] > 0 {
                self.bars.push((slot.clone(), i as u8, sizes[i]));
            }
        }
        self.slots[n] = Some(slot.clone());
        slot
    }

    pub fn slot(&self, device_number: u8) -> Option<&Arc<Slot>> {
        self.slots.get(device_number as usize).and_then(|s| s.as_ref())
    }

    /// Port read for 0xcf8..=0xcff; the value is right-aligned as the CPU
    /// sees it (the low `size` bytes).
    pub fn pio_read(&self, port: u16, size: u32) -> u32 {
        let shift = 8 * (port & 3);
        let low = ((1u64 << (8 * size)) - 1) as u32;
        if port < PCI_CONFIG_DATA {
            // Reads of the address latch.
            return (self.addr.load(Ordering::Relaxed) >> shift) & low;
        }
        let a = self.addr.load(Ordering::Relaxed);
        if a & 0x8000_0000 == 0 || a & 0x7fff_0700 != 0 {
            return low;
        }
        let dev = ((a >> 11) & 31) as usize;
        let reg = (a & 0xfc) as u8 + (port & 3) as u8;
        let mut v = 0u32;
        match self.slots.get(dev).and_then(|s| s.as_ref()) {
            Some(slot) => {
                let cfg = slot.cfg.lock().unwrap();
                for i in 0..size.min(4 - (port & 3) as u32) {
                    v |= (cfg.read(reg.wrapping_add(i as u8), 1) as u32) << (8 * i);
                }
            }
            None => v = low,
        }
        v
    }

    /// Port write for 0xcf8..=0xcff; `val` is right-aligned.
    pub fn pio_write(&self, port: u16, val: u32, size: u32) {
        let shift = 8 * (port & 3);
        let mask = ((1u64 << (8 * size)) - 1) as u32;
        if port < PCI_CONFIG_DATA {
            // Writes of the address latch (byte lanes).
            self.addr.try_update(Ordering::Relaxed, Ordering::Relaxed, |old| {
                Some((old & !(mask << shift)) | ((val & mask) << shift))
            })
            .ok();
            return;
        }
        let a = self.addr.load(Ordering::Relaxed);
        if a & 0x8000_0000 == 0 || a & 0x7fff_0700 != 0 {
            return;
        }
        let dev = ((a >> 11) & 31) as usize;
        let reg = (a & 0xfc) as u8 + (port & 3) as u8;
        let size = size.min(4 - (port & 3) as u32);
        let Some(Some(slot)) = self.slots.get(dev) else { return };
        let info = {
            let mut cfg = slot.cfg.lock().unwrap();
            cfg.write(reg, val, size);
            for i in 0..6 {
                if slot.sizes[i] > 0 && (reg as usize..reg as usize + size as usize)
                    .any(|r| (0x10 + 4 * i..0x14 + 4 * i).contains(&r))
                {
                    slot.bars[i].store(cfg.bar_base(i) as u64, Ordering::Release);
                }
            }
            cfg.info()
        };
        slot.dev.config_changed(info);
    }

    /// Memory read from a device BAR; `None` when no BAR covers `addr`.
    pub fn mmio_read(&self, addr: u64, size: u32) -> Option<u64> {
        let (slot, bar, off) = self.find(addr)?;
        Some(slot.dev.bar_read(bar, off, size))
    }

    /// Memory write to a device BAR; false when no BAR covers `addr`.
    pub fn mmio_write(&self, addr: u64, val: u64, size: u32) -> bool {
        match self.find(addr) {
            Some((slot, bar, off)) => {
                slot.dev.bar_write(bar, off, val, size);
                true
            }
            None => false,
        }
    }

    fn find(&self, addr: u64) -> Option<(Arc<Slot>, u8, u64)> {
        for (slot, bar, size) in &self.bars {
            let base = slot.bars[*bar as usize].load(Ordering::Acquire);
            if base != 0 && addr >= base && addr - base < *size as u64 {
                return Some((slot.clone(), *bar, addr - base));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Dummy;
    impl PciDevice for Dummy {
        fn vendor_id(&self) -> u16 {
            0x1234
        }
        fn device_id(&self) -> u16 {
            0x5678
        }
        fn class_code(&self) -> u32 {
            0x010203
        }
        fn bar_sizes(&self) -> [u32; 6] {
            [0x4000, 0, 0, 0, 0, 0]
        }
        fn vendor_caps(&self) -> Vec<Vec<u8>> {
            vec![vec![9, 0, 16, 1, 0, 0x40, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]
        }
        fn bar_read(&self, _bar: u8, off: u64, _size: u32) -> u64 {
            off as u64 + 5
        }
        fn bar_write(&self, _bar: u8, _off: u64, _val: u64, _size: u32) {}
    }

    fn select(bus: &PciBus, dev: usize, reg: u8) {
        bus.pio_write(0xcf8, 0x8000_0000 | (dev as u32) << 11 | (reg & 0xfc) as u32, 4);
    }

    fn cfg_read(bus: &PciBus, dev: usize, reg: u8, size: u32) -> u32 {
        select(bus, dev, reg);
        bus.pio_read(0xcfc + (reg & 3) as u16, size)
    }

    fn cfg_write(bus: &PciBus, dev: usize, reg: u8, val: u32, size: u32) {
        select(bus, dev, reg);
        bus.pio_write(0xcfc + (reg & 3) as u16, val, size);
    }

    #[test]
    fn config_sizing_and_bar_relocation() {
        let mut bus = PciBus::new();
        bus.attach(3, Arc::new(Dummy), 0xc000_0000);
        assert_eq!(cfg_read(&bus, 3, 0x00, 4), 0x5678_1234, "vendor and device id");
        assert_eq!(cfg_read(&bus, 3, 0x02, 2), 0x5678);
        assert_eq!(cfg_read(&bus, 3, 0x0b, 1), 0x01, "class code");
        cfg_write(&bus, 3, 0x00, 0xffff_ffff, 4);
        assert_eq!(cfg_read(&bus, 3, 0x00, 4), 0x5678_1234, "identifiers are read-only");
        assert_eq!(cfg_read(&bus, 3, 0x34, 1), 0x40, "capability pointer");
        assert_eq!(cfg_read(&bus, 3, 0x06, 2) & 0x10, 0x10, "capabilities list bit");
        assert_eq!(cfg_read(&bus, 3, 0x42, 1), 16, "capability length");
        assert_eq!(cfg_read(&bus, 3, 0x43, 1), 1, "common configuration cfg type");
        // BAR sizing: a 16 KiB BAR.
        cfg_write(&bus, 3, 0x10, 0xffff_ffff, 4);
        assert_eq!(cfg_read(&bus, 3, 0x10, 4), 0xffff_c000);
        // Move the BAR; the memory dispatch follows.
        cfg_write(&bus, 3, 0x10, 0xd100_4001, 4);
        assert_eq!(cfg_read(&bus, 3, 0x10, 4), 0xd100_4000, "16 KiB aligned, type bits zero");
        assert_eq!(bus.mmio_read(0xd100_400a, 4), Some(15));
        assert_eq!(bus.mmio_read(0xd100_8000, 4), None, "outside the BAR");
        // Command register: writable bits only.
        cfg_write(&bus, 3, 0x04, 0xffff, 2);
        assert_eq!(cfg_read(&bus, 3, 0x04, 2), 0x04_47, "bit 9 is reserved, bit 10 is interrupt disable");
        // Interrupt line is writable, the pin is not.
        cfg_write(&bus, 3, 0x3c, 0xffff_ffff, 4);
        assert_eq!(cfg_read(&bus, 3, 0x3c, 4), 0x0000_01ff, "line writable, pin INTA# fixed");
        // Unattached device and bus 1.
        assert_eq!(cfg_read(&bus, 4, 0x00, 4), 0xffff_ffff);
        bus.pio_write(0xcf8, 0x8081_1800, 4);
        assert_eq!(bus.pio_read(0xcfc, 4), 0xffff_ffff);
        // Byte write to the address latch.
        select(&bus, 3, 0);
        bus.pio_write(0xcf9, 0x01, 1);
        assert_eq!(bus.pio_read(0xcf8, 4), 0x8000_0100, "byte lanes of the latch");
        assert_eq!(bus.pio_read(0xcf8, 2), 0x0100, "word read of the latch");
    }
}
