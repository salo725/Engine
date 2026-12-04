//! Guest physical memory and I/O routing.
//!
//! The machine has a flat guest-physical address space made of RAM areas (backed
//! by host memory) and small holes in front of devices (MMIO). Port I/O uses a
//! separate space. Both device spaces are described by sorted, non-overlapping
//! ranges so a lookup is one binary search.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Condvar, Mutex};

use crate::sys;

/// Size of a page in bytes.
pub const PAGE_SIZE: u64 = 4096;

/// The device that answers accesses to a range of addresses or ports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    /// A Base Address Register of a PCI device (`dev` is the slot number).
    PciBar { dev: u8, bar: u8 },
    /// Local APIC of the running virtual CPU.
    Lapic,
    IoApic,
    /// PCI configuration mechanism #1 ports 0xcf8/0xcfc.
    PciConfig,
    Pic,
    Pit,
    Rtc,
    /// 8042 keyboard controller (keyboard and AUX mouse).
    Kbc,
    Serial(u8),
    /// ACPI power management (PM1a event/control, PM timer, GPE0).
    Pm,
    /// Port 0x61 (PIT channel 2 gate / speaker) and port 0x80 (POST code).
    Misc,
    /// Ports 0x92 / 0xcf9: fast reset and A20.
    Reset,
    /// Port 0xf0/0xf1: coprocessor error reset (ignored).
    Coproc,
}

#[derive(Clone, Copy, Debug)]
pub struct Range {
    pub start: u64,
    pub end: u64,
    pub target: Target,
}

/// A sorted set of non-overlapping ranges mapping addresses to targets.
#[derive(Default)]
pub struct IoSpace {
    ranges: Vec<Range>,
}

impl IoSpace {
    pub fn new() -> Self {
        IoSpace { ranges: Vec::new() }
    }

    /// Registers `[start, start+len)` for `target`, replacing anything it overlaps.
    pub fn map(&mut self, start: u64, len: u64, target: Target) {
        let end = start.saturating_add(len);
        let ranges = &mut self.ranges;
        // Trim neighbours that overlap, then insert in sorted position.
        for r in ranges.iter_mut() {
            if r.start < end && r.end > start {
                if r.start < start && r.end > end {
                    // Fully surrounded: keep the part before, the rest is dropped.
                    r.end = start;
                } else if r.start < start {
                    r.end = start;
                } else if r.end > end {
                    r.start = end;
                } else {
                    r.start = u64::MAX;
                    r.end = u64::MAX;
                }
            }
        }
        ranges.retain(|r| r.start < r.end);
        let idx = ranges.partition_point(|r| r.start < start);
        ranges.insert(idx, Range { start, end, target });
        debug_assert!(ranges.windows(2).all(|w| w[0].end <= w[1].start), "overlapping I/O ranges");
    }

    pub fn unmap(&mut self, start: u64, len: u64) {
        let end = start.saturating_add(len);
        let ranges = &mut self.ranges;
        for r in ranges.iter_mut() {
            if r.start < end && r.end > start {
                if r.start < start {
                    r.end = start;
                } else if r.end > end {
                    r.start = end;
                } else {
                    r.start = u64::MAX;
                    r.end = u64::MAX;
                }
            }
        }
        ranges.retain(|r| r.start < r.end);
    }

    /// Finds the target containing `addr`, returning it with the offset from the
    /// start of its range.
    #[inline]
    pub fn find(&self, addr: u64) -> Option<(Target, u64)> {
        let ranges = &self.ranges;
        if ranges.is_empty() {
            return None;
        }
        let idx = ranges.partition_point(|r| r.start <= addr);
        if idx == 0 {
            return None;
        }
        let r = &ranges[idx - 1];
        if addr < r.end {
            Some((r.target, addr - r.start))
        } else {
            None
        }
    }

    /// Finds the start address of the first range with this target (for a BAR).
    pub fn base_of(&self, target: Target) -> Option<u64> {
        self.ranges.iter().find(|r| r.target == target).map(|r| r.start)
    }
}

/// A contiguous RAM area backed by anonymous host memory obtained with `mmap`.
pub struct RamArea {
    pub start: u64,
    pub len: u64,
    /// Host address of the first byte; page-aligned, valid until dropped.
    pub ptr: *mut u8,
}

/// All guest RAM. Areas never overlap and are kept in ascending order.
///
/// Several virtual CPUs share the RAM, exactly as physical CPUs share memory on
/// a real machine, so every accessor takes `&self` and goes through raw
/// pointers into mappings that are created once and never move or shrink. No
/// `&mut` into RAM is ever handed out, which is what makes the `UnsafeCell`
/// sound.
///
/// Memory is only committed by the kernel when the guest first touches it, so
/// a machine with 4 GiB of guest RAM that idles uses far less host memory;
/// huge pages are requested where the host allows it.
#[derive(Default)]
pub struct GuestMemory {
    areas: UnsafeCell<Vec<RamArea>>,
}

// SAFETY: see the type comment; all methods use raw pointers or shared slices.
unsafe impl Send for GuestMemory {}
unsafe impl Sync for GuestMemory {}

impl Drop for GuestMemory {
    fn drop(&mut self) {
        // SAFETY: exclusive borrow while dropping.
        for a in unsafe { &*self.areas.get() } {
            // SAFETY: the mapping was created in `add_area` and not unmapped before.
            unsafe {
                sys::munmap(a.ptr as *mut sys::c_void, a.len as usize);
            }
        }
    }
}

impl GuestMemory {
    pub fn new() -> Self {
        GuestMemory { areas: UnsafeCell::new(Vec::new()) }
    }

    /// Adds `[start, start+len)` of RAM, zero-filled. `len` is rounded up to
    /// a page. Fails only when the host cannot provide the mapping.
    pub fn add_area(&mut self, start: u64, len: u64) -> std::io::Result<()> {
        let len = (len + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
        // SAFETY: no file descriptor is involved; the kernel chooses the address.
        let ptr = unsafe {
            sys::mmap(
                std::ptr::null_mut(),
                len as usize,
                sys::PROT_READ | sys::PROT_WRITE,
                sys::MAP_PRIVATE | sys::MAP_ANONYMOUS | sys::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if ptr == sys::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        // Transparent huge pages: purely an optimisation, ignored when unsupported.
        // SAFETY: the range is the mapping just created.
        unsafe {
            sys::madvise(ptr, len as usize, sys::MADV_HUGEPAGE);
        }
        // SAFETY: exclusive borrow during construction.
        unsafe { (*self.areas.get()).push(RamArea { start, len, ptr: ptr as *mut u8 }) };
        // SAFETY: exclusive borrow during construction.
        unsafe { (*self.areas.get()).sort_by_key(|a| a.start) };
        Ok(())
    }

    fn area_containing(&self, addr: u64) -> Option<usize> {
        // SAFETY: the vector of areas is immutable after construction.
        let areas = unsafe { &*self.areas.get() };
        let idx = areas.partition_point(|a| a.start <= addr);
        if idx == 0 {
            return None;
        }
        let a = &areas[idx - 1];
        if addr < a.start + a.len {
            Some(idx - 1)
        } else {
            None
        }
    }

    /// Host pointer to the start of the RAM area holding `addr`.
    #[inline]
    pub fn area_ptr(&self, addr: u64) -> Option<(*mut u8, u64, u64)> {
        let i = self.area_containing(addr)?;
        // SAFETY: area list is immutable; the mapping stays valid.
        let a = unsafe { &*self.areas.get() }.get(i)?;
        Some((a.ptr, a.start, a.len))
    }

    /// Returns the host slice for `[addr, addr+len)` if it lies in one RAM area.
    #[inline]
    pub fn slice(&self, addr: u64, len: usize) -> Option<&[u8]> {
        let i = self.area_containing(addr)?;
        // SAFETY: shared view of RAM that stays mapped.
        let a = unsafe { &*self.areas.get() }.get(i)?;
        let off = (addr - a.start) as usize;
        if off + len > a.len as usize {
            return None;
        }
        // SAFETY: [ptr+off, ptr+off+len) is inside the mapping; nobody frees it
        // while `self` is borrowed.
        Some(unsafe { std::slice::from_raw_parts(a.ptr.add(off), len) })
    }

    /// Writable host slice for `[addr, addr+len)` if it lies in one RAM area.
    #[inline]
    pub fn slice_mut(&self, addr: u64, len: usize) -> Option<&mut [u8]> {
        let i = self.area_containing(addr)?;
        // SAFETY: shared view of the area list.
        let a = unsafe { &*self.areas.get() }.get(i)?;
        let off = (addr - a.start) as usize;
        if off + len > a.len as usize {
            return None;
        }
        // SAFETY: same as `slice`; the mapping is writable and outlives the borrow.
        Some(unsafe { std::slice::from_raw_parts_mut(a.ptr.add(off), len) })
    }

    /// True when `[addr, addr+len)` lies entirely in RAM.
    pub fn is_ram(&self, addr: u64, len: u64) -> bool {
        match self.area_containing(addr) {
            Some(i) => {
                // SAFETY: read-only.
                let a = unsafe { &*self.areas.get() }.get(i).unwrap();
                addr + len <= a.start + a.len
            }
            None => false,
        }
    }

    pub fn total(&self) -> u64 {
        // SAFETY: read-only.
        unsafe { &*self.areas.get() }.iter().map(|a| a.len).sum()
    }

    pub fn areas(&self) -> impl Iterator<Item = (u64, u64)> {
        // SAFETY: read-only.
        unsafe { &*self.areas.get() }.iter().map(|a| (a.start, a.len))
    }

    /// Writes `buf` to guest RAM, crossing area boundaries if needed. Returns the
    /// number of bytes actually written.
    pub fn write(&self, mut addr: u64, mut buf: &[u8]) -> usize {
        let mut done = 0;
        while !buf.is_empty() {
            let Some((ptr, start, len)) = self.area_ptr(addr) else { break };
            let off = (addr - start) as usize;
            let n = buf.len().min(len as usize - off);
            // SAFETY: [ptr+off, ptr+off+n) is inside the area's buffer.
            unsafe { core::ptr::copy_nonoverlapping(buf.as_ptr(), ptr.add(off), n) };
            done += n;
            addr += n as u64;
            buf = &buf[n..];
        }
        done
    }

    /// Reads from guest RAM into `buf`, crossing area boundaries if needed.
    /// Unmapped bytes are left untouched. Returns the number of bytes read.
    pub fn read(&self, mut addr: u64, mut buf: &mut [u8]) -> usize {
        let mut done = 0;
        while !buf.is_empty() {
            let Some((ptr, start, len)) = self.area_ptr(addr) else { break };
            let off = (addr - start) as usize;
            let n = buf.len().min(len as usize - off);
            // SAFETY: [ptr+off, ptr+off+n) is inside the area's buffer.
            unsafe { core::ptr::copy_nonoverlapping(ptr.add(off), buf.as_mut_ptr(), n) };
            done += n;
            addr += n as u64;
            buf = &mut buf[n..];
        }
        done
    }

    pub fn read_u8(&self, addr: u64) -> u8 {
        let mut v = [0u8; 1];
        if self.read(addr, &mut v) == 0 {
            return 0xff;
        }
        v[0]
    }

    pub fn read_u16(&self, addr: u64) -> u16 {
        let mut v = [0u8; 2];
        self.read(addr, &mut v);
        u16::from_le_bytes(v)
    }

    pub fn read_u32(&self, addr: u64) -> u32 {
        let mut v = [0u8; 4];
        self.read(addr, &mut v);
        u32::from_le_bytes(v)
    }

    pub fn read_u64(&self, addr: u64) -> u64 {
        let mut v = [0u8; 8];
        self.read(addr, &mut v);
        u64::from_le_bytes(v)
    }

    pub fn write_u8(&self, addr: u64, v: u8) {
        self.write(addr, &[v]);
    }

    pub fn write_u16(&self, addr: u64, v: u16) {
        self.write(addr, &v.to_le_bytes());
    }

    pub fn write_u32(&self, addr: u64, v: u32) {
        self.write(addr, &v.to_le_bytes());
    }

    pub fn write_u64(&self, addr: u64, v: u64) {
        self.write(addr, &v.to_le_bytes());
    }
}

/// Interrupt lines shared by all threads of a virtual machine.
///
/// Lines carry a level, and devices that raise a brief pulse can instead set a
/// pulse flag that the interrupt controller clears when it has latched the edge,
/// so a quick pulse can never be lost between two polls.
pub struct IrqLines {
    levels: [AtomicU32; 4],
    pulses: [AtomicU32; 4],
    /// Incremented whenever a line changes; used to wake halted virtual CPUs.
    epoch: AtomicU32,
    wake_lock: Mutex<u64>,
    wake_cvar: Condvar,
}

pub const MAX_GSI: usize = 128;

impl Default for IrqLines {
    fn default() -> Self {
        Self::new()
    }
}

impl IrqLines {
    pub fn new() -> Self {
        IrqLines {
            levels: Default::default(),
            pulses: Default::default(),
            epoch: AtomicU32::new(0),
            wake_lock: Mutex::new(0),
            wake_cvar: Condvar::new(),
        }
    }

    /// Drives a level-triggered line; returns whether the level changed.
    pub fn set_level(&self, gsi: usize, level: bool) -> bool {
        if gsi >= MAX_GSI {
            return false;
        }
        let bit = 1u32 << (gsi & 31);
        let w = &self.levels[gsi >> 5];
        let old = if level { w.fetch_or(bit, Ordering::Release) } else { w.fetch_and(!bit, Ordering::Release) };
        let changed = (old & bit != 0) != level;
        if changed {
            self.changed();
        }
        changed
    }

    /// Pulses an edge-triggered line. The pulse is latched until consumed.
    pub fn pulse(&self, gsi: usize) {
        if gsi >= MAX_GSI {
            return;
        }
        let _ = self.pulses[gsi >> 5].fetch_or(1u32 << (gsi & 31), Ordering::Release);
        self.changed();
    }

    /// Returns the electrical state of a line (level or unconsumed pulse).
    #[inline]
    pub fn is_high(&self, gsi: usize) -> bool {
        let b = 1u32 << (gsi & 31);
        self.levels[gsi >> 5].load(Ordering::Acquire) & b != 0
            || self.pulses[gsi >> 5].load(Ordering::Acquire) & b != 0
    }

    pub fn level(&self, gsi: usize) -> bool {
        let b = 1u32 << (gsi & 31);
        self.levels[gsi >> 5].load(Ordering::Acquire) & b != 0
    }

    /// Consumes a pending pulse on `gsi`, returning whether one was pending.
    #[inline]
    pub fn take_pulse(&self, gsi: usize) -> bool {
        let b = 1u32 << (gsi & 31);
        self.pulses[gsi >> 5].fetch_and(!b, Ordering::AcqRel) & b != 0
    }

    fn changed(&self) {
        self.epoch.fetch_add(1, Ordering::Release);
        // Waking every waiter is cheap (there is at most one waiter per vCPU).
        if let Ok(g) = self.wake_lock.lock() {
            self.wake_cvar.notify_all();
            drop(g);
        }
    }

    pub fn epoch(&self) -> u32 {
        self.epoch.load(Ordering::Acquire)
    }

    /// Wakes every halted virtual CPU without changing a line (used when a
    /// timer or a device other than an interrupt line needs attention).
    pub fn kick(&self) {
        self.changed();
    }

    /// Blocks until an interrupt line changes or `timeout_ns` nanoseconds pass.
    pub fn wait_for_change(&self, last_epoch: u32, timeout_ns: u64) {
        if timeout_ns == 0 {
            return;
        }
        let guard = match self.wake_lock.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        if self.epoch.load(Ordering::Acquire) != last_epoch {
            return;
        }
        let _ = self
            .wake_cvar
            .wait_timeout(guard, std::time::Duration::from_nanos(timeout_ns.min(1_000_000_000)));
    }
}

/// Where devices send their interrupt request lines. With KVM the controller
/// sits in the kernel; without it the emulator's own PIC and I/O APIC play
/// that role (see `devices::pic` / `devices::ioapic`).
pub trait IrqChip: Send + Sync {
    /// Drives global system interrupt `gsi` to `level`.
    fn set_irq(&self, gsi: u32, level: bool);

    /// Raises `gsi` for one edge.
    fn pulse_irq(&self, gsi: u32) {
        self.set_irq(gsi, true);
        self.set_irq(gsi, false);
    }
}
