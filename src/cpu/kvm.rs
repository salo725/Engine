//! KVM back end: the guest runs on the hardware virtualisation extensions of
//! the host (Intel VT-x or AMD-V) through the KVM interface of the kernel.
//!
//! Only the thin layer between Rust structures and the KVM ioctls lives here.
//! Interrupt controllers (local and I/O APIC, 8259A, PIT) are emulated inside
//! the kernel, which is both faster and simpler; every device the Android
//! image needs beyond those is modelled in this crate (see `devices`).

use std::fs::File;
use std::io;
use std::os::unix::io::{AsRawFd, FromRawFd, RawFd};
use std::ptr;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, OnceLock};

use crate::bus::{IrqChip, IrqLines};
use crate::sys::{self, c_int, c_ulong, c_void};
use super::kvm_abi as abi;

/// Maximum number of entries in the CPUID and MSR buffers.
pub const MAX_CPUID: usize = 80;
pub const MAX_MSRS: usize = 64;

// ---- KVM structures (layouts asserted against the generated header values) --

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KvmRegs {
    pub rax: u64, pub rbx: u64, pub rcx: u64, pub rdx: u64,
    pub rsi: u64, pub rdi: u64, pub rsp: u64, pub rbp: u64,
    pub r8: u64, pub r9: u64, pub r10: u64, pub r11: u64,
    pub r12: u64, pub r13: u64, pub r14: u64, pub r15: u64,
    pub rip: u64, pub rflags: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KvmSegment {
    pub base: u64,
    pub limit: u32,
    pub selector: u16,
    pub type_: u8,
    pub present: u8,
    pub dpl: u8,
    pub db: u8,
    pub s: u8,
    pub l: u8,
    pub g: u8,
    pub avl: u8,
    pub unusable: u8,
    pub padding: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KvmDtable {
    pub base: u64,
    pub limit: u16,
    pub padding: [u16; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KvmSregs {
    pub cs: KvmSegment, pub ds: KvmSegment, pub es: KvmSegment, pub fs: KvmSegment,
    pub gs: KvmSegment, pub ss: KvmSegment, pub tr: KvmSegment, pub ldt: KvmSegment,
    pub gdt: KvmDtable, pub idt: KvmDtable,
    pub cr0: u64, pub cr2: u64, pub cr3: u64, pub cr4: u64, pub cr8: u64,
    pub efer: u64, pub apic_base: u64,
    pub interrupt_bitmap: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KvmCpuidEntry2 {
    pub function: u32,
    pub index: u32,
    pub flags: u32,
    pub eax: u32,
    pub ebx: u32,
    pub ecx: u32,
    pub edx: u32,
    pub padding: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct KvmCpuid2 {
    nent: u32,
    padding: u32,
    entries: [KvmCpuidEntry2; MAX_CPUID],
}

impl Default for KvmCpuid2 {
    fn default() -> Self {
        KvmCpuid2 { nent: 0, padding: 0, entries: [KvmCpuidEntry2::default(); MAX_CPUID] }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct KvmMsrEntry {
    index: u32,
    reserved: u32,
    data: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct KvmMsrs {
    nmsrs: u32,
    pad: u32,
    entries: [KvmMsrEntry; MAX_MSRS],
}

impl Default for KvmMsrs {
    fn default() -> Self {
        KvmMsrs { nmsrs: 0, pad: 0, entries: [KvmMsrEntry::default(); MAX_MSRS] }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct KvmUserMemRegion {
    slot: u32,
    flags: u32,
    guest_phys_addr: u64,
    memory_size: u64,
    userspace_addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct KvmIrqLevel {
    irq: u32,
    level: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct KvmMpState {
    mp_state: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct KvmGuestDebug {
    control: u32,
    pad: u32,
    arch: [u64; 8],
}

/// The request that reads one of the kernel's interrupt controllers: the
/// number of the controller and a buffer for its state.
#[repr(C)]
#[derive(Clone, Copy)]
struct KvmIrqChipState {
    chip_id: u32,
    pad: u32,
    chip: [u8; SIZE_IRQCHIP_STATE],
}

/// Size of the state buffer of `KVM_GET_IRQCHIP`; the I/O APIC uses 216 of it.
const SIZE_IRQCHIP_STATE: usize = 512;

/// Layout checks: fail to compile if the structures drift from the header.
const _: () = {
    use core::mem::{offset_of, size_of};
    assert!(size_of::<KvmRegs>() == abi::SIZE_kvm_regs);
    assert!(size_of::<KvmSregs>() == abi::SIZE_kvm_sregs);
    assert!(size_of::<KvmSegment>() == abi::SIZE_kvm_segment);
    assert!(size_of::<KvmDtable>() == abi::SIZE_kvm_dtable);
    assert!(size_of::<KvmCpuidEntry2>() == abi::SIZE_kvm_cpuid_entry2);
    assert!(offset_of!(KvmCpuid2, entries) == abi::OFF_kvm_cpuid2_entries);
    assert!(size_of::<KvmMsrEntry>() == abi::SIZE_kvm_msr_entry);
    assert!(offset_of!(KvmMsrs, entries) == abi::OFF_kvm_msrs_entries);
    assert!(size_of::<KvmUserMemRegion>() == abi::SIZE_kvm_userspace_memory_region);
    assert!(size_of::<KvmIrqLevel>() == abi::SIZE_kvm_irq_level);
    assert!(size_of::<KvmMpState>() == abi::SIZE_kvm_mp_state);
    assert!(size_of::<KvmGuestDebug>() == abi::SIZE_kvm_guest_debug);
    assert!(size_of::<KvmIrqChipState>() == abi::SIZE_kvm_irqchip);
};

// ---- Views into the shared `kvm_run` page ----------------------------------

/// A memory-mapped I/O access the guest made (`KVM_EXIT_MMIO`).
#[derive(Clone, Copy, Debug)]
pub struct MmioExit {
    pub addr: u64,
    pub len: usize,
    pub is_write: bool,
    pub data: [u8; 8],
}

/// A port I/O access the guest made (`KVM_EXIT_IO`). For string instructions
/// `count` values of `size` bytes each go to the same port.
#[derive(Clone, Copy, Debug)]
pub struct IoExit {
    pub port: u16,
    pub size: usize,
    pub count: usize,
    pub is_write: bool,
}

/// Why `KVM_RUN` returned.
#[derive(Clone, Debug)]
pub enum RunExit {
    /// Port I/O; the values follow in `data`.
    Io(IoExit),
    /// Memory-mapped I/O.
    Mmio(MmioExit),
    /// The guest executed `hlt`.
    Hlt,
    /// The guest requested a reset (for example a triple fault or a write to
    /// the reset register handled in kernel space).
    Reset,
    /// The guest powered itself off or hit a triple fault.
    Shutdown,
    /// The guest crashed (`KVM_SYSTEM_EVENT_CRASH`).
    Crash,
    /// An exception the kernel could not deliver itself.
    Exception { vector: u8, error_code: u32 },
    /// A debug exception that has to be re-injected.
    Debug,
    /// A signal or a pending interrupt interrupted the run; nothing to do.
    Spurious,
    /// An unrecoverable error.
    Failed(String),
}

/// Everything reported with a `KVM_RUN` exit.
#[derive(Clone, Copy)]
pub struct KvmRun {
    base: *mut u8,
}

const MMIO: usize = abi::OFF_kvm_run_mmio_phys_addr;
const IO: usize = abi::OFF_kvm_run_io_direction;

impl KvmRun {
    #[inline]
    fn u8_at(&self, off: usize) -> u8 {
        // SAFETY: the run page stays mapped for the life of the vCPU.
        unsafe { self.base.add(off).read() }
    }

    #[inline]
    fn u16_at(&self, off: usize) -> u16 {
        // SAFETY: as above.
        unsafe { (self.base.add(off) as *const u16).read_unaligned() }
    }

    #[inline]
    fn u32_at(&self, off: usize) -> u32 {
        // SAFETY: as above.
        unsafe { (self.base.add(off) as *const u32).read_unaligned() }
    }

    #[inline]
    fn u64_at(&self, off: usize) -> u64 {
        // SAFETY: as above.
        unsafe { (self.base.add(off) as *const u64).read_unaligned() }
    }

    /// Classifies the exit; call right after `Vcpu::run`.
    pub fn exit(&self) -> RunExit {
        match self.u32_at(abi::OFF_kvm_run_exit_reason) {
            abi::KVM_EXIT_IO => RunExit::Io(IoExit {
                port: self.u16_at(IO + abi::OFF_kvm_run_io_port - IO),
                size: self.u8_at(IO + abi::OFF_kvm_run_io_size - IO) as usize,
                count: self.u32_at(IO + abi::OFF_kvm_run_io_count - IO) as usize,
                is_write: self.u8_at(IO) == abi::KVM_EXIT_IO_OUT as u8,
            }),
            abi::KVM_EXIT_MMIO => RunExit::Mmio(MmioExit {
                addr: self.u64_at(MMIO),
                len: self.u32_at(abi::OFF_kvm_run_mmio_len) as usize,
                is_write: self.u8_at(abi::OFF_kvm_run_mmio_is_write) != 0,
                data: {
                    let mut d = [0u8; 8];
                    for (i, b) in d.iter_mut().enumerate() {
                        *b = self.u8_at(abi::OFF_kvm_run_mmio_data + i);
                    }
                    d
                },
            }),
            abi::KVM_EXIT_HLT => RunExit::Hlt,
            abi::KVM_EXIT_SHUTDOWN => RunExit::Shutdown,
            abi::KVM_EXIT_SYSTEM_EVENT => match self.u32_at(abi::OFF_kvm_run_system_event_type) {
                abi::KVM_SYSTEM_EVENT_RESET => RunExit::Reset,
                abi::KVM_SYSTEM_EVENT_CRASH => RunExit::Crash,
                _ => RunExit::Shutdown,
            },
            abi::KVM_EXIT_EXCEPTION => RunExit::Exception {
                vector: self.u32_at(abi::OFF_kvm_run_ex_exception) as u8,
                error_code: self.u32_at(abi::OFF_kvm_run_ex_error_code),
            },
            abi::KVM_EXIT_DEBUG => RunExit::Debug,
            abi::KVM_EXIT_INTR | abi::KVM_EXIT_IRQ_WINDOW_OPEN => RunExit::Spurious,
            abi::KVM_EXIT_FAIL_ENTRY => RunExit::Failed(format!(
                "KVM entry failed (reason {:#x}, cpu {})",
                self.u64_at(abi::OFF_kvm_run_fail_entry_hardware_entry_failure_reason),
                self.u32_at(abi::OFF_kvm_run_fail_entry_cpu)
            )),
            abi::KVM_EXIT_INTERNAL_ERROR => RunExit::Failed(format!(
                "KVM internal error {}",
                self.u32_at(abi::OFF_kvm_run_internal_suberror)
            )),
            other => RunExit::Failed(format!("KVM exit reason {other}")),
        }
    }

    /// The port I/O values: `count` values of `size` bytes, little-endian.
    pub fn io_data(&self) -> &[u8] {
        let io = match self.exit() {
            RunExit::Io(io) => io,
            _ => return &[],
        };
        let off = self.u64_at(abi::OFF_kvm_run_io_data_offset) as usize;
        // SAFETY: KVM reports the offset within the mapped run page.
        unsafe { core::slice::from_raw_parts(self.base.add(off), io.count * io.size) }
    }

    /// Overwrites the port I/O values (result of an `in` instruction).
    pub fn set_io_data(&self, data: &[u8]) {
        if let RunExit::Io(io) = self.exit() {
            let off = self.u64_at(abi::OFF_kvm_run_io_data_offset) as usize;
            let n = data.len().min(io.count * io.size);
            // SAFETY: the destination is inside the mapped run page.
            unsafe { core::ptr::copy_nonoverlapping(data.as_ptr(), self.base.add(off), n) };
        }
    }

    /// Stores the result of a memory-mapped read.
    pub fn set_mmio_data(&self, data: &[u8]) {
        if let RunExit::Mmio(m) = self.exit() {
            let n = data.len().min(m.len).min(8);
            // SAFETY: `mmio.data` is 8 bytes inside the mapped run page.
            unsafe { core::ptr::copy_nonoverlapping(data.as_ptr(), self.base.add(abi::OFF_kvm_run_mmio_data), n) };
        }
    }
}

// ---- ioctl helpers ----------------------------------------------------------

/// Whether every request to the virtualisation interface is reported on the
/// standard error, with what the kernel answered. Set the environment variable
/// `ENGINE_KVM_TRACE` to turn it on.
fn trace() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ENGINE_KVM_TRACE").is_some())
}

/// Name of a request to the virtualisation interface, for the trace.
fn request_name(req: c_ulong) -> &'static str {
    match req {
        r if r == abi::KVM_GET_API_VERSION => "KVM_GET_API_VERSION",
        r if r == abi::KVM_CREATE_VM => "KVM_CREATE_VM",
        r if r == abi::KVM_CHECK_EXTENSION => "KVM_CHECK_EXTENSION",
        r if r == abi::KVM_GET_VCPU_MMAP_SIZE => "KVM_GET_VCPU_MMAP_SIZE",
        r if r == abi::KVM_GET_SUPPORTED_CPUID => "KVM_GET_SUPPORTED_CPUID",
        r if r == abi::KVM_CREATE_VCPU => "KVM_CREATE_VCPU",
        r if r == abi::KVM_SET_USER_MEMORY_REGION => "KVM_SET_USER_MEMORY_REGION",
        r if r == abi::KVM_CREATE_IRQCHIP => "KVM_CREATE_IRQCHIP",
        r if r == abi::KVM_IRQ_LINE => "KVM_IRQ_LINE",
        r if r == abi::KVM_CREATE_PIT2 => "KVM_CREATE_PIT2",
        r if r == abi::KVM_RUN => "KVM_RUN",
        r if r == abi::KVM_GET_REGS => "KVM_GET_REGS",
        r if r == abi::KVM_SET_REGS => "KVM_SET_REGS",
        r if r == abi::KVM_GET_SREGS => "KVM_GET_SREGS",
        r if r == abi::KVM_SET_SREGS => "KVM_SET_SREGS",
        r if r == abi::KVM_SET_MSRS => "KVM_SET_MSRS",
        r if r == abi::KVM_SET_CPUID2 => "KVM_SET_CPUID2",
        r if r == abi::KVM_SET_TSC_KHZ => "KVM_SET_TSC_KHZ",
        r if r == abi::KVM_SET_GUEST_DEBUG => "KVM_SET_GUEST_DEBUG",
        _ => "an unknown request",
    }
}

fn ioctl(fd: RawFd, req: c_ulong, arg: *mut c_void) -> io::Result<c_int> {
    // The interrupt lines change all the time; naming them one by one would
    // bury everything else in the trace.
    let quiet = req == abi::KVM_IRQ_LINE || req == abi::KVM_RUN;
    loop {
        // SAFETY: the caller passes a valid (possibly null) argument for `req`.
        let r = unsafe { sys::ioctl(fd, req, arg) };
        if r >= 0 {
            if trace() && !quiet {
                eprintln!("engine: kvm {} -> {r}", request_name(req));
            }
            return Ok(r);
        }
        let e = io::Error::last_os_error();
        if e.kind() != io::ErrorKind::Interrupted {
            if trace() && !quiet {
                eprintln!("engine: kvm {} -> {e}", request_name(req));
            }
            return Err(e);
        }
        if trace() && !quiet {
            eprintln!("engine: kvm {} -> interrupted, asked again", request_name(req));
        }
    }
}

fn ioctl_ptr<T>(fd: RawFd, req: c_ulong, arg: &mut T) -> io::Result<c_int> {
    ioctl(fd, req, arg as *mut T as *mut c_void)
}

/// The KVM driver (`/dev/kvm`).
pub struct Kvm {
    fd: File,
    run_map_size: usize,
}

impl Kvm {
    pub fn open() -> io::Result<Kvm> {
        let fd = File::options().read(true).write(true).open("/dev/kvm")?;
        let v = ioctl(fd.as_raw_fd(), abi::KVM_GET_API_VERSION, ptr::null_mut())?;
        if v != abi::KVM_API_VERSION as c_int {
            return Err(io::Error::other(format!("unexpected KVM API version {v}")));
        }
        let n = ioctl(fd.as_raw_fd(), abi::KVM_GET_VCPU_MMAP_SIZE, ptr::null_mut())?;
        if n <= 0 || (n as usize) < abi::SIZE_kvm_run {
            return Err(io::Error::other(format!("bad KVM run area size {n}")));
        }
        Ok(Kvm { fd, run_map_size: n as usize })
    }

    /// The processor features the kernel lets guests use. This is a request to
    /// the driver itself (a "system ioctl" in the words of the KVM interface),
    /// not to one virtual machine: a kernel answers it with `ENOTTY` when it is
    /// sent to the descriptor of a virtual machine.
    pub fn supported_cpuid(&self) -> io::Result<Vec<KvmCpuidEntry2>> {
        let mut c = KvmCpuid2 { nent: MAX_CPUID as u32, ..Default::default() };
        ioctl_ptr(self.fd.as_raw_fd(), abi::KVM_GET_SUPPORTED_CPUID, &mut c)?;
        let n = (c.nent as usize).min(MAX_CPUID);
        Ok(c.entries[..n].to_vec())
    }

    pub fn create_vm(&self) -> io::Result<Vm> {
        let fd = ioctl(self.fd.as_raw_fd(), abi::KVM_CREATE_VM, ptr::null_mut())?;
        // SAFETY: KVM returned a fresh file descriptor.
        let file = unsafe { File::from_raw_fd(fd) };
        Ok(Vm { fd: file, run_map_size: self.run_map_size })
    }
}

/// A virtual machine: its memory slots, interrupt chip and virtual CPUs.
pub struct Vm {
    fd: File,
    run_map_size: usize,
}

impl Vm {
    pub fn check_extension(&self, cap: u32) -> bool {
        ioctl(self.fd.as_raw_fd(), abi::KVM_CHECK_EXTENSION, cap as usize as *mut c_void)
            .map(|r| r > 0)
            .unwrap_or(false)
    }

    /// Registers guest RAM: `[gpa, gpa+len)` is backed by host memory at `ptr`.
    pub fn set_memory(&self, slot: u32, gpa: u64, len: u64, ptr: *mut u8) -> io::Result<()> {
        let mut r = KvmUserMemRegion {
            slot,
            flags: 0,
            guest_phys_addr: gpa,
            memory_size: len,
            userspace_addr: ptr as u64,
        };
        ioctl_ptr(self.fd.as_raw_fd(), abi::KVM_SET_USER_MEMORY_REGION, &mut r).map(|_| ())
    }

    /// Creates the in-kernel 8259A / I/O APIC pair.
    pub fn create_irqchip(&self) -> io::Result<()> {
        ioctl(self.fd.as_raw_fd(), abi::KVM_CREATE_IRQCHIP, ptr::null_mut()).map(|_| ())
    }

    /// Creates the in-kernel PIT (timer); port 0x61 stays in kernel space.
    pub fn create_pit2(&self) -> io::Result<()> {
        let mut cfg = [0u32; 16];
        cfg[0] = abi::KVM_PIT_SPEAKER_DUMMY;
        ioctl_ptr(self.fd.as_raw_fd(), abi::KVM_CREATE_PIT2, &mut cfg).map(|_| ())
    }

    pub fn create_vcpu(&self, id: u32) -> io::Result<Vcpu> {
        let fd = ioctl(self.fd.as_raw_fd(), abi::KVM_CREATE_VCPU, id as usize as *mut c_void)?;
        // SAFETY: KVM returned a fresh file descriptor.
        let file = unsafe { File::from_raw_fd(fd) };
        // SAFETY: KVM maps the run page of this vCPU at offset 0 of its descriptor.
        let ptr = unsafe {
            sys::mmap(
                ptr::null_mut(),
                self.run_map_size,
                sys::PROT_READ | sys::PROT_WRITE,
                sys::MAP_SHARED,
                fd,
                0,
            )
        };
        if ptr == sys::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Vcpu { fd: file, id, run_ptr: ptr as *mut u8, map_len: self.run_map_size })
    }

    /// Reads the redirection table of the kernel's I/O APIC: one entry per
    /// input line (24), and a bit mask of the lines that are asserted now.
    pub fn ioapic(&self) -> io::Result<([u64; 24], u32)> {
        let mut chip = KvmIrqChipState { chip_id: abi::KVM_IRQCHIP_IOAPIC, pad: 0, chip: [0; SIZE_IRQCHIP_STATE] };
        ioctl_ptr(self.fd.as_raw_fd(), abi::KVM_GET_IRQCHIP, &mut chip)?;
        // The state of the I/O APIC: base address, register selector, id, the
        // asserted lines, a spare word, then the entries.
        let word = |off: usize| u64::from_le_bytes(chip.chip[off..off + 8].try_into().unwrap());
        let mut entries = [0u64; 24];
        for (i, entry) in entries.iter_mut().enumerate() {
            *entry = word(24 + 8 * i);
        }
        let asserted = u32::from_le_bytes(chip.chip[16..20].try_into().unwrap());
        Ok((entries, asserted))
    }

    /// Drives one input line of the in-kernel interrupt controller.
    pub fn irq_line(&self, gsi: u32, level: bool) -> io::Result<()> {
        let mut lv = KvmIrqLevel { irq: gsi, level: level as u32 };
        ioctl_ptr(self.fd.as_raw_fd(), abi::KVM_IRQ_LINE, &mut lv).map(|_| ())
    }
}

/// Routes the interrupt lines of the devices into the in-kernel controller.
pub struct KvmIrqChip {
    vm: Arc<Vm>,
    lines: Arc<IrqLines>,
}

impl KvmIrqChip {
    pub fn new(vm: Arc<Vm>, lines: Arc<IrqLines>) -> KvmIrqChip {
        KvmIrqChip { vm, lines }
    }
}

/// Lines of the interrupt trace written so far.
static IRQ_TRACE: AtomicUsize = AtomicUsize::new(0);
/// How many interrupt line changes the device trace holds.
const TRACE_IRQ_LINES: usize = 2000;

impl IrqChip for KvmIrqChip {
    fn set_irq(&self, gsi: u32, level: bool) {
        // Only changed lines cost an ioctl.
        if self.lines.set_level(gsi as usize, level) {
            crate::devices::report(
                &IRQ_TRACE,
                TRACE_IRQ_LINES,
                format_args!("interrupt line GSI {gsi} {}", if level { "asserted" } else { "released" }),
            );
            if self.vm.irq_line(gsi, level).is_err() {
                eprintln!("engine: KVM_IRQ_LINE failed");
            }
        }
    }
}

/// One virtual CPU.
pub struct Vcpu {
    fd: File,
    id: u32,
    run_ptr: *mut u8,
    map_len: usize,
}

// SAFETY: the descriptor and the mapped run page are used by one thread at a
// time; they are moved to the vCPU thread once and never shared.
unsafe impl Send for Vcpu {}

impl Drop for Vcpu {
    fn drop(&mut self) {
        // SAFETY: the mapping was created in `Vm::create_vcpu`.
        unsafe {
            sys::munmap(self.run_ptr as *mut c_void, self.map_len);
        }
    }
}

impl Vcpu {
    pub fn id(&self) -> u32 {
        self.id
    }

    /// Runs guest code until the next exit. A signal that reaches this thread
    /// ends the run with an `Interrupted` error instead (the machine uses one
    /// to wake a halted processor); the caller then runs again.
    pub fn run(&self) -> io::Result<KvmRun> {
        // SAFETY: the run page is mapped for the life of the vCPU and KVM
        // only writes inside it. The request itself takes no argument; the
        // kernel answers EINVAL for any non-zero one, so the exit is always
        // read from the mapped page afterwards.
        let r = unsafe { sys::ioctl(self.fd.as_raw_fd(), abi::KVM_RUN, ptr::null_mut::<u8>()) };
        if r < 0 {
            let err = io::Error::last_os_error();
            if err.kind() != io::ErrorKind::Interrupted {
                // The wake-up signal is expected; anything else deserves a name.
                return Err(io::Error::new(err.kind(), format!("KVM_RUN: {err}")));
            }
            return Err(err);
        }
        Ok(KvmRun { base: self.run_ptr })
    }

    pub fn get_regs(&self) -> io::Result<KvmRegs> {
        let mut r = KvmRegs::default();
        ioctl_ptr(self.fd.as_raw_fd(), abi::KVM_GET_REGS, &mut r)?;
        Ok(r)
    }

    pub fn set_regs(&self, r: &KvmRegs) -> io::Result<()> {
        let mut c = *r;
        ioctl_ptr(self.fd.as_raw_fd(), abi::KVM_SET_REGS, &mut c).map(|_| ())
    }

    pub fn get_sregs(&self) -> io::Result<KvmSregs> {
        let mut s = KvmSregs::default();
        ioctl_ptr(self.fd.as_raw_fd(), abi::KVM_GET_SREGS, &mut s)?;
        Ok(s)
    }

    pub fn set_sregs(&self, s: &KvmSregs) -> io::Result<()> {
        let mut c = *s;
        ioctl_ptr(self.fd.as_raw_fd(), abi::KVM_SET_SREGS, &mut c).map(|_| ())
    }

    pub fn set_cpuid2(&self, entries: &[KvmCpuidEntry2]) -> io::Result<()> {
        if entries.len() > MAX_CPUID {
            return Err(io::Error::other("too many CPUID entries"));
        }
        let mut c = KvmCpuid2 { nent: entries.len() as u32, ..Default::default() };
        for (d, s) in c.entries.iter_mut().zip(entries) {
            *d = *s;
        }
        ioctl_ptr(self.fd.as_raw_fd(), abi::KVM_SET_CPUID2, &mut c).map(|_| ())
    }

    /// Declares the processor runnable again after it halted; without this the
    /// next run request would return at once instead of running the guest.
    pub fn set_runnable(&self) -> io::Result<()> {
        let mut mp = KvmMpState { mp_state: abi::KVM_MP_STATE_RUNNABLE };
        ioctl_ptr(self.fd.as_raw_fd(), abi::KVM_SET_MP_STATE, &mut mp).map(|_| ())
    }

    /// Where the kernel keeps the processor now: "runnable" or "halted", or
    /// one of the states of a processor being started.
    pub fn mp_state(&self) -> io::Result<&'static str> {
        let mut mp = KvmMpState::default();
        ioctl_ptr(self.fd.as_raw_fd(), abi::KVM_GET_MP_STATE, &mut mp)?;
        Ok(match mp.mp_state {
            abi::KVM_MP_STATE_RUNNABLE => "runnable",
            abi::KVM_MP_STATE_UNINITIALIZED => "not started",
            abi::KVM_MP_STATE_INIT_RECEIVED => "waiting for a start-up signal",
            abi::KVM_MP_STATE_HALTED => "halted",
            _ => "in an unknown state",
        })
    }

    /// Reads the registers of the kernel's local APIC. They are indexed by
    /// the offset the processor uses for them: `0x80` is the task priority,
    /// `0xf0` the spurious interrupt vector, `0x100` upwards the in-service
    /// registers, `0x200` upwards the request registers.
    pub fn lapic(&self) -> io::Result<[u8; abi::SIZE_kvm_lapic_state]> {
        let mut regs = [0u8; abi::SIZE_kvm_lapic_state];
        ioctl_ptr(self.fd.as_raw_fd(), abi::KVM_GET_LAPIC, &mut regs)?;
        Ok(regs)
    }

    /// Waits until a device or the kernel's own timers end the halt of the
    /// processor. The kernel blocks the calling thread for that time, so a
    /// halted guest costs no host processor time. The run that waited is
    /// returned so that its exit is served like any other: the kernel does
    /// not report an exit a second time, so one that nobody serves is lost.
    /// `Interrupted` means a signal ended the wait.
    pub fn park(&self) -> io::Result<KvmRun> {
        // SAFETY: the request takes no argument and only ends the halt.
        let r = unsafe { sys::ioctl(self.fd.as_raw_fd(), abi::KVM_RUN, ptr::null_mut::<u8>()) };
        if r < 0 {
            return Err(io::Error::last_os_error());
        }
        self.set_runnable()?;
        Ok(KvmRun { base: self.run_ptr })
    }

    /// Writes model specific registers; returns the number written.
    pub fn set_msrs(&self, msrs: &[(u32, u64)]) -> io::Result<usize> {
        let n = msrs.len().min(MAX_MSRS);
        let mut m = KvmMsrs { nmsrs: n as u32, ..Default::default() };
        for (e, (index, data)) in m.entries.iter_mut().zip(msrs) {
            *e = KvmMsrEntry { index: *index, reserved: 0, data: *data };
        }
        let r = ioctl_ptr(self.fd.as_raw_fd(), abi::KVM_SET_MSRS, &mut m)?;
        Ok(r as usize)
    }

    /// Fixes the guest TSC frequency (needs `KVM_CAP_TSC_CONTROL`).
    pub fn set_tsc_khz(&self, khz: u32) -> io::Result<()> {
        ioctl(self.fd.as_raw_fd(), abi::KVM_SET_TSC_KHZ, khz as usize as *mut c_void).map(|_| ())
    }

    /// Hands a debug break (`#BP`) to the guest: the kernel injects it at the
    /// next entry of the processor, wherever it is. It gives a reported debug
    /// exception back to the guest, and it makes a guest report its state when
    /// the run asks for it. Fails with `EBUSY` while another exception is on
    /// its way to the guest.
    pub fn inject_debug(&self) -> io::Result<()> {
        let mut d = KvmGuestDebug { control: abi::KVM_GUESTDBG_INJECT_BP, ..Default::default() };
        ioctl_ptr(self.fd.as_raw_fd(), abi::KVM_SET_GUEST_DEBUG, &mut d).map(|_| ())
    }

    /// Puts the CPU in the state the 32-bit entry point of a Linux kernel
    /// expects: protected mode, paging off, flat 4 GiB segments, interrupts
    /// off, and the address of the boot parameters in `esi` (and `ebx`, for
    /// protocol versions before 2.12).
    pub fn boot_protected_32(&self, entry: u32, boot_params: u32) -> io::Result<()> {
        const CODE: u8 = 0x0b; // present, code, execute/read/accessed
        const DATA: u8 = 0x03; // present, data, read/write/accessed
        let seg = |ty: u8| KvmSegment {
            base: 0,
            limit: u32::MAX,
            selector: 0,
            type_: ty,
            present: 1,
            dpl: 0,
            db: 1,
            s: 1,
            l: 0,
            g: 1,
            avl: 0,
            unusable: 0,
            padding: 0,
        };
        let sregs = KvmSregs {
            cs: seg(CODE),
            ds: seg(DATA),
            es: seg(DATA),
            fs: seg(DATA),
            gs: seg(DATA),
            ss: seg(DATA),
            // A 32-bit busy TSS with no table behind it: the guest loads its own.
            tr: KvmSegment { limit: 0xffff, type_: 0x0b, present: 1, db: 1, ..Default::default() },
            ldt: KvmSegment { unusable: 1, ..Default::default() },
            cr0: 0x31, // protection enabled, error reporting native, extension type
            apic_base: APIC_BASE_BSP,
            ..Default::default()
        };
        self.set_sregs(&sregs)?;
        let regs = KvmRegs { rip: entry as u64, rsi: boot_params as u64, rbx: boot_params as u64, rflags: 2, ..Default::default() };
        self.set_regs(&regs)
    }

    /// Puts the CPU in the state the 64-bit entry point of a Linux kernel
    /// expects: long mode with paging, the flat segments of the GDT at `gdt`
    /// (selectors 0x10 for code and 0x18 for data), the page tables in `cr3`,
    /// interrupts off, and the address of the boot parameters in `rsi`.
    pub fn boot_long_mode(&self, entry: u64, boot_params: u64, gdt: u64, gdt_len: u16, cr3: u64) -> io::Result<()> {
        self.set_sregs(&long_mode_sregs(gdt, gdt_len, cr3))?;
        self.set_regs(&long_mode_regs(entry, boot_params))
    }
}

/// Local APIC of the bootstrap CPU: at its default address, enabled, marked as
/// the processor that booted.
const APIC_BASE_BSP: u64 = 0xfee0_0900;

/// Control registers of the kernel's own 32-bit entry path, which the 64-bit
/// entry path relies on the loader for: protected mode, paging, native error
/// reporting, write protection and alignment checking.
const CR0_LONG_MODE: u64 = 1 << 0 | 1 << 1 | 1 << 4 | 1 << 5 | 1 << 16 | 1 << 18 | 1 << 31;
/// Physical-address extensions (required by long mode), global pages, and
/// SSE for the operating system.
const CR4_LONG_MODE: u64 = 1 << 5 | 1 << 7 | 1 << 9 | 1 << 10;
/// System-call extensions, long mode enabled and active.
const EFER_LONG_MODE: u64 = 1 << 0 | 1 << 8 | 1 << 10;

/// Selector of the code segment in the GDT of the boot entry.
pub const BOOT_CS: u16 = 0x10;
/// Selector of the data segments in the GDT of the boot entry.
pub const BOOT_DS: u16 = 0x18;

/// The system registers of the 64-bit boot entry: long mode with the page
/// tables at `cr3` and the segments of the GDT at `gdt`.
pub fn long_mode_sregs(gdt: u64, gdt_len: u16, cr3: u64) -> KvmSregs {
    const CODE: u8 = 0x0b; // present, code, execute/read/accessed
    const DATA: u8 = 0x03; // present, data, read/write/accessed
    let seg = |selector: u16, kind: u8, long: u8| KvmSegment {
        base: 0,
        limit: u32::MAX,
        selector,
        type_: kind,
        present: 1,
        dpl: 0,
        db: 0,
        s: 1,
        l: long,
        g: 1,
        avl: 0,
        unusable: 0,
        padding: 0,
    };
    KvmSregs {
        cs: seg(BOOT_CS, CODE, 1),
        ds: seg(BOOT_DS, DATA, 0),
        es: seg(BOOT_DS, DATA, 0),
        fs: seg(BOOT_DS, DATA, 0),
        gs: seg(BOOT_DS, DATA, 0),
        ss: seg(BOOT_DS, DATA, 0),
        // A 32-bit busy TSS with no table behind it: the guest loads its own.
        tr: KvmSegment { limit: 0xffff, type_: 0x0b, present: 1, db: 1, ..Default::default() },
        ldt: KvmSegment { unusable: 1, ..Default::default() },
        // No interrupt table: interrupts stay off until the guest loads one.
        gdt: KvmDtable { base: gdt, limit: gdt_len, ..Default::default() },
        cr0: CR0_LONG_MODE,
        cr3,
        cr4: CR4_LONG_MODE,
        efer: EFER_LONG_MODE,
        apic_base: APIC_BASE_BSP,
        ..Default::default()
    }
}

/// The general registers of the 64-bit boot entry.
pub fn long_mode_regs(entry: u64, boot_params: u64) -> KvmRegs {
    KvmRegs { rip: entry, rsi: boot_params, rflags: 2, ..Default::default() }
}

/// Narrows what KVM would expose to features every host can honour and the
/// guest image does not depend on: SSE4 and below, no AVX or AVX-512, no
/// transactional memory, memory protection keys, SGX or nested
/// virtualisation. Everything else (KVM paravirtual clock and spinlocks,
/// topology, cache and TSC leaves) is passed through unchanged.
pub fn cpuid_model(mut v: Vec<KvmCpuidEntry2>) -> Vec<KvmCpuidEntry2> {
    for e in v.iter_mut() {
        match e.function {
            1 => {
                e.ecx &= !((1 << 12) | (1 << 27) | (1 << 28) | (1 << 29) | (1 << 30)); // FMA, AVX, F16C, RDRAND
                e.ecx &= !((1 << 5) | (1 << 6) | (1 << 15) | (1 << 18)); // VMX, SMX, PDCM, DCA
            }
            7 if e.index == 0 => {
                e.ebx &= (1 << 0) | (1 << 1) | (1 << 3) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 9)
                    | (1 << 18) | (1 << 19) | (1 << 21) | (1 << 22);
                e.ecx &= (1 << 22) | (1 << 25) | (1 << 27) | (1 << 28);
                e.edx &= (1 << 4) | (1 << 9) | (1 << 14);
            }
            7 if e.index != 0 => {
                e.eax = 0;
                e.ebx = 0;
                e.ecx = 0;
                e.edx = 0;
            }
            0x8000_0001 => {
                e.ecx &= !((1 << 2) | (1 << 11) | (1 << 15) | (1 << 16)); // SVM, XOP, LWP, FMA4
                e.ecx &= !((1 << 22) | (1 << 23)); // performance counters
            }
            0x8000_001d..=0x8000_001f | 0x8000_0020..=0x8000_0026 => {
                e.eax = 0;
                e.ebx = 0;
                e.ecx = 0;
                e.edx = 0;
            }
            _ => {}
        }
    }
    // Omit leaves the guest has no use for.
    v.retain(|e| !matches!(e.function, 0x0a | 0x0f | 0x14 | 0x1b | 0x1f | 0x8000_001d..=0x8000_0026));
    v
}

/// Entry state of the bootstrap CPU for the first run.
#[cfg(test)]
mod tests {
    use super::*;

    fn leaf(v: &[KvmCpuidEntry2], function: u32) -> Option<&KvmCpuidEntry2> {
        v.iter().find(|e| e.function == function && e.index == 0)
    }

    /// The trace names every request the engine sends.
    #[test]
    fn every_request_has_its_name() {
        for req in [
            abi::KVM_GET_API_VERSION,
            abi::KVM_CREATE_VM,
            abi::KVM_GET_VCPU_MMAP_SIZE,
            abi::KVM_GET_SUPPORTED_CPUID,
            abi::KVM_CREATE_VCPU,
            abi::KVM_SET_USER_MEMORY_REGION,
            abi::KVM_CREATE_IRQCHIP,
            abi::KVM_IRQ_LINE,
            abi::KVM_CREATE_PIT2,
            abi::KVM_RUN,
            abi::KVM_GET_REGS,
            abi::KVM_SET_REGS,
            abi::KVM_GET_SREGS,
            abi::KVM_SET_SREGS,
            abi::KVM_SET_MSRS,
            abi::KVM_SET_CPUID2,
            abi::KVM_SET_TSC_KHZ,
            abi::KVM_SET_GUEST_DEBUG,
        ] {
            let name = request_name(req);
            assert!(name.starts_with("KVM_") && name.len() > 4, "{req:#x} is {name}");
            assert_eq!(request_name(req + 0x100), "an unknown request");
        }
        assert_eq!(request_name(0), "an unknown request");
    }

    #[test]
    fn cpuid_model_removes_avx_and_keeps_baseline() {
        let v = vec![
            KvmCpuidEntry2 { function: 1, eax: 1, ebx: 2, ecx: (1 << 27) | (1 << 19) | (1 << 24) | (1 << 20) | (1 << 25) | (1 << 31), edx: u32::MAX, ..Default::default() },
            KvmCpuidEntry2 { function: 7, eax: 1, ebx: (1 << 5) | (1 << 9) | (1 << 10) | (1 << 19), ecx: (1 << 22) | (1 << 5), edx: u32::MAX, ..Default::default() },
            KvmCpuidEntry2 { function: 7, index: 1, eax: 7, ..Default::default() },
            KvmCpuidEntry2 { function: 0x0a, eax: 1, ..Default::default() },
            KvmCpuidEntry2 { function: 0x4000_0001, eax: 0x7b, ..Default::default() },
        ];
        let m = cpuid_model(v);
        let l1 = leaf(&m, 1).unwrap();
        assert_eq!(l1.ecx & (1 << 27), 0, "AVX removed");
        assert_eq!(l1.ecx & (1 << 19), 1 << 19, "SSE4.2 kept");
        assert_eq!(l1.ecx & (1 << 24), 1 << 24, "AES kept");
        assert_eq!(l1.ecx & (1 << 25), 1 << 25, "XSAVE kept");
        assert_eq!(l1.ecx & (1 << 20), 1 << 20, "x2APIC kept");
        assert_eq!(l1.ecx & (1 << 31), 1 << 31, "hypervisor bit kept");
        let l7 = leaf(&m, 7).unwrap();
        assert_eq!(l7.ebx & (1 << 5), 0, "AVX2 removed");
        assert_eq!(l7.ebx & (1 << 10), 0, "RTM removed");
        assert_eq!(l7.ebx & (1 << 9), 1 << 9, "INVPCID kept");
        assert!(leaf(&m, 0x0a).is_none(), "PMU leaf dropped");
        assert_eq!(leaf(&m, 0x4000_0001).unwrap().eax, 0x7b, "KVM leaves untouched");
        assert!(m.iter().any(|e| e.function == 7 && e.index == 1 && e.eax == 0));
    }

    /// What the boot stub of the Android image's kernel (4.19.110, `req_flags`
    /// of `arch/x86/boot/cpucheck.c`) demands: CPUID leaf 1 EDX bits 0 (FPU),
    /// 5 (MSR), 6 (PAE), 8 (CMPXCHG8), 15 (CMOV), 24 (FXSR), 25 (SSE), 26
    /// (SSE2) and leaf 0x80000001 EDX bit 29 (long mode). Read from the kernel
    /// binary with `scripts/kernel_cpu_requirements.py`; the kernel does not
    /// require SSE3 or 1 GiB pages.
    const ANDROID_KERNEL_REQUIRES_LEAF1_EDX: u32 = (1 << 0) | (1 << 5) | (1 << 6) | (1 << 8) | (1 << 15) | (1 << 24) | (1 << 25) | (1 << 26);
    const ANDROID_KERNEL_REQUIRES_8000_0001_EDX: u32 = 1 << 29;

    #[test]
    fn cpuid_model_keeps_every_feature_the_android_kernel_demands() {
        // A host with every extended feature set, as KVM would report it.
        let v = vec![
            KvmCpuidEntry2 { function: 1, eax: 0x906ea, ebx: 0x10200800, ecx: u32::MAX, edx: u32::MAX, ..Default::default() },
            KvmCpuidEntry2 { function: 0x8000_0001, eax: 0, ebx: 0, ecx: u32::MAX, edx: u32::MAX, ..Default::default() },
        ];
        let m = cpuid_model(v);
        let l1 = leaf(&m, 1).unwrap();
        assert_eq!(l1.edx & ANDROID_KERNEL_REQUIRES_LEAF1_EDX, ANDROID_KERNEL_REQUIRES_LEAF1_EDX);
        let ext = leaf(&m, 0x8000_0001).unwrap();
        assert_eq!(ext.edx & ANDROID_KERNEL_REQUIRES_8000_0001_EDX, ANDROID_KERNEL_REQUIRES_8000_0001_EDX);
        // Not required by this kernel, but passed through when the host has them.
        assert_eq!(ext.edx & (1 << 26), 1 << 26, "1 GiB pages");
        assert_eq!(l1.ecx & (1 << 0), 1 << 0, "SSE3");
    }

    /// The state the 64-bit entry of a kernel asks for (Documentation/x86/
    /// boot.txt): long mode with paging, 64-bit code at 0x10 and data at
    /// 0x18, both flat, interrupts off, the boot parameters in `rsi`.
    #[test]
    fn long_mode_entry_state() {
        let s = long_mode_sregs(0xa_0000, 31, 0xa_1000);
        assert_eq!(s.cr0 & ((1 << 0) | (1 << 31)), (1 << 0) | (1 << 31), "protected mode and paging");
        assert_eq!(s.cr4 & (1 << 5), 1 << 5, "PAE");
        assert_eq!(s.efer & ((1 << 8) | (1 << 10)), (1 << 8) | (1 << 10), "long mode enabled and active");
        assert_eq!(s.cr3, 0xa_1000);
        assert_eq!(s.cs.selector, 0x10);
        assert_eq!(s.cs.l, 1);
        assert_eq!(s.cs.db, 0, "a 64-bit code segment has no default size");
        assert_eq!(s.cs.type_ & 0x08, 0x08, "execute/read");
        for seg in [s.ds, s.es, s.fs, s.gs, s.ss] {
            assert_eq!(seg.selector, 0x18);
            assert_eq!(seg.l, 0);
            assert_eq!(seg.type_ & 0x02, 0x02, "read/write");
        }
        for seg in [s.cs, s.ds, s.es, s.fs, s.gs, s.ss] {
            assert_eq!((seg.base, seg.limit, seg.g, seg.present, seg.unusable), (0, u32::MAX, 1, 1, 0));
        }
        assert_eq!((s.gdt.base, s.gdt.limit), (0xa_0000, 31));
        assert_eq!((s.idt.base, s.idt.limit), (0, 0));
        assert_eq!(s.apic_base & 0x900, 0x900, "APIC enabled, bootstrap CPU");
        assert_eq!(s.interrupt_bitmap, [0; 4]);
        let r = long_mode_regs(0x100_0200, 0x7000);
        assert_eq!((r.rip, r.rsi), (0x100_0200, 0x7000));
        assert_eq!(r.rflags & 2, 2);
        assert_eq!(r.rflags & 0x200, 0, "interrupts off");
    }
}
