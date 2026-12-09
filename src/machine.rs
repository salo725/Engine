//! The virtual machine as the guest finds it: its memory, the firmware
//! tables, the devices and the virtual processor that runs the guest.
//!
//! The machine is laid out like a PC of the last twenty years. RAM fills the
//! first 3 GiB of the address space and goes on at 4 GiB when there is more;
//! between them lies the window from [`MMIO_BASE`] up to the I/O APIC where
//! the PCI devices put their registers. The interrupt controllers and the
//! timer are emulated by KVM itself, so every other access to a port or to
//! the window leaves the guest and arrives here, where the port map says
//! which device answers.

use std::collections::BTreeMap;
use std::fmt;
use std::io;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::boot::{self, BootLayout};
use crate::bus::{GuestMemory, IrqChip, IrqLines, IoSpace, Target};
use crate::cpu::kvm::{cpuid_model, Kvm, KvmIrqChip, KvmRun, RunExit, Vcpu, Vm};
use crate::devices::blk::{DiskImage, VirtioBlk};
use crate::devices::chipset::{CONTROL_A, DELAY, PORT_B, POST, RESET, SystemPorts};
use crate::devices::gpu::VirtioGpu;
use crate::devices::i8042::{DATA_PORT, Ps2Controller, STATUS_PORT};
use crate::devices::pci::{intx_gsi, PciBus, PciDevice, PCI_CONFIG_ADDRESS};
use crate::devices::pm::{AcpiPm, BASE as PM_BASE, REGISTERS as PM_REGISTERS};
use crate::devices::rtc::{ADDRESS_PORT, Rtc};
use crate::devices::serial::{COM1, COM1_IRQ, Serial};
use crate::devices::{MachineControl, PortDevice, read_bytes, read_le, write_bytes, write_le};
use crate::display::Display;
use crate::firmware;
use crate::sys;
use crate::virtio::VirtioPci;

/// Lowest address of the window the PCI devices map their registers into.
pub const MMIO_BASE: u64 = 0xc000_0000;
/// Last address of the window; the I/O APIC follows at 0xfec0_0000.
pub const MMIO_END: u64 = 0xfebf_ffff;
/// RAM below 4 GiB never reaches the window.
const LOW_RAM_END: u64 = 0xc000_0000;
/// RAM that does not fit below 4 GiB starts here.
const HIGH_RAM_BASE: u64 = 1 << 32;
/// Smallest guest memory that holds the kernel and its ramdisk, in MiB.
pub const MIN_MEMORY_MIB: u64 = 64;
/// Largest guest memory the first page tables can map, in MiB.
pub const MAX_MEMORY_MIB: u64 = 61 << 10;

/// PCI device number of the disk.
pub const BLOCK_SLOT: u8 = 1;
/// PCI device number of the graphics adapter.
pub const GPU_SLOT: u8 = 2;

/// How long a run may last, and what interrupts it once.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Limits {
    /// The virtual processor stops after this much time.
    pub timeout: Option<Duration>,
    /// After this much time a debug break is handed to the guest once, to the
    /// processor wherever it happens to be. A kernel asked to dump its trace
    /// on an oops (`ftrace_dump_on_oops`) then prints what it was doing.
    pub break_after: Option<Duration>,
}

/// What the machine is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// Guest memory, in MiB.
    pub memory_mib: u64,
    /// Number of virtual processors; the machine starts one.
    pub cpus: u8,
    /// Size of the display, in pixels.
    pub display: (u32, u32),
}

impl Default for Config {
    fn default() -> Config {
        Config { memory_mib: 2048, cpus: 1, display: (1280, 720) }
    }
}

impl Config {
    pub fn memory_bytes(&self) -> u64 {
        self.memory_mib << 20
    }
}

/// The RAM areas of a machine with `total` bytes: as much as fits below the
/// PCI window, the rest above 4 GiB.
pub fn ram_areas(total: u64) -> Vec<(u64, u64)> {
    let low = total.min(LOW_RAM_END);
    let mut areas = vec![(0, low)];
    if total > low {
        areas.push((HIGH_RAM_BASE, total - low));
    }
    areas
}

/// Why a machine could not be built or started.
#[derive(Debug)]
pub enum MachineError {
    /// `/dev/kvm` could not be opened.
    NoKvm(io::Error),
    /// The kernel's virtualisation interface rejected a request; `what` names
    /// the step it belonged to.
    Kvm { what: &'static str, err: io::Error },
    /// The host could not provide the guest memory.
    Memory(io::Error),
    /// The guest memory size is outside what the machine supports (in MiB).
    MemorySize(u64),
    /// The machine was asked for more processors than it starts.
    Processors(u8),
    /// The kernel could not be loaded.
    Boot(boot::BootError),
    /// The firmware tables could not be written.
    Firmware(firmware::FirmwareError),
}

impl fmt::Display for MachineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MachineError::NoKvm(err) => write!(f, "cannot open /dev/kvm: {err}"),
            MachineError::Kvm { what, err } => write!(f, "{what}: {err}"),
            MachineError::Memory(err) => write!(f, "guest memory: {err}"),
            MachineError::MemorySize(mib) => {
                write!(f, "{mib} MiB of memory is not supported (between {MIN_MEMORY_MIB} MiB and {MAX_MEMORY_MIB} MiB)")
            }
            MachineError::Processors(n) => write!(f, "a machine with {n} processors is not supported (one)"),
            MachineError::Boot(err) => write!(f, "the kernel could not be loaded: {err}"),
            MachineError::Firmware(err) => write!(f, "{err}"),
        }
    }
}

impl MachineError {
    /// The error of a request to the virtualisation interface, with the step
    /// it belonged to.
    fn kvm<T>(result: io::Result<T>, what: &'static str) -> Result<T, MachineError> {
        result.map_err(|err| MachineError::Kvm { what, err })
    }
}

impl std::error::Error for MachineError {}

/// What the guest wrote to its serial port, kept for the log.
pub struct SerialLog {
    text: Mutex<Vec<u8>>,
    /// The run ends once the output ends with this text.
    until: Option<Vec<u8>>,
    found: AtomicBool,
    /// Copy of the output for the user; every line is written out at once.
    echo: bool,
    out: Mutex<io::Stdout>,
}

impl SerialLog {
    /// An empty log. The run ends once the output ends with `until`, and the
    /// output is also written to the standard output when `echo` is set.
    pub fn new(until: Option<&str>, echo: bool) -> SerialLog {
        SerialLog {
            text: Mutex::new(Vec::new()),
            until: until.map(|t| t.as_bytes().to_vec()),
            found: AtomicBool::new(false),
            echo,
            out: Mutex::new(io::stdout()),
        }
    }

    /// One byte the guest sent.
    pub fn push(&self, byte: u8) {
        {
            let mut text = self.text.lock().unwrap();
            text.push(byte);
            if let Some(until) = &self.until {
                if text.ends_with(until) {
                    self.found.store(true, Ordering::Release);
                }
            }
        }
        if self.echo {
            let mut out = self.out.lock().unwrap();
            let _ = out.write_all(&[byte]);
            if byte == b'\n' {
                let _ = out.flush();
            }
        }
    }

    /// Everything the guest sent so far.
    pub fn text(&self) -> Vec<u8> {
        self.text.lock().unwrap().clone()
    }

    /// Whether the stop text has been seen.
    pub fn found(&self) -> bool {
        self.found.load(Ordering::Acquire)
    }
}

/// The request a device left for the machine, if any.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Request {
    Reset,
    PowerOff,
    Suspend,
    /// The window asks for the run to end at once.
    Quit,
}

/// Where devices leave their requests. The thread of the virtual processor
/// carries them out between two exits.
#[derive(Default)]
pub struct Control(AtomicU8);

impl Control {
    fn request(&self) -> Option<Request> {
        match self.0.load(Ordering::Acquire) {
            1 => Some(Request::Reset),
            2 => Some(Request::PowerOff),
            3 => Some(Request::Suspend),
            4 => Some(Request::Quit),
            _ => None,
        }
    }

    /// Asks for the run to end at once (the window was closed for the second
    /// time or its quit hotkey was used).
    pub fn quit(&self) {
        self.0.store(4, Ordering::Release);
    }
}

impl MachineControl for Control {
    fn reset(&self) {
        self.0.store(1, Ordering::Release);
    }

    fn power_off(&self) {
        self.0.store(2, Ordering::Release);
    }

    fn suspend(&self) {
        self.0.store(3, Ordering::Release);
    }
}

/// Accesses of the guest that no device answered; they are listed after a run.
#[derive(Default)]
struct Unmapped {
    /// Port I/O: the port and the numbers of reads and writes.
    ports: Mutex<BTreeMap<u16, [u64; 2]>>,
    /// Memory-mapped I/O: the address and whether it was a write.
    memory: Mutex<Vec<(u64, bool)>>,
}

/// Everything the guest reaches through port or memory-mapped I/O.
pub struct Devices {
    /// Which ports go to which device.
    pub io: IoSpace,
    pub pci: PciBus,
    pub serial: Arc<Serial>,
    pub rtc: Arc<Rtc>,
    pub pm: Arc<AcpiPm>,
    pub kbc: Arc<Ps2Controller>,
    pub ports: Arc<SystemPorts>,
    /// The transport of the disk, whose queues a traced run reports at its end.
    pub block: Arc<VirtioPci>,
    unmapped: Unmapped,
}

impl Devices {
    fn new(
        mem: Arc<GuestMemory>,
        irq: Arc<dyn IrqChip>,
        control: Arc<dyn MachineControl>,
        disk: Arc<DiskImage>,
        display: Arc<Display>,
        sink: Box<dyn FnMut(u8) + Send>,
    ) -> Devices {
        let serial = Arc::new(Serial::new(COM1, COM1_IRQ, irq.clone(), sink));
        let rtc = Arc::new(Rtc::new());
        let pm = Arc::new(AcpiPm::new(irq.clone(), control.clone()));
        let kbc = Arc::new(Ps2Controller::new(irq.clone(), control.clone()));
        let ports = Arc::new(SystemPorts::new(control));

        // The disk is device 1 and the graphics adapter device 2; their single
        // register block each is laid out from the start of the window.
        let mut pci = PciBus::new();
        let block = Arc::new(VirtioPci::new(
            Arc::new(VirtioBlk::new(disk)),
            mem.clone(),
            irq.clone(),
            intx_gsi(BLOCK_SLOT, 1).unwrap_or(0),
        ));
        let block_size = block.bar_sizes()[0] as u64;
        pci.attach(BLOCK_SLOT, block.clone(), MMIO_BASE);
        let gpu = Arc::new(VirtioPci::new(
            Arc::new(VirtioGpu::new(display)),
            mem,
            irq,
            intx_gsi(GPU_SLOT, 1).unwrap_or(0),
        ));
        pci.attach(GPU_SLOT, gpu, MMIO_BASE + block_size);

        let mut io = IoSpace::new();
        io.map(COM1, 8, Target::Serial(0));
        io.map(ADDRESS_PORT, 2, Target::Rtc);
        io.map(PM_BASE, PM_REGISTERS, Target::Pm);
        io.map(DATA_PORT, 1, Target::Kbc);
        io.map(STATUS_PORT, 1, Target::Kbc);
        io.map(PORT_B, 1, Target::Misc);
        io.map(POST, 1, Target::Misc);
        io.map(DELAY, 1, Target::Misc);
        io.map(CONTROL_A, 1, Target::Reset);
        // 0xcf8 to 0xcfb latch the address and 0xcfc to 0xcff carry the data;
        // the reset register at 0xcf9 is served by the same target below.
        io.map(PCI_CONFIG_ADDRESS as u64, 8, Target::PciConfig);
        Devices { io, pci, serial, rtc, pm, kbc, ports, block, unmapped: Unmapped::default() }
    }

    /// Reads `size` bytes at `port` as an `in` instruction does. A port no
    /// device answers reads as all ones, like an open bus.
    pub fn pio_read(&self, port: u64, size: u32) -> u64 {
        match self.target_of(port, size) {
            TargetOf::One(target) => self.read_target(target, port, size),
            TargetOf::Split => {
                read_bytes(port, size, |p| match self.io.find(p) {
                    Some((target, _)) => self.read_target(target, p, 1) as u8,
                    None => {
                        self.note_port(p, false);
                        0xff
                    }
                })
            }
            TargetOf::None => {
                self.note_port(port, false);
                (1u64 << (8 * size)) - 1
            }
        }
    }

    /// Writes the `size` low bytes of `value` to `port`.
    pub fn pio_write(&self, port: u64, size: u32, value: u64) {
        match self.target_of(port, size) {
            TargetOf::One(target) => self.write_target(target, port, size, value),
            TargetOf::Split => write_bytes(port, size, value, |p, byte| match self.io.find(p) {
                Some((target, _)) => self.write_target(target, p, 1, u64::from(byte)),
                None => self.note_port(p, true),
            }),
            TargetOf::None => self.note_port(port, true),
        }
    }

    /// Reads from the registers of a PCI device; `None` when no device is
    /// mapped at `addr`.
    pub fn mmio_read(&self, addr: u64, size: u32) -> Option<u64> {
        match self.pci.mmio_read(addr, size) {
            Some(value) => Some(value),
            None => {
                self.note_memory(addr, false);
                None
            }
        }
    }

    /// Writes to the registers of a PCI device; false when no device is
    /// mapped at `addr`.
    pub fn mmio_write(&self, addr: u64, value: u64, size: u32) -> bool {
        let done = self.pci.mmio_write(addr, value, size);
        if !done {
            self.note_memory(addr, true);
        }
        done
    }

    /// How a port access reaches the devices: through one target, through
    /// several (an access that starts in one range and ends in the next), or
    /// through none.
    fn target_of(&self, port: u64, size: u32) -> TargetOf {
        match (self.io.find(port), self.io.find(port + size as u64 - 1)) {
            (Some((first, _)), Some((last, _))) if first == last => TargetOf::One(first),
            (Some(_), _) | (_, Some(_)) => TargetOf::Split,
            (None, None) => TargetOf::None,
        }
    }

    fn read_target(&self, target: Target, port: u64, size: u32) -> u64 {
        match target {
            Target::PciConfig => match port == RESET && size == 1 {
                // The reset register lies inside the address latch, as on the
                // PIIX: a byte access to 0xcf9 reaches it.
                true => self.ports.read(port, size),
                false => u64::from(self.pci.pio_read(port as u16, size)),
            },
            Target::Serial(_) => self.serial.read(port, size),
            Target::Rtc => self.rtc.read(port, size),
            Target::Pm => self.pm.read(port, size),
            Target::Kbc => self.kbc.read(port, size),
            Target::Misc | Target::Reset => self.ports.read(port, size),
            // The interrupt controllers, the timer and the APICs live in the
            // kernel with KVM; a range mapped to them should not be reached.
            Target::Pic | Target::Pit | Target::Lapic | Target::IoApic | Target::Coproc => {
                let value = (1u64 << (8 * size)) - 1;
                for i in 0..size {
                    self.note_port(port + i as u64, false);
                }
                value
            }
            // No device has a register block in port space.
            Target::PciBar { .. } => 0,
        }
    }

    fn write_target(&self, target: Target, port: u64, size: u32, value: u64) {
        match target {
            Target::PciConfig => match port == RESET && size == 1 {
                true => self.ports.write(port, size, value),
                false => self.pci.pio_write(port as u16, value as u32, size),
            },
            Target::Serial(_) => self.serial.write(port, size, value),
            Target::Rtc => self.rtc.write(port, size, value),
            Target::Pm => self.pm.write(port, size, value),
            Target::Kbc => self.kbc.write(port, size, value),
            Target::Misc | Target::Reset => self.ports.write(port, size, value),
            Target::Pic | Target::Pit | Target::Lapic | Target::IoApic | Target::Coproc => {
                for i in 0..size {
                    self.note_port(port + i as u64, true);
                }
            }
            Target::PciBar { .. } => {}
        }
    }

    fn note_port(&self, port: u64, write: bool) {
        let mut ports = self.unmapped.ports.lock().unwrap();
        let counts = ports.entry(port as u16).or_insert([0; 2]);
        counts[usize::from(write)] += 1;
    }

    fn note_memory(&self, addr: u64, write: bool) {
        let mut memory = self.unmapped.memory.lock().unwrap();
        // The first accesses are the interesting ones; a guest that loops on
        // an address must not grow the list without end.
        if memory.len() < 32 {
            memory.push((addr, write));
        }
    }

    /// The accesses no device answered, as lines for the log of a run.
    pub fn unmapped_accesses(&self) -> Vec<String> {
        let mut lines = Vec::new();
        for (port, [reads, writes]) in self.unmapped.ports.lock().unwrap().iter() {
            lines.push(format!("port {port:#04x}: {reads} reads, {writes} writes"));
        }
        let memory = self.unmapped.memory.lock().unwrap();
        if !memory.is_empty() {
            let shown: Vec<String> = memory.iter().map(|(addr, write)| if *write { format!("{addr:#x}") } else { format!("{addr:#x} (read)") }).collect();
            lines.push(format!("memory: {}", shown.join(", ")));
        }
        lines
    }
}

/// Outcome of [`Devices::target_of`].
enum TargetOf {
    One(Target),
    Split,
    None,
}

/// Why the virtual processor stopped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The guest switched itself off (ACPI sleep state S5).
    PoweredOff,
    /// The guest asked for a restart.
    Reset,
    /// The guest went to sleep (ACPI sleep states S1 to S3).
    Suspended,
    /// The serial output ended with the stop text.
    Reached,
    /// The time limit passed.
    TimedOut,
    /// The window asked for the run to end.
    Quit,
    /// The guest or the processor stopped with an error; the text says what
    /// happened and where the guest was.
    Failed(String),
}

/// The values of one exit of the virtual processor: what the guest wrote,
/// and where the answers to its reads go.
trait RunData {
    fn io_data(&self) -> &[u8];
    fn set_io_data(&self, data: &[u8]);
    fn set_mmio_data(&self, data: &[u8]);
}

impl RunData for KvmRun {
    fn io_data(&self) -> &[u8] {
        KvmRun::io_data(self)
    }

    fn set_io_data(&self, data: &[u8]) {
        KvmRun::set_io_data(self, data);
    }

    fn set_mmio_data(&self, data: &[u8]) {
        KvmRun::set_mmio_data(self, data);
    }
}

/// What the thread of the virtual processor does after an exit.
#[derive(Debug)]
enum Flow {
    /// Run the guest again.
    Continue,
    /// Park the processor in the kernel until a device wakes it, then run
    /// the guest again. This is what `hlt` asks for: a halted processor
    /// must not burn host time, and the kernel's sleep also ends on its
    /// own for the devices that keep time.
    Park,
    /// Hand a debug exception back to the guest, then run again.
    Reinject,
    /// Stop, because the guest asked for it.
    Request(Request),
    /// Stop, because the guest cannot go on.
    Broken(&'static str),
    /// Stop, because KVM or the machine failed.
    Failed(String),
}

/// Serves one exit of the virtual processor. `true` when the processor
/// halted and should be parked in the kernel until a device wakes it.
fn serve(devices: &Devices, run: &impl RunData, exit: RunExit) -> Flow {
    match exit {
        RunExit::Io(io) => {
            let data = run.io_data();
            let stride = io.size;
            if io.is_write {
                for i in 0..io.count {
                    let value = read_le(data, i * stride, stride as u32);
                    devices.pio_write(u64::from(io.port), io.size as u32, value);
                }
            } else {
                let mut out = vec![0u8; io.count * stride];
                for i in 0..io.count {
                    let value = devices.pio_read(u64::from(io.port), io.size as u32);
                    write_le(&mut out, i * stride, value, stride as u32);
                }
                run.set_io_data(&out);
            }
            Flow::Continue
        }
        RunExit::Mmio(mmio) => {
            if mmio.is_write {
                let value = read_le(&mmio.data, 0, mmio.len as u32);
                devices.mmio_write(mmio.addr, value, mmio.len as u32);
            } else {
                let value = devices.mmio_read(mmio.addr, mmio.len as u32).unwrap_or(0);
                run.set_mmio_data(&value.to_le_bytes()[..mmio.len.min(8)]);
            }
            Flow::Continue
        }
        RunExit::Hlt | RunExit::Spurious => Flow::Park,
        RunExit::Reset => Flow::Request(Request::Reset),
        RunExit::Shutdown => Flow::Broken("the guest triple-faulted"),
        RunExit::Crash => Flow::Broken("the guest reported a crash"),
        RunExit::Debug => Flow::Reinject,
        RunExit::Exception { vector, error_code } => {
            Flow::Failed(format!("the guest raised exception {vector} ({}) with error code {error_code:#x}", exception_name(vector)))
        }
        RunExit::Failed(text) => Flow::Failed(text),
    }
}

/// Name of an exception the guest raised, for the report of a failed run.
fn exception_name(vector: u8) -> &'static str {
    match vector {
        0 => "divide error",
        6 => "invalid opcode",
        8 => "double fault",
        10 => "invalid task state segment",
        11 => "segment not present",
        12 => "stack fault",
        13 => "general protection fault",
        14 => "page fault",
        _ => "exception",
    }
}

/// Ends a run when its time is up, or asks for a debug break when its time
/// has come. The watchdog thread marks the run as expired or the break as
/// due and takes the processor out of a halted `KVM_RUN` with a signal.
struct Watchdog {
    done: Arc<AtomicBool>,
    expired: Arc<AtomicBool>,
    /// Set when the time of the debug break came; the run loop hands it over.
    break_due: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<()>>,
}

impl Watchdog {
    fn start(timeout: Option<Duration>, break_after: Option<Duration>) -> Watchdog {
        let done = Arc::new(AtomicBool::new(false));
        let expired = Arc::new(AtomicBool::new(false));
        let break_due = Arc::new(AtomicBool::new(false));
        let thread = if timeout.is_none() && break_after.is_none() {
            None
        } else {
            let done = Arc::clone(&done);
            let expired = Arc::clone(&expired);
            let break_due = Arc::clone(&break_due);
            // The signal goes to the thread that runs the guest: this one.
            let processor = sys::thread_id();
            Some(thread::spawn(move || {
                let start = Instant::now();
                let expire = timeout.map(|limit| start + limit);
                // The time of the break; gone once it has come.
                let mut brk = break_after.map(|limit| start + limit);
                while !done.load(Ordering::Acquire) {
                    let now = Instant::now();
                    if brk.is_some_and(|at| at <= now) {
                        brk = None;
                        break_due.store(true, Ordering::Release);
                        sys::thread_signal(processor, sys::WAKE_SIGNAL);
                    }
                    if expire.is_some_and(|at| at <= now) {
                        expired.store(true, Ordering::Release);
                        sys::thread_signal(processor, sys::WAKE_SIGNAL);
                        break;
                    }
                    // Sleep until the nearest time still ahead, in steps that
                    // notice the end of the run.
                    let ahead = [brk, expire].into_iter().flatten().filter(|at| *at > now).min();
                    let left = ahead.map_or(Duration::from_millis(50), |at| at.saturating_duration_since(now));
                    sys::sleep_ns(left.min(Duration::from_millis(50)).as_nanos() as u64);
                }
            }))
        };
        Watchdog { done, expired, break_due, thread }
    }

    fn expired(&self) -> bool {
        self.expired.load(Ordering::Acquire)
    }

    /// Whether the time of the debug break has come and it was not handed
    /// over yet.
    fn break_due(&self) -> bool {
        self.break_due.load(Ordering::Acquire)
    }

    /// Notes that the break was handed over, so it is not asked for again.
    fn break_taken(&self) {
        self.break_due.store(false, Ordering::Release);
    }
}

impl Drop for Watchdog {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// A virtual machine that runs on the virtualisation extensions of the
/// processor. It is built once per guest: [`Machine::start`] loads the kernel
/// and [`Machine::run`] runs it.
pub struct Machine {
    /// Guest RAM: address and length of every area.
    pub ram: Vec<(u64, u64)>,
    pub mem: Arc<GuestMemory>,
    pub display: Arc<Display>,
    /// Everything the guest reaches through port or memory-mapped I/O.
    pub devices: Arc<Devices>,
    /// What the guest wrote to its serial port.
    pub serial_log: Arc<SerialLog>,
    /// Where the kernel, its ramdisk and the command line were placed.
    pub layout: Option<BootLayout>,
    /// The window thread pokes this when input arrived for the guest.
    pub wake: Arc<crate::window::Wake>,
    control: Arc<Control>,
    kvm: Kvm,
    vm: Arc<Vm>,
    vcpu: Option<Vcpu>,
}

impl Machine {
    /// Builds the machine: guest memory, the KVM interfaces, the devices and
    /// the firmware tables. Nothing runs until a kernel is loaded with
    /// [`Machine::start`]. `serial_log` receives what the guest sends to its
    /// serial port.
    pub fn new(config: Config, disk: Arc<DiskImage>, serial_log: Arc<SerialLog>) -> Result<Machine, MachineError> {
        if config.cpus != 1 {
            return Err(MachineError::Processors(config.cpus));
        }
        if !(MIN_MEMORY_MIB..=MAX_MEMORY_MIB).contains(&config.memory_mib) {
            return Err(MachineError::MemorySize(config.memory_mib));
        }
        let ram = ram_areas(config.memory_bytes());

        let kvm = Kvm::open().map_err(MachineError::NoKvm)?;
        let vm = Arc::new(MachineError::kvm(kvm.create_vm(), "creating the virtual machine")?);
        // The descriptor of the driver stays: the processor features the host
        // allows are asked for from it, not from the virtual machine.

        let mut mem = GuestMemory::new();
        for &(start, len) in &ram {
            mem.add_area(start, len).map_err(MachineError::Memory)?;
        }
        let mem = Arc::new(mem);
        // Every RAM area is one memory slot of the kernel.
        for (slot, &(start, len)) in ram.iter().enumerate() {
            let (ptr, ..) = mem
                .area_ptr(start)
                .ok_or_else(|| MachineError::Memory(io::Error::other("a RAM area is missing")))?;
            MachineError::kvm(vm.set_memory(slot as u32, start, len, ptr), "registering the guest memory")?;
        }
        // The interrupt controllers, the I/O APIC and the timer live in the
        // kernel: a device interrupt is a line change, not an exit.
        MachineError::kvm(vm.create_irqchip(), "creating the interrupt controller")?;
        MachineError::kvm(vm.create_pit2(), "creating the timer")?;

        let irq: Arc<dyn IrqChip> = Arc::new(KvmIrqChip::new(Arc::clone(&vm), Arc::new(IrqLines::new())));
        let control = Arc::new(Control::default());
        let display = Arc::new(Display::new(config.display.0, config.display.1));
        let log = Arc::clone(&serial_log);
        let devices = Devices::new(
            Arc::clone(&mem),
            irq,
            control.clone(),
            disk,
            Arc::clone(&display),
            Box::new(move |byte| log.push(byte)),
        );
        firmware::write_to(&mem, config.cpus, &ram, MMIO_BASE, MMIO_END).map_err(MachineError::Firmware)?;
        Ok(Machine {
            ram,
            mem,
            display,
            devices: Arc::new(devices),
            serial_log,
            layout: None,
            wake: Arc::new(crate::window::Wake::default()),
            control,
            kvm,
            vm,
            vcpu: None,
        })
    }

    /// Loads a kernel as the Linux boot protocol describes, with its initial
    /// ramdisk and its command line, and puts the virtual processor in the
    /// state the 64-bit entry point of the kernel expects.
    pub fn start(&mut self, kernel: &[u8], initrd: &[u8], cmdline: &str) -> Result<(), MachineError> {        let layout = boot::load(&self.mem, kernel, initrd, cmdline).map_err(MachineError::Boot)?;
        let vcpu = MachineError::kvm(self.vm.create_vcpu(0), "creating the virtual processor")?;
        let cpuid = cpuid_model(MachineError::kvm(self.kvm.supported_cpuid(), "reading the processor features the host allows")?);
        MachineError::kvm(vcpu.set_cpuid2(&cpuid), "setting the processor features of the guest")?;
        let gdt_len = boot::boot_gdt().len() as u16 - 1;
        MachineError::kvm(
            vcpu.boot_long_mode(layout.entry, layout.boot_params, layout.gdt, gdt_len, layout.page_tables),
            "setting the entry state of the virtual processor",
        )?;
        self.layout = Some(layout);
        self.vcpu = Some(vcpu);
        Ok(())
    }

    /// Runs the guest until it switches itself off, asks for a restart, goes
    /// to sleep or fails, or until the time limit or the stop text of the
    /// serial log ends the run.
    pub fn run(&mut self, limits: &Limits) -> Outcome {
        let Some(vcpu) = self.vcpu.take() else {
            return Outcome::Failed("no kernel was loaded".into());
        };
        let outcome = self.run_on(&vcpu, limits);
        if crate::devices::tracing() {
            self.trace_interrupt_state(&vcpu);
        }
        self.vcpu = Some(vcpu);
        outcome
    }

    /// Where the window leaves its request to end the run.
    pub fn control(&self) -> Arc<Control> {
        Arc::clone(&self.control)
    }

    /// Ends the device trace with the state of the guest's interrupt
    /// controllers and of the disk's queues: the redirection table of the
    /// I/O APIC, the registers of the local APIC, where the processor is, and
    /// what the driver's rings in guest RAM hold next to what the disk has
    /// taken and completed. A guest that waits for an interrupt it never
    /// receives shows there which line lost it, and whether the request
    /// reached the device at all.
    fn trace_interrupt_state(&self, vcpu: &Vcpu) {
        let lines = AtomicUsize::new(0);
        let say = |text: std::fmt::Arguments<'_>| crate::devices::report(&lines, 64, text);

        let queues = AtomicUsize::new(0);
        for line in self.devices.block.queue_report() {
            crate::devices::report(&queues, 48, format_args!("{line}"));
        }

        match self.vm.ioapic() {
            Ok((entries, asserted)) => {
                say(format_args!("I/O APIC: lines asserted {asserted:#010x}"));
                for (gsi, &entry) in entries.iter().enumerate() {
                    if entry == 0 {
                        continue;
                    }
                    let delivery = match (entry >> 8) & 7 {
                        0 => "fixed",
                        1 => "lowest priority",
                        2 => "SMI",
                        4 => "NMI",
                        5 => "INIT",
                        7 => "external interrupt",
                        _ => "invalid",
                    };
                    say(format_args!(
                        "I/O APIC line {gsi}: vector {:#04x}, {delivery}, destination {} ({}), {}-triggered, active {}, {}",
                        entry & 0xff,
                        entry >> 56,
                        if entry & (1 << 11) != 0 { "logical" } else { "physical" },
                        if entry & (1 << 15) != 0 { "level" } else { "edge" },
                        if entry & (1 << 13) != 0 { "low" } else { "high" },
                        if entry & (1 << 16) != 0 { "masked" } else { "enabled" }
                    ));
                }
            }
            Err(err) => say(format_args!("I/O APIC: its state cannot be read: {err}")),
        }

        match vcpu.lapic() {
            Ok(regs) => {
                let reg = |off: usize| u32::from_le_bytes(regs[off..off + 4].try_into().unwrap());
                // The numbers of the interrupt vectors whose bits are set in
                // the eight registers that start at `off`.
                let set = |off: usize| {
                    (16..256u32)
                        .filter(|&v| reg(off + (v / 32) as usize * 4) & (1 << (v % 32)) != 0)
                        .map(|v| format!("{v:#04x}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                };
                let svr = reg(0xf0);
                say(format_args!(
                    "local APIC: id {}, task priority {:#x}, {} (spurious vector register {svr:#010x})",
                    reg(0x20) >> 24,
                    reg(0x80),
                    if svr & 0x100 != 0 { "interrupts enabled" } else { "interrupts disabled" }
                ));
                say(format_args!("local APIC: in service [{}], requested [{}]", set(0x100), set(0x200)));
                say(format_args!(
                    "local APIC: timer {:#010x} (count {} of {}, divide {:#x}), LINT0 {:#010x}, LINT1 {:#010x}, error {:#010x}",
                    reg(0x320),
                    reg(0x390),
                    reg(0x380),
                    reg(0x3e0),
                    reg(0x350),
                    reg(0x360),
                    reg(0x370)
                ));
            }
            Err(err) => say(format_args!("local APIC: its state cannot be read: {err}")),
        }

        let state = vcpu.mp_state().unwrap_or("in an unknown state");
        say(format_args!("processor: {state}; {}", registers(vcpu)));
    }

    fn run_on(&self, vcpu: &Vcpu, limits: &Limits) -> Outcome {
        if let Err(err) = accept_wake_signal() {
            return Outcome::Failed(format!("the wake-up signal cannot be prepared: {err}"));
        }
        // The window thread wakes this thread when input arrived.
        self.wake.set_processor(sys::thread_id());
        // Its drop stops the watchdog thread, so the run leaves nothing behind.
        let started = Instant::now();
        let watchdog = Watchdog::start(limits.timeout, limits.break_after);
        let outcome = loop {
            match self.control.request() {
                Some(Request::Reset) => break Outcome::Reset,
                Some(Request::PowerOff) => break Outcome::PoweredOff,
                Some(Request::Suspend) => break Outcome::Suspended,
                Some(Request::Quit) => break Outcome::Quit,
                None => {}
            }
            // Input that arrived while the guest was halted has no exit of its
            // own; the device work runs here, as it does after every exit.
            if self.wake.take() {
                self.housekeeping();
            }
            if self.serial_log.found() {
                break Outcome::Reached;
            }
            if watchdog.expired() {
                break Outcome::TimedOut;
            }
            if watchdog.break_due() {
                match vcpu.inject_debug() {
                    Ok(()) => {
                        watchdog.break_taken();
                        eprintln!("engine: debug break handed to the guest {:.3} s after the start of the run", started.elapsed().as_secs_f64());
                    }
                    // An exception is already on its way to the guest; the
                    // break is handed over after the next run delivered it.
                    Err(err) if err.raw_os_error() == Some(sys::EBUSY) => {}
                    Err(err) => break Outcome::Failed(format!("a debug break cannot be handed to the guest: {err}")),
                }
            }
            let run = match vcpu.run() {
                Ok(run) => run,
                // The wake-up signal ended the run before anything happened.
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => break Outcome::Failed(format!("the virtual processor cannot run: {err}")),
            };
            self.housekeeping();
            let flow = match serve(&self.devices, &run, run.exit()) {
                Flow::Park => {
                    // With the interrupt chips inside the kernel, which is the
                    // only arrangement this machine builds, a halt never
                    // leaves the run request; this is for a kernel that
                    // reports it. The run that waits is served like the first
                    // one, and the wake-up signal must not end it for good: it
                    // is only for the watchdog and later for input.
                    match vcpu.park() {
                        Ok(waited) => match serve(&self.devices, &waited, waited.exit()) {
                            // A second halt is served by the next pass.
                            Flow::Park => Flow::Continue,
                            flow => flow,
                        },
                        Err(err) if err.kind() == io::ErrorKind::Interrupted => Flow::Continue,
                        Err(err) => break Outcome::Failed(format!("the halted processor cannot wait: {err}")),
                    }
                }
                flow => flow,
            };
            match flow {
                Flow::Continue => {}
                Flow::Park => {}
                Flow::Reinject => {
                    if let Err(err) = vcpu.inject_debug() {
                        break Outcome::Failed(format!("a debug exception cannot be handed back: {err}"));
                    }
                }
                Flow::Request(Request::Reset) => break Outcome::Reset,
                Flow::Request(Request::PowerOff) => break Outcome::PoweredOff,
                Flow::Request(Request::Suspend) => break Outcome::Suspended,
                Flow::Request(Request::Quit) => break Outcome::Quit,
                Flow::Broken(why) => break Outcome::Failed(format!("{why}; {}", registers(vcpu))),
                Flow::Failed(text) => break Outcome::Failed(format!("{text}; {}", registers(vcpu))),
            }
        };
        drop(watchdog);
        outcome
    }

    /// Device work that has no exit of its own: the timer wrap of the power
    /// management registers and the key repeat of the keyboard.
    fn housekeeping(&self) {
        self.devices.pm.poll();
        self.devices.kbc.tick(sys::now_ns());
    }
}

extern "C" fn ignore_signal(_signal: sys::c_int) {}

/// Makes the calling thread the one the wake-up signal interrupts: from now
/// on the signal has a harmless handler in this process, and this thread
/// lets it through.
fn accept_wake_signal() -> io::Result<()> {
    sys::set_signal_handler(sys::WAKE_SIGNAL, ignore_signal)?;
    sys::thread_mask(sys::SIG_UNBLOCK, sys::WAKE_SIGNAL)
}

/// Where the guest was when it stopped.
fn registers(vcpu: &Vcpu) -> String {
    let (Ok(regs), Ok(sregs)) = (vcpu.get_regs(), vcpu.get_sregs()) else {
        return "the registers could not be read".into();
    };
    format!(
        "rip {:#x}, rsp {:#x}, rflags {:#x}, cs {:#x} at {:#x}, cr0 {:#x}, cr2 {:#x}, cr3 {:#x}, cr4 {:#x}, efer {:#x}",
        regs.rip,
        regs.rsp,
        regs.rflags,
        sregs.cs.selector,
        sregs.cs.base,
        sregs.cr0,
        sregs.cr2,
        sregs.cr3,
        sregs.cr4,
        sregs.efer
    )
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;

    use super::*;
    use crate::cpu::kvm::{IoExit, MmioExit};
    use crate::devices::rtc::DATA_PORT as RTC_DATA;
    use crate::devices::test_support::RecordingChip;
    use crate::virtio::BAR_SIZE;

    /// An image under the build directory, removed when the test ends.
    struct TestFile(PathBuf);

    impl Drop for TestFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// A small disk image: 64 KiB, filled with zero.
    fn image_file(name: &str) -> TestFile {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("target").join(name);
        std::fs::write(&path, vec![0u8; 64 << 10]).unwrap();
        TestFile(path)
    }

    /// The devices of the machine on a recording interrupt chip, with the
    /// serial output collected in `serial`.
    fn build(name: &str, serial: Arc<Mutex<Vec<u8>>>) -> (TestFile, Arc<Devices>, Arc<Control>) {
        let file = image_file(name);
        let disk = Arc::new(DiskImage::open(&file.0, false).unwrap());
        let mut mem = GuestMemory::new();
        mem.add_area(0, 8 << 20).unwrap();
        let control = Arc::new(Control::default());
        let devices = Devices::new(
            Arc::new(mem),
            Arc::new(RecordingChip::default()),
            control.clone(),
            disk,
            Arc::new(Display::new(640, 400)),
            Box::new(move |byte| serial.lock().unwrap().push(byte)),
        );
        (file, Arc::new(devices), control)
    }

    /// What one exit carried, and where the answers to a read went.
    struct FakeRun<'a> {
        written: &'a [u8],
        answers: RefCell<Vec<u8>>,
    }

    impl FakeRun<'_> {
        fn reading() -> FakeRun<'static> {
            FakeRun { written: b"", answers: RefCell::new(Vec::new()) }
        }
    }

    impl RunData for FakeRun<'_> {
        fn io_data(&self) -> &[u8] {
            self.written
        }

        fn set_io_data(&self, data: &[u8]) {
            self.answers.borrow_mut().extend_from_slice(data);
        }

        fn set_mmio_data(&self, data: &[u8]) {
            self.answers.borrow_mut().extend_from_slice(data);
        }
    }

    fn io(port: u64, size: usize, count: usize, is_write: bool) -> RunExit {
        RunExit::Io(IoExit { port: port as u16, size, count, is_write })
    }

    fn mmio(addr: u64, len: usize, is_write: bool, value: u64) -> RunExit {
        RunExit::Mmio(MmioExit { addr, len, is_write, data: value.to_le_bytes() })
    }

    fn no_output() -> Arc<Mutex<Vec<u8>>> {
        Arc::new(Mutex::new(Vec::new()))
    }

    #[test]
    fn ram_fills_the_space_below_the_window_and_goes_on_above_4_gib() {
        assert_eq!(ram_areas(512 << 20), vec![(0, 512 << 20)]);
        assert_eq!(ram_areas(3 << 30), vec![(0, 3 << 30)]);
        assert_eq!(ram_areas(4 << 30), vec![(0, 3 << 30), (4 << 30, 1 << 30)]);
        let biggest = ram_areas(MAX_MEMORY_MIB << 20);
        assert_eq!(biggest, vec![(0, 3 << 30), (4 << 30, (MAX_MEMORY_MIB - 3072) << 20)]);
        // The layout is one the kernel is told about and the first page tables map.
        assert!(boot::e820_map(biggest.iter().copied()).is_ok());
        assert!(boot::page_tables(&biggest).is_ok());
        assert!(boot::page_tables(&ram_areas((MAX_MEMORY_MIB + 1) << 20)).is_err());
        assert_eq!(MMIO_BASE, LOW_RAM_END);
        assert!(MMIO_END < 0xfec0_0000, "the I/O APIC is outside the window");
    }

    #[test]
    fn every_port_reaches_its_device() {
        let (_file, devices, _control) = build("machine-ports.img", no_output());

        // The serial port: the line status register of an idle 16550.
        assert_eq!(devices.pio_read(COM1 + 5, 1) & 0x60, 0x60);
        // The real time clock: the seconds register is in range.
        devices.pio_write(ADDRESS_PORT, 1, 0);
        assert!(devices.pio_read(RTC_DATA, 1) <= 0x59);

        // The PCI configuration mechanism: the address latch, then the data ports.
        let address = |slot: u8, register: u64| 0x8000_0000 | (u64::from(slot) << 11) | register;
        devices.pio_write(PCI_CONFIG_ADDRESS as u64, 4, address(BLOCK_SLOT, 0));
        assert_eq!(devices.pio_read(PCI_CONFIG_ADDRESS as u64, 4), address(BLOCK_SLOT, 0));
        assert_eq!(devices.pio_read(0xcfc, 4), 0x1042_1af4, "the virtio disk");
        devices.pio_write(PCI_CONFIG_ADDRESS as u64, 4, address(GPU_SLOT, 0));
        assert_eq!(devices.pio_read(0xcfc, 4), 0x1050_1af4, "the virtio graphics adapter");
        // Both register blocks start in the window and do not overlap.
        devices.pio_write(PCI_CONFIG_ADDRESS as u64, 4, address(BLOCK_SLOT, 0x10));
        assert_eq!(devices.pio_read(0xcfc, 4), u64::from(MMIO_BASE as u32));
        devices.pio_write(PCI_CONFIG_ADDRESS as u64, 4, address(GPU_SLOT, 0x10));
        assert_eq!(devices.pio_read(0xcfc, 4), u64::from((MMIO_BASE + u64::from(BAR_SIZE)) as u32));

        // Ports no device answers read as an open bus.
        assert_eq!(devices.pio_read(0x2f8, 1), 0xff);
        assert_eq!(devices.pio_read(0x2f8, 2), 0xffff);
        assert_eq!(devices.pio_read(0x2f8, 4), 0xffff_ffff);
        assert!(devices.unmapped_accesses().iter().any(|line| line.contains("port 0x2f8: 3 reads")));
    }

    #[test]
    fn an_access_across_two_devices_is_served_a_byte_at_a_time() {
        let (_file, devices, _control) = build("machine-split.img", no_output());
        // Port 0x63 answers nothing; 0x64 is the keyboard controller.
        let value = devices.pio_read(0x63, 2);
        assert_eq!(value & 0xff, 0xff);
        assert_eq!(value >> 8, devices.pio_read(STATUS_PORT, 1));
        // A word written at 0x60 reaches the keyboard controller and port B.
        devices.pio_write(DATA_PORT, 2, 0x1234);
        assert_eq!(devices.pio_read(PORT_B, 1) & 0x0f, 0x02);
    }

    #[test]
    fn exits_are_served_by_the_devices() {
        let serial = Arc::new(Mutex::new(Vec::new()));
        let (_file, devices, _control) = build("machine-exits.img", Arc::clone(&serial));

        // Three bytes the guest sent to the serial port with one string output.
        let run = FakeRun { written: b"abc", answers: RefCell::new(Vec::new()) };
        assert!(matches!(serve(&devices, &run, io(COM1, 1, 3, true)), Flow::Continue));
        assert_eq!(*serial.lock().unwrap(), b"abc");

        // A string input from the line status register: one answer per access.
        let run = FakeRun::reading();
        serve(&devices, &run, io(COM1 + 5, 1, 2, false));
        assert_eq!(*run.answers.borrow(), vec![0x60, 0x60]);

        // A word output: the value is read little-endian from the exit.
        let run = FakeRun { written: &[0x03, 0x01], answers: RefCell::new(Vec::new()) };
        serve(&devices, &run, io(DATA_PORT, 2, 1, true));
        assert_eq!(devices.pio_read(PORT_B, 1) & 0x0f, 0x01);

        // The status register of the disk's virtio configuration, written and
        // read through memory-mapped exits.
        let run = FakeRun::reading();
        serve(&devices, &run, mmio(MMIO_BASE + 0x14, 1, true, 3));
        assert_eq!(devices.mmio_read(MMIO_BASE + 0x14, 1), Some(3));
        serve(&devices, &run, mmio(MMIO_BASE + 0x14, 1, false, 0));
        assert_eq!(*run.answers.borrow(), vec![3]);
        // A 32-bit access: the four bytes of the exit, lowest first.
        serve(&devices, &run, mmio(MMIO_BASE, 4, true, 1));
        assert_eq!(devices.mmio_read(MMIO_BASE, 4), Some(1));
        serve(&devices, &run, mmio(MMIO_BASE, 4, false, 0));
        assert_eq!(*run.answers.borrow(), vec![3, 1, 0, 0, 0]);

        // The block of the graphics adapter is the second one in the window.
        serve(&devices, &run, mmio(MMIO_BASE + u64::from(BAR_SIZE) + 0x14, 1, true, 1));
        assert_eq!(devices.mmio_read(MMIO_BASE + u64::from(BAR_SIZE) + 0x14, 1), Some(1));

        // Memory no device answers reads as zero and is listed.
        serve(&devices, &run, mmio(0xd000_0000, 4, false, 0));
        serve(&devices, &run, mmio(0xd000_0004, 2, true, 0xffff));
        assert!(devices.unmapped_accesses().iter().any(|line| line.contains("0xd0000004")));
    }

    #[test]
    fn stopping_exits_report_what_the_guest_did() {
        let (_file, devices, _control) = build("machine-stops.img", no_output());
        let run = FakeRun::reading();
        assert!(matches!(serve(&devices, &run, RunExit::Hlt), Flow::Park));
        assert!(matches!(serve(&devices, &run, RunExit::Spurious), Flow::Park));
        assert!(matches!(serve(&devices, &run, RunExit::Debug), Flow::Reinject));
        assert!(matches!(serve(&devices, &run, RunExit::Reset), Flow::Request(Request::Reset)));
        assert!(matches!(serve(&devices, &run, RunExit::Shutdown), Flow::Broken(_)));
        assert!(matches!(serve(&devices, &run, RunExit::Crash), Flow::Broken(_)));
        match serve(&devices, &run, RunExit::Exception { vector: 13, error_code: 0 }) {
            Flow::Failed(text) => assert!(text.contains("general protection fault"), "{text}"),
            other => panic!("{other:?}"),
        }
        match serve(&devices, &run, RunExit::Failed("KVM exit reason 99".into())) {
            Flow::Failed(text) => assert_eq!(text, "KVM exit reason 99"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn devices_stop_the_machine_through_its_control() {
        let (_file, devices, control) = build("machine-reset.img", no_output());
        assert_eq!(control.request(), None);
        // The kernel's reboot: 0x06 to the reset register.
        devices.pio_write(RESET, 1, 0x06);
        assert_eq!(control.request(), Some(Request::Reset));

        let (_file, devices, control) = build("machine-sleep.img", no_output());
        // ACPI sleep state S5: sleep type 0 with the sleep enable bit in the
        // control register PM1a_CNT (0x604).
        devices.pio_write(0x604, 2, 1 << 13);
        assert_eq!(control.request(), Some(Request::PowerOff));

        // Sleep state S3: sleep type 1.
        let (_file, devices, control) = build("machine-sleep-3.img", no_output());
        devices.pio_write(0x604, 2, (1 << 10) | (1 << 13));
        assert_eq!(control.request(), Some(Request::Suspend));
    }

    #[test]
    fn the_serial_log_ends_the_run_at_the_stop_text() {
        let log = SerialLog::new(Some("login:"), false);
        for byte in b"Android\nlogin: " {
            log.push(*byte);
        }
        assert!(log.found());
        assert_eq!(log.text(), b"Android\nlogin: ".to_vec());
        let log = SerialLog::new(Some("login:"), false);
        for byte in b"log" {
            log.push(*byte);
        }
        assert!(!log.found());
        let plain = SerialLog::new(None, false);
        plain.push(b'x');
        assert_eq!(plain.text(), b"x".to_vec());
        assert!(!plain.found());
    }

    /// The checks that need no virtualisation interface come first, so they
    /// are the same on every host.
    #[test]
    fn the_machine_refuses_what_it_cannot_build() {
        let file = image_file("machine-limits.img");
        let disk = Arc::new(DiskImage::open(&file.0, false).unwrap());
        let log = Arc::new(SerialLog::new(None, false));
        let small = Config { memory_mib: MIN_MEMORY_MIB - 1, ..Config::default() };
        assert!(matches!(Machine::new(small, Arc::clone(&disk), Arc::clone(&log)), Err(MachineError::MemorySize(63))));
        let large = Config { memory_mib: MAX_MEMORY_MIB + 1, ..Config::default() };
        assert!(matches!(Machine::new(large, Arc::clone(&disk), Arc::clone(&log)), Err(MachineError::MemorySize(_))));
        let two = Config { cpus: 2, ..Config::default() };
        assert!(matches!(Machine::new(two, disk, log), Err(MachineError::Processors(2))));
        assert_eq!(Config::default().memory_bytes(), 2048 << 20);
    }

    /// The watchdog asks for the debug break when its time has come, without
    /// ending the run, and asks for it only once.
    #[test]
    fn the_watchdog_asks_for_the_break_before_the_time_limit() {
        assert!(Watchdog::start(None, None).thread.is_none(), "nothing to wait for");
        // The wake-up signal stays pending in this thread: the test reads only the flags.
        sys::thread_mask(sys::SIG_BLOCK, sys::WAKE_SIGNAL).unwrap();
        let watchdog = Watchdog::start(Some(Duration::from_millis(600)), Some(Duration::from_millis(20)));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !watchdog.break_due() {
            assert!(Instant::now() < deadline, "the break was not asked for");
            sys::sleep_ns(2_000_000);
        }
        assert!(!watchdog.expired(), "the break comes before the time limit");
        watchdog.break_taken();
        sys::sleep_ns(100_000_000);
        assert!(!watchdog.break_due(), "the break is not asked for twice");
        while !watchdog.expired() {
            assert!(Instant::now() < deadline, "the run did not expire");
            sys::sleep_ns(5_000_000);
        }
    }
}
