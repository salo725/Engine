//! Virtual CPU back ends.
//!
//! `kvm` runs the guest on the hardware virtualisation extensions of the host
//! (Intel VT-x / AMD-V). `interp` is a complete x86-64 interpreter written in
//! this crate, used when the host has no `/dev/kvm`, so the emulator also works
//! on old machines and inside nested environments.

// The interpreter is wired in once its decoder rewrite is complete.
// pub mod interp;
#[cfg(target_arch = "x86_64")]
pub mod kvm;
#[cfg(target_arch = "x86_64")]
pub mod kvm_abi;

use crate::bus::{GuestMemory, IoSpace, IrqLines, Target};

/// Why a virtual CPU stopped executing guest code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExitReason {
    /// The guest executed `hlt`; sleep until an interrupt is pending.
    Hlt,
    /// Shutdown (triple fault, or a device asked the machine to stop).
    Shutdown,
    /// The machine must be reset (the guest requested a reboot).
    Reset,
    /// The back end hit an error it could not recover from.
    Failed,
}

/// Everything a virtual CPU needs from the outside world. The machine
/// implements it; the interpreter calls into it for device access and timers.
pub trait VmEnv: Send + Sync {
    fn mem(&self) -> &GuestMemory;
    fn mmio_space(&self) -> &IoSpace;
    fn pio_space(&self) -> &IoSpace;
    fn mmio_read(&self, target: Target, off: u64, size: u32) -> u64;
    fn mmio_write(&self, target: Target, off: u64, val: u64, size: u32);
    fn pio_read(&self, target: Target, off: u64, size: u32) -> u32;
    fn pio_write(&self, target: Target, off: u64, val: u32, size: u32);
    fn irqs(&self) -> &IrqLines;

    /// Advances the emulated timers and interrupt controllers. Every delivery
    /// addressed to the calling CPU (I/O APIC lines, inter-processor
    /// interrupts) is reported through `deliver(vector, delivery_mode)`.
    fn poll_interrupts(&self, cpu: usize, deliver: &mut dyn FnMut(u8, u8));

    /// The legacy 8259A asserts INTR: acknowledge and return the vector.
    fn pic_ack(&self) -> Option<u8>;
    /// True when the IMCR register routes the 8259A straight to the CPU,
    /// bypassing the local APIC.
    fn pic_bypasses_apic(&self) -> bool;
    /// The CPU acknowledged the interrupt `vector`: level-triggered redirection
    /// entries in the I/O APIC may be re-armed.
    fn eoi(&self, vector: u8);

    /// Set when a device decided the machine must stop or reset.
    fn exit_request(&self) -> Option<ExitReason>;
}

/// SIMD extensions of the host CPU that the interpreter may expose to the
/// guest (the interpreter executes guest SIMD instructions on the host's
/// own SIMD units).
#[derive(Clone, Copy, Debug, Default)]
pub struct HostSimd {
    pub ssse3: bool,
    pub sse41: bool,
    pub sse42: bool,
    pub popcnt: bool,
}

impl HostSimd {
    pub fn detect() -> HostSimd {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("sse4.2") {
                return HostSimd { ssse3: true, sse41: true, sse42: true, popcnt: true };
            }
            HostSimd {
                ssse3: std::arch::is_x86_feature_detected!("ssse3"),
                sse41: std::arch::is_x86_feature_detected!("sse4.1"),
                sse42: false,
                popcnt: std::arch::is_x86_feature_detected!("popcnt"),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            HostSimd::default()
        }
    }
}

fn leaf1_edx(ncpu: u32) -> u32 {
    let mut edx: u32 = 1 << 0 // FPU
        | 1 << 2 // DE
        | 1 << 3 // PSE
        | 1 << 4 // TSC
        | 1 << 5 // MSR
        | 1 << 6 // PAE
        | 1 << 8 // CMPXCHG8B
        | 1 << 9 // APIC
        | 1 << 11 // SEP
        | 1 << 12 // MTRR
        | 1 << 13 // PGE
        | 1 << 15 // CMOV
        | 1 << 16 // PAT
        | 1 << 17 // PSE-36
        | 1 << 19 // CLFLUSH
        | 1 << 22 // ACPI
        | 1 << 23 // MMX
        | 1 << 24 // FXSR
        | 1 << 25 // SSE
        | 1 << 26; // SSE2
    if ncpu > 1 {
        edx |= 1 << 28; // HTT
    }
    edx
}

/// CPUID of the interpreted CPU: a plain 64-bit "Intel family 6, model 15"
/// core with a 1 GHz invariant TSC, but no AVX, no XSAVE and no performance
/// counters, which keeps the model small and exact.
pub fn interp_cpuid(leaf: u32, sub: u32, host: &HostSimd, apic_id: u8, ncpu: u32) -> [u32; 4] {
    let ncpu = ncpu.clamp(1, 255);
    let mut r = [0u32; 4];
    match leaf {
        0 => {
            r[0] = 0x7;
            r[1] = u32::from_le_bytes(*b"Genu");
            r[3] = u32::from_le_bytes(*b"ineI");
            r[2] = u32::from_le_bytes(*b"ntel");
        }
        1 => {
            // stepping 11, model 15, family 6
            r[0] = 0x0000_06FB;
            r[1] = (8 << 8) | (ncpu << 16) | ((apic_id as u32) << 24);
            let mut ecx: u32 = 1 << 0 // SSE3
                | 1 << 13 // CX16
                | 1 << 31; // hypervisor
            if host.ssse3 {
                ecx |= 1 << 9;
            }
            if host.sse41 {
                ecx |= 1 << 19;
            }
            if host.sse42 {
                ecx |= 1 << 20;
            }
            if host.popcnt {
                ecx |= 1 << 23;
            }
            r[2] = ecx;
            r[3] = leaf1_edx(ncpu);
        }
        2 => {
            // No legacy cache descriptors; the deterministic leaf 4 is used.
            r[0] = 1;
        }
        3 => r[2] = 1,
        4 => {
            let (ty, level, ways, sets) = match sub {
                0 => (1u32, 1u32, 8u32, 63u32), // 32 KiB L1 data
                1 => (2, 1, 8, 63),            // 32 KiB L1 code
                2 => (2, 2, 8, 511),           // 256 KiB L2
                3 => (2, 3, 16, 4095),         // 4 MiB L3
                _ => (0, 0, 0, 0),
            };
            if ty != 0 {
                let share = if level == 1 || ncpu == 1 { 0 } else { ncpu - 1 };
                r[0] = ty | (level << 5) | (1 << 8) | (share << 26);
                r[1] = 0x3F | ((ways - 1) << 22);
                r[2] = sets;
            }
        }
        0x8000_0000 => r[0] = 0x8000_0008,
        0x8000_0001 => {
            r[2] = 1 << 0 | 1 << 4; // LAHF/SAHF, legacy CR8 access
            r[3] = leaf1_edx(ncpu) & 0x0003_FFFF
                | 1 << 11 // SYSCALL/SYSRET
                | 1 << 20 // NX
                | 1 << 26 // PDPE1GB
                | 1 << 29; // LM
        }
        0x8000_0002..=0x8000_0004 => {
            let brand: Vec<u8> = format!("{:<48}", "Engine Virtual CPU").into_bytes();
            let off = (leaf - 0x8000_0002) as usize * 16;
            for i in 0..4 {
                r[i] = u32::from_le_bytes([brand[off + i * 4], brand[off + i * 4 + 1], brand[off + i * 4 + 2], brand[off + i * 4 + 3]]);
            }
        }
        0x8000_0007 => r[3] = 1 << 8, // invariant TSC
        0x8000_0008 => r[0] = 40 | (48 << 8), // 40 physical / 48 virtual address bits
        _ => {}
    }
    r
}
