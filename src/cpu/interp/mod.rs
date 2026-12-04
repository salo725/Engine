//! A from-scratch x86-64 interpreter.
//!
//! Every guest instruction is fetched, decoded and executed by this module:
//! real mode, 16/32-bit protected mode, compat mode and 64-bit long mode, with
//! segmentation, paging (non-PAE, PAE and 4-level), a software TLB, x87, MMX
//! and SSE. The guest's SIMD and x87 instructions run on the host's own
//! floating-point units with the guest's control words mapped in, which gives
//! exact semantics at native speed; everything else is executed in Rust.

use std::sync::Arc;

use crate::cpu::{ExitReason, HostSimd, VmEnv};
use crate::devices::lapic::{ApicEffect, DM_FIXED, DM_INIT, DM_LOWEST, DM_NMI, DM_STARTUP, Lapic};

mod decode;
mod exec;
mod exec_fp;
mod fpu;
mod system;

pub use fpu::Fpu;

pub const ES: usize = 0;
pub const CS: usize = 1;
pub const SS: usize = 2;
pub const DS: usize = 3;
pub const FS: usize = 4;
pub const GS: usize = 5;

pub const RAX: usize = 0;
pub const RCX: usize = 1;
pub const RDX: usize = 2;
pub const RBX: usize = 3;
pub const RSP: usize = 4;
pub const RBP: usize = 5;
pub const RSI: usize = 6;
pub const RDI: usize = 7;

// EFLAGS bits
pub const CF: u64 = 1 << 0;
pub const PF: u64 = 1 << 2;
pub const AF: u64 = 1 << 4;
pub const ZF: u64 = 1 << 6;
pub const SF: u64 = 1 << 7;
pub const TF: u64 = 1 << 8;
pub const IF: u64 = 1 << 9;
pub const DF: u64 = 1 << 10;
pub const OF: u64 = 1 << 11;
pub const NT: u64 = 1 << 14;
pub const RF: u64 = 1 << 16;
pub const VM: u64 = 1 << 17;
pub const AC: u64 = 1 << 18;
pub const VIF: u64 = 1 << 19;
pub const VIP: u64 = 1 << 20;
pub const ID: u64 = 1 << 21;
pub const IOPL: u64 = 3 << 12;
pub const FLAGS_FIXED: u64 = 1 << 1;
pub const FLAGS_VALID: u64 = CF | 1 << 1 | PF | AF | ZF | SF | TF | IF | DF | OF | IOPL | NT | RF | VM | AC | VIF | VIP | ID;

// Exception vectors
pub const DE: u8 = 0;
pub const DB: u8 = 1;
pub const NMI: u8 = 2;
pub const BP: u8 = 3;
pub const OF_EXC: u8 = 4;
pub const BR: u8 = 5;
pub const UD: u8 = 6;
pub const NM: u8 = 7;
pub const DF_EXC: u8 = 8;
pub const TS: u8 = 10;
pub const NP: u8 = 11;
pub const SS_EXC: u8 = 12;
pub const GP: u8 = 13;
pub const PF: u8 = 14;
pub const MF: u8 = 16;
pub const AC_EXC: u8 = 17;
pub const XM: u8 = 19;

// Control register bits
pub const CR0_PE: u64 = 1 << 0;
pub const CR0_MP: u64 = 1 << 1;
pub const CR0_EM: u64 = 1 << 2;
pub const CR0_TS: u64 = 1 << 3;
pub const CR0_ET: u64 = 1 << 4;
pub const CR0_NE: u64 = 1 << 5;
pub const CR0_WP: u64 = 1 << 16;
pub const CR0_AM: u64 = 1 << 18;
pub const CR0_NW: u64 = 1 << 29;
pub const CR0_CD: u64 = 1 << 30;
pub const CR0_PG: u64 = 1 << 31;

pub const CR4_VME: u64 = 1 << 0;
pub const CR4_PSE: u64 = 1 << 4;
pub const CR4_PAE: u64 = 1 << 5;
pub const CR4_PGE: u64 = 1 << 7;
pub const CR4_OSFXSR: u64 = 1 << 9;
pub const CR4_OSXMMEXCPT: u64 = 1 << 10;
pub const CR4_LA57: u64 = 1 << 12;
pub const CR4_PCIDE: u64 = 1 << 17;
pub const CR4_SMEP: u64 = 1 << 20;
pub const CR4_SMAP: u64 = 1 << 21;
pub const CR4_PKE: u64 = 1 << 22;
pub const CR4_PDPE1GB: u64 = 1 << 26;

pub const EFER_SCE: u64 = 1 << 0;
pub const EFER_LME: u64 = 1 << 8;
pub const EFER_LMA: u64 = 1 << 10;
pub const EFER_NXE: u64 = 1 << 11;

/// An exception to be delivered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Exc {
    pub vec: u8,
    pub code: u64,
    pub has_code: bool,
}

impl Exc {
    pub const fn new(vec: u8, code: u64) -> Exc {
        Exc { vec, code, has_code: true }
    }
}

pub type Res<T> = Result<T, Exc>;

pub const fn ud() -> Exc {
    Exc { vec: UD, code: 0, has_code: false }
}
pub const fn gp(code: u64) -> Exc {
    Exc::new(GP, code)
}
pub const fn pf(code: u64) -> Exc {
    Exc::new(PF, code)
}
pub const fn ss(code: u64) -> Exc {
    Exc::new(SS_EXC, code)
}
pub const fn np(code: u64) -> Exc {
    Exc::new(NP, code)
}

#[inline]
pub const fn size_mask(size: u32) -> u64 {
    if size == 64 {
        u64::MAX
    } else {
        (1u64 << size) - 1
    }
}

#[inline]
pub const fn sign_bit(size: u32) -> u64 {
    1u64 << (size - 1)
}

/// Sign-extend the low `size` bits of `v`.
#[inline]
pub fn sext(v: u64, size: u32) -> u64 {
    if size == 64 {
        return v;
    }
    let s = 1u64 << (size - 1);
    let m = size_mask(size);
    ((v ^ s).wrapping_sub(s)) & m | if v & s != 0 { !m } else { 0 }
}

#[inline]
fn parity(b: u8) -> bool {
    b.count_ones() & 1 == 0
}

#[inline]
pub fn canonical(a: u64) -> bool {
    let hi = (a >> 47) & 0x1FFFF;
    hi == 0 || hi == 0x1FFFF
}

/// Segment cache entry (visible selector plus hidden descriptor cache).
#[derive(Clone, Copy, Debug)]
pub struct Segment {
    pub sel: u16,
    pub base: u64,
    pub limit: u32,
    /// bits 0-3 type, 4 S, 5-6 DPL, 7 P, 8 AVL, 9 L, 10 D/B, 11 G
    pub attr: u16,
    /// No descriptor has been loaded.
    pub unusable: bool,
}

impl Segment {
    pub fn null() -> Segment {
        Segment { sel: 0, base: 0, limit: 0, attr: 0, unusable: true }
    }
    #[inline]
    pub fn is_code(&self) -> bool {
        self.attr & 0x18 == 0x18
    }
    #[inline]
    pub fn is_writable(&self) -> bool {
        !self.is_code() && self.attr & 0x2 != 0
    }
    #[inline]
    pub fn is_readable(&self) -> bool {
        !self.is_code() || self.attr & 0x2 != 0
    }
    #[inline]
    pub fn conforming(&self) -> bool {
        self.attr & 0x1C == 0x1C
    }
    #[inline]
    pub fn dpl(&self) -> u8 {
        (self.attr >> 5) as u8 & 3
    }
    #[inline]
    pub fn present(&self) -> bool {
        self.attr & 0x80 != 0
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TablePtr {
    pub base: u64,
    pub limit: u32,
}

#[derive(Clone, Copy)]
struct TlbEntry {
    /// Virtual page number, the valid flag in bit 63 and the global flag in bit 62.
    tag: u64,
    ptr: *mut u8,
    /// Guest-physical address of the page (for MMIO).
    gpa: u64,
    /// bit 0: writable, bit 1: user-accessible, bit 2: executable, bit 3: RAM page
    perm: u8,
    /// Guest-physical address of the leaf paging-structure entry and its value (A/D updates).
    pte: u64,
    leaf: u64,
    leaf_size: u32,
}

const TLB_BITS: usize = 10;
const TLB_SIZE: usize = 1 << TLB_BITS;
const TLB_VALID: u64 = 1 << 63;
const TLB_GLOBAL: u64 = 1 << 62;
const P_W: u8 = 1;
const P_U: u8 = 2;
const P_X: u8 = 4;
const P_RAM: u8 = 8;
const ADDR_MASK: u64 = 0x0000_00FF_FFFF_F000; // 40 physical address bits

/// Kind of interrupt injection.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum IntKind {
    /// Hardware interrupt or NMI: no error code, clears IF.
    Hardware,
    /// Exception, with error code when `Exc::has_code`.
    Exception,
    /// `int n`, `int3`, `into`, `bound`: DPL checked, IF kept.
    Software,
}

/// The interpreter's view of one virtual CPU.
pub struct Cpu {
    pub id: usize,
    pub env: Arc<dyn VmEnv>,
    pub host: HostSimd,
    pub regs: [u64; 16],
    pub rip: u64,
    pub rflags: u64,
    pub segs: [Segment; 6],
    pub gdtr: TablePtr,
    pub ldtr: TablePtr,
    pub idtr: TablePtr,
    pub ldtr_sel: u16,
    pub tr_sel: u16,
    pub tr_base: u64,
    pub cr0: u64,
    pub cr2: u64,
    pub cr3: u64,
    pub cr4: u64,
    pub dr: [u64; 8],
    pub efer: u64,
    pub star: u64,
    pub lstar: u64,
    pub cstar: u64,
    pub fmask: u64,
    pub fs_base: u64,
    pub gs_base: u64,
    pub kernel_gs_base: u64,
    pub tsc_aux: u64,
    pub sysenter_cs: u64,
    pub sysenter_esp: u64,
    pub sysenter_eip: u64,
    pub apic: Lapic,
    pub fpu: Fpu,
    pub xmm: [u128; 16],
    pub mxcsr: u32,
    /// Scratch memory operand used while a SIMD instruction executes.
    pub simm: [u128; 2],
    tlb: Box<[TlbEntry]>,
    tlb_gen: u32,
    code_page: u64,
    code_ptr: *mut u8,
    /// Start of the instruction being executed (faults restart here).
    pub instr_start: u64,
    /// Scratch used by instruction handlers.
    pub scratch: [u8; 32],
    now_ns: u64,
    poll_countdown: u32,
    inbox_epoch: u32,
    irq_epoch: u32,
    int_hint: bool,
    nmi_pending: bool,
    nmi_blocked: bool,
    fault_depth: u8,
    /// Interrupts are inhibited for one instruction (after STI, MOV SS, POP SS).
    inhibit: bool,
    halted: bool,
    pub exit: Option<ExitReason>,
    pub instrs: u64,
    pub trace: bool,
    /// The x87 state has an unmasked exception condition pending.
    fp_exc_pending: bool,
    inbox_buf: Vec<(u8, u8)>,
}

impl Cpu {
    pub fn new(id: usize, env: Arc<dyn VmEnv>, host: HostSimd) -> Cpu {
        let mut cpu = Cpu {
            id,
            env,
            host,
            regs: [0; 16],
            rip: 0,
            rflags: FLAGS_FIXED,
            segs: [Segment::null(); 6],
            gdtr: TablePtr { base: 0, limit: 0 },
            ldtr: TablePtr { base: 0, limit: 0 },
            idtr: TablePtr { base: 0, limit: 0 },
            ldtr_sel: 0,
            tr_sel: 0,
            tr_base: 0,
            cr0: 0,
            cr2: 0,
            cr3: 0,
            cr4: 0,
            dr: [0; 8],
            efer: 0,
            star: 0,
            lstar: 0,
            cstar: 0,
            fmask: 0,
            fs_base: 0,
            gs_base: 0,
            kernel_gs_base: 0,
            tsc_aux: 0,
            sysenter_cs: 0,
            sysenter_esp: 0,
            sysenter_eip: 0,
            apic: Lapic::new(id as u8, id == 0),
            fpu: Fpu::new(),
            xmm: [0; 16],
            mxcsr: 0x1F80,
            simm: [0; 2],
            tlb: vec![TlbEntry { tag: 0, ptr: std::ptr::null_mut(), gpa: 0, perm: 0, pte: 0, leaf: 0, leaf_size: 0 }; TLB_SIZE].into_boxed_slice(),
            tlb_gen: 0,
            code_page: 0,
            code_ptr: std::ptr::null_mut(),
            instr_start: 0,
            scratch: [0; 32],
            now_ns: 0,
            poll_countdown: 0,
            inbox_epoch: 0,
            irq_epoch: u32::MAX,
            int_hint: true,
            nmi_pending: false,
            nmi_blocked: false,
            fault_depth: 0,
            inhibit: false,
            halted: false,
            exit: None,
            instrs: 0,
            trace: false,
            fp_exc_pending: false,
            inbox_buf: Vec::with_capacity(16),
        };
        cpu.fpu.reset();
        cpu
    }

    /// Reset vector for a cold start (real mode at f000:fff0).
    pub const RESET_VECTOR: u64 = 0xF_FFF0;

    pub fn reset(&mut self, entry: u64) {
        let id = self.id;
        let env = self.env.clone();
        let host = self.host;
        let trace = self.trace;
        let mut fresh = Cpu::new(id, env, host);
        fresh.trace = trace;
        *self = fresh;
        // Power-up state: real mode.
        self.segs[CS] = Segment { sel: 0xF000, base: 0xF0000, limit: 0xFFFF, attr: 0x9B, unusable: false };
        self.rip = 0xFFF0;
        for s in [ES, SS, DS, FS, GS] {
            self.segs[s] = Segment { sel: 0, base: 0, limit: 0xFFFF, attr: 0x93, unusable: false };
        }
        self.cr0 = 0x6000_0010 | 1 << 30 | 1 << 29; // ET, CD, NW
        self.rflags = FLAGS_FIXED;
        self.idtr = TablePtr { base: 0, limit: 0x3FF };
        self.dr[6] = 0xFFFF_0FF0;
        self.dr[7] = 0x400;
        if entry != Self::RESET_VECTOR {
            // Startup IPI: begin in real mode at the page given by the vector.
            self.segs[CS] = Segment { sel: (entry >> 4) as u16, base: entry, limit: 0xFFFF, attr: 0x9B, unusable: false };
            self.rip = 0;
        }
    }

    /// Boot state for the 32-bit protected mode entry of the Linux boot protocol.
    pub fn boot_protected_32(&mut self, entry: u64, boot_params: u64, cr0: u64, cr4: u64) {
        self.reset(0);
        self.rip = entry;
        self.regs[RSI] = boot_params;
        for s in 0..6 {
            self.segs[s] = Segment { sel: 0x10, base: 0, limit: 0xFFFF_FFFF, attr: 0x9B, unusable: false };
        }
        self.cr0 = cr0;
        self.cr4 = cr4;
        self.rflags = FLAGS_FIXED;
        self.apic = Lapic::new(self.id as u8, self.id == 0);
        self.apic.wait_for_sipi = false;
    }

    // ---- mode helpers -------------------------------------------------------------------

    /// Long mode is active (EFER.LMA).
    #[inline]
    pub fn ia32e(&self) -> bool {
        self.efer & EFER_LMA != 0
    }
    /// 64-bit code segment (CS.L).
    #[inline]
    pub fn long_mode(&self) -> bool {
        self.ia32e() && self.segs[CS].attr & 0x200 != 0
    }
    /// 32-bit code running under long mode (compatibility mode).
    #[inline]
    pub fn compat(&self) -> bool {
        self.ia32e() && self.segs[CS].attr & 0x200 == 0
    }
    /// Real mode (CR0.PE clear).
    #[inline]
    pub fn real(&self) -> bool {
        self.cr0 & CR0_PE == 0
    }
    /// Default operand size of the current code segment (16, 32 or 64 bits).
    #[inline]
    pub fn opsize(&self) -> u32 {
        if self.long_mode() {
            64
        } else if self.segs[CS].attr & 0x400 != 0 {
            32
        } else {
            16
        }
    }
    /// Default address size (16, 32 or 64 bits).
    #[inline]
    pub fn adsize(&self) -> u32 {
        self.opsize().min(64)
    }
    /// Default size for pushes made by the processor (interrupt frames).
    pub fn push_size(&self) -> u32 {
        if self.long_mode() {
            64
        } else if self.segs[SS].attr & 0x400 != 0 {
            32
        } else {
            16
        }
    }
    #[inline]
    pub fn cpl(&self) -> u8 {
        self.segs[CS].dpl()
    }
    #[inline]
    pub fn paging(&self) -> bool {
        self.cr0 & CR0_PG != 0
    }

    /// Linear address of `off` relative to segment register index `seg`.
    #[inline]
    pub fn lin(&self, seg: usize, off: u64) -> u64 {
        let mut a = off;
        if !self.long_mode() || seg == FS || seg == GS {
            a = a.wrapping_add(self.segs[seg].base);
        }
        if !self.long_mode() {
            a &= 0xFFFF_FFFF;
        }
        a
    }

    // ---- register access ----------------------------------------------------------------

    /// Read register `idx` (0-15) at `size` (8, 16, 32, 64).
    #[inline]
    pub fn reg(&self, idx: usize, size: u32) -> u64 {
        match size {
            8 => self.regs[idx] & 0xFF,
            16 => self.regs[idx] & 0xFFFF,
            32 => self.regs[idx] & 0xFFFF_FFFF,
            _ => self.regs[idx],
        }
    }

    /// Read the 8-bit register named by a ModRM reg/rm field (`n` < 8; n in 4..7
    /// is AH/CH/DH/BH when `rex` is false).
    #[inline]
    pub fn reg8(&self, n: u8, rex: bool) -> u64 {
        if n >= 4 && !rex {
            (self.regs[(n & 3) as usize] >> 8) & 0xFF
        } else {
            self.regs[n as usize] & 0xFF
        }
    }

    #[inline]
    pub fn set_reg(&mut self, idx: usize, size: u32, v: u64) {
        match size {
            8 => self.regs[idx] = (self.regs[idx] & !0xFF) | (v & 0xFF),
            16 => self.regs[idx] = (self.regs[idx] & !0xFFFF) | (v & 0xFFFF),
            32 => self.regs[idx] = v & 0xFFFF_FFFF,
            _ => self.regs[idx] = v,
        }
    }

    #[inline]
    pub fn set_reg8(&mut self, n: u8, rex: bool, v: u64) {
        let idx = (n & 7) as usize;
        if n >= 4 && !rex {
            self.regs[idx] = (self.regs[idx] & !0xFF00) | ((v & 0xFF) << 8);
        } else {
            self.regs[idx] = (self.regs[idx] & !0xFF) | (v & 0xFF);
        }
    }

    pub fn reg_name(idx: usize) -> &'static str {
        ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"][idx]
    }

    // ---- flags --------------------------------------------------------------------------

    #[inline]
    fn set_szp(&mut self, res: u64, size: u32) {
        let r = res & size_mask(size);
        self.rflags &= !(SF | ZF | PF);
        if r == 0 {
            self.rflags |= ZF;
        }
        if r & sign_bit(size) != 0 {
            self.rflags |= SF;
        }
        if parity(r as u8) {
            self.rflags |= PF;
        }
    }

    #[inline]
    pub fn add(&mut self, a: u64, b: u64, cin: bool, size: u32) -> u64 {
        let mask = size_mask(size);
        let av = a & mask;
        let bv = b & mask;
        let total = av + bv + cin as u64;
        let res = total & mask;
        self.rflags &= !(CF | PF | AF | ZF | SF | OF);
        if total > mask {
            self.rflags |= CF;
        }
        if (av ^ bv ^ total) & 0x10 != 0 {
            self.rflags |= AF;
        }
        if ((av ^ res) & (bv ^ res)) & sign_bit(size) != 0 {
            self.rflags |= OF;
        }
        if res == 0 {
            self.rflags |= ZF;
        }
        if res & sign_bit(size) != 0 {
            self.rflags |= SF;
        }
        if parity(res as u8) {
            self.rflags |= PF;
        }
        res
    }

    #[inline]
    pub fn sub(&mut self, a: u64, b: u64, bin: bool, size: u32) -> u64 {
        let mask = size_mask(size);
        let av = a & mask;
        let bv = b & mask;
        let total = av.wrapping_sub(bv).wrapping_sub(bin as u64);
        let res = total & mask;
        self.rflags &= !(CF | PF | AF | ZF | SF | OF);
        if av < bv || (bin && av == bv) {
            self.rflags |= CF;
        }
        if (av ^ bv ^ total) & 0x10 != 0 {
            self.rflags |= AF;
        }
        if ((av ^ bv) & (av ^ res)) & sign_bit(size) != 0 {
            self.rflags |= OF;
        }
        if res == 0 {
            self.rflags |= ZF;
        }
        if res & sign_bit(size) != 0 {
            self.rflags |= SF;
        }
        if parity(res as u8) {
            self.rflags |= PF;
        }
        res
    }

    #[inline]
    pub fn logic(&mut self, res: u64, size: u32) -> u64 {
        self.rflags &= !(CF | PF | AF | ZF | SF | OF);
        self.set_szp(res, size);
        res & size_mask(size)
    }

    #[inline]
    pub fn set_zf(&mut self, on: bool) {
        if on {
            self.rflags |= ZF;
        } else {
            self.rflags &= !ZF;
        }
    }

    #[inline]
    pub fn set_cf(&mut self, on: bool) {
        if on {
            self.rflags |= CF;
        } else {
            self.rflags &= !CF;
        }
    }

    pub fn condition(&self, cc: u8) -> bool {
        let f = self.rflags;
        match cc >> 1 {
            0 => f & OF != 0,
            1 => f & CF != 0,
            2 => f & ZF != 0,
            3 => f & (CF | ZF) != 0,
            4 => f & SF != 0,
            5 => f & PF != 0,
            6 => (f & SF != 0) != (f & OF != 0),
            _ => (f & ZF != 0) || (f & SF != 0) != (f & OF != 0),
        } != (cc & 1 != 0)
    }

    // ---- TLB and paging -----------------------------------------------------------------

    pub fn flush_tlb(&mut self) {
        for e in self.tlb.iter_mut() {
            e.tag = 0;
        }
        self.code_ptr = std::ptr::null_mut();
    }

    pub fn invlpg(&mut self, lin: u64) {
        let idx = ((lin >> 12) as usize) & (TLB_SIZE - 1);
        self.tlb[idx].tag = 0;
        self.code_ptr = std::ptr::null_mut();
        self.env.flush_all_tlbs();
    }

    /// Make this CPU's TLB consistent with the rest of the machine.
    #[inline]
    fn sync_tlb(&mut self) {
        let g = self.env.tlb_generation();
        if g != self.tlb_gen {
            self.tlb_gen = g;
            self.flush_tlb();
        }
    }

    fn page_fault(&mut self, lin: u64, code: u64) -> Res<(*mut u8, bool)> {
        self.cr2 = lin;
        Err(pf(code))
    }

    /// Full page walk for `lin`; fills the TLB and returns the host page
    /// pointer (`None` for I/O or unmapped pages).
    fn xlate(&mut self, lin: u64, write: bool, fetch: bool) -> Res<Option<*mut u8>> {
        let user = self.cpl() == 3;
        let mut err = 0;
        if write {
            err |= 2;
        }
        if user {
            err |= 4;
        }
        if fetch {
            err |= 0x10;
        }
        if self.cr0 & CR0_PG == 0 {
            let phys = if self.long_mode() { lin } else { lin & 0xFFFF_FFFF };
            let perm = P_W | P_U | P_X;
            return Ok(self.fill_tlb(lin, phys, 0, 0, 0, perm));
        }
        let pae = self.cr4 & CR4_PAE != 0;
        let nxe = self.efer & EFER_NXE != 0;
        let wp = self.cr0 & CR0_WP != 0;
        let (leaf, leaf_addr, shift, esize): (u64, u64, u32, u32);
        if !pae {
            if self.long_mode() {
                return Err(gp(0));
            }
            // 32-bit non-PAE: two levels of 32-bit entries.
            let cr3 = self.cr3 & 0xFFFF_F000;
            let pde_addr = cr3 | ((lin >> 22) & 0x3FF) << 2;
            let pde = self.phys_read(pde_addr, 4)?;
            if pde & 1 == 0 {
                return self.page_fault(lin, err);
            }
            if self.cr4 & CR4_PSE != 0 && pde & 0x80 != 0 {
                leaf = pde;
                leaf_addr = pde_addr;
                shift = 22;
            } else {
                let pte_addr = (pde & 0xFFFF_F000) | ((lin >> 12) & 0x3FF) << 2;
                let pte = self.phys_read(pte_addr, 4)?;
                if pte & 1 == 0 {
                    return self.page_fault(lin, err);
                }
                leaf = pte;
                leaf_addr = pte_addr;
                shift = 12;
            }
            esize = 4;
        } else {
            // 3-level (PAE) or 4-level (IA-32e) paging.
            let levels: u32 = if self.ia32e() { 4 } else { 3 };
            let mut table = self.cr3 & ADDR_MASK;
            leaf = 0;
            leaf_addr = 0;
            shift = 12;
            esize = 8;
            for level in 0..levels {
                let s = 12 + 9 * (levels - 1 - level);
                let addr = table | ((lin >> s) & 0x1FF) << 3;
                let pte = self.phys_read(addr, 8)?;
                if pte & 1 == 0 {
                    return self.page_fault(lin, err);
                }
                if !nxe && pte >> 63 != 0 {
                    return self.page_fault(lin, err | 8);
                }
                if level == levels - 1 {
                    leaf = pte;
                    leaf_addr = addr;
                    break;
                }
                if pte & 0x80 != 0 {
                    if level == levels - 2 {
                        leaf = pte;
                        leaf_addr = addr;
                        shift = 21;
                        break;
                    } else if level == levels - 3 && self.cr4 & CR4_PDPE1GB != 0 {
                        leaf = pte;
                        leaf_addr = addr;
                        shift = 30;
                        break;
                    } else {
                        return self.page_fault(lin, err | 8);
                    }
                }
                table = pte & ADDR_MASK;
            }
        }
        let rw = leaf & 2 != 0;
        let us = leaf & 4 != 0;
        let nx = nxe && leaf >> 63 != 0;
        let wf = !rw && (user || !us || wp);
        let uf = user && !us;
        let xf = fetch && nx;
        if wf || uf || xf {
            return self.page_fault(lin, err | if wf { 2 } else { 0 });
        }
        let updated = leaf | 0x20 | if write { 0x40 } else { 0 };
        if updated != leaf {
            self.phys_write(leaf_addr, updated, esize);
        }
        let page_mask = if shift == 30 {
            !0x3FFF_FFFFu64
        } else if shift == 21 {
            !0x1F_FFFFu64
        } else {
            !0xFFFu64
        };
        let phys_page = leaf & page_mask & ADDR_MASK;
        let can_write = rw || (!user && !us && !wp);
        let perm = P_W * can_write as u8 | P_U * us as u8 | P_X * (!nx) as u8;
        Ok(self.fill_tlb(lin, phys_page, leaf_addr, updated, updated, perm))
    }

    /// Looks up the RAM page for `phys_page` and installs a TLB entry.
    fn fill_tlb(&mut self, lin: u64, phys_page: u64, pte_addr: u64, pte: u64, leaf: u64, perm: u8) -> Option<*mut u8> {
        let vpn = lin >> 12;
        let idx = (vpn as usize) & (TLB_SIZE - 1);
        let (ptr, is_ram) = match self.env.mem().area_ptr(phys_page) {
            Some((base, start, _)) => {
                // SAFETY: the page is inside the area's buffer, which never moves.
                let p = unsafe { base.add((phys_page - start) as usize) };
                (p, true)
            }
            None => (std::ptr::null_mut(), false),
        };
        let global = pte & 0x100 != 0 && self.cr4 & CR4_PGE != 0 && pte_addr != 0;
        self.tlb[idx] = TlbEntry {
            tag: vpn | TLB_VALID | if global { TLB_GLOBAL } else { 0 },
            ptr,
            gpa: phys_page,
            perm: perm | if is_ram { P_RAM } else { 0 },
            pte: pte_addr,
            leaf,
            leaf_size: 0,
        };
        if is_ram {
            Some(ptr)
        } else {
            None
        }
    }

    /// Translate `lin`: returns the host page pointer, or `None` for an I/O page.
    #[inline(always)]
    fn page(&mut self, lin: u64, write: bool, fetch: bool) -> Res<Option<*mut u8>> {
        let vpn = lin >> 12;
        let idx = (vpn as usize) & (TLB_SIZE - 1);
        let e = self.tlb[idx];
        if e.tag & !TLB_GLOBAL == vpn | TLB_VALID {
            let mut need = 0;
            if write {
                need |= P_W;
            }
            if fetch {
                need |= P_X;
            }
            if self.segs[CS].attr & 0x60 == 0x60 {
                need |= P_U;
            }
            if e.perm & need == need {
                return Ok(if e.perm & P_RAM != 0 { Some(e.ptr) } else { None });
            }
        }
        self.xlate(lin, write, fetch)
    }

    /// Guest-physical address of the I/O page holding `lin` (after `page()` said I/O).
    #[inline]
    fn io_addr(&self, lin: u64) -> u64 {
        let idx = ((lin >> 12) as usize) & (TLB_SIZE - 1);
        self.tlb[idx].gpa | lin & 0xFFF
    }

    // ---- memory access ------------------------------------------------------------------

    /// Physical read used by the page walker (page tables must live in RAM).
    fn phys_read(&self, addr: u64, size: u32) -> Res<u64> {
        if !self.env.mem().is_ram(addr, size as u64) {
            return Err(gp(0));
        }
        Ok(match size {
            4 => self.env.mem().read_u32(addr) as u64,
            _ => self.env.mem().read_u64(addr),
        })
    }

    fn phys_write(&self, addr: u64, v: u64, size: u32) {
        match size {
            4 => self.env.mem().write_u32(addr, v as u32),
            _ => self.env.mem().write_u64(addr, v),
        }
    }

    /// Read `size` (1, 2, 4 or 8) bytes at linear address `lin`.
    #[inline]
    pub fn read_lin(&mut self, lin: u64, size: u32) -> Res<u64> {
        if self.long_mode() && !canonical(lin) {
            return Err(gp(0));
        }
        let off = (lin & 0xFFF) as usize;
        if off + size as usize <= 4096 {
            if let Some(ptr) = self.page(lin, false, false)? {
                // SAFETY: `ptr` points to the 4 KiB page holding `lin`; the
                // access was checked to stay inside the page.
                let p = unsafe { ptr.add(off) };
                return Ok(unsafe {
                    match size {
                        1 => *p as u64,
                        2 => (p as *const u16).read_unaligned() as u64,
                        4 => (p as *const u32).read_unaligned() as u64,
                        _ => (p as *const u64).read_unaligned(),
                    }
                });
            }
            let gpa = self.io_addr(lin);
            return self.mmio_read(gpa, size);
        }
        // Crosses a page boundary: byte by byte.
        let mut v = 0u64;
        for i in 0..size {
            v |= self.read_lin(lin.wrapping_add(i as u64), 1)? << (8 * i);
        }
        Ok(v)
    }

    /// Write `size` (1, 2, 4 or 8) bytes at linear address `lin`.
    #[inline]
    pub fn write_lin(&mut self, lin: u64, size: u32, v: u64) -> Res<()> {
        if self.long_mode() && !canonical(lin) {
            return Err(gp(0));
        }
        let off = (lin & 0xFFF) as usize;
        if off + size as usize <= 4096 {
            if let Some(ptr) = self.page(lin, true, false)? {
                // SAFETY: see read_lin.
                let p = unsafe { ptr.add(off) };
                unsafe {
                    match size {
                        1 => *p = v as u8,
                        2 => (p as *mut u16).write_unaligned(v as u16),
                        4 => (p as *mut u32).write_unaligned(v as u32),
                        _ => (p as *mut u64).write_unaligned(v),
                    }
                }
                return Ok(());
            }
            let gpa = self.io_addr(lin);
            return self.mmio_write(gpa, size, v);
        }
        for i in 0..size {
            self.write_lin(lin.wrapping_add(i as u64), 1, v >> (8 * i))?;
        }
        Ok(())
    }

    fn mmio_read(&mut self, gpa: u64, size: u32) -> Res<u64> {
        self.int_hint = true;
        match self.env.mmio_space().find(gpa) {
            Some((crate::bus::Target::Lapic, off)) => self.apic_read(off, size),
            Some((t, off)) => Ok(self.env.mmio_read(t, off, size)),
            None => Ok(size_mask(size)),
        }
    }

    fn mmio_write(&mut self, gpa: u64, size: u32, v: u64) -> Res<()> {
        self.int_hint = true;
        match self.env.mmio_space().find(gpa) {
            Some((crate::bus::Target::Lapic, off)) => self.apic_write(off, v, size),
            Some((t, off)) => {
                self.env.mmio_write(t, off, v, size);
                Ok(())
            }
            None => Ok(()),
        }
    }

    fn apic_read(&mut self, off: u64, size: u32) -> Res<u64> {
        if size != 4 || off & 3 != 0 || off >= 0x400 {
            return Err(gp(0));
        }
        let now = self.env.now_ns();
        Ok(self.apic.read(off as u32, now) as u64)
    }

    fn apic_write(&mut self, off: u64, v: u64, size: u32) -> Res<()> {
        if size != 4 || off & 3 != 0 || off >= 0x400 {
            return Err(gp(0));
        }
        let now = self.env.now_ns();
        match self.apic.write(off as u32, v as u32, now) {
            ApicEffect::Eoi(vec) => {
                self.env.eoi(vec);
                self.int_hint = true;
            }
            ApicEffect::SendIpi { lo, hi } => self.send_ipi(lo, hi)?,
            ApicEffect::None => self.int_hint = true,
        }
        Ok(())
    }

    /// Port I/O read (size 1, 2 or 4).
    pub fn pio_read(&mut self, port: u64, size: u32) -> Res<u64> {
        if port + size as u64 > 0x1_0000 {
            return Err(gp(0));
        }
        self.int_hint = true;
        match self.env.pio_space().find(port) {
            Some((t, off)) => Ok(self.env.pio_read(t, off, size) as u64),
            None => Ok(size_mask(size)),
        }
    }

    pub fn pio_write(&mut self, port: u64, size: u32, v: u64) -> Res<()> {
        if port + size as u64 > 0x1_0000 {
            return Err(gp(0));
        }
        self.int_hint = true;
        if let Some((t, off)) = self.env.pio_space().find(port) {
            self.env.pio_write(t, off, v as u32, size);
        }
        Ok(())
    }

    // ---- interrupts ---------------------------------------------------------------------

    fn send_ipi(&mut self, lo: u32, hi: u32) -> Res<()> {
        let shorthand = (lo >> 18) & 3;
        let dm = ((lo >> 8) & 7) as u8;
        let dest_mode_logical = lo & (1 << 11) != 0;
        let level = lo & (1 << 15) != 0;
        let vector = lo as u8;
        let mut to_self = shorthand == 1 || shorthand == 2;
        if shorthand == 0 {
            let dest = hi >> 24;
            to_self = if dest_mode_logical {
                // Flat logical model.
                (self.apic.ldr >> 24) & dest != 0 && self.apic.dfr >> 28 == 0xF
            } else {
                dest & 0xF == self.apic.id as u32 & 0xF
            };
        }
        if to_self {
            match dm {
                DM_FIXED | DM_LOWEST => self.apic.receive_fixed(vector, level),
                DM_NMI => self.nmi_pending = true,
                DM_INIT | DM_STARTUP => {}
                _ => {}
            }
        }
        let mut lo2 = lo;
        if shorthand == 0 && to_self && self.env.ncpu() == 1 {
            lo2 = lo; // nothing to send
            return Ok(());
        }
        self.env.send_ipi(self.id, lo2, hi);
        self.int_hint = true;
        Ok(())
    }

    /// Advances timers and drains deliveries queued for this CPU.
    fn poll(&mut self) {
        let now = self.env.now_ns();
        self.now_ns = now;
        self.sync_tlb();
        self.apic.tick(now);
        self.env.poll_interrupts(self.id);
        let e = self.env.irqs().epoch();
        if e != self.irq_epoch {
            self.irq_epoch = e;
            self.int_hint = true;
        }
        let inbox = self.env.inbox(self.id);
        let ib = inbox.epoch();
        if ib != self.inbox_epoch {
            self.inbox_epoch = ib;
            self.int_hint = true;
            inbox.drain(&mut self.inbox_buf);
            for &(v, m) in &self.inbox_buf {
                match m & 0xF {
                    DM_FIXED | DM_LOWEST => self.apic.receive_fixed(v, m & 0x80 != 0),
                    DM_NMI => self.nmi_pending = true,
                    DM_INIT => {
                        if self.id != 0 {
                            self.apic.wait_for_sipi = true;
                        }
                    }
                    DM_STARTUP => {
                        if self.id != 0 {
                            self.reset((v as u64) << 12);
                            self.apic.wait_for_sipi = false;
                        }
                    }
                    _ => {}
                }
            }
            self.inbox_buf.clear();
        }
        if let Some(r) = self.env.exit_request() {
            if self.exit.is_none() {
                self.exit = Some(r);
            }
        }
    }

    /// Takes one pending interrupt if it may be delivered now. Returns true
    /// when an interrupt was injected.
    fn check_events(&mut self) -> Res<bool> {
        self.int_hint = false;
        self.poll();
        if self.exit.is_some() {
            return Ok(false);
        }
        if !self.nmi_blocked {
            if self.apic.nmi_latched {
                self.apic.nmi_latched = false;
                self.nmi_pending = true;
            }
            if self.env.inbox(self.id).take_nmi() {
                self.nmi_pending = true;
            }
        }
        if self.nmi_pending && !self.nmi_blocked {
            self.nmi_pending = false;
            self.inject(NMI, IntKind::Hardware)?;
            return Ok(true);
        }
        if self.rflags & IF != 0 && !self.inhibit {
            if let Some(v) = self.apic.next_interrupt() {
                self.inject(v, IntKind::Hardware)?;
                return Ok(true);
            }
            let ext = self.env.pic_bypasses_apic() || !self.apic.hw_enabled() || self.apic.lint0_is_extint();
            if ext {
                if let Some(v) = self.env.pic_ack() {
                    self.inject(v, IntKind::Hardware)?;
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// Sleeps while the guest is halted until an interrupt can be delivered.
    fn halted(&mut self) {
        loop {
            self.int_hint = true;
            match self.check_events() {
                Ok(true) => {
                    self.halted = false;
                    return;
                }
                Ok(false) => {}
                Err(e) => {
                    self.halted = false;
                    self.fault(e);
                    return;
                }
            }
            if self.exit.is_some() || self.apic.wait_for_sipi {
                self.halted = false;
                return;
            }
            let mut timeout = self.env.next_timer_deadline().saturating_sub(self.env.now_ns());
            if self.apic.timer_armed {
                timeout = timeout.min(self.apic.deadline_ns.saturating_sub(self.now_ns));
            }
            let timeout = timeout.clamp(20_000, 20_000_000);
            self.env.halt_wait(self.id, timeout);
        }
    }

    fn wait_for_sipi(&mut self) {
        let epoch = self.env.inbox(self.id).epoch();
        self.env.halt_wait(self.id, 50_000_000);
        let _ = epoch;
        self.poll();
    }

    /// Delivers an exception (handling double and triple faults).
    pub fn fault(&mut self, e: Exc) {
        if !matches!(e.vec, DB | BP | OF_EXC) {
            self.rip = self.instr_start;
        }
        let mut cur = e;
        loop {
            if self.fault_depth >= 2 || (self.fault_depth == 1 && cur.vec == DF_EXC) {
                // Triple fault: the CPU resets itself.
                self.exit = Some(ExitReason::Reset);
                return;
            }
            let exc = if self.fault_depth == 1 { Exc::new(DF_EXC, cur.vec as u64 & 0xFFFF) } else { cur };
            self.fault_depth += 1;
            match self.inject(exc, IntKind::Exception) {
                Ok(()) => {
                    self.fault_depth = 0;
                    return;
                }
                Err(e2) => {
                    self.rip = self.instr_start;
                    cur = e2;
                }
            }
        }
    }

    // ---- main loop ----------------------------------------------------------------------

    /// Runs guest code until the CPU halts, the machine stops or resets.
    pub fn run(&mut self) -> ExitReason {
        if self.exit.is_none() {
            self.exit = None;
        }
        let mut countdown: u32 = 0;
        loop {
            if let Some(r) = self.exit {
                return r;
            }
            if self.apic.wait_for_sipi {
                self.wait_for_sipi();
                continue;
            }
            if self.halted {
                self.halted();
                continue;
            }
            if self.int_hint {
                if let Err(e) = self.check_events() {
                    self.fault(e);
                    continue;
                }
                if self.exit.is_some() || self.apic.wait_for_sipi {
                    continue;
                }
            }
            let inhibit = self.inhibit;
            self.inhibit = false;
            match self.step() {
                Ok(()) => {}
                Err(e) => {
                    if self.halted {
                        // `hlt` reported through the error channel: clear the flag.
                        self.halted = false;
                        // fallthrough: faults still take precedence
                    }
                    self.fault(e);
                }
            }
            self.inhibit = inhibit;
            self.instrs += 1;
            if self.trace {
                self.trace_insn();
            }
            countdown -= 1;
            if countdown == 0 {
                countdown = 2048;
                self.int_hint = true;
            }
        }
    }

    #[inline]
    fn step(&mut self) -> Res<()> {
        self.instr_start = self.rip;
        let d = self.decode()?;
        self.execute(d)
    }

    fn trace_insn(&mut self) {
        if self.trace {
            let cs = self.segs[CS];
            eprintln!(
                "{:04x}:{:016x} rip={:016x} rax={:016x} rbx={:016x} rcx={:016x} rdx={:016x} rsi={:016x} rdi={:016x} rsp={:016x} rbp={:016x} fl={:016x} cr0={:x} cr3={:x} cr4={:x}",
                cs.sel, self.instr_start, self.rip, self.regs[RAX], self.regs[RBX], self.regs[RCX], self.regs[RDX], self.regs[RSI], self.regs[RDI], self.regs[RSP], self.regs[RBP], self.rflags, self.cr0, self.cr3, self.cr4
            );
        }
    }
}
