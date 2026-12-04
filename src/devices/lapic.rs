//! Local APIC (xAPIC, memory mapped at 0xfee00000) used by the interpreter back end.
//!
//! One instance belongs to every virtual CPU. Deliveries that come from other
//! CPUs or from the I/O APIC travel through an [`ApicInbox`], a small queue that
//! the owner drains between instructions.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Condvar, Mutex};

pub const APIC_BASE_DEFAULT: u64 = 0xFEE0_0000;

// Register offsets
pub const APIC_ID: u32 = 0x020;
pub const APIC_VERSION: u32 = 0x030;
pub const APIC_TPR: u32 = 0x080;
pub const APIC_PPR: u32 = 0x0A0;
pub const APIC_EOI: u32 = 0x0B0;
pub const APIC_LDR: u32 = 0x0D0;
pub const APIC_DFR: u32 = 0x0E0;
pub const APIC_ISR: u32 = 0x100;
pub const APIC_TMR: u32 = 0x180;
pub const APIC_IRR: u32 = 0x200;
pub const APIC_ESR: u32 = 0x2C0;
pub const APIC_ICR_LOW: u32 = 0x300;
pub const APIC_ICR_HIGH: u32 = 0x310;
pub const APIC_LVT_TIMER: u32 = 0x320;
pub const APIC_LVT_THERMAL: u32 = 0x330;
pub const APIC_LVT_PERF: u32 = 0x340;
pub const APIC_LVT_LINT0: u32 = 0x350;
pub const APIC_LVT_LINT1: u32 = 0x360;
pub const APIC_LVT_ERROR: u32 = 0x370;
pub const APIC_INIT_COUNT: u32 = 0x380;
pub const APIC_CUR_COUNT: u32 = 0x390;
pub const APIC_DIVIDE: u32 = 0x3E0;
pub const APIC_SVR: u32 = 0x0F0;

// Delivery modes
pub const DM_FIXED: u8 = 0;
pub const DM_LOWEST: u8 = 1;
pub const DM_SMI: u8 = 2;
pub const DM_NMI: u8 = 4;
pub const DM_INIT: u8 = 5;
pub const DM_STARTUP: u8 = 6;
pub const DM_EXTINT: u8 = 7;

// LVT indices
pub const LVT_TIMER: usize = 0;
pub const LVT_THERMAL: usize = 1;
pub const LVT_PERF: usize = 2;
pub const LVT_LINT0: usize = 3;
pub const LVT_LINT1: usize = 4;
pub const LVT_ERROR: usize = 5;

fn lvt_index(off: u32) -> usize {
    match off {
        APIC_LVT_TIMER => LVT_TIMER,
        APIC_LVT_THERMAL => LVT_THERMAL,
        APIC_LVT_PERF => LVT_PERF,
        APIC_LVT_LINT0 => LVT_LINT0,
        APIC_LVT_LINT1 => LVT_LINT1,
        _ => LVT_ERROR,
    }
}

/// Effects of a register write that the CPU has to act on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApicEffect {
    None,
    /// End of interrupt for `vector`: forward it to the I/O APIC.
    Eoi(u8),
    /// An inter-processor interrupt was requested.
    SendIpi { lo: u32, hi: u32 },
}

/// Queue of interrupt deliveries addressed to one local APIC.
#[derive(Default)]
pub struct ApicInbox {
    queue: Mutex<VecDeque<(u8, u8)>>,
    nmi: AtomicBool,
    epoch: AtomicU32,
    wake: Mutex<u64>,
    cvar: Condvar,
}

impl ApicInbox {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn deliver(&self, vector: u8, mode: u8) {
        if let Ok(mut q) = self.queue.lock() {
            q.push_back((vector, mode));
        }
        self.notify();
    }

    pub fn deliver_nmi(&self) {
        self.nmi.store(true, Ordering::Release);
        self.notify();
    }

    fn notify(&self) {
        self.epoch.fetch_add(1, Ordering::Release);
        if let Ok(g) = self.wake.lock() {
            self.cvar.notify_all();
            drop(g);
        }
    }

    pub fn epoch(&self) -> u32 {
        self.epoch.load(Ordering::Acquire)
    }

    pub fn take_nmi(&self) -> bool {
        self.nmi.swap(false, Ordering::AcqRel)
    }

    /// Drains the queue into `out`.
    pub fn drain(&self, out: &mut Vec<(u8, u8)>) {
        if let Ok(mut q) = self.queue.lock() {
            out.extend(q.drain(..));
        }
    }

    /// Blocks until something is delivered or `timeout_ns` passes.
    pub fn wait(&self, last_epoch: u32, timeout_ns: u64) {
        let guard = match self.wake.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        if self.epoch() != last_epoch {
            return;
        }
        let _ = self.cvar.wait_timeout(guard, std::time::Duration::from_nanos(timeout_ns.min(200_000_000)));
    }
}

/// The local APIC of one virtual CPU.
pub struct Lapic {
    pub id: u8,
    /// MSR 0x1b: base address, BSP flag (bit 8), global enable (bit 11).
    pub base_msr: u64,
    pub tpr: u32,
    pub ldr: u32,
    pub dfr: u32,
    pub svr: u32,
    pub irr: [u32; 8],
    pub isr: [u32; 8],
    pub tmr: [u32; 8],
    /// Timer, thermal, performance counter, LINT0, LINT1, error.
    pub lvt: [u32; 6],
    pub icr_hi: u32,
    pub divide: u32,
    pub init_count: u32,
    /// Time (in virtual nanoseconds) at which the timer fires next.
    pub deadline_ns: u64,
    /// Period of the timer in virtual nanoseconds (0 = one-shot).
    pub period_ns: u64,
    pub timer_armed: bool,
    /// A local source (timer, LINT1) raised an NMI that was not taken yet.
    pub nmi_latched: bool,
    /// Application processor waiting for a startup IPI.
    pub wait_for_sipi: bool,
    /// Page (vector << 12) the next startup IPI will jump to.
    pub sipi_page: u32,
}

impl Lapic {
    pub fn new(id: u8, bsp: bool) -> Lapic {
        Lapic {
            id,
            base_msr: APIC_BASE_DEFAULT | if bsp { 1 << 8 } else { 0 } | 1 << 11,
            tpr: 0,
            ldr: 0,
            dfr: 0xFFFF_FFFF,
            svr: 0x2FF,
            irr: [0; 8],
            isr: [0; 8],
            tmr: [0; 8],
            lvt: [0x1_0000; 6],
            icr_hi: 0,
            divide: 0,
            init_count: 0,
            deadline_ns: 0,
            period_ns: 0,
            timer_armed: false,
            nmi_latched: false,
            wait_for_sipi: !bsp,
            sipi_page: 0,
        }
    }

    /// Hardware enable bit of the APIC base MSR.
    #[inline]
    pub fn hw_enabled(&self) -> bool {
        self.base_msr & (1 << 11) != 0
    }

    /// Software enable bit (SVR.8).
    #[inline]
    pub fn sw_enabled(&self) -> bool {
        self.svr & (1 << 8) != 0
    }

    #[inline]
    pub fn enabled(&self) -> bool {
        self.hw_enabled() && self.sw_enabled()
    }

    /// MMIO base address from the base MSR.
    pub fn mmio_base(&self) -> u64 {
        self.base_msr & 0xFFFF_F000
    }

    #[inline]
    fn lvt_mode(&self, idx: usize) -> (u8, bool) {
        let e = self.lvt[idx];
        (((e >> 8) & 7) as u8, e & (1 << 16) != 0)
    }

    /// True when LINT0 is programmed as the ExtINT input for the 8259A.
    pub fn lint0_is_extint(&self) -> bool {
        let (mode, masked) = self.lvt_mode(LVT_LINT0);
        mode == DM_EXTINT && !masked
    }

    /// A local source raises the interrupt described by LVT entry `idx`.
    fn lvt_raise(&mut self, idx: usize) {
        let (mode, masked) = self.lvt_mode(idx);
        if masked || !self.enabled() {
            return;
        }
        match mode {
            DM_FIXED => {
                let v = (self.lvt[idx] & 0xFF) as u8;
                self.irr[(v >> 5) as usize] |= 1 << (v & 31);
            }
            DM_NMI => self.nmi_latched = true,
            _ => {}
        }
    }

    /// Advances the timer to virtual time `now_ns`.
    pub fn tick(&mut self, now_ns: u64) {
        if !self.timer_armed || now_ns < self.deadline_ns {
            return;
        }
        self.lvt_raise(LVT_TIMER);
        if self.period_ns != 0 {
            // Periodic: schedule the following periods, coalescing lost ones.
            while self.deadline_ns <= now_ns {
                self.deadline_ns += self.period_ns;
            }
        } else {
            self.timer_armed = false;
        }
    }

    fn highest(regs: &[u32; 8]) -> Option<u8> {
        for i in (0..8).rev() {
            if regs[i] != 0 {
                return Some((i * 32 + 31 - regs[i].leading_zeros() as usize) as u8);
            }
        }
        None
    }

    pub fn ppr(&self) -> u32 {
        let isrv = highest(&self.isr).unwrap_or(0) & 0xF0;
        let tpr = self.tpr & 0xF0;
        isrv.max(tpr)
    }

    /// Takes the highest vector pending in IRR that passes the priority gate.
    pub fn next_interrupt(&mut self) -> Option<u8> {
        if !self.enabled() {
            return None;
        }
        let v = highest(&self.irr)?;
        if (v >> 4) <= (self.ppr() >> 4) || v < 16 {
            return None;
        }
        self.irr[(v >> 5) as usize] &= !(1 << (v & 31));
        self.isr[(v >> 5) as usize] |= 1 << (v & 31);
        Some(v)
    }

    /// Delivers a fixed or lowest-priority interrupt into IRR.
    pub fn receive_fixed(&mut self, vector: u8, level: bool) {
        if vector < 16 || !self.enabled() {
            return;
        }
        let i = (vector >> 5) as usize;
        let bit = 1 << (vector & 31);
        self.irr[i] |= bit;
        if level {
            self.tmr[i] |= bit;
        } else {
            self.tmr[i] &= !bit;
        }
    }

    /// The interrupt currently in service finished; returns the vector when the
    /// IOI has to be broadcast for a level-triggered interrupt.
    pub fn eoi(&mut self) -> Option<u8> {
        let v = highest(&self.isr)?;
        let i = (v >> 5) as usize;
        self.isr[i] &= !(1 << (v & 31));
        if self.tmr[i] & (1 << (v & 31)) != 0 {
            Some(v)
        } else {
            None
        }
    }

    fn ticks_to_ns(&self, ticks: u64) -> u64 {
        let d = (self.divide & 7) as u32;
        if d >= 4 {
            ticks << (d - 4)
        } else {
            (ticks >> (4 - d)).max(1)
        }
    }

    fn ns_to_ticks(&self, ns: u64) -> u64 {
        let d = (self.divide & 7) as u32;
        if d >= 4 {
            ns >> (d - 4)
        } else {
            ns << (4 - d)
        }
    }

    fn arm_timer(&mut self, now_ns: u64) {
        if self.init_count == 0 {
            self.timer_armed = false;
            return;
        }
        let dur = self.ticks_to_ns(self.init_count as u64).max(1);
        self.period_ns = if self.lvt[LVT_TIMER] & (1 << 17) != 0 { dur } else { 0 };
        self.deadline_ns = now_ns + dur;
        self.timer_armed = true;
    }

    /// Current count of the timer at virtual time `now_ns`.
    pub fn current_count(&self, now_ns: u64) -> u32 {
        if !self.timer_armed {
            return 0;
        }
        let left = self.deadline_ns.saturating_sub(now_ns);
        self.ns_to_ticks(left).min(self.init_count as u64) as u32
    }

    /// Reads a register.
    pub fn read(&mut self, off: u32, now_ns: u64) -> u32 {
        if !self.hw_enabled() {
            return 0;
        }
        match off {
            APIC_ID => (self.id as u32) << 24,
            APIC_VERSION => 0x0005_0014,
            APIC_TPR => self.tpr & 0xFF,
            APIC_PPR => self.ppr(),
            APIC_LDR => self.ldr,
            APIC_DFR => self.dfr,
            APIC_SVR => self.svr,
            APIC_ESR => 0,
            APIC_ICR_LOW => 0,
            APIC_ICR_HIGH => self.icr_hi,
            APIC_LVT_TIMER | APIC_LVT_THERMAL | APIC_LVT_PERF | APIC_LVT_LINT0 | APIC_LVT_LINT1 | APIC_LVT_ERROR => {
                self.lvt[lvt_index(off)]
            }
            APIC_INIT_COUNT => self.init_count,
            APIC_CUR_COUNT => self.current_count(now_ns),
            APIC_DIVIDE => self.divide,
            APIC_ISR..=APIC_ISR + 0x70 => self.isr[((off - APIC_ISR) >> 4) as usize],
            APIC_TMR..=APIC_TMR + 0x70 => self.tmr[((off - APIC_TMR) >> 4) as usize],
            APIC_IRR..=APIC_IRR + 0x70 => self.irr[((off - APIC_IRR) >> 4) as usize],
            _ => 0,
        }
    }

    /// Writes a register and reports what has to be done outside the APIC.
    pub fn write(&mut self, off: u32, val: u32, now_ns: u64) -> ApicEffect {
        if !self.hw_enabled() {
            return ApicEffect::None;
        }
        match off {
            APIC_ID => self.id = ((val >> 24) & 0xF) as u8,
            APIC_TPR => self.tpr = val & 0xFF,
            APIC_EOI => {
                if let Some(v) = self.eoi() {
                    return ApicEffect::Eoi(v);
                }
            }
            APIC_LDR => self.ldr = val & 0xFF00_0000,
            APIC_DFR => self.dfr = (val & 0xF000_0000) | 0x0FFF_FFFF,
            APIC_SVR => {
                let was = self.sw_enabled();
                self.svr = (val & 0x1FF) | 1 << 9;
                if was && !self.sw_enabled() {
                    self.irr = [0; 8];
                    self.isr = [0; 8];
                    self.timer_armed = false;
                }
            }
            APIC_ICR_LOW => return ApicEffect::SendIpi { lo: val, hi: self.icr_hi },
            APIC_ICR_HIGH => self.icr_hi = val,
            APIC_LVT_TIMER => self.lvt[LVT_TIMER] = val & 0x0007_00FF,
            APIC_LVT_THERMAL | APIC_LVT_PERF | APIC_LVT_ERROR => {
                self.lvt[lvt_index(off)] = val & 0x0001_07FF;
            }
            APIC_LVT_LINT0 | APIC_LVT_LINT1 => {
                self.lvt[lvt_index(off)] = val & 0x0001_AFFF;
            }
            APIC_INIT_COUNT => {
                self.init_count = val;
                self.arm_timer(now_ns);
            }
            APIC_DIVIDE => self.divide = val & 0xF,
            _ => {}
        }
        ApicEffect::None
    }
}
