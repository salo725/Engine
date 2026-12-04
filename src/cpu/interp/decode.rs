//! Instruction decoder: prefixes, opcode maps, ModRM/SIB and immediates.
//!
//! The decoder resolves operand direction, so `a` is always the destination
//! (first operand in Intel syntax), `b` the source and `c` a third operand
//! (CL for the variable double shifts). Immediates travel in `imm`, with `b`
//! left empty. Memory operands become `Loc::Mem` with the linear address in
//! `ea`.

use super::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Loc {
    None,
    /// General purpose register; 0-15 are full registers, 16-19 mean AH/CH/DH/BH.
    Reg(u8),
    /// Memory operand whose linear address is `Decoded::ea`.
    Mem,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(non_camel_case_types)]
pub enum Op {
    Add, Or, Adc, Sbb, And, Sub, Xor, Cmp,
    Test, Mov, Lea, Xchg, Movzx, Movsx, Movsxd,
    Inc, Dec, Not, Neg, Mul, Imul, Imul2, Div, Idiv,
    Rol, Ror, Rcl, Rcr, Shl, Shr, Sar, Shld, Shrd,
    Push, Pop, Pusha, Popa, Pushf, Popf, Sahf, Lahf,
    Jmp, JmpFar, Jcc, Call, CallFar, Ret, RetFar, Loop, Jrcxz, Int, Iret, Into,
    Clc, Stc, Cmc, Cli, Sti, Cld, Std, Hlt, Nop, Ud2, Clts,
    Cmov, Setcc,
    Bt, Bts, Btr, Btc, Bsf, Bsr, Popcnt, Cmpxchg, Cmpxchg8b, Xadd, Bswap, Xlat, Cbw, Cwd,
    Cpuid, Rdtsc, Rdmsr, Wrmsr, Rdpmc,
    Syscall, Sysret, Sysenter, Sysexit,
    MovCr, MovDr, Sgdt, Sidt, Lgdt, Lidt, Lldt, Sldt, Ltr, Str, Verr, Verw, Smsw, Lmsw, Invlpg, Invd, Wbinvd, Lar, Lsl,
    Lss, Lfs, Lgs, Arpl, Bound, MovToSeg, MovFromSeg,
    Enter, Leave,
    Movs, Stos, Lods, Scas, Cmps, Ins, Outs, In, Out,
    Aam, Aad, Daa, Das, Aaa, Aas,
    Clflush, Lfence, Mfence, Sfence, Pause,
    X87, Emms, Fxsave, Fxrstor, Ldmxcsr, Stmxcsr, Fwait,
    Sse, MovNti, Ud1,
}

const ALU_OPS: [Op; 8] = [Op::Add, Op::Or, Op::Adc, Op::Sbb, Op::And, Op::Sub, Op::Xor, Op::Cmp];
const SHIFT_OPS: [Op; 8] = [Op::Rol, Op::Ror, Op::Rcl, Op::Rcr, Op::Shl, Op::Shr, Op::Shl, Op::Sar];

#[derive(Clone, Copy, Debug, Default)]
pub struct Pfx {
    pub opsz: u32,
    pub adsz: u32,
    pub segov: u8,
    pub rep: u8,
    /// 0 none, 1 = 66, 2 = F3, 3 = F2
    pub pp: u8,
    pub rex: u8,
    pub lock: bool,
    pub map: u8,
}

#[derive(Clone, Copy, Debug)]
pub struct Decoded {
    pub op: Op,
    pub a: Loc,
    pub b: Loc,
    pub c: Loc,
    pub imm: u64,
    pub ea: u64,
    pub size: u32,
    /// ModRM reg field for grouped opcodes (condition code, control register, segment...)
    pub sub: u8,
    pub opc: u8,
    pub map: u8,
    pub pp: u8,
    pub rep: u8,
    pub rex: u8,
    pub lock: bool,
}

struct Rm {
    reg: u8,
    rm: u8,
    is_mem: bool,
}

impl Cpu {
    /// Reads the next instruction byte.
    #[inline(always)]
    fn fetch8(&mut self) -> Res<u8> {
        let rip = self.rip;
        if self.code_ptr.is_null() || rip & !0xFFFu64 != self.code_page {
            self.refresh_code()?;
            return self.fetch8();
        }
        // SAFETY: code_ptr points at the page holding rip (see refresh_code).
        let b = unsafe { *self.code_ptr.add((rip & 0xFFF) as usize) };
        self.rip = rip.wrapping_add(1);
        Ok(b)
    }

    fn peek8(&mut self) -> Res<u8> {
        let rip = self.rip;
        if self.code_ptr.is_null() || rip & !0xFFFu64 != self.code_page {
            self.refresh_code()?;
            return self.peek8();
        }
        // SAFETY: see fetch8.
        Ok(unsafe { *self.code_ptr.add((rip & 0xFFF) as usize) })
    }

    fn refresh_code(&mut self) -> Res<()> {
        let rip = self.rip;
        if self.long_mode() && !canonical(rip) {
            return Err(gp(0));
        }
        let lin = if self.long_mode() { rip } else { self.lin(CS, rip & size_mask(self.adsize())) };
        match self.page(lin, false, true)? {
            Some(ptr) => {
                self.code_ptr = ptr;
                self.code_page = lin & !0xFFF;
                Ok(())
            }
            None => {
                // Instruction fetch from an I/O page: report as a page fault.
                self.cr2 = lin;
                Err(pf(0x10))
            }
        }
    }

    fn fetch_imm(&mut self, size: u32) -> Res<u64> {
        let mut v = 0u64;
        for i in 0..size / 8 {
            v |= (self.fetch8()? as u64) << (8 * i);
        }
        Ok(v)
    }

    /// Reads a ModRM byte and computes the effective address (stored in `ea`).
    fn modrm(&mut self, p: &Pfx) -> Res<Rm> {
        let m = self.fetch8()?;
        let mut reg = (m >> 3) & 7;
        let mut rm = m & 7;
        if p.rex & 4 != 0 {
            reg |= 8;
        }
        if p.rex & 1 != 0 {
            rm |= 8;
        }
        let is_mem = m >> 6 != 3;
        if is_mem {
            let mut off = 0u64;
            let mut sseg = DS;
            let mut rip_rel = false;
            if p.adsz == 16 {
                let (o, s) = match m & 7 {
                    0 => (self.regs[RBX].wrapping_add(self.regs[RSI]), DS),
                    1 => (self.regs[RBX].wrapping_add(self.regs[RDI]), DS),
                    2 => (self.regs[RBP].wrapping_add(self.regs[RSI]), SS),
                    3 => (self.regs[RBP].wrapping_add(self.regs[RDI]), SS),
                    4 => (self.regs[RSI], DS),
                    5 => (self.regs[RDI], DS),
                    6 if m >> 6 == 0 => (self.fetch_imm(16)?, DS),
                    6 => (self.regs[RBP], SS),
                    _ => (self.regs[RBX], DS),
                };
                off = o;
                sseg = s;
            } else {
                match m & 7 {
                    4 => {
                        let sib = self.fetch8()?;
                        let scale = (sib >> 6) as u32;
                        let mut index = (sib >> 3) & 7;
                        if p.rex & 2 != 0 {
                            index |= 8;
                        }
                        if index & 7 != 4 {
                            off = self.reg(index as usize, p.adsz) << scale;
                        }
                        if sib & 7 == 5 && m >> 6 == 0 {
                            off = off.wrapping_add(sext(self.fetch_imm(32)?, 32));
                        } else {
                            let mut base = sib & 7;
                            if p.rex & 1 != 0 {
                                base |= 8;
                            }
                            off = off.wrapping_add(self.reg(base as usize, p.adsz));
                            if sib & 7 == 5 {
                                sseg = SS;
                            }
                        }
                    }
                    5 if m >> 6 == 0 => {
                        let d = sext(self.fetch_imm(32)?, 32);
                        if self.long_mode() {
                            // Resolved after the whole instruction has been read.
                            rip_rel = true;
                        }
                        off = d;
                    }
                    _ => {
                        off = self.reg(rm as usize, p.adsz);
                        if m & 7 == 5 {
                            sseg = SS;
                        }
                    }
                }
                match m >> 6 {
                    1 => off = off.wrapping_add(sext(self.fetch8()? as u64, 8)),
                    2 => off = off.wrapping_add(sext(self.fetch_imm(32)?, 32)),
                    _ => {}
                }
            }
            off &= size_mask(p.adsz);
            if rip_rel {
                self.ea_rip = true;
                self.ea = off;
            } else {
                self.ea_rip = false;
                let seg = if p.segov == 0xFF { sseg } else { p.segov as usize };
                self.ea = self.lin(seg, off);
            }
        }
        Ok(Rm { reg, rm, is_mem })
    }

    fn rm_loc(rm: u8, is_mem: bool, size: u32, rex: u8) -> Loc {
        if is_mem {
            Loc::Mem
        } else if size == 8 && (4..8).contains(&rm) && rex == 0 {
            Loc::Reg(16 + rm)
        } else {
            Loc::Reg(rm)
        }
    }

    /// Decoded record for the current prefix state and the pending `ea`.
    fn dec(&self, op: Op, a: Loc, b: Loc, c: Loc, imm: u64, size: u32) -> Res<Decoded> {
        let p = &self.pfx;
        let ea = if self.ea_rip { self.rip.wrapping_add(self.ea) } else { self.ea };
        if self.long_mode() && ea >> 47 != 0 && !(ea >> 47 == 0x1FFFF) {
            return Err(gp(0));
        }
        Ok(Decoded {
            op,
            a,
            b,
            c,
            imm,
            ea,
            size,
            sub: 0,
            opc: 0,
            map: p.map,
            pp: p.pp,
            rep: p.rep,
            rex: p.rex,
            lock: p.lock,
        })
    }

    fn with(mut d: Decoded, sub: u8, opc: u8) -> Decoded {
        d.sub = sub;
        d.opc = opc;
        d
    }

    /// Decodes one instruction at `rip`; on return `rip` points past it.
    pub fn decode(&mut self) -> Res<Decoded> {
        let mut p = Pfx { opsz: self.opsize(), adsz: self.adsize(), segov: 0xFF, rep: 0, pp: 0, rex: 0, lock: false, map: 0 };
        let lm = self.long_mode();
        let mut op: u8;
        loop {
            let b = self.fetch8()?;
            match b {
                0x66 => {
                    p.pp = 1;
                }
                0x67 => {
                    p.adsz = if p.adsz == 64 { 32 } else if p.adsz == 32 { 16 } else { 32 };
                }
                0xF2 => {
                    p.rep = 2;
                    p.pp = 3;
                }
                0xF3 => {
                    p.rep = 1;
                    p.pp = 2;
                }
                0x2E => p.segov = CS as u8,
                0x36 => p.segov = SS as u8,
                0x3E => p.segov = DS as u8,
                0x26 => p.segov = ES as u8,
                0x64 => p.segov = FS as u8,
                0x65 => p.segov = GS as u8,
                0xF0 => p.lock = true,
                0x40..=0x4F if lm => p.rex = b,
                0x9B => {
                    // FWAIT, or the ignored "wait" prefix in front of x87 opcodes.
                    if (0xD8..=0xDF).contains(&self.peek8()?) {
                        continue;
                    }
                    op = b;
                    break;
                }
                b => {
                    op = b;
                    break;
                }
            }
        }
        // Operand size: 64-bit mode defaults to 32 bits unless REX.W; 66 selects 16.
        p.opsz = if lm {
            if p.rex & 8 != 0 { 64 } else if p.pp == 1 { 16 } else { 32 }
        } else if p.pp == 1 {
            if p.opsz == 16 { 32 } else { 16 }
        } else {
            p.opsz
        };
        let mut map = 0u8;
        if op == 0x0F {
            map = 1;
            op = self.fetch8()?;
            if op == 0x38 {
                map = 2;
                op = self.fetch8()?;
            } else if op == 0x3A {
                map = 3;
                op = self.fetch8()?;
            }
        }
        p.map = map;
        self.pfx = p;
        let sz = if p.opsz == 64 && p.rex & 8 == 0 && !lm { 32 } else { p.opsz };
        // Size of stack words for push/pop/call/ret/enter/leave.
        let st = if lm { if p.pp == 1 { 16 } else { 64 } } else { sz };
        let sz_ = sz;

        macro_rules! m {
            () => {
                self.modrm(&p)?
            };
        }
        macro_rules! done {
            ($op:expr, $a:expr, $b:expr, $c:expr, $imm:expr, $size:expr) => {
                return self.dec($op, $a, $b, $c, $imm, $size)
            };
        }

        if map == 0 {
            match op {
                // ALU: Eb,Gb / Ev,Gv / Gb,Eb / Gv,Ev
                0x00..=0x3B if op & 7 <= 3 && (op >> 3) % 2 == 0 || (op >> 3) % 2 == 1 && op & 7 <= 3 && matches!(op >> 3, 1 | 3 | 5 | 7) => {
                    let alu = ALU_OPS[(op >> 3) as usize];
                    let size = if op & 1 == 0 { 8 } else { sz };
                    let r = m!();
                    let rl = Self::rm_loc(r.rm, r.is_mem, size, p.rex);
                    let gl = Loc::Reg(r.reg);
                    if op & 2 == 0 {
                        done!(alu, rl, gl, Loc::None, 0, size);
                    } else {
                        done!(alu, gl, rl, Loc::None, 0, size);
                    }
                }
                0x04 | 0x0C | 0x14 | 0x1C | 0x24 | 0x2C | 0x34 | 0x3C => {
                    let imm = self.fetch_imm(8)?;
                    done!(ALU_OPS[(op >> 3) as usize], Loc::Reg(0), Loc::None, Loc::None, imm, 8);
                }
                0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 | 0x3D => {
                    let imm = if sz == 16 { self.fetch_imm(16)? } else { sext(self.fetch_imm(32)?, 32) };
                    done!(ALU_OPS[(op >> 3) as usize], Loc::Reg(0), Loc::None, Loc::None, imm, sz);
                }
                0x06 | 0x0E | 0x16 | 0x1E => {
                    if lm {
                        return Err(ud());
                    }
                    let seg = match op { 0x06 => ES as u8, 0x0E => CS as u8, 0x16 => SS as u8, _ => DS as u8 };
                    let mut d = self.dec(Op::Push, Loc::None, Loc::None, Loc::None, 0, st)?;
                    d.sub = seg;
                    return Ok(d);
                }
                0x07 | 0x17 | 0x1F => {
                    if lm {
                        return Err(ud());
                    }
                    let seg = match op { 0x07 => ES as u8, 0x17 => SS as u8, _ => DS as u8 };
                    let mut d = self.dec(Op::Pop, Loc::None, Loc::None, Loc::None, 0, 16)?;
                    d.sub = seg;
                    return Ok(d);
                }
                0x27 => done!(Op::Daa, Loc::None, Loc::None, Loc::None, 0, 8),
                0x2F => done!(Op::Das, Loc::None, Loc::None, Loc::None, 0, 8),
                0x37 => done!(Op::Aaa, Loc::None, Loc::None, Loc::None, 0, 8),
                0x3F => done!(Op::Aas, Loc::None, Loc::None, Loc::None, 0, 8),
                0x40..=0x47 => done!(Op::Inc, Loc::Reg(op & 7), Loc::None, Loc::None, 0, sz),
                0x48..=0x4F => done!(Op::Dec, Loc::Reg(op & 7), Loc::None, Loc::None, 0, sz),
                0x50..=0x57 => {
                    let r = ((p.rex & 1) << 3) | (op & 7);
                    done!(Op::Push, Loc::Reg(r), Loc::None, Loc::None, 0, st);
                }
                0x58..=0x5F => {
                    let r = ((p.rex & 1) << 3) | (op & 7);
                    done!(Op::Pop, Loc::Reg(r), Loc::None, Loc::None, 0, st);
                }
                0x60 => {
                    if lm {
                        return Err(ud());
                    }
                    done!(Op::Pusha, Loc::None, Loc::None, Loc::None, 0, sz);
                }
                0x61 => {
                    if lm {
                        return Err(ud());
                    }
                    done!(Op::Popa, Loc::None, Loc::None, Loc::None, 0, sz);
                }
                0x62 => {
                    if lm {
                        return Err(ud());
                    }
                    let r = m!();
                    done!(Op::Bound, Loc::Reg(r.reg), Self::rm_loc(r.rm, r.is_mem, sz, p.rex), Loc::None, 0, sz);
                }
                0x63 => {
                    let r = m!();
                    if lm {
                        done!(Op::Movsxd, Loc::Reg(r.reg), Self::rm_loc(r.rm, r.is_mem, 32, p.rex), Loc::None, 0, 64);
                    } else {
                        done!(Op::Arpl, Self::rm_loc(r.rm, r.is_mem, 16, p.rex), Loc::Reg(r.reg), Loc::None, 0, 16);
                    }
                }
                0x68 => {
                    let imm = if sz == 16 { self.fetch_imm(16)? } else { sext(self.fetch_imm(32)?, 32) };
                    done!(Op::Push, Loc::None, Loc::None, Loc::None, imm, st);
                }
                0x6A => {
                    let imm = sext(self.fetch_imm(8)?, 8);
                    done!(Op::Push, Loc::None, Loc::None, Loc::None, imm, st);
                }
                0x69 | 0x6B => {
                    let r = m!();
                    let imm = if op == 0x6B { sext(self.fetch_imm(8)?, 8) } else if sz == 16 { self.fetch_imm(16)? } else { sext(self.fetch_imm(32)?, 32) };
                    done!(Op::Imul2, Loc::Reg(r.reg), Self::rm_loc(r.rm, r.is_mem, sz, p.rex), Loc::None, imm, sz);
                }
                0x6C | 0x6D => {
                    let size = if op == 0x6C { 8 } else if lm { if p.pp == 1 { 16 } else { 64 } } else { sz };
                    done!(Op::Ins, Loc::None, Loc::None, Loc::None, 0, size);
                }
                0x6E | 0x6F => {
                    let size = if op == 0x6E { 8 } else if lm { if p.pp == 1 { 16 } else { 64 } } else { sz };
                    done!(Op::Outs, Loc::None, Loc::None, Loc::None, 0, size);
                }
                0x70..=0x7F => {
                    let imm = sext(self.fetch_imm(8)?, 8);
                    let mut d = self.dec(Op::Jcc, Loc::None, Loc::None, Loc::None, imm, 0)?;
                    d.sub = op & 0xF;
                    return Ok(d);
                }
                0x80..=0x83 => {
                    let r = m!();
                    let alu = ALU_OPS[r.reg as usize];
                    let size = if op == 0x80 || op == 0x82 { 8 } else { sz };
                    let imm = if op == 0x81 {
                        if sz == 16 { self.fetch_imm(16)? } else { sext(self.fetch_imm(32)?, 32) }
                    } else {
                        sext(self.fetch_imm(8)?, 8)
                    };
                    done!(alu, Self::rm_loc(r.rm, r.is_mem, size, p.rex), Loc::None, Loc::None, imm, size);
                }
                0x84 | 0x85 => {
                    let r = m!();
                    let size = if op == 0x84 { 8 } else { sz };
                    done!(Op::Test, Self::rm_loc(r.rm, r.is_mem, size, p.rex), Loc::Reg(r.reg), Loc::None, 0, size);
                }
                0x86 | 0x87 => {
                    let r = m!();
                    let size = if op == 0x86 { 8 } else { sz };
                    done!(Op::Xchg, Self::rm_loc(r.rm, r.is_mem, size, p.rex), Loc::Reg(r.reg), Loc::None, 0, size);
                }
                0x88 | 0x89 | 0x8A | 0x8B => {
                    let r = m!();
                    let size = if op < 0x8A { if op == 0x88 { 8 } else { sz } } else if op == 0x8A { 8 } else { sz };
                    let rl = Self::rm_loc(r.rm, r.is_mem, size, p.rex);
                    if op < 0x8A {
                        done!(Op::Mov, rl, Loc::Reg(r.reg), Loc::None, 0, size);
                    } else {
                        done!(Op::Mov, Loc::Reg(r.reg), rl, Loc::None, 0, size);
                    }
                }
                0x8C => {
                    let r = m!();
                    let size = if sz == 16 { 16 } else { sz_ };
                    let mut d = self.dec(Op::MovFromSeg, Self::rm_loc(r.rm, r.is_mem, size, p.rex), Loc::None, Loc::None, 0, size)?;
                    d.sub = r.reg;
                    return Ok(d);
                }
                0x8D => {
                    let r = m!();
                    if !r.is_mem {
                        return Err(ud());
                    }
                    done!(Op::Lea, Loc::Reg(r.reg), Loc::Mem, Loc::None, 0, sz);
                }
                0x8E => {
                    let r = m!();
                    let mut d = self.dec(Op::MovToSeg, Loc::None, Self::rm_loc(r.rm, r.is_mem, 16, p.rex), Loc::None, 0, 16)?;
                    d.sub = r.reg;
                    return Ok(d);
                }
                0x8F => {
                    let r = m!();
                    if r.reg != 0 {
                        return Err(ud());
                    }
                    done!(Op::Pop, Self::rm_loc(r.rm, r.is_mem, sz, p.rex), Loc::None, Loc::None, 0, sz);
                }
                0x90 => {
                    if p.rep == 1 {
                        done!(Op::Pause, Loc::None, Loc::None, Loc::None, 0, 0);
                    }
                    done!(Op::Nop, Loc::None, Loc::None, Loc::None, 0, 0);
                }
                0x91..=0x97 => {
                    let r = ((p.rex & 1) << 3) | (op & 7);
                    done!(Op::Xchg, Loc::Reg(0), Loc::Reg(r), Loc::None, 0, sz);
                }
                0x98 => done!(Op::Cbw, Loc::None, Loc::None, Loc::None, 0, sz),
                0x99 => done!(Op::Cwd, Loc::None, Loc::None, Loc::None, 0, sz),
                0x9A => {
                    if lm {
                        return Err(ud());
                    }
                    let off = self.fetch_imm(sz)?;
                    let sel = self.fetch_imm(16)?;
                    done!(Op::CallFar, Loc::None, Loc::None, Loc::None, off | sel << 32, sz);
                }
                0x9B => done!(Op::Fwait, Loc::None, Loc::None, Loc::None, 0, 0),
                0x9C | 0x9D => {
                    let opx = if op == 0x9C { Op::Pushf } else { Op::Popf };
                    done!(opx, Loc::None, Loc::None, Loc::None, 0, st);
                }
                0x9E => done!(Op::Sahf, Loc::None, Loc::None, Loc::None, 0, 0),
                0x9F => done!(Op::Lahf, Loc::None, Loc::None, Loc::None, 0, 0),
                0xA0..=0xA3 => {
                    let off = self.fetch_imm(p.adsz)?;
                    let seg = if p.segov == 0xFF { DS } else { p.segov as usize };
                    let ea = self.lin(seg, off);
                    let mut d = self.dec(Op::Mov, Loc::None, Loc::None, Loc::None, 0, 0)?;
                    d.ea = ea;
                    let size = if op & 1 == 0 { 8 } else { sz };
                    d.size = size;
                    let rax = (p.rex & 1) << 3;
                    if op < 0xA2 {
                        d.a = Loc::Reg(rax);
                        d.b = Loc::Mem;
                    } else {
                        d.a = Loc::Mem;
                        d.b = Loc::Reg(rax);
                    }
                    return Ok(d);
                }
                0xA4..=0xA7 | 0xAA..=0xAF => {
                    let size = if op & 1 == 0 { 8 } else if lm { if p.pp == 1 { 16 } else { 64 } } else { sz };
                    let opx = match op & 0xFE {
                        0xA4 => Op::Movs,
                        0xA6 => Op::Cmps,
                        0xAA => Op::Stos,
                        0xAC => Op::Lods,
                        _ => Op::Scas,
                    };
                    done!(opx, Loc::None, Loc::None, Loc::None, 0, size);
                }
                0xA8 => {
                    let imm = self.fetch_imm(8)?;
                    done!(Op::Test, Loc::Reg(0), Loc::None, Loc::None, imm, 8);
                }
                0xA9 => {
                    let imm = if sz == 16 { self.fetch_imm(16)? } else { sext(self.fetch_imm(32)?, 32) };
                    done!(Op::Test, Loc::Reg(0), Loc::None, Loc::None, imm, sz);
                }
                0xB0..=0xB7 => {
                    let imm = self.fetch_imm(8)?;
                    done!(Op::Mov, Loc::Reg(op & 7), Loc::None, Loc::None, imm, 8);
                }
                0xB8..=0xBF => {
                    let r = ((p.rex & 1) << 3) | (op & 7);
                    let imm = if sz == 64 { self.fetch_imm(64)? } else if sz == 16 { self.fetch_imm(16)? } else { self.fetch_imm(32)? };
                    done!(Op::Mov, Loc::Reg(r), Loc::None, Loc::None, imm, sz);
                }
                0xC0 | 0xC1 => {
                    let r = m!();
                    let size = if op == 0xC0 { 8 } else { sz };
                    let imm = self.fetch_imm(8)?;
                    done!(SHIFT_OPS[r.reg as usize], Self::rm_loc(r.rm, r.is_mem, size, p.rex), Loc::None, Loc::None, imm, size);
                }
                0xC2 => {
                    let imm = self.fetch_imm(16)?;
                    done!(Op::Ret, Loc::None, Loc::None, Loc::None, imm, st);
                }
                0xC3 => done!(Op::Ret, Loc::None, Loc::None, Loc::None, 0, st),
                0xC6 => {
                    let r = m!();
                    if r.reg != 0 && lm {
                        return Err(ud());
                    }
                    let imm = self.fetch_imm(8)?;
                    done!(Op::Mov, Self::rm_loc(r.rm, r.is_mem, 8, p.rex), Loc::None, Loc::None, imm, 8);
                }
                0xC7 => {
                    let r = m!();
                    if r.reg != 0 && lm {
                        return Err(ud());
                    }
                    let imm = if sz == 16 { self.fetch_imm(16)? } else { sext(self.fetch_imm(32)?, 32) };
                    done!(Op::Mov, Self::rm_loc(r.rm, r.is_mem, sz, p.rex), Loc::None, Loc::None, imm, sz);
                }
                0xC8 => {
                    let size = self.fetch_imm(16)?;
                    let level = self.fetch_imm(8)?;
                    done!(Op::Enter, Loc::None, Loc::None, Loc::None, size | level << 16, st);
                }
                0xC9 => done!(Op::Leave, Loc::None, Loc::None, Loc::None, 0, st),
                0xCA | 0xCB => {
                    let imm = if op == 0xCA { self.fetch_imm(16)? } else { 0 };
                    done!(Op::RetFar, Loc::None, Loc::None, Loc::None, imm, sz);
                }
                0xCC => done!(Op::Int, Loc::None, Loc::None, Loc::None, 3, 0),
                0xCD => {
                    let imm = self.fetch_imm(8)?;
                    done!(Op::Int, Loc::None, Loc::None, Loc::None, imm, 0);
                }
                0xCE => {
                    if lm {
                        return Err(ud());
                    }
                    done!(Op::Into, Loc::None, Loc::None, Loc::None, 0, 0);
                }
                0xCF => {
                    let size = if lm { if p.rex & 8 != 0 { 64 } else { 32 } } else { sz };
                    done!(Op::Iret, Loc::None, Loc::None, Loc::None, 0, size);
                }
                0xD0..=0xD3 => {
                    let r = m!();
                    let size = if op & 1 == 0 { 8 } else { sz };
                    let by_cl = op >= 0xD2;
                    if by_cl {
                        done!(SHIFT_OPS[r.reg as usize], Self::rm_loc(r.rm, r.is_mem, size, p.rex), Loc::None, Loc::Reg(RCX as u8), 0, size);
                    } else {
                        done!(SHIFT_OPS[r.reg as usize], Self::rm_loc(r.rm, r.is_mem, size, p.rex), Loc::None, Loc::None, 1, size);
                    }
                }
                0xD4 | 0xD5 => {
                    if lm {
                        return Err(ud());
                    }
                    let imm = self.fetch_imm(8)?;
                    done!(if op == 0xD4 { Op::Aam } else { Op::Aad }, Loc::None, Loc::None, Loc::None, imm, 16);
                }
                0xD6 => return Err(ud()),
                0xD7 => {
                    let size = if lm { 64 } else { sz };
                    done!(Op::Xlat, Loc::None, Loc::None, Loc::None, 0, size);
                }
                0xD8..=0xDF => {
                    let r = m!();
                    let a = if r.is_mem { Loc::Mem } else { Loc::Reg(r.rm) };
                    let mut d = self.dec(Op::X87, a, Loc::None, Loc::None, 0, 0)?;
                    d.opc = op;
                    d.sub = r.reg;
                    return Ok(d);
                }
                0xE0..=0xE2 => {
                    let imm = sext(self.fetch_imm(8)?, 8);
                    let mut d = self.dec(Op::Loop, Loc::None, Loc::None, Loc::None, imm, p.adsz)?;
                    d.sub = op & 3;
                    return Ok(d);
                }
                0xE3 => {
                    let imm = sext(self.fetch_imm(8)?, 8);
                    done!(Op::Jrcxz, Loc::None, Loc::None, Loc::None, imm, p.adsz);
                }
                0xE4 | 0xE5 => {
                    let imm = self.fetch_imm(8)?;
                    done!(Op::In, Loc::Reg(0), Loc::None, Loc::None, imm, if op == 0xE4 { 8 } else { sz });
                }
                0xE6 | 0xE7 => {
                    let imm = self.fetch_imm(8)?;
                    done!(Op::Out, Loc::Reg(0), Loc::None, Loc::None, imm, if op == 0xE6 { 8 } else { sz });
                }
                0xE8 => {
                    let imm = if sz == 16 { sext(self.fetch_imm(16)?, 16) } else { sext(self.fetch_imm(32)?, 32) };
                    done!(Op::Call, Loc::None, Loc::None, Loc::None, imm, st);
                }
                0xE9 | 0xEB => {
                    let imm = if op == 0xEB { sext(self.fetch_imm(8)?, 8) } else if sz == 16 { sext(self.fetch_imm(16)?, 16) } else { sext(self.fetch_imm(32)?, 32) };
                    done!(Op::Jmp, Loc::None, Loc::None, Loc::None, imm, sz);
                }
                0xEA => {
                    if lm {
                        return Err(ud());
                    }
                    let off = self.fetch_imm(sz)?;
                    let sel = self.fetch_imm(16)?;
                    done!(Op::JmpFar, Loc::None, Loc::None, Loc::None, off | sel << 32, sz);
                }
                0xEC | 0xED => {
                    done!(Op::In, Loc::Reg(0), Loc::Reg(RDX as u8), Loc::None, 0, if op == 0xEC { 8 } else { sz });
                }
                0xEE | 0xEF => {
                    done!(Op::Out, Loc::Reg(0), Loc::Reg(RDX as u8), Loc::None, 0, if op == 0xEE { 8 } else { sz });
                }
                0xF1 => done!(Op::Int, Loc::None, Loc::None, Loc::None, 1, 0),
                0xF4 => done!(Op::Hlt, Loc::None, Loc::None, Loc::None, 0, 0),
                0xF5 => done!(Op::Cmc, Loc::None, Loc::None, Loc::None, 0, 0),
                0xF6 | 0xF7 => {
                    let r = m!();
                    let size = if op == 0xF6 { 8 } else { sz };
                    let rl = Self::rm_loc(r.rm, r.is_mem, size, p.rex);
                    let opx = match r.reg {
                        0 | 1 => {
                            let imm = if op == 0xF6 { self.fetch_imm(8)? } else if sz == 16 { self.fetch_imm(16)? } else { sext(self.fetch_imm(32)?, 32) };
                            done!(Op::Test, rl, Loc::None, Loc::None, imm, size);
                        }
                        2 => Op::Not,
                        3 => Op::Neg,
                        4 => Op::Mul,
                        5 => Op::Imul,
                        6 => Op::Div,
                        _ => Op::Idiv,
                    };
                    done!(opx, rl, Loc::None, Loc::None, 0, size);
                }
                0xF8 => done!(Op::Clc, Loc::None, Loc::None, Loc::None, 0, 0),
                0xF9 => done!(Op::Stc, Loc::None, Loc::None, Loc::None, 0, 0),
                0xFA => done!(Op::Cli, Loc::None, Loc::None, Loc::None, 0, 0),
                0xFB => done!(Op::Sti, Loc::None, Loc::None, Loc::None, 0, 0),
                0xFC => done!(Op::Cld, Loc::None, Loc::None, Loc::None, 0, 0),
                0xFD => done!(Op::Std, Loc::None, Loc::None, Loc::None, 0, 0),
                0xFE => {
                    let r = m!();
                    match r.reg {
                        0 => done!(Op::Inc, Self::rm_loc(r.rm, r.is_mem, 8, p.rex), Loc::None, Loc::None, 0, 8),
                        1 => done!(Op::Dec, Self::rm_loc(r.rm, r.is_mem, 8, p.rex), Loc::None, Loc::None, 0, 8),
                        _ => return Err(ud()),
                    }
                }
                0xFF => {
                    let r = m!();
                    let rl = Self::rm_loc(r.rm, r.is_mem, sz, p.rex);
                    match r.reg {
                        0 => done!(Op::Inc, rl, Loc::None, Loc::None, 0, sz),
                        1 => done!(Op::Dec, rl, Loc::None, Loc::None, 0, sz),
                        2 => done!(Op::Call, rl, Loc::None, Loc::None, 0, st),
                        3 => done!(Op::CallFar, Loc::Mem, Loc::None, Loc::None, 0, sz),
                        4 => done!(Op::Jmp, rl, Loc::None, Loc::None, 0, st),
                        5 => done!(Op::JmpFar, Loc::Mem, Loc::None, Loc::None, 0, sz),
                        6 => done!(Op::Push, rl, Loc::None, Loc::None, 0, st),
                        _ => return Err(ud()),
                    }
                }
                0xC4 | 0xC5 => return Err(ud()),
                _ => return Err(ud()),
            }
        }

        // ---- two-byte map (0F xx) ----
        macro_rules! sse {
            ($imm:expr) => {{
                let r = m!();
                let mut d = self.dec(Op::Sse, Loc::Reg(r.reg), Self::rm_loc(r.rm, r.is_mem, 16, p.rex), Loc::None, $imm, 16)?;
                d.opc = op;
                d.sub = if r.is_mem { 0 } else { r.rm };
                d.a = Loc::Reg(r.reg);
                return Ok(d);
            }};
        }
        if map == 2 || map == 3 {
            let imm = if map == 3 { self.fetch_imm(8)? } else { 0 };
            sse!(imm);
        }
        match op {
            0x00 => {
                let r = m!();
                let opx = match r.reg {
                    0 => Op::Sldt,
                    1 => Op::Str,
                    2 => Op::Lldt,
                    3 => Op::Ltr,
                    4 => Op::Verr,
                    5 => Op::Verw,
                    _ => return Err(ud()),
                };
                if r.reg >= 2 {
                    done!(opx, Self::rm_loc(r.rm, r.is_mem, 16, p.rex), Loc::None, Loc::None, 0, 16);
                } else {
                    done!(opx, Loc::Reg(r.rm), Loc::None, Loc::None, 0, sz);
                }
            }
            0x01 => {
                let r = m!();
                match r.reg {
                    0 => done!(Op::Sgdt, Loc::Mem, Loc::None, Loc::None, 0, 0),
                    1 => done!(Op::Sidt, Loc::Mem, Loc::None, Loc::None, 0, lm as u32 * 8),
                    1 + 1 => done!(Op::Lgdt, Loc::Mem, Loc::None, Loc::None, 0, 0),
                    3 => done!(Op::Lidt, Loc::Mem, Loc::None, Loc::None, 0, 0),
                    4 => done!(Op::Smsw, Self::rm_loc(r.rm, r.is_mem, sz, p.rex), Loc::None, Loc::None, 0, sz),
                    6 => done!(Op::Lmsw, Self::rm_loc(r.rm, r.is_mem, 16, p.rex), Loc::None, Loc::None, 0, 16),
                    7 if r.is_mem => done!(Op::Invlpg, Loc::Mem, Loc::None, Loc::None, 0, 0),
                    _ => return Err(ud()),
                }
            }
            0x02 => {
                let r = m!();
                done!(Op::Lar, Loc::Reg(r.reg), Self::rm_loc(r.rm, r.is_mem, 16, p.rex), Loc::None, 0, sz);
            }
            0x03 => {
                let r = m!();
                done!(Op::Lsl, Loc::Reg(r.reg), Self::rm_loc(r.rm, r.is_mem, 16, p.rex), Loc::None, 0, sz);
            }
            0x05 => done!(Op::Syscall, Loc::None, Loc::None, Loc::None, 0, 0),
            0x06 => done!(Op::Clts, Loc::None, Loc::None, Loc::None, 0, 0),
            0x07 => done!(Op::Sysret, Loc::None, Loc::None, Loc::None, 0, 0),
            0x08 => done!(Op::Invd, Loc::None, Loc::None, Loc::None, 0, 0),
            0x09 => done!(Op::Wbinvd, Loc::None, Loc::None, Loc::None, 0, 0),
            0x0B => return Err(ud()),
            0x0D => {
                let _ = m!();
                done!(Op::Nop, Loc::None, Loc::None, Loc::None, 0, 0);
            }
            0x10..=0x17 | 0x28..=0x2F => sse!(0),
            0x18..=0x1F => {
                let _ = m!();
                done!(Op::Nop, Loc::None, Loc::None, Loc::None, 0, 0);
            }
            0x20 | 0x21 | 0x22 | 0x23 => {
                let r = m!();
                if r.is_mem {
                    return Err(ud());
                }
                let size = sz;
                if op < 0x22 {
                    // mov reg, cr/dr
                    let mut d = self.dec(if op == 0x20 { Op::MovCr } else { Op::MovDr }, Loc::Reg(r.rm), Loc::None, Loc::None, 0, size)?;
                    d.sub = r.reg;
                    return Ok(d);
                } else {
                    let mut d = self.dec(if op == 0x22 { Op::MovCr } else { Op::MovDr }, Loc::None, Loc::Reg(r.rm), Loc::None, 0, size)?;
                    d.sub = 0x80 | r.reg;
                    return Ok(d);
                }
            }
            0x25 => done!(Op::Sysenter, Loc::None, Loc::None, Loc::None, 0, 0),
            0x30 => done!(Op::Wrmsr, Loc::None, Loc::None, Loc::None, 0, 0),
            0x31 => done!(Op::Rdtsc, Loc::None, Loc::None, Loc::None, 0, 0),
            0x89 => done!(Op::Rdmsr, Loc::None, Loc::None, Loc::None, 0, 0),
            0x32 => done!(Op::Rdmsr, Loc::None, Loc::None, Loc::None, 0, 0),
            0x33 => done!(Op::Rdpmc, Loc::None, Loc::None, Loc::None, 0, 0),
            0x35 => done!(Op::Sysexit, Loc::None, Loc::None, Loc::None, 0, 0),
            0x40..=0x4F => {
                let r = m!();
                let mut d = self.dec(Op::Cmov, Loc::Reg(r.reg), Self::rm_loc(r.rm, r.is_mem, sz, p.rex), Loc::None, 0, sz)?;
                d.sub = op & 0xF;
                return Ok(d);
            }
            0x77 => done!(Op::Emms, Loc::None, Loc::None, Loc::None, 0, 0),
            0x80..=0x8F => {
                let imm = if sz == 16 { sext(self.fetch_imm(16)?, 16) } else { sext(self.fetch_imm(32)?, 32) };
                let mut d = self.dec(Op::Jcc, Loc::None, Loc::None, Loc::None, imm, 0)?;
                d.sub = op & 0xF;
                return Ok(d);
            }
            0x90..=0x9F => {
                let r = m!();
                let mut d = self.dec(Op::Setcc, Self::rm_loc(r.rm, r.is_mem, 8, p.rex), Loc::None, Loc::None, 0, 8)?;
                d.sub = op & 0xF;
                return Ok(d);
            }
            0xA0 => {
                let mut d = self.dec(Op::Push, Loc::None, Loc::None, Loc::None, 0, st)?;
                d.sub = FS as u8;
                return Ok(d);
            }
            0xA1 => {
                let mut d = self.dec(Op::Pop, Loc::None, Loc::None, Loc::None, 0, 16)?;
                d.sub = FS as u8;
                return Ok(d);
            }
            0xA8 => {
                let mut d = self.dec(Op::Push, Loc::None, Loc::None, Loc::None, 0, st)?;
                d.sub = GS as u8;
                return Ok(d);
            }
            0xA9 => {
                let let d = self.dec(...)?;   // placeholder
            }
            0xA2 => done!(Op::Cpuid, Loc::None, Loc::None, Loc::None, 0, 0),
            0xA3 | 0xAB | 0xB3 | 0xBB => {
                let r = m!();
                let opx = match op {
                    0xA3 => Op::Bt,
                    0xAB => Op::Bts,
                    0xB3 => Op::Btr,
                    _ => Op::Btc,
                };
                done!(opx, Self::rm_loc(r.rm, r.is_mem, sz, p.rex), Loc::Reg(r.reg), Loc::None, 0, sz);
            }
            0xA4 | 0xA5 | 0xAC | 0xAD => {
                let r = m!();
                let opx = if op == 0xA4 || op == 0xA5 { Op::Shld } else { Op::Shrd };
                if op & 1 == 0 {
                    let imm = self.fetch_imm(8)?;
                    done!(opx, Loc::Reg(r.reg), Self::rm_loc(r.rm, r.is_mem, sz, p.rex), Loc::None, imm, sz);
                } else {
                    done!(opx, Loc::Reg(r.reg), Self::rm_loc(r.rm, r.is_mem, sz, p.rex), Loc::Reg(RCX as u8), 0, src_size(sz, 8));
                }
            }
            0xAE => {
                let r = m!();
                let opx = match r.reg {
                    0 => Op::Fxsave,
                    1 => Op::Fxrstor,
                    2 => Op::Ldmxcsr,
                    3 => Op::Stmxcsr,
                    5 if !r.is_mem => Op::Lfence,
                    6 if !r.is_mem => Op::Mfence,
                    7 if !r.is_mem => Op::Sfence,
                    7 => Op::Clflush,
                    _ => return Err(ud()),
                };
                if matches!(r.reg, 5..=7) && !r.is_mem {
                    done!(opx, Loc::None, Loc::None, Loc::None, 0, 0);
                }
                done!(opx, Loc::Mem, Loc::None, Loc::None, 0, 0);
            }
            0xAF => {
                r
            }
            0xB0 | 0xB1 => {
                let r = m!();
                let size = if op == 0xB0 { 8 } else { sz };
                done!(Op::Cmpxchg, Self::rm_loc(r.rm, r.is_mem, size, a_placeholder(), p.rex), Loc::Reg(r.reg), Loc::None, 0, size);
            }
            0xB2 | 0xB4 | 0xB5 => {
                r
            }
            0xB6 | 0xB7 | 0xBE | 0xBF => {
                let r = m!();
                let (opx, src) = match op {
                    0xB6 => (Op::Movzx, 8),
                    0xB7 => (Op::Movzx, 16),
                    0xBE => (Op::Movsx, 8),
                    _ => (Op::Movsx, 16),
                };
                if sz == src {
                    return Err(ud());
                }
                done!(opx, Loc::Reg(r.reg), Self::rm_loc(r.rm, r.is_mem, src, p.rex), Loc::None, 0, sz);
            }
            0xB8 => {
                let r = m!();
                if p.pp != 2 {
                    return Err(ud());
                }
                done!(Op::Popcnt, Loc::Reg(r.reg), Self::rm_loc(r.rm, r.is_mem, sz, p.rex), Loc::None, 0, sz);
            }
            0xB9 => return Err(ud()),
            0xBA => {
                let r = m!();
                if r.reg < 4 {
                    return Err(ud());
                }
                let imm = self.fetch_imm(8)?;
                let opx = match r.reg {
                    4 => Op::Bt,
                    5 => Op::Bts,
                    6 => Op::Btr,
                    _ => Op::Btc,
                };
                done!(opx, Self::rm_loc(r.rm, r.is_mem, sz, p.rex), Loc::None, Loc::None, imm, sz);
            }
            0xBC | 0xBD => {
                let r = m!();
                done!(if op == 0xBC { Op::Bsf } else { Op::Bsr }, Loc::Reg(r.reg), Self::rm_loc(r.rm, r.is_mem, sz, p.rex), Loc::None, 0, sz);
            }
            0xC0 | 0xC1 => {
                let r = m!();
                let size = if op == 0xC0 { 8 } else { sz };
                done!(Op::Xadd, Self::rm_loc(r.rm, r.is_mem, size, p.rex), Loc::Reg(r.reg), Loc::None, 0, size);
            }
            0xC2 | 0xC6 | 0xC7 => {
                let imm = self.fetch_imm(8)?;
                sse!(imm);
            }
            0xC3 => {
                let r = m!();
                done!(Op::MovNti, Loc::Mem, Loc::Reg(r.reg), Loc::None, 0, sz);
            }
            0xC4 | 0xC5 => {
                let imm = self.fetch_imm(8)?;
                let r = m!();
                let mut d = self.dec(Op::Sse, Loc::Reg(r.reg), Self::rm_loc(r.rm, r.is_mem, 32, p.rex), Loc::Ne.., imm, 0)?;
                d.opc = op;
                d.pp = p.pp;
                return Ok(d);
            }
            0xC8..=0xCF => done!(Op::Bswap, Loc::Reg(r_placeholder()), Loc::None, Loc::None, 0, sz),
            0xD0..=0xF7 => sse!(0),
            _ => return Err(ud()),
        }
    }
}
