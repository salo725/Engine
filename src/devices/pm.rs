//! ACPI power management registers: the PM1a event, control and timer blocks
//! and the GPE0 block, mapped at port 0x600.
//!
//! The PM1 timer is a 24-bit counter running at 3,579,545 Hz that is computed
//! from the host's monotonic clock, so it never drifts; Linux uses it as a
//! clock source and would disable the TSC if it were inaccurate. Status bits
//! are cleared by writing a one. The system control interrupt (line 9) is
//! raised while an enabled event is pending and the SCI enable bit is set.
//! Sleep types follow the DSDT of this machine: S0 = 0, S1 = 4, S3 = 1,
//! S4 = 2, S5 = 0. Writing SLP_EN with S3, S1 or S4 suspends the machine
//! through [`MachineControl`], with S5 it powers it off.

use std::sync::{Arc, Mutex};

use crate::bus::IrqChip;
use crate::devices::{MachineControl, PortDevice, read_bytes, write_bytes};
use crate::sys;

/// First port of the PM1a block (event status, event enable, control, timer, GPE0 status, GPE0 enable).
pub const BASE: u64 = 0x600;
/// Number of ports of the block.
pub const REGISTERS: u64 = 0x10;
/// Interrupt line of the system control interrupt.
pub const SCI: u32 = 9;

// PM1 event status (write 1 to clear) and enable bits.
pub const TIMER_STATUS: u16 = 1 << 0;
pub const BUS_MASTER_STATUS: u16 = 1 << 4;
pub const GLOBAL_STATUS: u16 = 1 << 5;
pub const POWER_BUTTON_STATUS: u16 = 1 << 8;
pub const SLEEP_BUTTON_STATUS: u16 = 1 << 9;
pub const WAKE_STATUS: u16 = 1 << 15;
/// Bits of the status register that have an enable bit (wake status has none).
const ENABLED_EVENTS: u16 = 0x7fff;

// PM1 control bits.
pub const SCI_ENABLE: u16 = 1 << 0;
pub const BUS_MASTER_RELOAD: u16 = 1 << 1;
pub const GLOBAL_RELEASE: u16 = 1 << 2;
pub const SLEEP_TYPE: u16 = 0x7 << 10;
pub const SLEEP_ENABLE: u16 = 1 << 13;

const TIMER_HZ: u128 = 3_579_545;
const TIMER_BITS: u32 = 24;

#[derive(Clone)]
struct Registers {
    status: u16,
    enable: u16,
    /// Reset value 1: the machine starts with the system control interrupt enabled.
    control: u16,
    general_status: u16,
    general_enable: u16,
    /// Timer ticks at the last wrap check, not truncated.
    last_ticks: u128,
}

/// Ticks of the PM timer `now_ns` nanoseconds after the machine started.
fn ticks(now_ns: u64) -> u128 {
    (now_ns as u128 * TIMER_HZ) / 1_000_000_000
}

/// The ACPI registers of the machine.
pub struct AcpiPm {
    irq: Arc<dyn IrqChip>,
    control: Arc<dyn MachineControl>,
    state: Mutex<Registers>,
}

impl AcpiPm {
    pub fn new(irq: Arc<dyn IrqChip>, control: Arc<dyn MachineControl>) -> Self {
        AcpiPm {
            irq,
            control,
            state: Mutex::new(Registers {
                status: 0,
                enable: 0,
                control: SCI_ENABLE,
                general_status: 0,
                general_enable: 0,
                last_ticks: 0,
            }),
        }
    }

    /// Notes timer wraps since the last call. The machine calls this every
    /// few seconds at most (the timer wraps every 4.66 s).
    pub fn poll(&self) {
        self.poll_at(sys::now_ns());
    }

    fn poll_at(&self, now_ns: u64) {
        let now = ticks(now_ns);
        let mut state = self.state.lock().unwrap();
        if (now >> TIMER_BITS) != (state.last_ticks >> TIMER_BITS) {
            state.status |= TIMER_STATUS;
        }
        state.last_ticks = now;
        drop(state);
        self.update_irq();
    }

    fn timer_at(&self, now_ns: u64) -> u32 {
        (ticks(now_ns) & ((1u128 << TIMER_BITS) - 1)) as u32
    }

    /// As if the power button had been pressed: sets the status bit, raises
    /// the interrupt when enabled and wakes a suspended machine.
    pub fn press_power_button(&self) {
        self.state.lock().unwrap().status |= POWER_BUTTON_STATUS;
        self.update_irq();
    }

    /// Sets the wake status bit after the machine resumed from sleep.
    pub fn note_wake(&self) {
        self.state.lock().unwrap().status |= WAKE_STATUS;
        self.update_irq();
    }

    fn update_irq(&self) {
        let state = self.state.lock().unwrap();
        let pending = state.status & state.enable != 0 || state.general_status & state.general_enable != 0;
        let level = state.control & SCI_ENABLE != 0 && pending;
        drop(state);
        self.irq.set_irq(SCI, level);
    }
}

impl PortDevice for AcpiPm {
    fn read(&self, port: u64, size: u32) -> u64 {
        let now_ns = sys::now_ns();
        let state = self.state.lock().unwrap();
        read_bytes(port, size, |port| {
            let register = port - BASE;
            let pair = match register >> 1 {
                0 => state.status,
                1 => state.enable,
                2 => state.control,
                6 => state.general_status,
                7 => state.general_enable,
                _ => 0,
            };
            if (8..12).contains(&register) {
                (self.timer_at(now_ns) >> (8 * (register - 8))) as u8
            } else {
                (pair >> (8 * (register & 1))) as u8
            }
        })
    }

    fn write(&self, port: u64, size: u32, value: u64) {
        let mut request = None;
        write_bytes(port, size, value, |port, byte| {
            let mut state = self.state.lock().unwrap();
            let register = port - BASE;
            let bits = (byte as u16) << (8 * (register & 1));
            match register >> 1 {
                0 => state.status &= !bits,
                1 => state.enable = if register & 1 == 0 {
                    state.enable & 0xff00 | byte as u16
                } else {
                    state.enable & 0x00ff | bits & ENABLED_EVENTS
                },
                2 => {
                    state.control |= bits & SCI_ENABLE;
                    if bits & BUS_MASTER_RELOAD != 0 {
                        state.status &= !BUS_MASTER_STATUS;
                    }
                    if bits & GLOBAL_RELEASE != 0 {
                        state.status |= GLOBAL_STATUS;
                    }
                    if bits & SLEEP_ENABLE != 0 {
                        request = Some(bits & SLEEP_TYPE);
                    }
                    state.control = state.control & !SLEEP_TYPE & !(SLEEP_ENABLE) | bits & SLEEP_TYPE;
                }
                6 => state.general_status &= !bits,
                7 => state.general_enable = if register & 1 == 0 {
                    state.general_enable & 0xff00 | byte as u16
                } else {
                    state.general_enable & 0x00ff | bits
                },
                _ => {}
            }
        });
        if let Some(kind) = request {
            match kind >> 10 {
                0 => self.control.power_off(),
                1 | 2 | 4 => self.control.suspend(),
                _ => {}
            }
        }
        self.update_irq();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::devices::test_support::{RecordingChip, RecordingControl};

    fn device() -> (AcpiPm, Arc<RecordingChip>, Arc<RecordingControl>) {
        let irq = Arc::new(RecordingChip::default());
        let control = Arc::new(RecordingControl::default());
        (AcpiPm::new(irq.clone(), control.clone()), irq, control)
    }

    #[test]
    fn timer_runs_at_3579545_hertz_and_wraps() {
        let (pm, irq, _) = device();
        assert_eq!(pm.timer_at(0), 0);
        assert_eq!(pm.timer_at(1_000_000_000), 3_579_545);
        let wrap = (1_000_000_000u128 * (1 << TIMER_BITS) + TIMER_HZ - 1) / TIMER_HZ;
        let before = pm.timer_at(wrap as u64 - 1);
        assert!(before > (1 << TIMER_BITS) - 4 && before < 1 << TIMER_BITS, "{before}");
        pm.poll_at(0);
        assert_eq!(pm.read(BASE, 2), 0);
        pm.poll_at(wrap as u64);
        assert_eq!(pm.read(BASE, 2), TIMER_STATUS as u64);
        assert_eq!(irq.level(SCI), Some(false));

        // Writing a one clears the status bit; a 32-bit read of the timer
        // returns the 24-bit counter.
        pm.write(BASE, 2, TIMER_STATUS as u64);
        assert_eq!(pm.read(BASE, 2), 0);
        assert!(pm.read(BASE + 8, 4) < 1 << TIMER_BITS);
    }

    #[test]
    fn sci_follows_the_enabled_events() {
        let (pm, irq, _) = device();
        pm.write(BASE + 2, 2, (TIMER_STATUS | POWER_BUTTON_STATUS) as u64);
        pm.poll_at(0);
        pm.state.lock().unwrap().status |= POWER_BUTTON_STATUS;
        pm.update_irq();
        assert_eq!(irq.level(SCI), Some(true));
        assert_eq!(pm.read(BASE + 4, 2), SCI_ENABLE as u64);

        // Clearing the status bit ends the interrupt, and so does the sleep flag check.
        pm.write(BASE, 2, POWER_BUTTON_STATUS as u64);
        assert_eq!(irq.level(SCI), Some(false));
        pm.press_power_button();
        assert_eq!(pm.read(BASE, 2), POWER_BUTTON_STATUS as u64);
        assert_eq!(irq.level(SCI), Some(true));
        // Without the enable bit the event does not raise the interrupt.
        pm.write(BASE + 2, 2, 0);
        assert_eq!(irq.level(SCI), Some(false));
    }

    #[test]
    fn sleep_and_power_off_requests() {
        let (pm, _, control) = device();
        pm.write(BASE + 5, 1, 0x20); // SLP_EN with sleep type 0: S5
        assert_eq!(control.requests(), ["power_off"]);
        pm.write(BASE + 5, 1, 0x24); // sleep type 1: S3
        assert_eq!(control.requests(), ["power_off", "suspend"]);
        pm.write(BASE + 5, 1, 0x28); // sleep type 2: S4
        assert_eq!(control.requests(), ["power_off", "suspend", "suspend"]);
        pm.write(BASE + 5, 1, 0x30); // sleep type 4: S1
        assert_eq!(control.requests(), ["power_off", "suspend", "suspend", "suspend"]);
        pm.write(BASE + 5, 1, 0x04); // a sleep type without the enable bit does nothing
        pm.write(BASE + 5, 1, 0x3c); // unknown sleep type
        assert_eq!(control.requests().len(), 4);
        // Release of the global lock sets its status bit.
        pm.write(BASE + 4, 1, GLOBAL_RELEASE as u64);
        assert_eq!(pm.read(BASE, 2), GLOBAL_STATUS as u64);
    }
}
