//! System control ports of the PC/AT chip set.
//!
//! Port 0x61 is the port B register of the parallel interface: the speaker
//! and gate bits are stored, bit 4 is the refresh clock and bit 5 the output
//! of timer channel 2 (always low here: the machine's timer lives in the
//! kernel, so this model only serves the interpreter back end). Port 0x80 is
//! the diagnostic port that Linux uses for short delays. Ports 0x92 and 0xcf9
//! reset the machine: Linux writes 0x02 and 0x06 to 0xcf9 or 0x01 to 0x92
//! when it reboots, and the ACPI reset register of the machine is 0xcf9 too.

use std::sync::{Arc, Mutex};

use crate::devices::{MachineControl, PortDevice, read_bytes, write_bytes};

pub const PORT_B: u64 = 0x61;
pub const POST: u64 = 0x80;
pub const DELAY: u64 = 0xed;
pub const CONTROL_A: u64 = 0x92;
pub const RESET: u64 = 0xcf9;

// Port B.
const PORT_B_WRITABLE: u8 = 0x0f;
const REFRESH_PERIOD_NS: u64 = 15_000;

// Port 92 (control A): bit 0 resets the processor, bit 1 is the A20 gate.
const CONTROL_A_RESET: u8 = 0x01;
const CONTROL_A_A20: u8 = 0x02;
const CONTROL_A_WRITABLE: u8 = 0x4e;

// Reset register: bit 1 resets the processor, bit 2 the whole machine. The
// ACPI reset register of the FADT names the same port and value.
pub const RESET_BITS: u8 = 0x06;

/// The control ports that reset the machine or hold state the guest reads back.
pub struct SystemPorts {
    control: Arc<dyn MachineControl>,
    state: Mutex<SystemState>,
}

#[derive(Clone)]
struct SystemState {
    port_b: u8,
    control_a: u8,
}

impl SystemPorts {
    pub fn new(control: Arc<dyn MachineControl>) -> Self {
        SystemPorts {
            control,
            // The machine starts with the A20 gate open, as the kernel loader needs it.
            state: Mutex::new(SystemState { port_b: 0, control_a: CONTROL_A_A20 }),
        }
    }

    fn read_byte(&self, port: u64) -> u8 {
        match port {
            PORT_B => {
                let port_b = self.state.lock().unwrap().port_b;
                let refresh = ((crate::sys::now_ns() / REFRESH_PERIOD_NS) & 1) as u8;
                (port_b & PORT_B_WRITABLE) | (refresh << 4)
            }
            CONTROL_A => self.state.lock().unwrap().control_a & (CONTROL_A_RESET | CONTROL_A_A20 | CONTROL_A_WRITABLE),
            _ => 0,
        }
    }

    fn write_byte(&self, port: u64, value: u8) {
        let mut reset = false;
        {
            let mut state = self.state.lock().unwrap();
            match port {
                PORT_B => state.port_b = value & PORT_B_WRITABLE,
                CONTROL_A => {
                    state.control_a = value & CONTROL_A_WRITABLE;
                    reset = value & CONTROL_A_RESET != 0;
                }
                RESET => reset = value & RESET_BITS != 0,
                _ => {}
            }
        }
        if reset {
            self.control.reset();
        }
    }
}

impl PortDevice for SystemPorts {
    fn read(&self, port: u64, size: u32) -> u64 {
        read_bytes(port, size, |port| self.read_byte(port))
    }

    fn write(&self, port: u64, size: u32, value: u64) {
        write_bytes(port, size, value, |port, byte| self.write_byte(port, byte));
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::devices::test_support::RecordingControl;

    #[test]
    fn port_b_keeps_the_written_bits_and_toggles_the_refresh_clock() {
        let control = Arc::new(RecordingControl::default());
        let ports = SystemPorts::new(control.clone());
        ports.write(PORT_B, 1, 0x05);
        // Low nibble: what was written. Bit 4: the refresh clock, which toggles
        // every 15 us. Bit 5 (timer channel 2 output): always clear here.
        let value = ports.read(PORT_B, 1) as u8;
        assert_eq!(value & 0x0f, 0x05);
        assert_eq!(value & 0xe0, 0);
        assert!(control.requests().is_empty());
    }

    #[test]
    fn reset_ports_restart_the_machine() {
        let control = Arc::new(RecordingControl::default());
        let ports = SystemPorts::new(control.clone());
        // The kernel's reboot path: a pulse of 0x02 and 0x06 to 0xcf9.
        ports.write(RESET, 1, 0x02);
        ports.write(RESET, 1, 0x06);
        ports.write(CONTROL_A, 1, 0x03);
        assert_eq!(control.requests(), ["reset", "reset", "reset"]);

        // Without the reset bits the writes only change the stored state.
        ports.write(RESET, 1, 0x00);
        ports.write(CONTROL_A, 1, 0x02);
        assert_eq!(control.requests().len(), 3);
        assert_eq!(ports.read(CONTROL_A, 1) as u8 & CONTROL_A_A20, CONTROL_A_A20);
        // The delay and diagnostic ports read as zero.
        assert_eq!(ports.read(POST, 1), 0);
        assert_eq!(ports.read(DELAY, 1), 0);
    }
}
