//! 16550 serial port: the serial console of the guest.
//!
//! The registers follow the description of the PC16550D. The model keeps to
//! what operating systems rely on: the transmitter is always ready (a byte
//! written to the holding register is handed to the output sink at once), the
//! "holding register empty" interrupt is acknowledged by reading the
//! identification register, received bytes wait in a 16-byte FIFO, and the
//! loopback mode of the modem control register feeds the transmitter back into
//! the receiver. The line settings (divisor, word length, parity) are stored
//! but do not pace the data.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use crate::bus::IrqChip;
use crate::devices::PortDevice;

/// First port of the first serial interface (COM1).
pub const COM1: u64 = 0x3f8;
/// Interrupt line of the first serial interface.
pub const COM1_IRQ: u32 = 4;

// Registers, as offsets from the first port of the interface.
const HOLDING: u64 = 0; // receiver buffer on read, divisor low byte with DLAB set
const INTERRUPT_ENABLE: u64 = 1; // divisor high byte with DLAB set
const IDENTIFICATION: u64 = 2; // FIFO control on write
const LINE_CONTROL: u64 = 3;
const MODEM_CONTROL: u64 = 4;
const LINE_STATUS: u64 = 5;
const MODEM_STATUS: u64 = 6;
const SCRATCH: u64 = 7;

const DIVISOR_ACCESS: u8 = 0x80;

// Interrupt enable register.
const ENABLE_RECEIVED: u8 = 0x01;
const ENABLE_TRANSMIT: u8 = 0x02;
const ENABLE_LINE: u8 = 0x04;
const ENABLE_MODEM: u8 = 0x08;

// Line status register.
const STATUS_DATA: u8 = 0x01;
const STATUS_OVERRUN: u8 = 0x02;
const STATUS_EMPTY: u8 = 0x20;
const STATUS_IDLE: u8 = 0x40;

// Modem control register.
const CONTROL_LOOPBACK: u8 = 0x10;

// Modem status register: the upper nibble shows the lines, the lower nibble
// the lines that changed since the last read.
const MODEM_LINES: u8 = 0xf0;
const MODEM_DELTAS: u8 = 0x0f;
const MODEM_CONNECTED: u8 = 0xb0; // clear to send, data set ready, data carrier detect

const FIFO_ENABLE: u8 = 0x01;
const FIFO_CLEAR_RECEIVED: u8 = 0x02;
const FIFO_ENABLED_BITS: u8 = 0xc0;

// Interrupt identification register, by priority.
const CAUSE_LINE: u8 = 0x03;
const CAUSE_RECEIVED: u8 = 0x02;
const CAUSE_TRANSMIT: u8 = 0x04;
const CAUSE_MODEM: u8 = 0x00;
const CAUSE_NONE: u8 = 0x01;

/// Depth of the receiver FIFO, the size of the 16550.
const RECEIVE_DEPTH: usize = 16;

#[derive(Clone)]
struct Registers {
    enable: u8,
    line_control: u8,
    modem_control: u8,
    scratch: u8,
    divisor: u16,
    fifo: bool,
    /// Set by every transmitted byte; the transmit interrupt lasts until the
    /// identification register is read or another byte is written.
    transmit_pending: bool,
    received: VecDeque<u8>,
    /// Modem status register: lines in the upper nibble, changes in the lower.
    modem: u8,
    overrun: bool,
}

impl Registers {
    fn cause(&self) -> u8 {
        if self.enable & ENABLE_LINE != 0 && self.overrun {
            CAUSE_LINE
        } else if self.enable & ENABLE_RECEIVED != 0 && self.received.front().is_some() {
            CAUSE_RECEIVED
        } else if self.enable & ENABLE_TRANSMIT != 0 && self.transmit_pending {
            CAUSE_TRANSMIT
        } else if self.enable & ENABLE_MODEM != 0 && self.modem & MODEM_DELTAS != 0 {
            CAUSE_MODEM
        } else {
            CAUSE_NONE
        }
    }

    fn line_status(&self) -> u8 {
        let mut status = STATUS_EMPTY | STATUS_IDLE;
        if self.received.front().is_some() {
            status |= STATUS_DATA;
        }
        if self.overrun {
            status |= STATUS_OVERRUN;
        }
        status
    }

    /// Modem lines that follow from the modem control register.
    fn modem_lines(&self) -> u8 {
        if self.modem_control & CONTROL_LOOPBACK == 0 {
            return MODEM_CONNECTED;
        }
        // Loopback: data terminal ready is reported as data set ready, request
        // to send as clear to send, output 1 as ring indicator and output 2 as
        // data carrier detect.
        let control = self.modem_control;
        ((control & 0x01) << 5) | ((control & 0x02) << 3) | ((control & 0x04) << 4) | ((control & 0x08) << 4)
    }
}

/// A serial port. Create it with [`Serial::new`], map its eight ports with
/// [`PortDevice::read`] and [`PortDevice::write`] as the handlers, and feed
/// characters typed by the user with [`Serial::receive`].
pub struct Serial {
    /// First port of the interface.
    pub base: u64,
    /// Interrupt line of the interface.
    pub gsi: u32,
    irq: Arc<dyn IrqChip>,
    /// Receives every byte the guest transmits.
    sink: Mutex<Box<dyn FnMut(u8) + Send>>,
    state: Mutex<Registers>,
}

impl Serial {
    /// Creates the port at `base` (eight ports) that raises `gsi` and hands
    /// every transmitted byte to `sink`.
    pub fn new(base: u64, gsi: u32, irq: Arc<dyn IrqChip>, sink: Box<dyn FnMut(u8) + Send>) -> Self {
        Serial {
            base,
            gsi,
            irq,
            sink: Mutex::new(sink),
            state: Mutex::new(Registers {
                enable: 0,
                line_control: 0,
                modem_control: 0,
                scratch: 0,
                divisor: 0,
                fifo: false,
                transmit_pending: false,
                received: VecDeque::new(),
                modem: MODEM_CONNECTED,
                overrun: false,
            }),
        }
    }

    /// Delivers a byte to the guest as if it had arrived on the line.
    pub fn receive(&self, byte: u8) {
        let mut state = self.state.lock().unwrap();
        let depth = if state.fifo { RECEIVE_DEPTH } else { 1 };
        if state.received.len() < depth {
            state.received.push_back(byte);
        } else {
            state.overrun = true;
        }
        drop(state);
        self.update_irq();
    }

    fn read_byte(&self, port: u64) -> u8 {
        let mut state = self.state.lock().unwrap();
        let value = match port - self.base {
            HOLDING if state.line_control & DIVISOR_ACCESS != 0 => state.divisor as u8,
            HOLDING => state.received.pop_front().unwrap_or(0),
            INTERRUPT_ENABLE if state.line_control & DIVISOR_ACCESS != 0 => (state.divisor >> 8) as u8,
            INTERRUPT_ENABLE => state.enable,
            IDENTIFICATION => {
                let cause = state.cause();
                if cause == CAUSE_TRANSMIT {
                    state.transmit_pending = false;
                }
                cause | if state.fifo { FIFO_ENABLED_BITS } else { 0 }
            }
            LINE_CONTROL => state.line_control,
            MODEM_CONTROL => state.modem_control,
            LINE_STATUS => {
                let value = state.line_status();
                state.overrun = false;
                value
            }
            MODEM_STATUS => {
                let value = state.modem;
                state.modem &= MODEM_LINES;
                value
            }
            SCRATCH => state.scratch,
            _ => 0,
        };
        drop(state);
        self.update_irq();
        value
    }

    fn write_byte(&self, port: u64, value: u8) {
        let mut state = self.state.lock().unwrap();
        let loopback = state.modem_control & CONTROL_LOOPBACK != 0;
        let depth = if state.fifo { RECEIVE_DEPTH } else { 1 };
        match port - self.base {
            HOLDING if state.line_control & DIVISOR_ACCESS != 0 => state.divisor = (state.divisor & 0xff00) | value as u16,
            HOLDING => {
                state.transmit_pending = true;
                if loopback {
                    if state.received.len() < depth {
                        state.received.push_back(value);
                    } else {
                        state.overrun = true;
                    }
                } else {
                    (&mut *self.sink.lock().unwrap())(value);
                }
            }
            INTERRUPT_ENABLE if state.line_control & DIVISOR_ACCESS != 0 => {
                state.divisor = (state.divisor & 0x00ff) | ((value as u16) << 8);
            }
            INTERRUPT_ENABLE => state.enable = value & 0x0f,
            IDENTIFICATION => {
                state.fifo = value & FIFO_ENABLE != 0;
                if value & FIFO_CLEAR_RECEIVED != 0 {
                    state.received.clear();
                    state.overrun = false;
                }
            }
            LINE_CONTROL => state.line_control = value,
            MODEM_CONTROL => {
                state.modem_control = value & 0x1f;
                let lines = state.modem_lines();
                let changes = (lines ^ (state.modem & MODEM_LINES)) >> 4;
                state.modem = lines | (state.modem & MODEM_DELTAS) | changes;
            }
            SCRATCH => state.scratch = value,
            _ => {}
        }
        drop(state);
        self.update_irq();
    }

    /// Follows the interrupt line with the interrupt identification register.
    fn update_irq(&self) {
        let active = self.state.lock().unwrap().cause() != CAUSE_NONE;
        self.irq.set_irq(self.gsi, active);
    }
}

impl PortDevice for Serial {
    fn read(&self, port: u64, size: u32) -> u64 {
        crate::devices::read_bytes(port, size, |port| self.read_byte(port))
    }

    fn write(&self, port: u64, size: u32, value: u64) {
        crate::devices::write_bytes(port, size, value, |port, byte| self.write_byte(port, byte));
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::devices::test_support::RecordingChip;

    fn console(byte_out: &Arc<Mutex<Vec<u8>>>) -> (Serial, Arc<RecordingChip>) {
        let collected = Arc::clone(byte_out);
        let sink = Box::new(move |byte| collected.lock().unwrap().push(byte));
        let irq = Arc::new(RecordingChip::default());
        let serial = Serial::new(COM1, COM1_IRQ, irq.clone(), sink);
        (serial, irq)
    }

    fn out(serial: &Serial, register: u64, value: u8) {
        serial.write(COM1 + register, 1, value as u64);
    }

    fn inp(serial: &Serial, register: u64) -> u8 {
        serial.read(COM1 + register, 1) as u8
    }

    #[test]
    fn console_bytes_reach_the_sink() {
        let sent = Arc::new(Mutex::new(Vec::new()));
        let (serial, irq) = console(&sent);
        // The initialisation of the Linux early console: divisor 1, eight data
        // bits, FIFO reset, data terminal ready and request to send.
        out(&serial, LINE_CONTROL, 0x80);
        out(&serial, HOLDING, 0x01);
        out(&serial, INTERRUPT_ENABLE, 0x00);
        out(&serial, LINE_CONTROL, 0x03);
        out(&serial, IDENTIFICATION, 0x01);
        out(&serial, MODEM_CONTROL, 0x03);
        assert_eq!(inp(&serial, SCRATCH), 0);
        for byte in *b"Android\n" {
            assert_eq!(inp(&serial, LINE_STATUS) & (STATUS_EMPTY | STATUS_IDLE), STATUS_EMPTY | STATUS_IDLE);
            out(&serial, HOLDING, byte);
        }
        assert_eq!(*sent.lock().unwrap(), b"Android\n".to_vec());
        assert_eq!(irq.level(COM1_IRQ), Some(false));

        // Word access to the divisor and the line control register.
        out(&serial, LINE_CONTROL, 0x80);
        serial.write(COM1, 2, 0x0003);
        assert_eq!(serial.read(COM1, 2), 0x0003);
        out(&serial, LINE_CONTROL, 0x00);
        assert_eq!(inp(&serial, INTERRUPT_ENABLE), 0);
    }

    #[test]
    fn transmit_interrupt_is_acknowledged_by_the_identification_register() {
        let sent = Arc::new(Mutex::new(Vec::new()));
        let (serial, irq) = console(&sent);
        out(&serial, INTERRUPT_ENABLE, ENABLE_TRANSMIT);
        assert_eq!(inp(&serial, IDENTIFICATION) & 0x0f, CAUSE_NONE);
        assert_eq!(irq.level(COM1_IRQ), Some(false));

        out(&serial, HOLDING, b'x');
        assert_eq!(irq.level(COM1_IRQ), Some(true));
        // Reading the identification register reports the cause and ends the interrupt.
        assert_eq!(inp(&serial, IDENTIFICATION) & 0x0f, CAUSE_TRANSMIT);
        assert_eq!(irq.level(COM1_IRQ), Some(false));
        assert_eq!(inp(&serial, IDENTIFICATION) & 0x0f, CAUSE_NONE);
        assert_eq!(*sent.lock().unwrap(), b"x".to_vec());
    }

    #[test]
    fn received_bytes_raise_the_data_interrupt() {
        let sent = Arc::new(Mutex::new(Vec::new()));
        let (serial, irq) = console(&sent);
        out(&serial, INTERRUPT_ENABLE, ENABLE_RECEIVED);
        out(&serial, IDENTIFICATION, FIFO_ENABLE);
        assert_eq!(inp(&serial, LINE_STATUS), STATUS_EMPTY | STATUS_IDLE);

        serial.receive(b'a');
        serial.receive(b'b');
        assert_eq!(inp(&serial, LINE_STATUS), STATUS_EMPTY | STATUS_IDLE | STATUS_DATA);
        assert_eq!(inp(&serial, IDENTIFICATION) & 0x0f, CAUSE_RECEIVED);
        assert_eq!(irq.level(COM1_IRQ), Some(true));
        assert_eq!(inp(&serial, HOLDING), b'a');
        assert_eq!(irq.level(COM1_IRQ), Some(true));
        assert_eq!(inp(&serial, HOLDING), b'b');
        assert_eq!(inp(&serial, IDENTIFICATION) & 0x0f, CAUSE_NONE);
        assert_eq!(irq.level(COM1_IRQ), Some(false));
        assert_eq!(inp(&serial, HOLDING), 0);
    }

    #[test]
    fn overrun_is_reported_through_the_line_status_interrupt() {
        let sent = Arc::new(Mutex::new(Vec::new()));
        let (serial, irq) = console(&sent);
        out(&serial, INTERRUPT_ENABLE, ENABLE_RECEIVED | ENABLE_LINE);
        serial.receive(b'1');
        serial.receive(b'2');
        // The line status cause comes first; reading the line status clears the overrun flag.
        assert_eq!(inp(&serial, IDENTIFICATION) & 0x0f, CAUSE_LINE);
        assert_eq!(inp(&serial, LINE_STATUS), STATUS_EMPTY | STATUS_IDLE | STATUS_DATA | STATUS_OVERRUN);
        assert_eq!(inp(&serial, IDENTIFICATION) & 0x0f, CAUSE_RECEIVED);
        assert_eq!(inp(&serial, HOLDING), b'1');
        assert_eq!(inp(&serial, IDENTIFICATION) & 0x0f, CAUSE_NONE);
        assert_eq!(irq.level(COM1_IRQ), Some(false));

        // With the FIFO enabled all sixteen places are usable.
        out(&serial, IDENTIFICATION, FIFO_ENABLE);
        for byte in 0..16u8 {
            serial.receive(byte);
        }
        assert_eq!(inp(&serial, IDENTIFICATION), FIFO_ENABLED_BITS | CAUSE_RECEIVED);
        for byte in 0..16u8 {
            assert_eq!(inp(&serial, HOLDING) as u8, byte);
        }
        assert_eq!(inp(&serial, IDENTIFICATION), FIFO_ENABLED_BITS | CAUSE_NONE);
    }

    #[test]
    fn loopback_and_modem_lines() {
        let sent = Arc::new(Mutex::new(Vec::new()));
        let (serial, irq) = console(&sent);
        out(&serial, INTERRUPT_ENABLE, ENABLE_RECEIVED | ENABLE_MODEM);
        assert_eq!(inp(&serial, MODEM_STATUS), MODEM_CONNECTED);

        out(&serial, MODEM_CONTROL, CONTROL_LOOPBACK | 0x03);
        assert_eq!(irq.level(COM1_IRQ), Some(true));
        assert_eq!(inp(&serial, IDENTIFICATION) & 0x0f, CAUSE_MODEM);
        // Data set ready and clear to send are reported, data carrier detect changed.
        assert_eq!(inp(&serial, MODEM_STATUS), 0x38);
        assert_eq!(inp(&serial, MODEM_STATUS), 0x30);
        assert_eq!(irq.level(COM1_IRQ), Some(false));

        out(&serial, HOLDING, b'!');
        assert_eq!(irq.level(COM1_IRQ), Some(true));
        assert_eq!(inp(&serial, HOLDING), b'!');
        assert!(sent.lock().unwrap().is_empty());
        assert_eq!(inp(&serial, IDENTIFICATION) & 0x0f, CAUSE_NONE);
        assert_eq!(irq.level(COM1_IRQ), Some(false));
    }
}
