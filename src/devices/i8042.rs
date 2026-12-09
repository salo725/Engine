//! 8042 keyboard controller with its PS/2 keyboard and mouse.
//!
//! The controller has two registers: port 0x60 (data) and port 0x64 (a command
//! register on write, the status register on read). A byte written to 0x60 goes
//! to the keyboard, unless a controller command written to 0x64 claims it (the
//! control byte, or one of 0xd1..=0xd4). Data from both devices reaches the
//! guest through one output register: keyboard bytes raise interrupt 1, mouse
//! bytes interrupt 12 and the auxiliary-data status bit. There is one byte per
//! interrupt; when the guest reads a byte and the next byte of the same device
//! is already waiting, the line is pulsed so that the guest sees a new edge.
//!
//! The keyboard speaks scan set 2 and answers commands with 0xfa (ACK). While
//! the translation bit of the control byte is set the controller converts the
//! codes to scan set 1, the state in which PC firmware leaves the machine and
//! the one the Linux `atkbd` driver expects. Key repeat is done here, because
//! `atkbd` does not repeat keys in software.
//!
//! The mouse is an IntelliMouse: three byte packets with a wheel byte, id 3
//! once the guest has knocked 200/100/80 into the sample rate, id 0 before.
//! The Linux `psmouse` driver then binds to it as "Generic Wheel Mouse".
//! Reports are only made in stream mode, and only while reporting is enabled.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use crate::bus::IrqChip;
use crate::devices::{MachineControl, PortDevice, read_bytes, write_bytes};
use crate::sys;

/// Data port: to the keyboard (or a pending controller command), from the output register.
pub const DATA_PORT: u64 = 0x60;
/// Command port on write, status port on read.
pub const STATUS_PORT: u64 = 0x64;
/// Global system interrupt of the keyboard.
pub const KEYBOARD_IRQ: u32 = 1;
/// Global system interrupt of the auxiliary device (the mouse).
pub const MOUSE_IRQ: u32 = 12;

// Status register.
const OUTPUT_FULL: u8 = 0x01;
const INPUT_FULL: u8 = 0x02;
const SELF_TEST_PASSED: u8 = 0x04;
const LAST_WRITE_WAS_COMMAND: u8 = 0x08;
const KEYBOARD_UNLOCKED: u8 = 0x10;
const AUXILIARY_DATA: u8 = 0x20;

// Control byte.
const KEYBOARD_INTERRUPT: u8 = 0x01;
const MOUSE_INTERRUPT: u8 = 0x02;
const SYSTEM_FLAG: u8 = 0x04;
const KEYBOARD_DISABLED: u8 = 0x10;
const MOUSE_DISABLED: u8 = 0x20;
const TRANSLATION: u8 = 0x40;

/// Control byte as firmware leaves it: both ports enabled, both interrupts on,
/// translation to scan set 1 on.
const INITIAL_CONTROL: u8 = KEYBOARD_INTERRUPT | MOUSE_INTERRUPT | SYSTEM_FLAG | TRANSLATION;

// Controller commands.
const READ_CONTROL: u8 = 0x20;
const WRITE_CONTROL: u8 = 0x60;
const DISABLE_MOUSE: u8 = 0xa7;
const ENABLE_MOUSE: u8 = 0xa8;
const TEST_MOUSE: u8 = 0xa9;
const TEST_CONTROLLER: u8 = 0xaa;
const TEST_KEYBOARD: u8 = 0xab;
const DISABLE_KEYBOARD: u8 = 0xad;
const ENABLE_KEYBOARD: u8 = 0xae;
const READ_OUTPUT_PORT: u8 = 0xd0;
const WRITE_OUTPUT_PORT: u8 = 0xd1;
const WRITE_KEYBOARD_BUFFER: u8 = 0xd2;
const WRITE_MOUSE_BUFFER: u8 = 0xd3;
const WRITE_TO_MOUSE: u8 = 0xd4;
const A20_OFF: u8 = 0xdd;
const A20_ON: u8 = 0xdf;
const DIAGNOSTIC_PULSE: u8 = 0xee;

// Replies of the PS/2 devices.
const ACK: u8 = 0xfa;
const NAK: u8 = 0xfe;
const BAT_PASSED: u8 = 0xaa;
const ECHO: u8 = 0xee;

// Keyboard commands.
const SET_LEDS: u8 = 0xed;
const SELECT_SCAN_SET: u8 = 0xf0;
const KEYBOARD_ID: u8 = 0xf2;
const SET_REPEAT: u8 = 0xf3;
const ENABLE_SCANNING: u8 = 0xf4;
const DISABLE_SCANNING: u8 = 0xf5;
const SET_DEFAULTS: u8 = 0xf6;
const RESEND: u8 = 0xfe;
const RESET: u8 = 0xff;

// Mouse commands.
const SET_SCALE_1_TO_1: u8 = 0xe6;
const SET_SCALE_2_TO_1: u8 = 0xe7;
const SET_RESOLUTION: u8 = 0xe8;
const STATUS_REQUEST: u8 = 0xe9;
const STREAM_MODE: u8 = 0xea;
const POLL: u8 = 0xeb;
const RESET_WRAP_MODE: u8 = 0xec;
const SET_WRAP_MODE: u8 = 0xed;
const REMOTE_MODE: u8 = 0xf0;
const MOUSE_ID: u8 = 0xf2;
const SET_SAMPLE_RATE: u8 = 0xf3;
const REPORTING_ENABLE: u8 = 0xf4;
const REPORTING_DISABLE: u8 = 0xf5;

/// Bytes the keyboard may have on their way to the controller.
const KEYBOARD_QUEUE_BYTES: usize = 16;
/// Bytes the mouse may have on their way to the controller (16 packets).
const MOUSE_QUEUE_BYTES: usize = 64;

/// Milliseconds between repeats, for the five rate bits of the repeat byte
/// (30 down to 2 characters per second).
const REPEAT_PERIOD_MS: [u64; 32] = [
    33, 37, 42, 46, 50, 54, 58, 63, 67, 75, 83, 92, 100, 109, 116, 125, 133, 149, 167, 182, 200, 217, 232,
    250, 270, 303, 333, 370, 400, 435, 470, 500,
];
/// Milliseconds before the first repeat, for the two delay bits of the repeat byte.
const REPEAT_DELAY_MS: [u64; 4] = [250, 500, 750, 1000];
const DEFAULT_DELAY_NS: u64 = 500 * 1_000_000;
const DEFAULT_PERIOD_NS: u64 = 91 * 1_000_000;

/// Scan set 2 code of the key with scan set 1 code `i`, the table the Linux
/// `atkbd` driver uses for the same conversion.
const SET2_OF_SET1: [u8; 128] = [
    0, 118, 22, 30, 38, 37, 46, 54, 61, 62, 70, 69, 78, 85, 102, 13, 21, 29, 36, 45, 44, 53, 60, 67, 68, 77,
    84, 91, 90, 20, 28, 27, 35, 43, 52, 51, 59, 66, 75, 76, 82, 14, 18, 93, 26, 34, 33, 42, 50, 49, 58, 65, 73,
    74, 89, 124, 17, 41, 88, 5, 6, 4, 12, 3, 11, 2, 10, 1, 9, 119, 126, 108, 117, 125, 123, 107, 115, 116, 121,
    105, 114, 122, 112, 113, 127, 96, 97, 120, 7, 15, 23, 31, 39, 47, 55, 63, 71, 79, 86, 94, 8, 16, 24, 32, 40,
    48, 56, 64, 72, 80, 87, 111, 19, 25, 57, 81, 83, 92, 95, 98, 99, 100, 101, 103, 104, 106, 109, 110,
];

/// Scan set 2 make code of the key with scan set 1 code `code`, or 0 for a
/// code that no key has. The window needs it for the keys of the host.
pub fn set2_of_set1(code: u8) -> u8 {
    SET2_OF_SET1.get(usize::from(code)).copied().unwrap_or(0)
}

/// Scan set 1 code of the key with scan set 2 code `c`, or 0 when `c` is not a key code.
fn set1_of_set2(code: u8) -> u8 {
    SET2_OF_SET1.iter().position(|&set2| set2 == code).map_or(0, |set1| set1 as u8)
}

/// Whether a key repeats while it is held. Modifiers and the lock keys do not.
fn repeats(extended: bool, code: u8) -> bool {
    const LEFT_SHIFT: u8 = 0x12;
    const LEFT_CONTROL: u8 = 0x14;
    const LEFT_ALT: u8 = 0x11;
    const RIGHT_SHIFT: u8 = 0x59;
    const CAPS_LOCK: u8 = 0x58;
    const NUM_LOCK: u8 = 0x77;
    const SCROLL_LOCK: u8 = 0x7e;
    const LEFT_GUI: u8 = 0x1f;
    const RIGHT_GUI: u8 = 0x27;
    const APPLICATIONS: u8 = 0x2f;
    if extended {
        return !matches!(code, LEFT_CONTROL | LEFT_ALT | LEFT_GUI | RIGHT_GUI | APPLICATIONS);
    }
    !matches!(
        code,
        LEFT_SHIFT | RIGHT_SHIFT | LEFT_CONTROL | LEFT_ALT | CAPS_LOCK | NUM_LOCK | SCROLL_LOCK
    )
}

/// The scan set 2 keyboard: its command interface, the typematic timer and the
/// bytes waiting for the controller.
struct Keyboard {
    /// Whether key presses are reported (0xf4 / 0xf5).
    enabled: bool,
    leds: u8,
    delay_ns: u64,
    period_ns: u64,
    /// Command whose parameter byte is expected next.
    expect: Option<u8>,
    queue: VecDeque<u8>,
    /// Bytes of the last sequence sent, repeated on RESEND.
    last: Vec<u8>,
    /// Key that repeats while it is held, as (extended, code).
    repeat: Option<(bool, u8)>,
    next_repeat_ns: u64,
}

impl Keyboard {
    fn new() -> Self {
        Keyboard {
            enabled: true,
            leds: 0,
            delay_ns: DEFAULT_DELAY_NS,
            period_ns: DEFAULT_PERIOD_NS,
            expect: None,
            queue: VecDeque::new(),
            last: Vec::new(),
            repeat: None,
            next_repeat_ns: 0,
        }
    }

    fn send(&mut self, bytes: &[u8]) {
        self.last.clear();
        self.last.extend_from_slice(bytes);
        for byte in bytes {
            if self.queue.len() < KEYBOARD_QUEUE_BYTES {
                self.queue.push_back(*byte);
            }
        }
    }

    fn load_defaults(&mut self) {
        self.leds = 0;
        self.delay_ns = DEFAULT_DELAY_NS;
        self.period_ns = DEFAULT_PERIOD_NS;
    }

    fn command(&mut self, byte: u8) {
        if let Some(command) = self.expect.take() {
            match command {
                SET_LEDS => self.leds = byte & 0x07,
                SET_REPEAT => {
                    self.delay_ns = REPEAT_DELAY_MS[((byte >> 6) & 3) as usize] * 1_000_000;
                    self.period_ns = REPEAT_PERIOD_MS[(byte & 0x1f) as usize] * 1_000_000;
                }
                SELECT_SCAN_SET if byte == 2 => {}
                SELECT_SCAN_SET => {
                    self.send(&[ACK, 2]);
                    return;
                }
                _ => {}
            }
            self.send(&[ACK]);
            return;
        }
        match byte {
            SET_LEDS | SELECT_SCAN_SET | SET_REPEAT => {
                self.expect = Some(byte);
                self.send(&[ACK]);
            }
            KEYBOARD_ID => self.send(&[ACK, 0xab, 0x83]),
            ENABLE_SCANNING => {
                self.enabled = true;
                self.send(&[ACK]);
            }
            DISABLE_SCANNING => {
                self.enabled = false;
                self.repeat = None;
                self.send(&[ACK]);
            }
            SET_DEFAULTS => {
                self.load_defaults();
                self.enabled = true;
                self.send(&[ACK]);
            }
            RESET => {
                self.load_defaults();
                self.enabled = true;
                self.queue.clear();
                self.repeat = None;
                self.send(&[ACK, BAT_PASSED]);
            }
            RESEND => {
                if self.last.is_empty() {
                    self.send(&[NAK]);
                } else {
                    let last = self.last.clone();
                    self.send(&last);
                }
            }
            ECHO => self.send(&[ECHO]),
            0xf8..=0xfd => self.send(&[ACK]),
            _ => self.send(&[NAK]),
        }
    }

    /// Reports a key press or release. `code` is the scan set 2 code.
    fn key(&mut self, extended: bool, code: u8, pressed: bool, now_ns: u64) {
        if !self.enabled {
            return;
        }
        let mut bytes = Vec::with_capacity(3);
        if extended {
            bytes.push(0xe0);
        }
        if !pressed {
            bytes.push(0xf0);
        }
        bytes.push(code);
        self.send(&bytes);
        if !repeats(extended, code) {
            return;
        }
        if pressed {
            self.repeat = Some((extended, code));
            self.next_repeat_ns = now_ns + self.delay_ns;
        } else if self.repeat == Some((extended, code)) {
            self.repeat = None;
        }
    }

    /// Queues a sequence of bytes as they are, for keys without a make/break
    /// pair of their own (Pause, Print Screen).
    fn sequence(&mut self, bytes: &[u8]) {
        if self.enabled {
            self.send(bytes);
        }
    }

    /// Emits the repeats that are due at `now_ns`.
    fn tick(&mut self, now_ns: u64) {
        if !self.enabled {
            return;
        }
        let Some((extended, code)) = self.repeat else { return };
        let mut sent = 0;
        while now_ns >= self.next_repeat_ns && self.queue.len() + 3 <= KEYBOARD_QUEUE_BYTES && sent < 4 {
            self.next_repeat_ns += self.period_ns;
            self.last.clear();
            if extended {
                self.last.push(0xe0);
                self.queue.push_back(0xe0);
            }
            self.last.push(code);
            self.queue.push_back(code);
            sent += 1;
        }
        if sent == 4 && now_ns >= self.next_repeat_ns {
            self.next_repeat_ns = now_ns + self.period_ns;
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MouseMode {
    Stream,
    Remote,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Expected {
    Resolution,
    SampleRate,
}

/// The IntelliMouse behind the auxiliary port.
struct Mouse {
    resolution: u8,
    sample_rate: u8,
    scaling_2_to_1: bool,
    mode: MouseMode,
    enabled: bool,
    id: u8,
    expected: Option<Expected>,
    /// The two sample rates before the next one, for the IntelliMouse knock.
    history: [u8; 2],
    buttons: u8,
    buttons_reported: u8,
    /// Movement and wheel counts not yet reported, in mouse counts (y grows upwards).
    dx: i32,
    dy: i32,
    wheel: i32,
    queue: VecDeque<u8>,
    last_packet: Option<[u8; 4]>,
}

impl Mouse {
    fn new() -> Self {
        Mouse {
            resolution: 2,
            sample_rate: 100,
            scaling_2_to_1: false,
            mode: MouseMode::Stream,
            enabled: false,
            id: 0,
            expected: None,
            history: [0, 0],
            buttons: 0,
            buttons_reported: 0,
            dx: 0,
            dy: 0,
            wheel: 0,
            queue: VecDeque::new(),
            last_packet: None,
        }
    }

    fn send(&mut self, bytes: &[u8]) {
        for byte in bytes {
            if self.queue.len() < MOUSE_QUEUE_BYTES {
                self.queue.push_back(*byte);
            }
        }
    }

    fn load_defaults(&mut self) {
        self.resolution = 2;
        self.sample_rate = 100;
        self.scaling_2_to_1 = false;
        self.mode = MouseMode::Stream;
        self.enabled = false;
        self.expected = None;
        self.clear_counts();
    }

    fn clear_counts(&mut self) {
        self.dx = 0;
        self.dy = 0;
        self.wheel = 0;
    }

    fn command(&mut self, byte: u8) {
        match self.expected.take() {
            Some(Expected::Resolution) => {
                self.resolution = byte & 0x03;
                self.send(&[ACK]);
                return;
            }
            Some(Expected::SampleRate) => {
                // The knock that switches a plain PS/2 mouse into an IntelliMouse.
                if self.history == [200, 100] && byte == 80 {
                    self.id = 3;
                }
                self.history = [self.history[1], byte];
                self.sample_rate = byte;
                self.send(&[ACK]);
                return;
            }
            None => {}
        }
        match byte {
            SET_SCALE_1_TO_1 => {
                self.scaling_2_to_1 = false;
                self.send(&[ACK]);
            }
            SET_SCALE_2_TO_1 => {
                self.scaling_2_to_1 = true;
                self.send(&[ACK]);
            }
            SET_RESOLUTION => {
                self.expected = Some(Expected::Resolution);
                self.send(&[ACK]);
            }
            STATUS_REQUEST => {
                let status = [ACK, self.buttons & 0x07, self.resolution, self.sample_rate];
                self.send(&status);
            }
            STREAM_MODE => {
                self.mode = MouseMode::Stream;
                self.send(&[ACK]);
            }
            POLL => {
                let packet = self.take_packet().unwrap_or([0x08, 0, 0, 0]);
                self.last_packet = Some(packet);
                let mut reply = Vec::with_capacity(5);
                reply.push(ACK);
                reply.extend_from_slice(&packet);
                self.send(&reply);
            }
            RESET_WRAP_MODE | SET_WRAP_MODE => self.send(&[ACK]),
            REMOTE_MODE => {
                self.mode = MouseMode::Remote;
                self.send(&[ACK]);
            }
            MOUSE_ID => self.send(&[ACK, self.id]),
            SET_SAMPLE_RATE => {
                self.expected = Some(Expected::SampleRate);
                self.send(&[ACK]);
            }
            REPORTING_ENABLE => {
                self.enabled = true;
                self.clear_counts();
                self.send(&[ACK]);
            }
            REPORTING_DISABLE => {
                self.enabled = false;
                self.send(&[ACK]);
            }
            SET_DEFAULTS => {
                self.load_defaults();
                self.send(&[ACK]);
            }
            RESEND => match self.last_packet {
                Some(packet) => self.send(&packet),
                None => self.send(&[NAK]),
            },
            RESET => {
                self.load_defaults();
                self.id = 0;
                self.history = [0, 0];
                self.buttons_reported = self.buttons;
                self.send(&[ACK, BAT_PASSED, 0x00]);
            }
            _ => self.send(&[NAK]),
        }
    }

    /// Adds movement in screen coordinates (y grows downwards).
    fn move_by(&mut self, dx: i32, dy: i32) {
        self.dx = (self.dx + dx).clamp(-100_000, 100_000);
        self.dy = (self.dy - dy).clamp(-100_000, 100_000);
    }

    /// `buttons`: bit 0 left, bit 1 right, bit 2 middle.
    fn set_buttons(&mut self, buttons: u8) {
        self.buttons = buttons & 0x07;
    }

    /// Positive steps scroll upwards.
    fn add_wheel(&mut self, steps: i32) {
        self.wheel = (self.wheel + steps).clamp(-127, 127);
    }

    /// Converts raw counts to the counts of a 2:1 scaling mouse (1 → 1, 2 → 1,
    /// 3 → 3, 4 → 6 and three more per count).
    fn scale(count: i32) -> i32 {
        let scaled = match count.abs() {
            0 => 0,
            1 | 2 => 1,
            n => 3 * (n - 2),
        };
        count.signum() * scaled
    }

    /// Takes the pending movement, buttons and one wheel step as a packet.
    fn take_packet(&mut self) -> Option<[u8; 4]> {
        let idle = self.dx == 0 && self.dy == 0 && self.wheel == 0 && self.buttons == self.buttons_reported;
        if idle {
            return None;
        }
        let mut dx = self.dx;
        let mut dy = self.dy;
        if self.scaling_2_to_1 {
            dx = Mouse::scale(dx);
            dy = Mouse::scale(dy);
        }
        self.dx = 0;
        self.dy = 0;
        // A byte carries -255..=255; what does not fit waits for the next packet.
        if dx > 255 {
            self.dx = dx - 255;
            dx = 255;
        } else if dx < -255 {
            self.dx = dx + 255;
            dx = -255;
        }
        if dy > 255 {
            self.dy = dy - 255;
            dy = 255;
        } else if dy < -255 {
            self.dy = dy + 255;
            dy = -255;
        }
        let step = self.wheel.signum();
        self.wheel -= step;
        self.buttons_reported = self.buttons;
        let mut first = 0x08 | (self.buttons & 0x07);
        if dy < 0 {
            first |= 0x20;
        }
        if dx < 0 {
            first |= 0x10;
        }
        Some([first, dx as u8, dy as u8, (-step) as u8])
    }

    /// Starts reports in stream mode until nothing is left to report or the
    /// queue is full. Movement that does not fit into one packet and further
    /// wheel notches go into packets of their own.
    fn service(&mut self) {
        if self.mode != MouseMode::Stream || !self.enabled {
            return;
        }
        while self.queue.len() + 4 <= MOUSE_QUEUE_BYTES {
            let Some(packet) = self.take_packet() else { break };
            self.last_packet = Some(packet);
            self.queue.extend(packet);
        }
    }
}

/// Which device put the byte into the output register.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Source {
    Keyboard,
    Mouse,
    Controller,
}

struct State {
    control: u8,
    output: Option<(u8, Source)>,
    /// Bytes the guest put into the output register itself (0xd2, 0xd3);
    /// they are passed on untranslated.
    injected: VecDeque<(u8, Source)>,
    /// Controller command waiting for its byte on the data port.
    pending: Option<u8>,
    command_write: bool,
    a20: bool,
    /// A break prefix (0xf0) was translated; the next code gets its bit 7.
    break_pending: bool,
    keyboard: Keyboard,
    mouse: Mouse,
    /// Levels last driven on interrupts 1 and 12.
    levels: [bool; 2],
}

impl State {
    fn new() -> Self {
        State {
            control: INITIAL_CONTROL,
            output: None,
            injected: VecDeque::new(),
            pending: None,
            command_write: false,
            a20: true,
            break_pending: false,
            keyboard: Keyboard::new(),
            mouse: Mouse::new(),
            levels: [false, false],
        }
    }

    fn status(&self) -> u8 {
        let mut status = SELF_TEST_PASSED | KEYBOARD_UNLOCKED;
        if let Some((_, source)) = self.output {
            status |= OUTPUT_FULL;
            if source == Source::Mouse {
                status |= AUXILIARY_DATA;
            }
        }
        if self.command_write {
            status |= LAST_WRITE_WAS_COMMAND;
        }
        status
    }

    /// The controller's output port: bit 0 releases the reset line, bit 1 is A20,
    /// bits 2..=5 are the idle (high) clock and data lines of both devices.
    fn output_port(&self) -> u8 {
        0x3d | ((self.a20 as u8) << 1)
    }

    fn load(&mut self, byte: u8, source: Source) {
        self.output = Some((byte, source));
    }

    /// Converts a keyboard byte to scan set 1 while translation is on.
    /// Prefixes and replies pass through, the break prefix disappears and
    /// leaves its mark on the code that follows it.
    fn translate(&mut self, byte: u8) -> Option<u8> {
        if self.control & TRANSLATION == 0 {
            return Some(byte);
        }
        match byte {
            0xe0 | 0xe1 | 0xf1 | 0xf2 => Some(byte),
            0xf0 => {
                self.break_pending = true;
                None
            }
            ACK | NAK | BAT_PASSED | 0xff => Some(byte),
            code if code < 0x80 => {
                let set1 = set1_of_set2(code);
                if set1 == 0 {
                    return Some(code);
                }
                if self.break_pending {
                    self.break_pending = false;
                    Some(set1 | 0x80)
                } else {
                    Some(set1)
                }
            }
            _ => Some(byte),
        }
    }

    fn set_control(&mut self, byte: u8) {
        let previous = self.control;
        self.control = byte & 0x7f;
        if self.control & KEYBOARD_DISABLED != 0 && previous & KEYBOARD_DISABLED == 0 {
            self.keyboard.queue.clear();
            self.keyboard.repeat = None;
        }
        if self.control & MOUSE_DISABLED != 0 && previous & MOUSE_DISABLED == 0 {
            self.mouse.queue.clear();
        }
        if self.control & TRANSLATION == 0 {
            self.break_pending = false;
        }
    }

    /// Moves the next waiting byte into a free output register: first what the
    /// guest put there itself, then keyboard bytes (translated), then mouse
    /// bytes. Returns whether a byte was loaded.
    fn fill(&mut self) -> bool {
        if self.output.is_some() {
            return false;
        }
        if let Some(injected) = self.injected.pop_front() {
            self.output = Some(injected);
            return true;
        }
        if self.control & KEYBOARD_DISABLED == 0 {
            while let Some(byte) = self.keyboard.queue.pop_front() {
                if let Some(byte) = self.translate(byte) {
                    self.load(byte, Source::Keyboard);
                    return true;
                }
            }
        }
        if self.control & MOUSE_DISABLED == 0 {
            if let Some(byte) = self.mouse.queue.pop_front() {
                self.load(byte, Source::Mouse);
                return true;
            }
        }
        false
    }

    /// Follows the output register with the interrupt lines. A line that stays
    /// high after a new byte was loaded is pulsed, so that every byte is a
    /// new edge for the guest.
    fn sync_irqs(&mut self, irq: &dyn IrqChip, loaded: bool) {
        let active = [
            matches!(self.output, Some((_, Source::Keyboard)))
                && self.control & (KEYBOARD_INTERRUPT | KEYBOARD_DISABLED) == KEYBOARD_INTERRUPT,
            matches!(self.output, Some((_, Source::Mouse)))
                && self.control & (MOUSE_INTERRUPT | MOUSE_DISABLED) == MOUSE_INTERRUPT,
        ];
        for (index, gsi) in [KEYBOARD_IRQ, MOUSE_IRQ].into_iter().enumerate() {
            if active[index] != self.levels[index] {
                irq.set_irq(gsi, active[index]);
            } else if active[index] && loaded {
                irq.set_irq(gsi, false);
                irq.set_irq(gsi, true);
            }
        }
        self.levels = active;
    }
}

/// 8042 controller with keyboard and mouse.
pub struct Ps2Controller {
    irq: Arc<dyn IrqChip>,
    control: Arc<dyn MachineControl>,
    state: Mutex<State>,
}

impl Ps2Controller {
    pub fn new(irq: Arc<dyn IrqChip>, control: Arc<dyn MachineControl>) -> Self {
        Ps2Controller { irq, control, state: Mutex::new(State::new()) }
    }

    /// Whether A20 is enabled through the controller (0xdd / 0xdf, 0xd1).
    pub fn a20_is_enabled(&self) -> bool {
        self.state.lock().unwrap().a20
    }

    /// Reports a key press or release. `code` is the scan set 2 make code.
    /// A disabled keyboard interface does not take any notice of the key.
    pub fn key(&self, extended: bool, code: u8, pressed: bool) {
        self.key_at(extended, code, pressed, sys::now_ns());
    }

    fn key_at(&self, extended: bool, code: u8, pressed: bool, now_ns: u64) {
        let mut state = self.state.lock().unwrap();
        if state.control & KEYBOARD_DISABLED != 0 {
            return;
        }
        state.keyboard.key(extended, code, pressed, now_ns);
        let loaded = state.fill();
        state.sync_irqs(&*self.irq, loaded);
    }

    /// Queues scan set 2 bytes as they are (Pause, Print Screen).
    pub fn sequence(&self, bytes: &[u8]) {
        let mut state = self.state.lock().unwrap();
        if state.control & KEYBOARD_DISABLED != 0 {
            return;
        }
        state.keyboard.sequence(bytes);
        let loaded = state.fill();
        state.sync_irqs(&*self.irq, loaded);
    }

    /// Moves the mouse by `dx`/`dy` pixels, y towards the bottom of the screen.
    /// The movement is reported by the next [`tick`](Self::tick), together
    /// with the buttons and wheel notches set since.
    pub fn mouse_move(&self, dx: i32, dy: i32) {
        self.state.lock().unwrap().mouse.move_by(dx, dy);
    }

    /// Sets the mouse buttons: bit 0 left, bit 1 right, bit 2 middle.
    pub fn mouse_buttons(&self, buttons: u8) {
        self.state.lock().unwrap().mouse.set_buttons(buttons);
    }

    /// Scrolls `steps` notches; positive values scroll upwards.
    pub fn mouse_wheel(&self, steps: i32) {
        self.state.lock().unwrap().mouse.add_wheel(steps);
    }

    /// Advances the typematic timer and starts the mouse report for the input
    /// since the last call. The machine loop calls it on every round trip.
    pub fn tick(&self, now_ns: u64) {
        let mut state = self.state.lock().unwrap();
        state.keyboard.tick(now_ns);
        state.mouse.service();
        let loaded = state.fill();
        state.sync_irqs(&*self.irq, loaded);
    }

    fn data_read(&self) -> u8 {
        let mut state = self.state.lock().unwrap();
        let value = state.output.take().map(|(byte, _)| byte).unwrap_or(0);
        let loaded = state.fill();
        state.sync_irqs(&*self.irq, loaded);
        value
    }

    fn data_write(&self, byte: u8) {
        let mut reset = false;
        {
            let mut state = self.state.lock().unwrap();
            state.command_write = false;
            match state.pending.take() {
                Some(WRITE_CONTROL) => state.set_control(byte),
                Some(WRITE_OUTPUT_PORT) => {
                    state.a20 = byte & 0x02 != 0;
                    reset = byte & 0x01 == 0;
                }
                Some(WRITE_KEYBOARD_BUFFER) => state.injected.push_back((byte, Source::Keyboard)),
                Some(WRITE_MOUSE_BUFFER) => state.injected.push_back((byte, Source::Mouse)),
                Some(WRITE_TO_MOUSE) => state.mouse.command(byte),
                _ => state.keyboard.command(byte),
            }
            state.mouse.service();
            let loaded = state.fill();
            state.sync_irqs(&*self.irq, loaded);
        }
        // A zero on the reset line of the output port holds the machine in reset.
        if reset {
            self.control.reset();
        }
    }

    fn command(&self, byte: u8) {
        let mut reset = false;
        {
            let mut state = self.state.lock().unwrap();
            state.command_write = true;
            match byte {
                READ_CONTROL => {
                    let control = state.control;
                    state.load(control, Source::Controller);
                }
                WRITE_CONTROL | WRITE_OUTPUT_PORT | WRITE_KEYBOARD_BUFFER | WRITE_MOUSE_BUFFER
                | WRITE_TO_MOUSE => state.pending = Some(byte),
                DISABLE_MOUSE => {
                    state.control |= MOUSE_DISABLED;
                    state.mouse.queue.clear();
                }
                ENABLE_MOUSE => state.control &= !MOUSE_DISABLED,
                TEST_MOUSE | TEST_KEYBOARD => state.load(0x00, Source::Controller),
                TEST_CONTROLLER => state.load(0x55, Source::Controller),
                DISABLE_KEYBOARD => {
                    state.control |= KEYBOARD_DISABLED;
                    state.keyboard.queue.clear();
                    state.keyboard.repeat = None;
                }
                ENABLE_KEYBOARD => state.control &= !KEYBOARD_DISABLED,
                READ_OUTPUT_PORT => {
                    let value = state.output_port();
                    state.load(value, Source::Controller);
                }
                A20_OFF => state.a20 = false,
                A20_ON => state.a20 = true,
                DIAGNOSTIC_PULSE => state.load(ECHO, Source::Controller),
                // Pulse output port lines low: the bits that are zero name the
                // lines, bit 0 is the reset line.
                0xf0..=0xff => reset = byte & 0x01 == 0,
                _ => {}
            }
            let loaded = state.fill();
            state.sync_irqs(&*self.irq, loaded);
        }
        if reset {
            self.control.reset();
        }
    }
}

impl PortDevice for Ps2Controller {
    fn read(&self, port: u64, size: u32) -> u64 {
        read_bytes(port, size, |port| match port {
            DATA_PORT => self.data_read(),
            STATUS_PORT => self.state.lock().unwrap().status(),
            _ => 0,
        })
    }

    fn write(&self, port: u64, size: u32, value: u64) {
        write_bytes(port, size, value, |port, byte| match port {
            DATA_PORT => self.data_write(byte),
            STATUS_PORT => self.command(byte),
            _ => {}
        });
    }
}

#[cfg(test)]
mod tests;
