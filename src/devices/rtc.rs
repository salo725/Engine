//! Real time clock with the register layout of the Motorola MC146818.
//!
//! The guest reaches the 128 registers through two ports: it writes the
//! register number to port 0x70 and reads or writes the data through port
//! 0x71. The time comes from the host clock: the model keeps the difference
//! between the guest time and the host's monotonic clock, so the date only
//! has to be converted when it is read or set. Ten registers hold the date
//! and time, two hold the status, one the valid RAM flag, and the rest is
//! battery-backed memory that survives a reset. The century lives in
//! register 0x32, which the firmware tables of the machine announce to the
//! guest.
//!
//! What is not modelled: the periodic, alarm and update-ended interrupts
//! (Linux's `rtc-cmos` does not need them unless an alarm is programmed) and
//! the square wave output.

use std::sync::Mutex;

use crate::devices::PortDevice;
use crate::sys;

/// Port that holds the register number.
pub const ADDRESS_PORT: u64 = 0x70;
/// Port through which the register is read or written.
pub const DATA_PORT: u64 = 0x71;

// Registers with the time.
const SECONDS: usize = 0;
const SECONDS_ALARM: usize = 1;
const MINUTES: usize = 2;
const MINUTES_ALARM: usize = 3;
const HOURS: usize = 4;
const HOURS_ALARM: usize = 5;
const DAY_OF_WEEK: usize = 6;
const DAY_OF_MONTH: usize = 7;
const MONTH: usize = 8;
const YEAR: usize = 9;
const STATUS_A: usize = 10;
const STATUS_B: usize = 11;
const STATUS_C: usize = 12;
const STATUS_D: usize = 13;
/// Register that holds the century (20 for the years 2000 to 2099).
pub const CENTURY_REGISTER: usize = 0x32;

// Status A: 32.768 kHz time base, divider for the 32 kHz signal, 1024 Hz
// periodic rate. Bit 7 is the update-in-progress flag.
const STATUS_A_RESET: u8 = 0x26;
const UPDATE_IN_PROGRESS: u8 = 0x80;
// Divider selection bits: 010 is the only setting that lets the clock run.
const DIVIDER_RUNNING: u8 = 0x20;
const DIVIDER_MASK: u8 = 0x70;

// Status B bits.
const B_24_HOUR: u8 = 0x02;
const B_BINARY: u8 = 0x04;
const B_SET: u8 = 0x80;
// The Linux driver refuses the clock unless it runs in 24-hour mode.
const STATUS_B_RESET: u8 = B_24_HOUR;
const STATUS_D_VALID: u8 = 0x80;

const NS_PER_SECOND: i128 = 1_000_000_000;
const NS_PER_DAY: i128 = 86_400 * NS_PER_SECOND;
/// Before every full second the chip copies the time into the registers and
/// reports the update for this long.
const UPDATE_DURATION_NS: u128 = 244_000;

/// Days from 1970-01-01 to `year`-`month`-`day` of the proleptic Gregorian
/// calendar (negative for earlier dates).
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400; // year within the era, [0, 399]
    let mp = (month as i64 + 9) % 12; // March-based month, [0, 11]
    let doy = (153 * mp + 2) / 5 + day as i64 - 1; // day within the year, [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // day within the era, [0, 146096]
    era * 146_097 + doe - 719_468
}

/// Inverse of [`days_from_civil`]: year, month and day of a day count.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32; // [1, 31]
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32; // [1, 12]
    (if month <= 2 { y + 1 } else { y }, month, day)
}

/// A broken-down time. `weekday` counts from Sunday (1) like the clock's
/// day-of-week register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Time {
    year: i64,
    month: u32,
    day: u32,
    weekday: u32,
    hour: u32,
    minute: u32,
    second: u32,
    /// Nanoseconds within the second.
    nanos: u32,
}

impl Time {
    fn from_ns(ns: i128) -> Self {
        let seconds = ns.div_euclid(NS_PER_SECOND);
        let days = (seconds.div_euclid(86_400)) as i64;
        let of_day = seconds.rem_euclid(86_400);
        let (year, month, day) = civil_from_days(days);
        Time {
            year,
            month,
            day,
            // 1970-01-01 was a Thursday.
            weekday: ((days.rem_euclid(7) + 4) % 7 + 1) as u32,
            hour: (of_day / 3600) as u32,
            minute: (of_day % 3600 / 60) as u32,
            second: (of_day % 60) as u32,
            nanos: ns.rem_euclid(NS_PER_SECOND) as u32,
        }
    }

    /// Nanoseconds since 1970-01-01T00:00:00, without the fraction of the second.
    fn to_ns(&self) -> i128 {
        let day = days_from_civil(self.year, self.month, self.day);
        day as i128 * NS_PER_DAY
            + (self.hour as i128 * 3600 + self.minute as i128 * 60 + self.second as i128) * NS_PER_SECOND
    }
}

struct Clock {
    /// Guest time minus the host's monotonic clock, in nanoseconds.
    offset_ns: i128,
    /// Time held while the SET bit of status B is set.
    held: Option<i128>,
    /// Alarms, status and battery-backed memory; the time registers are computed.
    registers: [u8; 128],
    /// Register selected through the address port.
    address: usize,
}

impl Clock {
    /// A clock showing the host's wall-clock time, reset as after a power failure.
    fn new() -> Self {
        let realtime = sys::realtime_ns() as i128;
        let mut registers = [0u8; 128];
        registers[STATUS_A] = STATUS_A_RESET;
        registers[STATUS_B] = STATUS_B_RESET;
        Clock { offset_ns: realtime - sys::now_ns() as i128, held: None, registers, address: 0 }
    }

    fn time_ns(&self) -> i128 {
        match self.held {
            Some(held) => held,
            None => sys::now_ns() as i128 + self.offset_ns,
        }
    }

    fn binary(&self) -> bool {
        self.registers[STATUS_B] & B_BINARY != 0
    }

    fn encode(&self, value: u32) -> u8 {
        if self.binary() {
            value as u8
        } else {
            (((value / 10) << 4) | (value % 10)) as u8
        }
    }

    fn decode(&self, value: u8) -> u32 {
        if self.binary() {
            value as u32
        } else {
            ((value >> 4) * 10 + (value & 0x0f)) as u32
        }
    }

    /// Reads one of the ten time registers.
    fn read_time(&self, register: usize) -> u8 {
        let time = Time::from_ns(self.time_ns());
        match register {
            SECONDS => self.encode(time.second),
            MINUTES => self.encode(time.minute),
            HOURS if self.registers[STATUS_B] & B_24_HOUR != 0 => self.encode(time.hour),
            HOURS => {
                // 12-hour mode: bit 7 is set after noon, 12 stands for noon and midnight.
                let hour = match time.hour % 12 {
                    0 => 12,
                    other => other,
                };
                self.encode(hour) | if time.hour >= 12 { 0x80 } else { 0 }
            }
            DAY_OF_WEEK => self.encode(time.weekday),
            DAY_OF_MONTH => self.encode(time.day),
            MONTH => self.encode(time.month),
            YEAR => self.encode((time.year.rem_euclid(100)) as u32),
            CENTURY_REGISTER => self.encode((time.year.div_euclid(100)) as u32),
            _ => 0,
        }
    }

    /// Writes one of the ten time registers; the other fields keep their value.
    fn write_time(&mut self, register: usize, value: u8) {
        let mut time = Time::from_ns(self.time_ns());
        match register {
            SECONDS => time.second = self.decode(value),
            MINUTES => time.minute = self.decode(value),
            HOURS if self.registers[STATUS_B] & B_24_HOUR != 0 => time.hour = self.decode(value),
            HOURS => {
                let hour = match self.decode(value & 0x7f) % 12 {
                    0 => 12,
                    other => other,
                };
                time.hour = hour % 12 + if value & 0x80 != 0 { 12 } else { 0 };
            }
            DAY_OF_WEEK => (),
            DAY_OF_MONTH => time.day = self.decode(value),
            MONTH => time.month = self.decode(value),
            YEAR => time.year = time.year.div_euclid(100) * 100 + self.decode(value) as i64,
            CENTURY_REGISTER => time.year = time.year.rem_euclid(100) + self.decode(value) as i64 * 100,
            _ => return,
        }
        time.nanos = 0;
        let ns = time.to_ns();
        match self.held {
            Some(_) => self.held = Some(ns),
            None => self.offset_ns = ns - sys::now_ns() as i128,
        }
    }

    /// Status register A for the guest time `time_ns`: the stored setting and,
    /// during the last 244 us of a running second, the update-in-progress flag.
    fn status_a(&self, time_ns: i128) -> u8 {
        let mut value = self.registers[STATUS_A] & 0x7f;
        let running = self.registers[STATUS_A] & DIVIDER_MASK == DIVIDER_RUNNING;
        let before_second = NS_PER_SECOND - time_ns.rem_euclid(NS_PER_SECOND);
        if self.held.is_none() && running && before_second <= UPDATE_DURATION_NS as i128 {
            value |= UPDATE_IN_PROGRESS;
        }
        value
    }

    fn read(&mut self, register: usize) -> u8 {
        match register {
            SECONDS..=YEAR | CENTURY_REGISTER => self.read_time(register),
            STATUS_A => self.status_a(self.time_ns()),
            STATUS_C => 0,
            STATUS_D => STATUS_D_VALID,
            _ => self.registers[register],
        }
    }

    fn write(&mut self, register: usize, value: u8) {
        match register {
            SECONDS..=YEAR | CENTURY_REGISTER => self.write_time(register, value),
            STATUS_A => self.registers[STATUS_A] = value & 0x7f,
            STATUS_B => {
                let was_held = self.registers[STATUS_B] & B_SET != 0;
                self.registers[STATUS_B] = value;
                match (was_held, value & B_SET != 0) {
                    (false, true) => self.held = Some(self.time_ns()),
                    (true, false) => {
                        // The guest has set the time: continue from it.
                        self.offset_ns = self.held.take().unwrap() - sys::now_ns() as i128;
                    }
                    _ => {}
                }
            }
            // Read-only: the interrupt flags and the valid RAM flag.
            STATUS_C | STATUS_D => {}
            _ => self.registers[register] = value,
        }
    }
}

/// The real time clock. Map [`ADDRESS_PORT`] and [`DATA_PORT`] to it.
pub struct Rtc {
    clock: Mutex<Clock>,
}

impl Default for Rtc {
    fn default() -> Self {
        Self::new()
    }
}

impl Rtc {
    /// Creates the clock showing the host's wall-clock time.
    pub fn new() -> Self {
        Rtc { clock: Mutex::new(Clock::new()) }
    }

    /// Reads the register that the address port selected.
    pub fn read_selected(&self) -> u8 {
        let mut clock = self.clock.lock().unwrap();
        let address = clock.address;
        clock.read(address)
    }

    /// Writes the register that the address port selected.
    pub fn write_selected(&self, value: u8) {
        let mut clock = self.clock.lock().unwrap();
        let address = clock.address;
        clock.write(address, value);
    }
}

impl PortDevice for Rtc {
    fn read(&self, port: u64, size: u32) -> u64 {
        crate::devices::read_bytes(port, size, |port| match port {
            ADDRESS_PORT => 0,
            DATA_PORT => self.read_selected(),
            _ => 0,
        })
    }

    fn write(&self, port: u64, size: u32, value: u64) {
        crate::devices::write_bytes(port, size, value, |port, byte| match port {
            // Bit 7 of the address port masks the non-maskable interrupt; the
            // machine has no source for one, so the bit is ignored.
            ADDRESS_PORT => self.clock.lock().unwrap().address = (byte & 0x7f) as usize,
            DATA_PORT => self.write_selected(byte),
            _ => {}
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn select(rtc: &Rtc, register: usize) {
        rtc.write(ADDRESS_PORT, 1, register as u64);
    }

    fn read(rtc: &Rtc, register: usize) -> u8 {
        select(rtc, register);
        rtc.read(DATA_PORT, 1) as u8
    }

    fn write(rtc: &Rtc, register: usize, value: u8) {
        select(rtc, register);
        rtc.write(DATA_PORT, 1, value as u64);
    }

    /// Sets the time the way Linux does: hold the clock, write the registers,
    /// release it.
    fn set(rtc: &Rtc, values: &[(usize, u8)]) {
        let control = read(rtc, STATUS_B);
        write(rtc, STATUS_B, control | B_SET);
        for &(register, value) in values {
            write(rtc, register, value);
        }
        write(rtc, STATUS_B, control);
    }

    #[test]
    fn calendar_conversions_round_trip() {
        assert_eq!(days_from_civil(1970, 1, 1), 0);
        assert_eq!(Time::from_ns(0), Time { year: 1970, month: 1, day: 1, weekday: 5, hour: 0, minute: 0, second: 0, nanos: 0 });
        assert_eq!(days_from_civil(2000, 3, 1), 11_017);
        assert_eq!(days_from_civil(1999, 12, 31), 10_956);
        for days in [-1_000_000i64, -719_469, -1, 0, 1, 10_956, 11_016, 11_017, 20_000, 3_652_059] {
            let (year, month, day) = civil_from_days(days);
            assert_eq!(days_from_civil(year, month, day), days, "day count {days}");
        }
        let time = Time::from_ns(NS_PER_DAY * 20_791 + 13 * 3600 * NS_PER_SECOND + 61 * NS_PER_SECOND + 5);
        assert_eq!(time, Time { year: 2026, month: 12, day: 4, weekday: 6, hour: 13, minute: 1, second: 1, nanos: 5 });
        assert_eq!(time.to_ns(), NS_PER_DAY * 20_791 + 13 * 3600 * NS_PER_SECOND + 61 * NS_PER_SECOND);
    }

    #[test]
    fn reset_state_is_what_the_linux_driver_requires() {
        let rtc = Rtc::new();
        // Time base and divider; the update flag may be set in the last 244 us of a second.
        assert_eq!(read(&rtc, STATUS_A) & 0x7f, 0x26);
        // The driver fails with "only 24-hr supported" when the 24-hour bit is missing.
        assert_eq!(read(&rtc, STATUS_B), 0x02);
        assert_eq!(read(&rtc, STATUS_D), 0x80);
        assert_eq!(read(&rtc, STATUS_C), 0);
        // Battery-backed memory starts cleared and keeps what the guest writes.
        assert_eq!(read(&rtc, 0x40), 0);
        write(&rtc, 0x40, 0x5a);
        assert_eq!(read(&rtc, 0x40), 0x5a);
        write(&rtc, 0x40, 0);
    }

    #[test]
    fn set_and_read_back_in_binary_coded_decimal() {
        let rtc = Rtc::new();
        set(&rtc, &[(SECONDS, 0x05), (MINUTES, 0x04), (HOURS, 0x15), (DAY_OF_WEEK, 6), (DAY_OF_MONTH, 0x04), (MONTH, 0x12), (YEAR, 0x26), (CENTURY_REGISTER, 0x20)]);
        assert_eq!(read(&rtc, SECONDS), 0x05);
        assert_eq!(read(&rtc, MINUTES), 0x04);
        assert_eq!(read(&rtc, HOURS), 0x15);
        assert_eq!(read(&rtc, DAY_OF_MONTH), 0x04);
        assert_eq!(read(&rtc, MONTH), 0x12);
        assert_eq!(read(&rtc, YEAR), 0x26);
        assert_eq!(read(&rtc, CENTURY_REGISTER), 0x20);
        // 2026-12-04 is a Friday: the sixth day counted from Sunday.
        assert_eq!(read(&rtc, DAY_OF_WEEK), 6);
    }

    #[test]
    fn binary_and_twelve_hour_modes() {
        let rtc = Rtc::new();
        set(&rtc, &[(SECONDS, 0x59), (HOURS, 0x13), (YEAR, 0x26), (CENTURY_REGISTER, 0x20)]);
        write(&rtc, STATUS_B, B_24_HOUR | B_BINARY);
        assert_eq!(read(&rtc, HOURS), 13);
        assert_eq!(read(&rtc, SECONDS), 59);
        assert_eq!(read(&rtc, YEAR), 26);
        assert_eq!(read(&rtc, CENTURY_REGISTER), 20);

        write(&rtc, STATUS_B, B_BINARY);
        assert_eq!(read(&rtc, HOURS), 1 | 0x80);
        set(&rtc, &[(HOURS, 12)]);
        assert_eq!(read(&rtc, HOURS), 12);
        set(&rtc, &[(HOURS, 0x80 | 12)]);
        write(&rtc, STATUS_B, B_24_HOUR | B_BINARY);
        assert_eq!(read(&rtc, HOURS), 12);

        // Setting a single register leaves the others alone.
        set(&rtc, &[(MINUTES, 34)]);
        assert_eq!((read(&rtc, HOURS), read(&rtc, MINUTES), read(&rtc, SECONDS)), (12, 34, 59));
    }

    #[test]
    fn the_update_flag_appears_only_before_a_full_second() {
        let mut clock = Clock::new();
        let second = 86_400 * NS_PER_SECOND + 30 * NS_PER_SECOND;
        assert_eq!(clock.status_a(second + 500_000_000), STATUS_A_RESET);
        assert_eq!(clock.status_a(second + NS_PER_SECOND - 244_001), STATUS_A_RESET);
        assert_eq!(clock.status_a(second + NS_PER_SECOND - 244_000), STATUS_A_RESET | UPDATE_IN_PROGRESS);
        assert_eq!(clock.status_a(second + NS_PER_SECOND - 1), STATUS_A_RESET | UPDATE_IN_PROGRESS);
        assert_eq!(clock.status_a(second + NS_PER_SECOND), STATUS_A_RESET);

        // A stopped divider or a held clock never reports an update.
        clock.registers[STATUS_A] = 0x06;
        assert_eq!(clock.status_a(second + NS_PER_SECOND - 1), 0x06);
        clock.registers[STATUS_A] = STATUS_A_RESET;
        clock.held = Some(second + NS_PER_SECOND - 1);
        assert_eq!(clock.status_a(second + NS_PER_SECOND - 1), STATUS_A_RESET);

        // After the guest has set the time the flag is clear for a whole second.
        let rtc = Rtc::new();
        set(&rtc, &[(SECONDS, 0x30)]);
        assert_eq!(read(&rtc, STATUS_A), STATUS_A_RESET);
    }
}
