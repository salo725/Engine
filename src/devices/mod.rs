//! Device models.
//!
//! Every device is written from scratch here against the public specifications
//! of the hardware it reproduces. The devices are the parts of a PC that an
//! Android image actually uses: the PCI bus with virtio storage and graphics,
//! the keyboard controller with its PS/2 keyboard and mouse, a serial port,
//! the real time clock and the ACPI power management registers.

use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};
use std::sync::OnceLock;

use crate::sys;

pub mod blk;
pub mod chipset;
pub mod gpu;
pub mod i8042;
pub mod pci;
pub mod pm;
pub mod rtc;
pub mod serial;

/// Reads `size` (1, 2 or 4) little-endian bytes of `bytes` at `off`.
pub fn read_le(bytes: &[u8], off: usize, size: u32) -> u64 {
    let mut v = 0u64;
    for i in 0..size.min(8) as usize {
        if let Some(b) = bytes.get(off.wrapping_add(i)) {
            v |= (*b as u64) << (8 * i);
        }
    }
    v
}

/// Writes `size` (1, 2, 4 or 8) little-endian bytes of `val` into `bytes` at
/// `off`; bytes outside the array are dropped.
pub fn write_le(bytes: &mut [u8], off: usize, val: u64, size: u32) {
    for i in 0..size.min(8) as usize {
        if let Some(b) = bytes.get_mut(off.wrapping_add(i)) {
            *b = (val >> (8 * i)) as u8;
        }
    }
}

/// A device that lives behind a range of processor port numbers.
///
/// The machine routes every access to a mapped port range to the device that
/// owns it and hands over the absolute port number, so a device with several
/// discontiguous register groups can still tell them apart.
pub trait PortDevice: Send + Sync {
    /// Reads `size` (1, 2 or 4) bytes at `port`, least significant byte first.
    fn read(&self, port: u64, size: u32) -> u64;
    /// Writes the `size` (1, 2 or 4) least significant bytes of `value` at `port`.
    fn write(&self, port: u64, size: u32, value: u64);
}

/// Reads `size` consecutive single-byte registers starting at `port` and joins
/// them least significant byte first. Devices built from byte-wide registers
/// use this to implement [`PortDevice::read`].
pub fn read_bytes<F: Fn(u64) -> u8>(port: u64, size: u32, byte: F) -> u64 {
    let mut v = 0u64;
    for i in 0..size.min(8) {
        v |= (byte(port + i as u64) as u64) << (8 * i);
    }
    v
}

/// Writes the `size` least significant bytes of `value` to consecutive
/// single-byte registers starting at `port`, least significant byte first.
pub fn write_bytes<F: FnMut(u64, u8)>(port: u64, size: u32, value: u64, mut byte: F) {
    for i in 0..size.min(8) {
        byte(port + i as u64, (value >> (8 * i)) as u8);
    }
}

/// Whether the devices report their steps on the standard error. Set the
/// environment variable `ENGINE_DEVICE_TRACE` to turn it on.
pub fn tracing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ENGINE_DEVICE_TRACE").is_some())
}

/// When the first traced event happened, in nanoseconds; 0 until then.
static TRACE_START: AtomicI64 = AtomicI64::new(0);

/// Writes one line of the device trace with the time since the first line.
/// `counter` counts the lines of one kind of event, which stops being
/// reported once `counter` reaches `limit`: a guest that loops on a device
/// must not flood the log.
pub fn report(counter: &AtomicUsize, limit: usize, text: std::fmt::Arguments<'_>) {
    if !tracing() || counter.fetch_add(1, Ordering::Relaxed) >= limit {
        return;
    }
    let now = sys::now_ns() as i64;
    // The line that arrives first sets the start; a second line that was
    // already on its way takes the start the first one set.
    let start = match TRACE_START.compare_exchange(0, now, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => now,
        Err(found) => found,
    };
    let seconds = (now - start) as f64 / 1e9;
    eprintln!("engine: device [{seconds:>9.3}] {text}");
}

/// What a device can ask the machine to do. The reset ports, the keyboard
/// controller and the ACPI registers receive it, so that none of them needs to
/// know how the machine is built.
pub trait MachineControl: Send + Sync {
    /// Restarts the machine as if the reset button had been pressed.
    fn reset(&self);
    /// Stops the machine as if the power button had been held.
    fn power_off(&self);
    /// Stops the virtual processors until a wake event arrives.
    fn suspend(&self);
}

#[cfg(test)]
pub(crate) mod test_support {
    use std::sync::Mutex;

    use super::MachineControl;
    use crate::bus::IrqChip;

    /// An interrupt chip that only records the line levels it was given.
    #[derive(Default)]
    pub struct RecordingChip(pub Mutex<Vec<(u32, bool)>>);

    impl RecordingChip {
        pub fn levels(&self, gsi: u32) -> Vec<bool> {
            self.0.lock().unwrap().iter().filter(|(g, _)| *g == gsi).map(|(_, l)| *l).collect()
        }

        /// Level of `gsi` after the last change, or `None` when it was never set.
        pub fn level(&self, gsi: u32) -> Option<bool> {
            self.0.lock().unwrap().iter().rev().find(|(g, _)| *g == gsi).map(|(_, l)| *l)
        }
    }

    impl IrqChip for RecordingChip {
        fn set_irq(&self, gsi: u32, level: bool) {
            self.0.lock().unwrap().push((gsi, level));
        }

        fn pulse_irq(&self, gsi: u32) {
            self.0.lock().unwrap().push((gsi, true));
            self.0.lock().unwrap().push((gsi, false));
        }
    }

    /// A machine control that records the requests instead of acting on them.
    #[derive(Default)]
    pub struct RecordingControl(pub Mutex<Vec<&'static str>>);

    impl RecordingControl {
        pub fn requests(&self) -> Vec<&'static str> {
            self.0.lock().unwrap().clone()
        }
    }

    impl MachineControl for RecordingControl {
        fn reset(&self) {
            self.0.lock().unwrap().push("reset");
        }

        fn power_off(&self) {
            self.0.lock().unwrap().push("power_off");
        }

        fn suspend(&self) {
            self.0.lock().unwrap().push("suspend");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn little_endian_helpers() {
        let mut b = [0u8; 8];
        write_le(&mut b, 2, 0x1122_3344_5566_7788, 4);
        assert_eq!(b, [0, 0, 0x88, 0x77, 0x66, 0x55, 0, 0]);
        assert_eq!(read_le(&b, 2, 4), 0x5566_7788);
        assert_eq!(read_le(&b, 6, 4), 0);
    }

    #[test]
    fn byte_registers_join_and_split() {
        let registers = [0x78u8, 0x56, 0x34, 0x12];
        let value = read_bytes(100, 4, |port| registers[(port - 100) as usize]);
        assert_eq!(value, 0x1234_5678);
        assert_eq!(read_bytes(100, 2, |port| registers[(port - 100) as usize]), 0x5678);

        let mut written = Vec::new();
        write_bytes(200, 4, 0xdd11_2233, |port, byte| written.push((port, byte)));
        assert_eq!(written, vec![(200, 0x33), (201, 0x22), (202, 0x11), (203, 0xdd)]);
    }
}
