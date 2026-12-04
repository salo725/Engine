//! Device models.
//!
//! Every device is written from scratch here against the public specifications
//! of the hardware it reproduces. The devices are the parts of a PC that an
//! Android image actually uses: the PCI bus with virtio storage and graphics,
//! the keyboard controller with its PS/2 keyboard and mouse, a serial port,
//! the real time clock and the ACPI power management registers.

pub mod blk;
pub mod gpu;
pub mod pci;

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
}
