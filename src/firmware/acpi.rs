//! The ACPI tables of the machine: the root pointer (RSDP), the root table
//! (XSDT, with an RSDT for systems that only read that), the FADT, the MADT
//! and the DSDT.
//!
//! Which fields matter and why, read in the sources of Linux 4.19:
//!
//! * ACPICA finds the RSDP in the EBDA (segment at 0x40e) or between 0xe0000
//!   and 0xfffff on 16-byte boundaries and checks its two checksums. Linux
//!   4.19 has no boot-protocol field for the address, so the scan is the only
//!   way the kernel finds the tables.
//! * The FADT must be revision 2 or later with the 8042 flag set, otherwise
//!   the kernel treats the keyboard controller as absent. The PM1a event and
//!   control blocks are required; the bit widths of the extended (64-bit)
//!   register fields must equal the byte lengths times eight.
//! * The MADT lists one local APIC per virtual CPU and the I/O APIC. It
//!   carries no interrupt source override: the kernel then maps ISA interrupt
//!   n to GSI n and sets the SCI up itself as level-triggered, active-low.
//!   KVM routes GSI n to PIC pin n and I/O APIC pin n and its PIT raises GSI
//!   0, so this mapping is the wiring of the machine.
//! * The DSDT holds the sleep packages (both `SLP_TYP` values of a state are
//!   equal), the PCI root bridge with its `_PRT` (link-less entries, so the
//!   source index is the GSI) and its `_CRS` (bus range, the configuration
//!   ports and the 32-bit MMIO window), and the power button device. The
//!   kernel only uses the `_CRS` windows when the BIOS date in SMBIOS is from
//!   2008 or later (`pci_acpi_crs_quirks`).
//! * Restart goes through the reset register of the FADT (`acpi_reset`):
//!   port 0xcf9, value 0x06, which the chipset treats as a reset request.

use crate::devices::{chipset, pci, pm, rtc};
use crate::firmware::aml;

/// OEM ID of every table (6 bytes).
pub const OEM_ID: &[u8; 6] = b"ENGINE";
/// Creator ID of every table (4 bytes).
pub const CREATOR_ID: &[u8; 4] = b"ENGI";

/// Local APIC of the processors and I/O APIC of the machine (see `devices::lapic`).
pub const LOCAL_APIC_ADDRESS: u32 = 0xfee0_0000;
pub const IO_APIC_ADDRESS: u32 = 0xfec0_0000;

/// FADT flags: write-back invalidation works, C1 is supported on all
/// processors, and the reset register below is implemented.
const FADT_WBINVD: u32 = 1 << 0;
const FADT_PROC_C1: u32 = 1 << 2;
const FADT_RESET_REGISTER: u32 = 1 << 10;
const FADT_FLAGS: u32 = FADT_WBINVD | FADT_PROC_C1 | FADT_RESET_REGISTER;

/// FADT boot architecture flags: legacy devices (the real-time clock), an
/// 8042 keyboard controller and no VGA device.
const LEGACY_DEVICES: u16 = 0x01;
const HAS_8042: u16 = 0x02;
const NO_VGA: u16 = 0x04;
const BOOT_FLAGS: u16 = LEGACY_DEVICES | HAS_8042 | NO_VGA;

/// Value the operating system writes to the reset register to restart the
/// machine: both reset bits of the chipset port.
const RESET_VALUE: u8 = chipset::RESET_BITS as u8;

/// `SLP_TYP` values of the sleep states, for both the `\_Sn` packages of the
/// DSDT and the PM1 control register (`devices::pm`): S0 and S5 share the
/// value 0 and differ in `SLP_EN` being set for S5.
const SLEEP_TYPES: [(&str, u64, &str); 5] = [
    ("_S0", 0, "running"),
    ("_S1", 4, "suspend"),
    ("_S3", 1, "suspend"),
    ("_S4", 2, "suspend"),
    ("_S5", 0, "power_off"),
];

/// A table with the 36-byte system description header.
pub struct Sdt {
    data: Vec<u8>,
}

impl Sdt {
    /// Starts a table: signature, revision, OEM ID, OEM table ID.
    pub fn new(signature: &[u8; 4], revision: u8, oem_table_id: &[u8; 8]) -> Self {
        let mut data = vec![0u8; 36];
        data[..4].copy_from_slice(signature);
        data[8] = revision;
        data[10..16].copy_from_slice(OEM_ID);
        data[16..24].copy_from_slice(oem_table_id);
        data[24..28].copy_from_slice(&1u32.to_le_bytes());
        data[28..32].copy_from_slice(CREATOR_ID);
        data[32..36].copy_from_slice(&0x100u32.to_le_bytes());
        Sdt { data }
    }

    /// Appends raw bytes.
    pub fn bytes(&mut self, bytes: &[u8]) {
        self.data.extend_from_slice(bytes);
    }

    pub fn u8(&mut self, v: u8) {
        self.data.push(v);
    }

    pub fn u16(&mut self, v: u16) {
        self.data.extend_from_slice(&v.to_le_bytes());
    }

    pub fn u32(&mut self, v: u32) {
        self.data.extend_from_slice(&v.to_le_bytes());
    }

    pub fn u64(&mut self, v: u64) {
        self.data.extend_from_slice(&v.to_le_bytes());
    }

    /// Appends a generic address structure (12 bytes): address space, bit
    /// width, bit offset, access size (0 = the natural width) and address.
    pub fn gas(&mut self, space: u8, bit_width: u8, bit_offset: u8, access_size: u8, address: u64) {
        self.bytes(&[space, bit_width, bit_offset, access_size]);
        self.u64(address);
    }

    /// Fills in the length and the checksum and returns the table. The sum
    /// of all bytes is zero, which the interpreter requires of the root
    /// tables and warns about for the others.
    pub fn finish(mut self) -> Vec<u8> {
        let len = self.data.len();
        self.data[4..8].copy_from_slice(&(len as u32).to_le_bytes());
        self.data[9] = 0;
        let sum = self.data.iter().fold(0u8, |a, &b| a.wrapping_add(b));
        self.data[9] = sum.wrapping_neg();
        self.data
    }
}

/// FADT, revision 3 (244 bytes): the PM registers of `devices::pm`, the SCI,
/// the reset register and the address of the DSDT. There is no FACS and no
/// SMI command: the machine starts in ACPI mode.
pub fn fadt(dsdt: u64) -> Vec<u8> {
    assert!(dsdt <= u32::MAX as u64);
    let mut t = Sdt::new(b"FACP", 3, b"ENGINEFA");
    t.u32(0); // firmware control (no FACS)
    t.u32(dsdt as u32); // DSDT
    t.u8(0); // model (reserved)
    t.u8(0); // preferred power management profile: unspecified
    t.u16(pm::SCI as u16); // SCI interrupt
    t.u32(0); // SMI command: no system management mode
    t.u8(0); // ACPI enable
    t.u8(0); // ACPI disable
    t.u8(0); // S4 BIOS request
    t.u8(0); // processor state control
    t.u32(pm::BASE as u32); // PM1a event block: status at 0x600, enable at 0x602
    t.u32(0); // PM1b event block
    t.u32(pm::BASE as u32 + 4); // PM1a control block
    t.u32(0); // PM1b control block
    t.u32(0); // PM2 control block
    t.u32(pm::BASE as u32 + 8); // PM timer block
    t.u32(pm::BASE as u32 + 12); // GPE0 block: status at 0x60c, enable at 0x60e
    t.u32(0); // GPE1 block
    t.u8(4); // PM1 event length (two 16-bit registers)
    t.u8(2); // PM1 control length
    t.u8(0); // PM2 control length
    t.u8(4); // PM timer length
    t.u8(4); // GPE0 block length (two 16-bit registers)
    t.u8(0); // GPE1 block length
    t.u8(0); // GPE1 base
    t.u8(0); // C2/C3 control
    t.u16(0); // C2 latency: no C2 state
    t.u16(0); // C3 latency: no C3 state
    t.u16(0); // flush size
    t.u16(0); // flush stride
    t.u8(0); // duty offset
    t.u8(0); // duty width
    t.u8(0); // day of month alarm
    t.u8(0); // month alarm
    t.u8(rtc::CENTURY_REGISTER as u8); // century register of the real-time clock
    t.u16(BOOT_FLAGS);
    t.u8(0); // reserved
    t.u32(FADT_FLAGS);
    t.gas(1, 8, 0, 0, chipset::RESET); // reset register: system I/O port 0xcf9
    t.u8(RESET_VALUE);
    t.bytes(&[0; 3]); // reserved
    t.u64(0); // extended firmware control
    t.u64(dsdt); // extended DSDT
    t.gas(1, 32, 0, 0, pm::BASE); // PM1a event
    t.bytes(&[0; 12]); // PM1b event: not present
    t.gas(1, 16, 0, 0, pm::BASE + 4); // PM1a control
    t.bytes(&[0; 12]); // PM1b control: not present
    t.bytes(&[0; 12]); // PM2 control: not present
    t.gas(1, 32, 0, 0, pm::BASE + 8); // PM timer
    t.gas(1, 32, 0, 0, pm::BASE + 12); // GPE0
    t.bytes(&[0; 12]); // GPE1: not present
    let table = t.finish();
    assert_eq!(table.len(), 244);
    table
}

/// MADT: one enabled local APIC entry per virtual CPU (APIC ID = processor
/// ID = index, which is how KVM numbers them) and the I/O APIC at GSI 0.
pub fn madt(cpus: u8) -> Vec<u8> {
    let mut t = Sdt::new(b"APIC", 1, b"ENGINEAP");
    t.u32(LOCAL_APIC_ADDRESS);
    t.u32(1); // PC/AT compatible: the 8259A controllers exist
    for index in 0..cpus {
        t.bytes(&[0, 8, index, index]); // processor local APIC
        t.u32(1); // enabled
    }
    t.bytes(&[1, 12, 0, 0]); // I/O APIC, ID 0
    t.u32(IO_APIC_ADDRESS);
    t.u32(0); // GSI base
    t.finish()
}

/// The `_CRS` resource template of the PCI root bridge: bus 0, the two
/// configuration ports, the port ranges around them and the 32-bit MMIO
/// window from `mmio_base` to `mmio_end` (inclusive).
fn pci_crs(mmio_base: u64, mmio_end: u64) -> Vec<u8> {
    let fixed = aml::MIN_FIXED | aml::MAX_FIXED;
    assert!(mmio_base <= mmio_end && mmio_end <= u32::MAX as u64);
    let mut r = Vec::new();
    aml::push_word_address(
        &mut r,
        aml::RESOURCE_BUS_NUMBER,
        fixed,
        0,
        0,
        0,
        0xff,
        0,
        0x100,
    );
    aml::push_io_port(&mut r, 0x0cf8, 0x0cf8, 1, 8);
    aml::push_word_address(
        &mut r,
        aml::RESOURCE_IO,
        fixed,
        aml::ENTIRE_RANGE,
        0,
        0,
        0x0cf7,
        0,
        0x0cf8,
    );
    aml::push_word_address(
        &mut r,
        aml::RESOURCE_IO,
        fixed,
        aml::ENTIRE_RANGE,
        0,
        0x0d00,
        0xffff,
        0,
        0xf300,
    );
    aml::push_dword_address(
        &mut r,
        aml::RESOURCE_MEMORY,
        fixed,
        aml::READ_WRITE | aml::NON_CACHEABLE,
        0,
        mmio_base as u32,
        mmio_end as u32,
        0,
        (mmio_end - mmio_base + 1) as u32,
    );
    aml::push_end_tag(&mut r);
    r
}

/// The `_PRT` entries of the PCI root bridge, one per device number 1..=31
/// and pin. The entries have no link device: the source index is the GSI,
/// taken from the wiring of the PCI bus (`pci::intx_gsi`).
fn pci_prt() -> Vec<Vec<u8>> {
    let mut entries = Vec::new();
    for device in 1..=31u64 {
        for pin in 1..=4u64 {
            let Some(gsi) = pci::intx_gsi(device as u8, pin as u8) else {
                continue;
            };
            let mut address = Vec::new();
            aml::push_integer(&mut address, device << 16 | 0xffff);
            let mut pin_index = Vec::new();
            aml::push_integer(&mut pin_index, pin - 1);
            let mut index = Vec::new();
            aml::push_integer(&mut index, gsi as u64);
            entries.push(aml::package(&[address, pin_index, vec![0x00], index]));
        }
    }
    entries
}

/// DSDT: the sleep packages, the PCI root bridge and the power button.
pub fn dsdt(mmio_base: u64, mmio_end: u64) -> Vec<u8> {
    let mut t = Sdt::new(b"DSDT", 1, b"ENGINEDS");
    let a = &mut t.data;
    for (name, sleep_type, _) in SLEEP_TYPES {
        let mut value = Vec::new();
        aml::push_integer(&mut value, sleep_type);
        aml::push_name(a, name, &aml::package(&[value.clone(), value]));
    }
    aml::push_scope(a, "\\_SB", |sb| {
        aml::push_device(sb, "PCI0", |bridge| {
            let mut hid = Vec::new();
            aml::push_eisa_id(&mut hid, "PNP0A03"); // PCI root bridge
            aml::push_name(bridge, "_HID", &hid);
            aml::push_name_integer(bridge, "_UID", 0);
            aml::push_name_integer(bridge, "_BBN", 0);
            aml::push_name(bridge, "_CRS", &aml::buffer(&pci_crs(mmio_base, mmio_end)));
            aml::push_name(bridge, "_PRT", &aml::package(&pci_prt()));
        });
        aml::push_device(sb, "PWRB", |button| {
            let mut hid = Vec::new();
            aml::push_eisa_id(&mut hid, "PNP0C0C"); // power button
            aml::push_name(button, "_HID", &hid);
            aml::push_name_integer(button, "_UID", 0xaa);
            // Present, functioning and decoding its resources, not shown in the UI.
            aml::push_name_integer(button, "_STA", 0x0b);
        });
    });
    t.finish()
}

/// XSDT: 64-bit addresses of the tables.
pub fn xsdt(entries: &[u64]) -> Vec<u8> {
    let mut t = Sdt::new(b"XSDT", 1, b"ENGINEXS");
    for entry in entries {
        t.u64(*entry);
    }
    t.finish()
}

/// RSDT: the same table with 32-bit addresses, for systems that read only it.
pub fn rsdt(entries: &[u64]) -> Vec<u8> {
    let mut t = Sdt::new(b"RSDT", 1, b"ENGINERS");
    for entry in entries {
        assert!(*entry <= u32::MAX as u64);
        t.u32(*entry as u32);
    }
    t.finish()
}

/// RSDP (revision 2, 36 bytes): the root pointer with both checksums.
pub fn rsdp(rsdt: u32, xsdt: u64) -> [u8; 36] {
    let mut r = [0u8; 36];
    r[..8].copy_from_slice(b"RSD PTR ");
    r[9..15].copy_from_slice(OEM_ID);
    r[15] = 2; // revision
    r[16..20].copy_from_slice(&rsdt.to_le_bytes());
    r[20..24].copy_from_slice(&36u32.to_le_bytes());
    r[24..32].copy_from_slice(&xsdt.to_le_bytes());
    fn sum(bytes: &[u8]) -> u8 {
        bytes.iter().fold(0u8, |a, &b| a.wrapping_add(b))
    }
    r[8] = sum(&r[..20]).wrapping_neg();
    r[32] = sum(&r).wrapping_neg();
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::devices::PortDevice;
    use crate::devices::pm::{SLEEP_ENABLE, SLEEP_TYPE};
    use crate::devices::test_support::{RecordingChip, RecordingControl};
    use std::sync::Arc;

    /// Sum of the bytes as the interpreter computes a checksum.
    fn sum(bytes: &[u8]) -> u8 {
        bytes.iter().fold(0u8, |a, &b| a.wrapping_add(b))
    }

    #[test]
    fn fadt_describes_the_pm_registers() {
        let dsdt_address = 0xe1_2340;
        let f = fadt(dsdt_address);
        assert_eq!(&f[..4], b"FACP");
        assert_eq!(f[8], 3, "revision");
        assert_eq!(sum(&f), 0, "checksum");
        assert_eq!(u32::from_le_bytes([f[4], f[5], f[6], f[7]]), 244);
        assert_eq!(u16::from_le_bytes([f[46], f[47]]), pm::SCI as u16);
        assert_eq!(u32::from_le_bytes([f[40], f[41], f[42], f[43]]), dsdt_address as u32);
        assert_eq!(u64::from_le_bytes(f[140..148].try_into().unwrap()), dsdt_address);
        // The 32-bit registers, their lengths, and the same registers in the extended fields.
        let (event, control, timer, gpe0) = (pm::BASE, pm::BASE + 4, pm::BASE + 8, pm::BASE + 12);
        assert_eq!(u32::from_le_bytes(f[56..60].try_into().unwrap()), event as u32);
        assert_eq!(u32::from_le_bytes(f[64..68].try_into().unwrap()), control as u32);
        assert_eq!(u32::from_le_bytes(f[76..80].try_into().unwrap()), timer as u32);
        assert_eq!(u32::from_le_bytes(f[80..84].try_into().unwrap()), gpe0 as u32);
        assert_eq!(&f[88..94], &[4, 2, 0, 4, 4, 0]);
        for (offset, address, width) in [
            (148, event, 32),
            (172, control, 16),
            (208, timer, 32),
            (220, gpe0, 32),
        ] {
            assert_eq!(&f[offset..offset + 4], &[1, width, 0, 0], "register at {offset}");
            assert_eq!(u64::from_le_bytes(f[offset + 4..offset + 12].try_into().unwrap()), address);
        }
        // Unused blocks are zero in both forms: the 32-bit addresses of PM1b,
        // PM2 and GPE1, the extended firmware control and the registers that
        // belong to them.
        for offset in [60, 68, 72, 84] {
            assert_eq!(&f[offset..offset + 4], &[0; 4], "offset {offset}");
        }
        assert_eq!(&f[132..140], &[0; 8], "extended firmware control");
        for offset in [160, 184, 196, 232] {
            assert_eq!(&f[offset..offset + 12], &[0; 12], "offset {offset}");
        }
        assert_eq!(u16::from_le_bytes([f[109], f[110]]), BOOT_FLAGS);
        assert_eq!(u32::from_le_bytes(f[112..116].try_into().unwrap()), FADT_FLAGS);
        assert_eq!(&f[116..128], &[1, 8, 0, 0, 0xf9, 0x0c, 0, 0, 0, 0, 0, 0]);
        assert_eq!(f[128], chipset::RESET_BITS);
        assert_eq!(f[108], rtc::CENTURY_REGISTER as u8);
    }

    #[test]
    fn madt_lists_the_processors_and_the_io_apic() {
        let m = madt(4);
        assert_eq!(&m[..4], b"APIC");
        assert_eq!(u32::from_le_bytes(m[36..40].try_into().unwrap()), LOCAL_APIC_ADDRESS);
        assert_eq!(u32::from_le_bytes(m[40..44].try_into().unwrap()), 1);
        let mut body = &m[44..];
        for index in 0..4u8 {
            assert_eq!(&body[..8], &[0, 8, index, index, 1, 0, 0, 0]);
            body = &body[8..];
        }
        assert_eq!(body.len(), 12);
        assert_eq!((body[0], body[1], body[2], body[3]), (1, 12, 0, 0));
        assert_eq!(u32::from_le_bytes(body[4..8].try_into().unwrap()), IO_APIC_ADDRESS);
        assert_eq!(u32::from_le_bytes(body[8..12].try_into().unwrap()), 0);
        assert_eq!(m.len(), 36 + 4 + 4 + 4 * 8 + 12);
    }

    #[test]
    fn madt_for_eight_processors_stays_inside_the_apic_ids() {
        let m = madt(8);
        let body = &m[44..m.len() - 12];
        for (index, entry) in body.chunks(8).enumerate() {
            assert_eq!((entry[2], entry[3]), (index as u8, index as u8));
        }
    }

    #[test]
    fn rsdp_points_to_both_root_tables() {
        let r = rsdp(0xe1_2000, 0xe1_1000);
        assert_eq!(&r[..8], b"RSD PTR ");
        assert_eq!(sum(&r[..20]), 0);
        assert_eq!(sum(&r[..36]), 0);
        assert_eq!(r[15], 2);
        assert_eq!(u32::from_le_bytes(r[16..20].try_into().unwrap()), 0xe1_2000);
        assert_eq!(u32::from_le_bytes(r[20..24].try_into().unwrap()), 36);
        assert_eq!(u64::from_le_bytes(r[24..32].try_into().unwrap()), 0xe1_1000);
        assert_eq!(&r[33..], &[0, 0, 0]);
    }

    #[test]
    fn root_tables_list_the_other_tables() {
        let x = xsdt(&[0xe1_1000, 0xe1_2000, 0xe1_3000]);
        let r = rsdt(&[0xe1_1000, 0xe1_2000, 0xe1_3000]);
        assert_eq!(sum(&x), 0);
        assert_eq!(sum(&r), 0);
        assert_eq!(x.len(), 36 + 24);
        let at64 = |at: usize| u64::from_le_bytes(x[at..at + 8].try_into().unwrap());
        let at32 = |at: usize| u32::from_le_bytes(r[at..at + 4].try_into().unwrap());
        assert_eq!((at64(36), at64(44), at64(52)), (0xe1_1000, 0xe1_2000, 0xe1_3000));
        assert_eq!(r.len(), 36 + 12);
        assert_eq!((at32(36), at32(40), at32(44)), (0xe1_1000, 0xe1_2000, 0xe1_3000));
    }

    // A reader for the AML encodings the writer produces, written from the
    // specification independently of the writer, so that the tests check
    // what the interpreter will see.

    #[derive(Debug, PartialEq)]
    enum Object {
        Integer(u64),
        Package(Vec<Object>),
        Buffer(Vec<u8>),
        Namespace(Vec<(String, Object)>),
    }

    struct Reader<'a> {
        aml: &'a [u8],
        pos: usize,
    }

    impl<'a> Reader<'a> {
        fn byte(&mut self) -> u8 {
            let b = self.aml[self.pos];
            self.pos += 1;
            b
        }

        fn take(&mut self, n: usize) -> &'a [u8] {
            let out = &self.aml[self.pos..self.pos + n];
            self.pos += n;
            out
        }

        /// Returns the end position of a package: the value counts the
        /// length field itself.
        fn pkg_length(&mut self) -> usize {
            let start = self.pos;
            let lead = self.byte();
            let mut value = (lead & 0x3f) as usize;
            for i in 0..((lead >> 6) & 3) as usize {
                value |= (self.byte() as usize) << (4 + 8 * i);
            }
            start + value
        }

        fn name(&mut self) -> String {
            if self.aml[self.pos] == 0x5c {
                self.pos += 1;
            }
            let seg = self.take(4);
            let end = seg.iter().rposition(|&c| c != b'_').map_or(0, |at| at + 1);
            String::from_utf8(seg[..end].to_vec()).unwrap()
        }

        fn integer(&mut self) -> u64 {
            match self.byte() {
                0x00 => 0,
                0x01 => 1,
                0x0a => self.byte() as u64,
                0x0b => u16::from_le_bytes(self.take(2).try_into().unwrap()) as u64,
                0x0c => u32::from_le_bytes(self.take(4).try_into().unwrap()) as u64,
                0x0e => u64::from_le_bytes(self.take(8).try_into().unwrap()),
                other => panic!("not an integer: {other:#x}"),
            }
        }

        fn data_object(&mut self) -> Object {
            match self.aml[self.pos] {
                0x12 => {
                    self.pos += 1;
                    let end = self.pkg_length();
                    let count = self.byte() as usize; // a plain byte, no prefix
                    let elements = (0..count).map(|_| self.data_object()).collect();
                    assert_eq!(self.pos, end, "package length");
                    Object::Package(elements)
                }
                0x11 => {
                    self.pos += 1;
                    let end = self.pkg_length();
                    let size = self.integer() as usize;
                    let data = self.take(size).to_vec();
                    assert_eq!(self.pos, end, "buffer length");
                    Object::Buffer(data)
                }
                _ => Object::Integer(self.integer()),
            }
        }

        /// Reads named objects and `Scope`/`Device` bodies up to `end`.
        fn term_list(&mut self, end: usize) -> Vec<(String, Object)> {
            let mut out = Vec::new();
            while self.pos < end {
                match self.byte() {
                    0x08 => {
                        let name = self.name();
                        out.push((name, self.data_object()));
                    }
                    0x10 => {
                        let end = self.pkg_length();
                        let name = self.name();
                        out.push((name, Object::Namespace(self.term_list(end))));
                    }
                    0x5b => {
                        assert_eq!(self.byte(), 0x82, "DeviceOp");
                        let end = self.pkg_length();
                        let name = self.name();
                        out.push((name, Object::Namespace(self.term_list(end))));
                    }
                    other => panic!("unexpected opcode {other:#x} at {}", self.pos - 1),
                }
            }
            assert_eq!(self.pos, end, "term list length");
            out
        }
    }

    /// Walks `path` through nested namespaces.
    fn get<'a>(objects: &'a [(String, Object)], path: &[&str]) -> &'a Object {
        let mut current = objects;
        for (i, part) in path.iter().enumerate() {
            let found = current
                .iter()
                .find(|(name, _)| name == part)
                .unwrap_or_else(|| panic!("missing {part}"));
            if i + 1 == path.len() {
                return &found.1;
            }
            match &found.1 {
                Object::Namespace(children) => current = children,
                other => panic!("{part} is {other:?}, not a namespace"),
            }
        }
        unreachable!()
    }

    /// Parses a resource template into `(tag, fields)`: the fields of the
    /// address descriptors are type, flags, type-specific flags, granularity,
    /// minimum, maximum, translation and length; those of an I/O port
    /// descriptor are minimum, maximum, alignment and length.
    fn resources(data: &[u8]) -> Vec<(u8, Vec<u64>)> {
        let mut out = Vec::new();
        let mut p = 0;
        while p < data.len() {
            let tag = data[p];
            if tag & 0x80 != 0 {
                let len = u16::from_le_bytes([data[p + 1], data[p + 2]]) as usize;
                let item = match tag {
                    0x87 => 4,
                    0x88 => 2,
                    other => panic!("unexpected large descriptor {other:#x}"),
                };
                let body = &data[p + 3..p + 3 + len];
                assert_eq!(body.len(), 3 + 5 * item, "descriptor {tag:#x}");
                let word = |off: usize| {
                    (0..item).fold(0u64, |v, i| v | (body[off + i] as u64) << (8 * i))
                };
                let mut fields = vec![body[0] as u64, body[1] as u64, body[2] as u64];
                fields.extend((0..5).map(|i| word(3 + i * item)));
                out.push((tag, fields));
                p += 3 + len;
            } else {
                let len = (tag & 7) as usize + 1;
                // The bytes after the tag; its low three bits hold this count.
                let body = &data[p + 1..p + len];
                let word16 = |off: usize| u16::from_le_bytes([body[off], body[off + 1]]) as u64;
                match tag {
                    // decode width, minimum, maximum, alignment, length
                    0x47 => {
                        assert_eq!(body.len(), 7, "I/O port descriptor size");
                        assert_eq!(body[0], 1, "16-bit decoding");
                        out.push((tag, vec![word16(1), word16(3), body[5] as u64, body[6] as u64]));
                    }
                    0x79 => {
                        assert_eq!(body, &[0], "end tag checksum byte");
                        out.push((tag, vec![]));
                    }
                    other => panic!("unexpected small descriptor {other:#x}"),
                }
                p += len;
            }
        }
        out
    }

    fn dsdt_namespace(mmio_base: u64, mmio_end: u64) -> (Vec<u8>, Vec<(String, Object)>) {
        let d = dsdt(mmio_base, mmio_end);
        assert_eq!(sum(&d), 0, "DSDT checksum");
        assert_eq!(u32::from_le_bytes(d[4..8].try_into().unwrap()) as usize, d.len());
        let namespace = Reader { aml: &d, pos: 36 }.term_list(d.len());
        (d, namespace)
    }

    #[test]
    fn dsdt_sleep_packages_match_the_pm_register() {
        let (_, namespace) = dsdt_namespace(0xc000_0000, 0xfebf_ffff);
        let control = Arc::new(RecordingControl::default());
        let device = pm::AcpiPm::new(Arc::new(RecordingChip::default()), control.clone());
        for (i, (name, sleep_type, request)) in SLEEP_TYPES.iter().enumerate() {
            let Object::Package(values) = get(&namespace, &[name]) else {
                panic!("{name} is not a package");
            };
            assert_eq!(
                values,
                &[Object::Integer(*sleep_type), Object::Integer(*sleep_type)][..],
                "the interpreter needs two equal SLP_TYP values"
            );
            if i == 0 {
                continue; // S0 is the running state; nothing is written for it
            }
            // What the kernel writes for the state: SLP_TYP in bits 12:10
            // and SLP_EN (bit 13). S0 is skipped above, so the value is never
            // the plain running state.
            let written = (sleep_type << 10) | SLEEP_ENABLE as u64;
            assert_eq!((written & SLEEP_TYPE as u64) >> 10, *sleep_type);
            device.write(pm::BASE + 4, 2, written);
            assert_eq!(control.requests().last(), Some(request), "{name}");
        }
        assert_eq!(control.requests(), ["suspend", "suspend", "suspend", "power_off"]);
    }

    #[test]
    fn dsdt_prt_follows_the_pci_bus_wiring() {
        let (_, namespace) = dsdt_namespace(0xc000_0000, 0xfebf_ffff);
        let Object::Package(entries) = get(&namespace, &["_SB", "PCI0", "_PRT"]) else {
            panic!("_PRT is not a package");
        };
        assert_eq!(entries.len(), 31 * 4);
        let mut seen = std::collections::HashSet::new();
        for entry in entries {
            let Object::Package(fields) = entry else {
                panic!("_PRT entry is not a package");
            };
            assert_eq!(fields.len(), 4);
            let [Object::Integer(address), Object::Integer(pin), Object::Integer(source), Object::Integer(gsi)] =
                fields[..]
            else {
                panic!("_PRT entry fields are not integers: {fields:?}");
            };
            let device = address >> 16;
            assert_eq!(address & 0xffff, 0xffff);
            assert!(source == 0, "the source is a link device name or zero");
            assert!((1..=31).contains(&device) && pin < 4);
            assert_eq!(Some(gsi as u32), pci::intx_gsi(device as u8, pin as u8 + 1));
            assert!(seen.insert((device, pin)));
        }
        assert_eq!(seen.len(), 31 * 4);
    }

    #[test]
    fn dsdt_prt_addresses_that_the_kernel_looks_up() {
        // The kernel matches the entry on the device number of the address
        // and `pin + 1`, for the two devices that exist.
        let (_, namespace) = dsdt_namespace(0xc000_0000, 0xfebf_ffff);
        let Object::Package(entries) = get(&namespace, &["_SB", "PCI0", "_PRT"]) else {
            panic!();
        };
        for (device, pin, expected) in [(1u64, 0u64, 10u64), (1, 1, 11), (2, 0, 11), (2, 1, 10)] {
            let found = entries.iter().find(|entry| match entry {
                Object::Package(f) => matches!(
                    (&f[0], &f[1]),
                    (Object::Integer(a), Object::Integer(p)) if a >> 16 == device && *p == pin
                ),
                _ => false,
            });
            let Some(Object::Package(f)) = found else {
                panic!("no entry for device {device} pin {pin}");
            };
            assert_eq!(f[3], Object::Integer(expected));
        }
    }

    #[test]
    fn dsdt_crs_covers_the_mmio_window_and_the_configuration_ports() {
        let (_, namespace) = dsdt_namespace(0xc000_0000, 0xfebf_ffff);
        let Object::Buffer(template) = get(&namespace, &["_SB", "PCI0", "_CRS"]) else {
            panic!("_CRS is not a buffer");
        };
        let r = resources(&template);
        let fixed = (aml::MIN_FIXED | aml::MAX_FIXED) as u64;
        assert_eq!(
            r[0],
            (0x88, vec![aml::RESOURCE_BUS_NUMBER as u64, fixed, 0, 0, 0, 0xff, 0, 0x100])
        );
        assert_eq!(r[1], (0x47, vec![0x0cf8, 0x0cf8, 1, 8]));
        assert_eq!(
            r[2],
            (0x88, vec![aml::RESOURCE_IO as u64, fixed, aml::ENTIRE_RANGE as u64, 0, 0, 0x0cf7, 0, 0x0cf8])
        );
        assert_eq!(
            r[3],
            (0x88, vec![aml::RESOURCE_IO as u64, fixed, aml::ENTIRE_RANGE as u64, 0, 0x0d00, 0xffff, 0, 0xf300])
        );
        assert_eq!(
            r[4],
            (
                0x87,
                vec![
                    aml::RESOURCE_MEMORY as u64,
                    fixed,
                    aml::READ_WRITE as u64,
                    0,
                    0xc000_0000,
                    0xfebf_ffff,
                    0,
                    0x3ec0_0000
                ]
            )
        );
        assert_eq!(r[5], (0x79, vec![]));
        assert_eq!(r.len(), 6);
    }

    #[test]
    fn dsdt_crs_takes_the_window_of_the_machine() {
        let (_, namespace) = dsdt_namespace(0xe000_0000, 0xfdff_ffff);
        let Object::Buffer(template) = get(&namespace, &["_SB", "PCI0", "_CRS"]) else {
            panic!();
        };
        assert_eq!(resources(&template)[4], (0x87, vec![0, 0x0c, 1, 0, 0xe000_0000, 0xfdff_ffff, 0, 0x1e00_0000]));
    }

    /// Turns the integer of an `_HID` into the EISA ID the interpreter
    /// reports (`acpi_ex_eisa_id_to_string`): the value is byte-swapped, then
    /// split into three letters (5 bits each) and four hex digits.
    fn eisa_name(id: u64) -> String {
        let bytes = (id as u32).to_be_bytes();
        let swapped = u32::from_le_bytes(bytes);
        let letter = |shift: u32| (b'@' + ((swapped >> shift) & 0x1f) as u8) as char;
        format!("{}{}{}{:04X}", letter(26), letter(21), letter(16), swapped & 0xffff)
    }

    #[test]
    fn dsdt_holds_a_root_bridge_and_a_power_button() {
        let (d, namespace) = dsdt_namespace(0xc000_0000, 0xfebf_ffff);
        assert_eq!(&d[..4], b"DSDT");
        assert_eq!(eisa_name(0x030a_d041), "PNP0A03", "the decoder reads known bytes right");
        assert_eq!(eisa_name(0x0105_d041), "PNP0501");
        let Object::Integer(bridge) = get(&namespace, &["_SB", "PCI0", "_HID"]) else {
            panic!("_HID is not an integer");
        };
        assert_eq!(eisa_name(*bridge), "PNP0A03");
        assert_eq!(get(&namespace, &["_SB", "PCI0", "_UID"]), &Object::Integer(0));
        assert_eq!(get(&namespace, &["_SB", "PCI0", "_BBN"]), &Object::Integer(0));
        let Object::Integer(button) = get(&namespace, &["_SB", "PWRB", "_HID"]) else {
            panic!("_HID is not an integer");
        };
        assert_eq!(eisa_name(*button), "PNP0C0C");
        assert_eq!(get(&namespace, &["_SB", "PWRB", "_STA"]), &Object::Integer(0x0b));
        assert_eq!(namespace.len(), 5 + 1, "five sleep packages and \\_SB");
    }

}
