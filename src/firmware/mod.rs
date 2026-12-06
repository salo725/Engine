//! The tables a PC firmware leaves in guest memory before it starts the boot
//! loader: the BIOS data area, the ACPI tables and the SMBIOS structures.
//!
//! The machine has no firmware code of its own, so this module builds the
//! tables from the configuration of the virtual machine (processors, memory,
//! MMIO window) and the constants of the devices, and writes them where a PC
//! firmware keeps them:
//!
//! * the BIOS data area at 0x400: two words that say where the extended data
//!   area begins and how much conventional memory the machine has,
//! * the ACPI root system description pointer at 0xe0000 and, from 0xe1000,
//!   the tables it names,
//! * the SMBIOS entry point at 0xf0000 and the structures at 0xf0200.

pub mod acpi;
pub mod aml;
pub mod smbios;

use std::fmt;

use crate::boot::EBDA_BASE;
use crate::bus::GuestMemory;

/// Address of the ACPI root system description pointer. Linux looks for it
/// in the extended data area and from 0xe0000 up.
pub const RSDP_ADDR: u64 = 0xe_0000;
/// First address of the ACPI tables.
pub const ACPI_BASE: u64 = 0xe_1000;
/// Address of the SMBIOS entry point. Linux looks for it from 0xf0000 to
/// 1 MiB only.
pub const SMBIOS_ENTRY_ADDR: u64 = 0xf_0000;
/// First address of the SMBIOS structures.
pub const SMBIOS_STRUCTS_ADDR: u64 = 0xf_0200;
/// End of the area the tables may occupy (the start of the kernel's memory).
pub const TABLES_END: u64 = crate::boot::FIRMWARE_END;
/// Size of the extended data area, in KiB, as written at its start.
const EBDA_KIB: u16 = 1;

/// Where the firmware tables were written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tables {
    /// The root system description pointer.
    pub rsdp: u64,
    /// The differentiating system description table.
    pub dsdt: u64,
    /// The fixed ACPI description table.
    pub fadt: u64,
    /// The multiple APIC description table.
    pub madt: u64,
    /// The SMBIOS entry point.
    pub smbios_entry: u64,
    /// The SMBIOS structures.
    pub smbios: u64,
}

/// Why the firmware tables could not be written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FirmwareError {
    /// The tables do not fit between the ACPI base and the SMBIOS entry point.
    NoRoom,
    /// Guest memory could not be written.
    MemoryUnavailable,
}

impl fmt::Display for FirmwareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FirmwareError::NoRoom => write!(f, "the firmware tables do not fit below 0xf0000"),
            FirmwareError::MemoryUnavailable => write!(f, "guest memory could not be written"),
        }
    }
}

impl std::error::Error for FirmwareError {}

/// Writes a byte string to guest memory and fails unless all of it arrived.
fn put(mem: &GuestMemory, addr: u64, bytes: &[u8]) -> Result<(), FirmwareError> {
    match mem.write(addr, bytes) == bytes.len() {
        true => Ok(()),
        false => Err(FirmwareError::MemoryUnavailable),
    }
}

/// Writes the BIOS data area, the ACPI tables and the SMBIOS tables for a
/// machine with `cpus` processors, the RAM areas `ram` and a PCI MMIO window
/// from `mmio_base` to `mmio_end` (inclusive), and returns where they are.
pub fn write_to(mem: &GuestMemory, cpus: u8, ram: &[(u64, u64)], mmio_base: u64, mmio_end: u64) -> Result<Tables, FirmwareError> {
    // The BIOS data area: the extended data area starts below 1 MiB and ends
    // there; the kernel reads both words to place its own boot trampoline.
    put(mem, 0x40e, &((EBDA_BASE >> 4) as u16).to_le_bytes())?;
    put(mem, 0x413, &((EBDA_BASE >> 10) as u16).to_le_bytes())?;
    put(mem, EBDA_BASE, &EBDA_KIB.to_le_bytes())?;

    // The ACPI tables, one after another, each on a 16-byte boundary.
    let mut at = ACPI_BASE;
    let mut place = |bytes: &[u8]| -> Result<u64, FirmwareError> {
        at = (at + 15) & !15;
        if at + bytes.len() as u64 > SMBIOS_ENTRY_ADDR {
            return Err(FirmwareError::NoRoom);
        }
        let address = at;
        put(mem, address, bytes)?;
        at += bytes.len() as u64;
        Ok(address)
    };
    let dsdt = place(&acpi::dsdt(mmio_base, mmio_end))?;
    let fadt = place(&acpi::fadt(dsdt))?;
    let madt = place(&acpi::madt(cpus))?;
    let xsdt = place(&acpi::xsdt(&[fadt, madt]))?;
    let rsdt = place(&acpi::rsdt(&[fadt, madt]))?;
    put(mem, RSDP_ADDR, &acpi::rsdp(rsdt as u32, xsdt))?;

    // The SMBIOS structures and their entry point.
    let table = smbios::table(cpus, ram);
    if SMBIOS_STRUCTS_ADDR + table.len() as u64 > TABLES_END {
        return Err(FirmwareError::NoRoom);
    }
    put(mem, SMBIOS_STRUCTS_ADDR, &table)?;
    let entry_point = smbios::entry_point(&table, SMBIOS_STRUCTS_ADDR as u32);
    put(mem, SMBIOS_ENTRY_ADDR, &entry_point)?;

    Ok(Tables { rsdp: RSDP_ADDR, dsdt, fadt, madt, smbios_entry: SMBIOS_ENTRY_ADDR, smbios: SMBIOS_STRUCTS_ADDR })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::boot::{E820_RESERVED, FIRMWARE_END, e820_map};
    use std::collections::HashSet;

    const RAM: [(u64, u64); 2] = [(0, 512 << 20), (4 << 30, 256 << 20)];
    const MMIO: (u64, u64) = (0xc000_0000, 0xfebf_ffff);

    /// Guest memory with the RAM areas of the tests, filled with a mark.
    fn guest() -> GuestMemory {
        let mut mem = GuestMemory::new();
        for &(start, len) in &RAM {
            mem.add_area(start, len).unwrap();
        }
        mem
    }

    /// Sum of the bytes, as every firmware checksum is computed.
    fn sum(bytes: &[u8]) -> u8 {
        bytes.iter().fold(0u8, |a, &b| a.wrapping_add(b))
    }

    /// Little-endian integers of a structure, counted from its type byte.
    fn u32_at(bytes: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
    }

    fn u64_at(bytes: &[u8], at: usize) -> u64 {
        u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
    }

    /// Length of the ACPI table at `addr`, from its header.
    fn length(mem: &GuestMemory, addr: u64) -> usize {
        mem.read_u32(addr + 4) as usize
    }

    #[test]
    fn the_tables_land_where_a_firmware_keeps_them() {
        let mem = guest();
        // Mark every byte, so that anything the tables touch by mistake
        // shows up.
        for &(start, len) in &RAM {
            mem.slice_mut(start, len as usize).unwrap().fill(0xee);
        }
        let tables = write_to(&mem, 4, &RAM, MMIO.0, MMIO.1).unwrap();

        // The memory map reserves the area the tables occupy: from the
        // extended data area to the end of the first megabyte.
        let reserved: Vec<(u64, u64)> = e820_map(RAM)
            .unwrap()
            .into_iter()
            .filter(|e| e.kind == E820_RESERVED)
            .map(|e| (e.addr, e.size))
            .collect();
        assert_eq!(reserved, [(EBDA_BASE, FIRMWARE_END - EBDA_BASE)]);
        let written = [tables.rsdp, tables.dsdt, tables.fadt, tables.madt, tables.smbios_entry, tables.smbios];
        assert!(written.into_iter().all(|a| a >= EBDA_BASE));
        let end = tables.smbios + mem.read_u16(tables.smbios_entry + 0x16) as u64;
        assert!(end <= TABLES_END);

        // The BIOS data area.
        assert_eq!(mem.read_u16(0x40e), 0x9fc0);
        assert_eq!(mem.read_u16(0x413), 0x27f);
        assert_eq!(mem.read_u16(EBDA_BASE), 1);

        // Nothing outside the reserved area was touched, apart from the two
        // words of the BIOS data area.
        let bda = mem.slice(0x400, 0x100).unwrap();
        for (i, byte) in bda.iter().enumerate() {
            let written_word = matches!(i, 0x0e..=0x0f | 0x13..=0x14);
            assert!(written_word || *byte == 0xee, "byte {:#x} of the BIOS data area was changed", 0x400 + i);
        }
        assert!(mem.slice(0x500, (EBDA_BASE - 0x500) as usize).unwrap().iter().all(|&b| b == 0xee));
        assert!(mem.slice(FIRMWARE_END, 0x1000).unwrap().iter().all(|&b| b == 0xee));
    }

    #[test]
    fn the_acpi_tables_agree_with_each_other() {
        let mem = guest();
        let t = write_to(&mem, 3, &RAM, MMIO.0, MMIO.1).unwrap();

        // Every table's checksum holds and every table is 16-byte aligned.
        for (addr, signature) in [(t.dsdt, *b"DSDT"), (t.fadt, *b"FACP"), (t.madt, *b"APIC")] {
            let len = length(&mem, addr);
            let bytes = mem.slice(addr, len).unwrap();
            assert_eq!(&bytes[..4], &signature);
            assert_eq!(sum(bytes), 0, "checksum of {}", String::from_utf8_lossy(&signature));
            assert_eq!(addr & 15, 0);
        }
        assert_eq!(length(&mem, t.fadt), 244);

        // The root pointer names the RSDT and the XSDT, and both of its
        // checksums hold.
        let rsdp = mem.slice(t.rsdp, 36).unwrap();
        assert_eq!(&rsdp[..8], b"RSD PTR ");
        assert_eq!(sum(&rsdp[..20]), 0);
        assert_eq!(sum(rsdp), 0);
        assert_eq!(rsdp[15], 2);
        let rsdt = u32::from_le_bytes(rsdp[16..20].try_into().unwrap()) as u64;
        let xsdt = u64::from_le_bytes(rsdp[24..32].try_into().unwrap());
        assert_eq!(mem.slice(rsdt, 4).unwrap(), b"RSDT");
        assert_eq!(mem.slice(xsdt, 4).unwrap(), b"XSDT");
        assert_eq!(sum(mem.slice(rsdt, length(&mem, rsdt)).unwrap()), 0);
        assert_eq!(sum(mem.slice(xsdt, length(&mem, xsdt)).unwrap()), 0);
        // Both lists hold the FADT and the MADT.
        assert_eq!(length(&mem, rsdt), 36 + 2 * 4);
        assert_eq!(length(&mem, xsdt), 36 + 2 * 8);
        assert_eq!(mem.read_u32(rsdt + 36), t.fadt as u32);
        assert_eq!(mem.read_u32(rsdt + 40), t.madt as u32);
        assert_eq!(mem.read_u64(xsdt + 36), t.fadt);
        assert_eq!(mem.read_u64(xsdt + 44), t.madt);

        // The FADT points at the DSDT in both of its fields, and the DSDT
        // describes the PCI root bridge.
        assert_eq!(mem.read_u32(t.fadt + 40), t.dsdt as u32);
        assert_eq!(mem.read_u64(t.fadt + 140), t.dsdt);
        let dsdt = mem.slice(t.dsdt, length(&mem, t.dsdt)).unwrap();
        assert!(dsdt.windows(4).any(|w| w == b"PCI0"));
        assert!(dsdt.windows(4).any(|w| w == b"_HID"));
    }

    #[test]
    fn the_smbios_tables_describe_the_machine() {
        let mem = guest();
        let t = write_to(&mem, 2, &RAM, MMIO.0, MMIO.1).unwrap();

        // The entry point: both checksums, and the address, the length and
        // the number of the structures.
        let entry = mem.slice(t.smbios_entry, 31).unwrap();
        assert_eq!(&entry[..4], b"_SM_");
        assert_eq!(&entry[16..21], b"_DMI_");
        assert_eq!(sum(&entry[..31]), 0);
        assert_eq!(sum(&entry[16..]), 0);
        assert_eq!((entry[6], entry[7]), (2, 8));
        let table_len = u16::from_le_bytes(entry[22..24].try_into().unwrap()) as usize;
        let address = u32::from_le_bytes(entry[24..28].try_into().unwrap()) as u64;
        let count = u16::from_le_bytes(entry[28..30].try_into().unwrap()) as usize;
        assert_eq!(address, t.smbios);
        let table = mem.slice(address, table_len).unwrap();

        // Read the structures back the way an operating system does: every
        // one has a unique handle, a formatted area of the stated length and
        // its strings after it, and the table ends with the end structure.
        let structures = smbios::structures(table);
        assert_eq!(structures.len(), count);
        let mut handles = HashSet::new();
        for (kind, bytes, strings) in &structures {
            let formatted = bytes[1] as usize;
            assert_eq!(bytes[0], *kind);
            assert!(formatted >= 4, "type {kind}: formatted length {formatted}");
            // Formatted area, strings and their terminator (the end
            // structure has no strings), plus at most one padding byte: the
            // next structure starts on an even offset.
            let content = formatted + if *kind == smbios::kind::END { 0 } else { strings.iter().map(|s| s.len() + 1).sum::<usize>() + 1 };
            assert!(content <= bytes.len() && bytes.len() <= content + 1, "type {kind}");
            assert!(bytes.len() % 2 == 0, "type {kind} is padded to an even length");
            assert!(handles.insert(u16::from_le_bytes([bytes[2], bytes[3]])), "type {kind}: repeated handle");
        }
        let last = structures.last().unwrap();
        assert_eq!((last.0, last.1.len()), (smbios::kind::END, 4));
        let of_type = |kind: u8| structures.iter().filter(|s| s.0 == kind).count();

        // One processor structure per CPU, one memory device and one mapped
        // range per RAM area.
        assert_eq!(of_type(smbios::kind::PROCESSOR), 2);
        assert_eq!(of_type(smbios::kind::MEMORY_DEVICE), RAM.len());
        assert_eq!(of_type(smbios::kind::MEMORY_MAPPED), RAM.len());
        for cpu in structures.iter().filter(|s| s.0 == smbios::kind::PROCESSOR) {
            assert_eq!(cpu.1[smbios::field::CPU_STATUS] & 0x07, 1); // enabled
            assert_ne!(cpu.1[smbios::field::CPU_STATUS] & 0x40, 0); // populated
        }
        assert_eq!(smbios::text(&structures[4], 1), "CPU 0");
        for (i, mapped) in structures.iter().filter(|s| s.0 == smbios::kind::MEMORY_MAPPED).enumerate() {
            let start = u64_at(&mapped.1, smbios::field::MAPPED_START);
            let end = u64_at(&mapped.1, smbios::field::MAPPED_END);
            assert_eq!(start, RAM[i].0);
            assert_eq!(end, RAM[i].0 + RAM[i].1 - 1);
        }
        for (i, device) in structures.iter().filter(|s| s.0 == smbios::kind::MEMORY_DEVICE).enumerate() {
            // Below 32 GiB the size is in MiB in the Size field and the
            // extended size is zero.
            assert_eq!(u16::from_le_bytes(device.1[0x0c..0x0e].try_into().unwrap()) as u64, RAM[i].1 >> 20);
            assert_eq!(u32_at(&device.1, smbios::field::MEMORY_SIZE), 0);
        }

        // The BIOS: the date is late enough for the kernel to use the window
        // of the PCI root bridge (2008 or later), and the machine has a name.
        let bios = &structures[0];
        assert_eq!(bios.0, smbios::kind::BIOS);
        let date = smbios::text(bios, bios.1[smbios::field::BIOS_DATE] as usize);
        assert_eq!(date, "12/05/2026");
        assert!(date[6..].parse::<u32>().unwrap() >= 2008);
        assert_eq!(smbios::text(bios, bios.1[4] as usize), "Engine");
        let system = &structures[1];
        assert_eq!(system.0, smbios::kind::SYSTEM);
        assert_eq!(smbios::text(system, system.1[smbios::field::SYSTEM_PRODUCT] as usize), "Engine Virtual Machine");
    }

    #[test]
    fn the_tables_need_memory_to_hold_them() {
        // Without the extended data area there is nowhere to write.
        let mut mem = GuestMemory::new();
        mem.add_area(0, 0x9_fc00).unwrap();
        assert_eq!(write_to(&mem, 1, &[(0, 0x9_fc00)], MMIO.0, MMIO.1), Err(FirmwareError::MemoryUnavailable));
        // With it, but without the area of the SMBIOS structures.
        let mut mem = GuestMemory::new();
        mem.add_area(0, 0xf_0000).unwrap();
        assert_eq!(write_to(&mem, 1, &[(0, 0xf_0000)], MMIO.0, MMIO.1), Err(FirmwareError::MemoryUnavailable));
    }
}
