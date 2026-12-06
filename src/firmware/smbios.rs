//! SMBIOS 2.8 tables: what an operating system reads from `/sys/class/dmi`
//! (the vendor, the product, the memory). The structures follow the layout of
//! the SMBIOS specification: type, length of the formatted area, a handle,
//! then the text strings, each NUL-terminated and numbered from 1, and a
//! second NUL after the last one. Every structure is padded to an even length.

/// Type numbers of the structures written here.
pub mod kind {
    pub const BIOS: u8 = 0;
    pub const SYSTEM: u8 = 1;
    pub const BASEBOARD: u8 = 2;
    pub const CHASSIS: u8 = 3;
    pub const PROCESSOR: u8 = 4;
    pub const MEMORY_ARRAY: u8 = 16;
    pub const MEMORY_DEVICE: u8 = 17;
    pub const MEMORY_MAPPED: u8 = 19;
    pub const BOOT: u8 = 32;
    pub const END: u8 = 127;
}

/// Name of the firmware.
pub const VENDOR: &str = "Engine";
/// Version of the firmware.
pub const VERSION: &str = "1.00";
/// Release date of the firmware, as the SMBIOS BIOS date.
pub const RELEASE_DATE: &str = "12/05/2026";
/// Name of the machine the guest sees.
pub const PRODUCT: &str = "Engine Virtual Machine";

/// Bytes of the entry point structure.
pub const ENTRY_LEN: usize = 31;

/// Builds the structure table.
#[derive(Default)]
pub struct Builder {
    out: Vec<u8>,
    next_handle: u16,
}

impl Builder {
    pub fn new() -> Builder {
        Builder { out: Vec::new(), next_handle: 1 }
    }

    /// Appends a structure of the given type. `body` follows the type, the
    /// length and the handle; the strings are numbered from 1 in order, so a
    /// byte of `body` that refers to the first string holds 1. Returns the
    /// handle given to the structure.
    pub fn push(&mut self, kind: u8, body: &[u8], strings: &[&str]) -> u16 {
        let handle = self.next_handle;
        self.next_handle += 1;
        let start = self.out.len();
        self.out.extend_from_slice(&[kind, 0]);
        self.out.extend_from_slice(&handle.to_le_bytes());
        self.out.extend_from_slice(body);
        self.out[start + 1] = (self.out.len() - start) as u8;
        for s in strings {
            self.out.extend_from_slice(s.as_bytes());
            self.out.push(0);
        }
        self.out.push(0);
        if self.out.len() & 1 != 0 {
            self.out.push(0);
        }
        handle
    }

    /// Ends the table and returns it.
    pub fn finish(mut self) -> Vec<u8> {
        self.push(kind::END, &[], &[]);
        self.out
    }
}

/// Adds a little-endian value to a vector.
fn put(out: &mut Vec<u8>, v: impl TryInto<u64>, bytes: usize) {
    let v = v.try_into().unwrap_or(0);
    for i in 0..bytes {
        out.push((v >> (8 * i)) as u8);
    }
}

/// Reads the structures of a table: the type, the bytes from the type byte
/// to the start of the next structure (formatted area, strings and padding)
/// and the strings in order.
pub fn structures(table: &[u8]) -> Vec<(u8, Vec<u8>, Vec<String>)> {
    let mut out = Vec::new();
    let mut p = 0;
    while p + 4 <= table.len() {
        let len = table[p + 1] as usize;
        if len < 4 || p + len > table.len() {
            break;
        }
        let kind = table[p];
        // The strings follow the formatted area; an empty string ends the
        // set (so a set without strings is a single NUL byte).
        let mut end = p + len;
        if kind != kind::END {
            loop {
                let Some(nul) = table[end..].iter().position(|&b| b == 0) else { break };
                end += nul + 1;
                if nul == 0 {
                    break;
                }
            }
        }
        let strings: Vec<String> = table[p + len..end]
            .split(|&b| b == 0)
            .filter(|s| !s.is_empty())
            .map(|s| String::from_utf8_lossy(s).into_owned())
            .collect();
        // Structures are padded to an even length, so the next one starts at
        // the next even offset.
        let padded = (end + 1) & !1;
        out.push((kind, table[p..padded.min(table.len())].to_vec(), strings));
        p = padded;
        if kind == kind::END {
            break;
        }
    }
    out
}

/// Number of structures and the length of the longest one.
fn stats(table: &[u8]) -> (u16, u16) {
    let all = structures(table);
    let longest = all.iter().map(|(_, s, _)| s.len()).max().unwrap_or(0);
    (all.len() as u16, longest.min(u16::MAX as usize) as u16)
}

/// The entry point of SMBIOS 2.x: `_SM_`, the version, the address of the
/// structure table, and two checksums (over the first 31 bytes and over the
/// last 16).
pub fn entry_point(table: &[u8], address: u32) -> [u8; ENTRY_LEN] {
    let (count, longest) = stats(table);
    let mut e = [0u8; ENTRY_LEN];
    e[0..4].copy_from_slice(b"_SM_");
    e[5] = 0x1f;
    e[6] = 2; // major version
    e[7] = 8; // minor version
    e[8..10].copy_from_slice(&longest.to_le_bytes());
    e[10] = 0; // entry point revision
    e[16..21].copy_from_slice(b"_DMI_");
    // 0x15 is the second checksum.
    e[22..24].copy_from_slice(&(table.len() as u16).to_le_bytes());
    e[24..28].copy_from_slice(&address.to_le_bytes());
    e[28..30].copy_from_slice(&count.to_le_bytes());
    e[30] = 0x28; // BCD revision 2.8
    let checksum = |bytes: &[u8]| bytes.iter().fold(0u8, |a, &b| a.wrapping_add(b));
    // The second checksum covers the last 15 bytes; the first one covers the
    // whole entry point, so it is computed last.
    e[21] = checksum(&e[0x10..]).wrapping_neg();
    e[4] = checksum(&e[..0x1f]).wrapping_neg();
    e
}

/// The identifier of the machine, in the byte order of the specification.
const UUID: [u8; 16] = [0x14, 0x2e, 0x8f, 0x6c, 0x47, 0x3b, 0x5a, 0x4d, 0x9a, 0x21, 0x5e, 0x0b, 0x7f, 0x3c, 0x1d, 0x88];

/// Offset of a field in a structure, counted from the type byte, for the
/// reader below.
pub mod field {
    /// Type 0: the release date.
    pub const BIOS_DATE: usize = 0x08;
    /// Type 1: the product name.
    pub const SYSTEM_PRODUCT: usize = 0x05;
    /// Type 4: the status.
    pub const CPU_STATUS: usize = 0x18;
    /// Type 17: the extended size (bits 30..5 hold MiB).
    pub const MEMORY_SIZE: usize = 0x1c;
    /// Type 19: the extended starting and ending addresses, in KiB.
    pub const MAPPED_START: usize = 0x0f;
    /// Type 19: the extended ending address, in KiB.
    pub const MAPPED_END: usize = 0x17;
}

/// Text a structure's field refers to: index `i` of its strings (numbered
/// from 1), or the empty string.
pub fn text<'a>(structure: &'a (u8, Vec<u8>, Vec<String>), i: usize) -> &'a str {
    structure.2.get(i.wrapping_sub(1)).map(String::as_str).unwrap_or("")
}

/// The structure table of the machine: one processor structure per CPU and
/// one memory structure per RAM area.
pub fn table(cpus: u8, ram: &[(u64, u64)]) -> Vec<u8> {
    let mut b = Builder::new();

    // Type 0: BIOS information. PCI is supported (bit 7), ACPI is supported
    // (first extension byte, bit 0) and the table describes a virtual machine
    // (second extension byte, bit 4, SMBIOS 2.7).
    let mut bios = Vec::new();
    put(&mut bios, 1, 1); // vendor
    put(&mut bios, 2, 1); // version
    put(&mut bios, 0xe000, 2); // starting address segment
    put(&mut bios, 3, 1); // release date
    put(&mut bios, 0, 1); // ROM size
    put(&mut bios, 1u64 << 7, 8); // characteristics
    put(&mut bios, 1, 1); // characteristics extension byte 1
    put(&mut bios, 1 << 4, 1); // characteristics extension byte 2
    put(&mut bios, 1, 1); // system BIOS major release
    put(&mut bios, 0, 1); // system BIOS minor release
    put(&mut bios, 0xffu8, 1); // embedded controller firmware major release: none
    put(&mut bios, 0xffu8, 1); // embedded controller firmware minor release: none
    assert_eq!(bios.len(), 0x14);
    b.push(kind::BIOS, &bios, &[VENDOR, VERSION, RELEASE_DATE]);

    // Type 1: system information.
    let mut system = Vec::new();
    put(&mut system, 1, 1); // manufacturer
    put(&mut system, 2, 1); // product name
    put(&mut system, 3, 1); // version
    put(&mut system, 0, 1); // serial number: none
    system.extend_from_slice(&UUID);
    put(&mut system, 6, 1); // wake-up type: power switch
    put(&mut system, 0, 1); // SKU number: none
    put(&mut system, 0, 1); // family: none
    assert_eq!(system.len(), 0x17);
    b.push(kind::SYSTEM, &system, &[VENDOR, PRODUCT, VERSION]);

    // Type 2: baseboard, a motherboard that is the hosting board.
    let mut board = Vec::new();
    put(&mut board, 1, 1); // manufacturer
    put(&mut board, 2, 1); // product
    put(&mut board, 0, 1); // version: none
    put(&mut board, 0, 1); // serial number: none
    put(&mut board, 0, 1); // asset tag: none
    put(&mut board, 0x09, 1); // feature flags: hosting board, replaceable
    put(&mut board, 0, 1); // location in chassis: none
    put(&mut board, 0, 2); // chassis handle: none
    put(&mut board, 0x0a, 1); // board type: motherboard
    put(&mut board, 0, 1); // number of contained object handles
    assert_eq!(board.len(), 0x0b);
    b.push(kind::BASEBOARD, &board, &[VENDOR, PRODUCT]);

    // Type 3: chassis.
    let mut chassis = Vec::new();
    put(&mut chassis, 1, 1); // manufacturer
    put(&mut chassis, 0x03, 1); // type: desktop
    put(&mut chassis, 0, 1); // version: none
    put(&mut chassis, 0, 1); // serial number: none
    put(&mut chassis, 0, 1); // asset tag: none
    put(&mut chassis, 3, 1); // boot-up state: safe
    put(&mut chassis, 3, 1); // power supply state: safe
    put(&mut chassis, 3, 1); // thermal state: safe
    put(&mut chassis, 3, 1); // security status: none
    put(&mut chassis, 0, 4); // OEM-defined
    put(&mut chassis, 0, 1); // height: unspecified
    put(&mut chassis, 1, 1); // number of power cords
    put(&mut chassis, 0, 1); // contained element count
    put(&mut chassis, 0, 1); // contained element record length
    assert_eq!(chassis.len(), 0x11);
    b.push(kind::CHASSIS, &chassis, &[VENDOR]);

    // Type 4: one central processor per CPU. The guest reads the real
    // processor data from CPUID; the structure only says that the socket is
    // populated and capable of 64-bit mode.
    for cpu in 0..cpus {
        let socket = format!("CPU {cpu}");
        let mut p = Vec::new();
        put(&mut p, 1, 1); // socket designation
        put(&mut p, 3, 1); // processor type: central processor
        put(&mut p, 0xfe, 1); // processor family: unknown
        put(&mut p, 2, 1); // processor manufacturer
        put(&mut p, 0, 8); // processor id: none
        put(&mut p, 3, 1); // processor version
        put(&mut p, 0, 1); // voltage: unknown
        put(&mut p, 0, 2); // external clock: unknown
        put(&mut p, 0, 2); // max speed: unknown
        put(&mut p, 0, 2); // current speed: unknown
        put(&mut p, 0x41, 1); // status: enabled, socket populated
        put(&mut p, 0x02, 1); // processor upgrade: unknown
        put(&mut p, 0xffff, 2); // L1 cache handle: none
        put(&mut p, 0xffff, 2); // L2 cache handle: none
        put(&mut p, 0xffff, 2); // L3 cache handle: none
        put(&mut p, 0, 1); // serial number: none
        put(&mut p, 0, 1); // asset tag: none
        put(&mut p, 0, 1); // part number: none
        put(&mut p, 1, 1); // core count
        put(&mut p, 1, 1); // cores enabled
        put(&mut p, 1, 1); // thread count
        put(&mut p, 1 << 2, 2); // characteristics: 64-bit capable
        put(&mut p, 0, 2); // characteristics 2: nothing
        assert_eq!(p.len(), 0x26);
        b.push(kind::PROCESSOR, &p, &[&socket, VENDOR, "Virtual CPU"]);
    }

    // Type 16: one physical memory array for all RAM.
    let total: u64 = ram.iter().map(|&(_, len)| len).sum();
    let mut array = Vec::new();
    put(&mut array, 3, 1); // location: system board
    put(&mut array, 3, 1); // use: system memory
    put(&mut array, 3, 1); // error correction: none
    put(&mut array, 0x8000_0000u32, 4); // maximum capacity: see the extended field
    put(&mut array, 0xffff, 2); // error information handle: none
    put(&mut array, ram.len() as u64, 2); // number of devices
    put(&mut array, total, 8); // extended maximum capacity, in bytes
    assert_eq!(array.len(), 0x13);
    let array_handle = b.push(kind::MEMORY_ARRAY, &array, &[]);

    // Types 17 and 19: a memory device and the bytes it occupies, per RAM area.
    for (i, &(start, len)) in ram.iter().enumerate() {
        let mib = len / (1 << 20);
        let mut device = Vec::new();
        put(&mut device, array_handle, 2); // physical memory array handle
        put(&mut device, 0xffff, 2); // memory error information handle: none
        put(&mut device, 64, 2); // total width
        put(&mut device, 64, 2); // data width
        // Up to 32 GiB minus 1 MiB the size is in MiB here and the extended
        // field stays zero; above, this is 0x7fff and the extended field
        // holds MiB in its low 31 bits.
        put(&mut device, mib.min(0x7fff), 2); // size
        put(&mut device, 0x09, 1); // form factor: DIMM
        put(&mut device, 0, 1); // device set
        put(&mut device, 1, 1); // device locator
        put(&mut device, 2, 1); // bank locator
        put(&mut device, 2, 1); // memory type: unknown
        put(&mut device, 0x80, 2); // type detail: synchronous
        put(&mut device, 0, 2); // speed: unknown
        put(&mut device, 3, 1); // manufacturer
        put(&mut device, 0, 1); // serial number: none
        put(&mut device, 0, 1); // asset tag: none
        put(&mut device, 0, 1); // part number: none
        put(&mut device, 0, 1); // attributes
        put(&mut device, if mib < 0x7fff { 0 } else { mib & 0x7fff_ffff }, 4); // extended size
        put(&mut device, 0, 2); // configured clock speed: unknown
        assert_eq!(device.len(), 0x1e);
        let locator = format!("DIMM {i}");
        let bank = format!("Bank {i}");
        b.push(kind::MEMORY_DEVICE, &device, &[&locator, &bank, VENDOR]);

        let mut mapped = Vec::new();
        put(&mut mapped, 0xffff_ffffu32, 4); // starting address: see the extended field
        put(&mut mapped, 0xffff_ffffu32, 4); // ending address: see the extended field
        put(&mut mapped, array_handle, 2); // memory array handle
        put(&mut mapped, 0, 1); // partition width
        put(&mut mapped, start, 8); // extended starting address, in bytes
        put(&mut mapped, start + len - 1, 8); // extended ending address, in bytes
        assert_eq!(mapped.len(), 0x1b);
        b.push(kind::MEMORY_MAPPED, &mapped, &[]);
    }

    // Type 32: no error during boot.
    let mut boot = Vec::new();
    put(&mut boot, 0, 6); // reserved
    put(&mut boot, 0, 1); // boot status: no errors detected
    b.push(kind::BOOT, &boot, &[]);
    b.finish()
}
