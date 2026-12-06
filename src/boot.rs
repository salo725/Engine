//! Linux boot protocol with the 64-bit entry: reads a bzImage, builds
//! `boot_params` (the "zero page") with the memory map, the command line and
//! the initial ramdisk, and writes the first page tables and GDT into guest
//! memory. Nothing here touches the CPU: the KVM back end and the interpreter
//! both start the guest from a [`BootLayout`].
//!
//! Field offsets and rules follow Documentation/x86/boot.txt and
//! Documentation/x86/zero-page.txt of Linux 4.19.

use std::fmt;

use crate::bus::GuestMemory;

/// Offsets inside a bzImage; those from 0x1f1 on are also the offsets of the
/// same fields inside `boot_params`.
mod off {
    pub const SETUP_SECTS: usize = 0x1f1;
    pub const SYSSIZE: usize = 0x1f4;
    pub const BOOT_FLAG: usize = 0x1fe;
    pub const HEADER_MAGIC: usize = 0x202;
    pub const VERSION: usize = 0x206;
    pub const E820_ENTRIES: usize = 0x1e8;
    pub const SENTINEL: usize = 0x1ef;
    pub const TYPE_OF_LOADER: usize = 0x210;
    pub const LOADFLAGS: usize = 0x211;
    pub const RAMDISK_IMAGE: usize = 0x218;
    pub const RAMDISK_SIZE: usize = 0x21c;
    pub const HEAP_END_PTR: usize = 0x224;
    pub const CMD_LINE_PTR: usize = 0x228;
    pub const INITRD_ADDR_MAX: usize = 0x22c;
    pub const KERNEL_ALIGNMENT: usize = 0x230;
    pub const RELOCATABLE: usize = 0x234;
    pub const XLOADFLAGS: usize = 0x236;
    pub const CMDLINE_SIZE: usize = 0x238;
    pub const PREF_ADDRESS: usize = 0x258;
    pub const INIT_SIZE: usize = 0x260;
    pub const HANDOVER_OFFSET: usize = 0x264;
    pub const E820_TABLE: usize = 0x2d0;
}

/// Byte offsets of the fields of an e820 entry (20 bytes, packed).
const E820_ADDR: usize = 0;
const E820_SIZE: usize = 8;
const E820_TYPE: usize = 16;
/// The zero page holds at most this many e820 entries.
const E820_MAX_ENTRIES: usize = 128;

/// Size of one page.
pub const PAGE: u64 = 4096;
/// Size of `struct boot_params`.
const BOOT_PARAMS_LEN: usize = 4096;
/// Where the zero page is built. Low memory below the firmware area that the
/// kernel may reuse once it has copied the page.
pub const BOOT_PARAMS_ADDR: u64 = 0x7000;
/// Where the command line is written.
pub const CMDLINE_ADDR: u64 = 0x8000;
/// Size of the kernel's own command line buffer, including the final NUL.
const COMMAND_LINE_SIZE: usize = 2048;

// ---- Guest memory map below 1 MiB -------------------------------------------

/// Start of the area the firmware keeps for itself: the BIOS data area
/// extension, the firmware tables, the GDT and the first page tables.
pub const EBDA_BASE: u64 = 0x9_fc00;
/// End of the firmware area; RAM the kernel may use starts here.
pub const FIRMWARE_END: u64 = 0x10_0000;
/// Where the GDT of the boot entry is written.
pub const GDT_ADDR: u64 = 0xa_0000;
/// Where the first page tables are written.
pub const PAGE_TABLES_ADDR: u64 = 0xa_1000;

/// `loadflags`: the protected-mode part is loaded high (above 0x100000).
const LOADED_HIGH: u8 = 1 << 0;
/// `loadflags`: `heap_end_ptr` is valid.
const CAN_USE_HEAP: u8 = 1 << 7;
/// `xloadflags`: the kernel has a 64-bit entry point.
const XLF_KERNEL_64: u16 = 1 << 0;
/// Lowest address for a relocatable kernel whose preferred address does not fit.
const DEFAULT_KERNEL_ADDR: u64 = 0x100_0000;

/// e820 entry type: usable RAM.
pub const E820_RAM: u32 = 1;
/// e820 entry type: reserved, not to be used by the kernel.
pub const E820_RESERVED: u32 = 2;

/// GDT selector of the code segment the 64-bit entry expects in `cs`.
pub const BOOT_CS: u16 = 0x10;
/// GDT selector of the data segment expected in `ds`, `es` and `ss`.
pub const BOOT_DS: u16 = 0x18;

/// Why a kernel could not be loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BootError {
    /// The image has fewer bytes than the setup header announces.
    Truncated { needed: usize },
    /// The image has neither the 0xaa55 boot flag nor the "HdrS" signature.
    NotALinuxKernel,
    /// The boot protocol version predates the 64-bit entry point (2.12).
    ProtocolTooOld(u16),
    /// The kernel has no 64-bit entry point.
    NotA64BitKernel,
    /// The kernel does not fit into the RAM below 4 GiB.
    NoRoomForKernel,
    /// The initial ramdisk does not fit into RAM.
    NoRoomForInitrd,
    /// More RAM than the first page tables can map.
    TooMuchMemory,
    /// Guest memory could not be written.
    MemoryUnavailable,
}

impl fmt::Display for BootError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BootError::Truncated { needed } => write!(f, "the kernel image is shorter than {needed} bytes"),
            BootError::NotALinuxKernel => write!(f, "not a Linux kernel image (no boot flag or HdrS signature)"),
            BootError::ProtocolTooOld(v) => write!(f, "boot protocol {:#04x} predates the 64-bit entry point", v),
            BootError::NotA64BitKernel => write!(f, "the kernel has no 64-bit entry point"),
            BootError::NoRoomForKernel => write!(f, "not enough memory below 4 GiB for the kernel"),
            BootError::NoRoomForInitrd => write!(f, "not enough memory for the initial ramdisk"),
            BootError::TooMuchMemory => write!(f, "too much memory for the first page tables (at most 61 GiB)"),
            BootError::MemoryUnavailable => write!(f, "guest memory could not be written"),
        }
    }
}

impl std::error::Error for BootError {}

/// One line of the memory map the kernel receives in the zero page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct E820Entry {
    pub addr: u64,
    pub size: u64,
    pub kind: u32,
}

/// What the setup header of a bzImage says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SetupHeader {
    /// Boot protocol version, major in the high byte.
    pub protocol: u16,
    /// Length of the real-mode setup at the start of the file.
    pub setup_len: u64,
    /// Length of the protected-mode part that follows it.
    pub kernel_len: u64,
    /// `loadflags` as the image sets them.
    pub loadflags: u8,
    /// Highest byte address the initial ramdisk may occupy.
    pub initrd_addr_max: u64,
    /// Alignment the kernel requires of its load address.
    pub kernel_alignment: u64,
    /// Whether the kernel may be loaded away from its preferred address.
    pub relocatable: bool,
    pub xloadflags: u16,
    /// Longest command line the kernel reads.
    pub cmdline_size: u32,
    /// Address the kernel prefers to be loaded at.
    pub pref_address: u64,
    /// Bytes the kernel needs, from its start, before it reads the memory map.
    pub init_size: u64,
    /// Offset of the 64-bit EFI handover entry point from the kernel start.
    pub handover_offset: u32,
    /// Number of bytes of the setup header the image carries.
    pub header_len: usize,
}

impl SetupHeader {
    /// Reads and checks the setup header at the start of a bzImage.
    pub fn parse(image: &[u8]) -> Result<SetupHeader, BootError> {
        // Every field read below ends at the handover offset (protocol 2.11).
        let needed = off::HANDOVER_OFFSET + 4;
        if image.len() < needed {
            return Err(BootError::Truncated { needed });
        }
        let u16_at = |o: usize| u16::from_le_bytes([image[o], image[o + 1]]);
        let u32_at = |o: usize| u32::from_le_bytes([image[o], image[o + 1], image[o + 2], image[o + 3]]);
        if u16_at(off::BOOT_FLAG) != 0xaa55 || &image[off::HEADER_MAGIC..off::HEADER_MAGIC + 4] != b"HdrS" {
            return Err(BootError::NotALinuxKernel);
        }
        let protocol = u16_at(off::VERSION);
        if protocol < 0x020c {
            return Err(BootError::ProtocolTooOld(protocol));
        }
        let xloadflags = u16_at(off::XLOADFLAGS);
        if xloadflags & XLF_KERNEL_64 == 0 {
            return Err(BootError::NotA64BitKernel);
        }
        // The header ends at 0x202 plus the byte at 0x201.
        let header_len = 0x202 + image[0x201] as usize;
        let setup_sects = match image[off::SETUP_SECTS] {
            0 => 4,
            n => n,
        };
        let setup_len = (setup_sects as u64 + 1) * 512;
        let kernel_len = u32_at(off::SYSSIZE) as u64 * 16;
        if image.len() < header_len {
            return Err(BootError::Truncated { needed: header_len });
        }
        if image.len() < (setup_len + kernel_len) as usize {
            return Err(BootError::Truncated { needed: (setup_len + kernel_len) as usize });
        }
        Ok(SetupHeader {
            protocol,
            setup_len,
            kernel_len,
            loadflags: image[off::LOADFLAGS],
            initrd_addr_max: u32_at(off::INITRD_ADDR_MAX) as u64,
            kernel_alignment: u32_at(off::KERNEL_ALIGNMENT) as u64,
            relocatable: image[off::RELOCATABLE] != 0,
            xloadflags,
            cmdline_size: u32_at(off::CMDLINE_SIZE),
            pref_address: u64::from_le_bytes(image[off::PREF_ADDRESS..off::PREF_ADDRESS + 8].try_into().unwrap()),
            init_size: u32_at(off::INIT_SIZE) as u64,
            handover_offset: u32_at(off::HANDOVER_OFFSET),
            header_len,
        })
    }
}

/// Where everything was placed in guest memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BootLayout {
    /// Address to jump to: the kernel start plus 0x200.
    pub entry: u64,
    /// Address the kernel was loaded at.
    pub kernel_start: u64,
    /// End of the range the kernel claims for itself.
    pub kernel_end: u64,
    /// Address of `boot_params`.
    pub boot_params: u64,
    /// Address of the command line.
    pub cmdline: u64,
    /// Address and length of the initial ramdisk.
    pub initrd: Option<(u64, u64)>,
    /// Address of the GDT with the segments of the 64-bit entry.
    pub gdt: u64,
    /// Address of the page tables to load into `cr3`.
    pub page_tables: u64,
}

/// Turns the RAM areas of the guest into the memory map of the zero page.
/// The firmware area [`EBDA_BASE`, [`FIRMWARE_END`]) is reported as reserved;
/// everything else is usable.
pub fn e820_map(areas: impl IntoIterator<Item = (u64, u64)>) -> Result<Vec<E820Entry>, BootError> {
    let mut map = Vec::new();
    for (start, len) in areas {
        let end = start + len;
        let parts = [
            (start, end.min(EBDA_BASE), E820_RAM),
            (start.max(EBDA_BASE), end.min(FIRMWARE_END), E820_RESERVED),
            (start.max(FIRMWARE_END), end, E820_RAM),
        ];
        for (from, to, kind) in parts {
            if from < to {
                map.push(E820Entry { addr: from, size: to - from, kind });
            }
        }
    }
    if map.len() > E820_MAX_ENTRIES {
        return Err(BootError::TooMuchMemory);
    }
    Ok(map)
}

/// The segment descriptors of the 64-bit entry: a null descriptor, an unused
/// one, code at 0x10 (execute/read) and data at 0x18 (read/write), both flat
/// and 4 GiB wide.
pub fn boot_gdt() -> [u8; 32] {
    // access: present, code, executable, readable, accessed; flags: 4 KiB
    // granularity, 64-bit code (so no default size).
    const CODE: u64 = 0x00af_9b00_0000_ffff;
    // access: present, data, writable, accessed; flags: granularity, default
    // size (32-bit).
    const DATA: u64 = 0x00cf_9300_0000_ffff;
    let mut gdt = [0u8; 32];
    gdt[16..24].copy_from_slice(&CODE.to_le_bytes());
    gdt[24..32].copy_from_slice(&DATA.to_le_bytes());
    gdt
}

/// Page tables for the boot entry: four levels, 2 MiB pages, writable and
/// unprivileged, identity-mapping every 2 MiB page that starts inside a RAM
/// area. Addresses outside RAM stay unmapped, so that device accesses to them
/// still trap.
///
/// The pages come out one after another: the level-4 table first, then the
/// level-3 table, then one level-2 table per GiB that holds RAM, from the
/// lowest GiB up. They map up to 512 GiB of physical addresses.
pub fn page_tables(areas: &[(u64, u64)]) -> Result<Vec<u8>, BootError> {
    const GIB: u64 = 1 << 30;
    const HUGE: u64 = 2 << 20;
    const ENTRY: u64 = 8;
    const TABLE: u64 = 0x03; // present, writable
    const LEAF: u64 = 0x83; // present, writable, 2 MiB page
    let mut dirs = Vec::new();
    for &(start, len) in areas {
        for dir in start / GIB..(start + len).div_ceil(GIB) {
            if !dirs.contains(&dir) {
                dirs.push(dir);
            }
        }
    }
    // The level-4 table has one entry; the area set aside for the tables ends
    // below the ACPI root pointer at 0xe0000, which leaves room for 61
    // level-2 tables (61 GiB with the RAM layout of the machine).
    match dirs.last() {
        Some(&last) if last < 512 && dirs.len() <= 61 => {}
        _ => return Err(BootError::TooMuchMemory),
    }
    let mut tables = vec![0u8; (2 + dirs.len()) * PAGE as usize];
    let mut entry = |page: u64, index: u64, value: u64| {
        let at = (page * PAGE + index * ENTRY) as usize;
        tables[at..at + 8].copy_from_slice(&value.to_le_bytes());
    };
    entry(0, 0, PAGE_TABLES_ADDR + PAGE | TABLE);
    for (n, &dir) in dirs.iter().enumerate() {
        entry(1, dir, PAGE_TABLES_ADDR + (2 + n as u64) * PAGE | TABLE);
        for i in 0..GIB / HUGE {
            let addr = dir * GIB + i * HUGE;
            if areas.iter().any(|&(start, len)| addr >= start && addr - start < len) {
                entry(2 + n as u64, i, addr | LEAF);
            }
        }
    }
    Ok(tables)
}

/// Loads a kernel, its initial ramdisk and its command line into guest memory
/// and returns where to find everything. `initrd` may be empty.
pub fn load(mem: &GuestMemory, image: &[u8], initrd: &[u8], cmdline: &str) -> Result<BootLayout, BootError> {
    let header = SetupHeader::parse(image)?;
    let areas: Vec<(u64, u64)> = mem.areas().collect();
    let e820 = e820_map(areas.iter().copied())?;
    let tables = page_tables(&areas)?;

    // The kernel stays in the RAM area that holds the first megabyte.
    let &(low_start, low_len) =
        areas.iter().find(|&&(start, len)| start <= FIRMWARE_END && start + len > FIRMWARE_END).ok_or(BootError::NoRoomForKernel)?;
    let low_end = low_start + low_len;
    // The kernel needs this much contiguous memory, from its start.
    let needed = header.init_size.max(header.kernel_len);
    let align = header.kernel_alignment.max(1);
    let fits = |at: u64| at >= FIRMWARE_END && at <= low_end && needed <= low_end - at;
    let mut start = header.pref_address;
    if !fits(start) {
        if !header.relocatable {
            return Err(BootError::NoRoomForKernel);
        }
        // The preferred address is too high for this much RAM: load the kernel
        // at the traditional address, or as high as it still fits.
        start = DEFAULT_KERNEL_ADDR.div_ceil(align) * align;
        if !fits(start) {
            start = (low_end - needed) / align * align;
        }
    }
    if !fits(start) {
        return Err(BootError::NoRoomForKernel);
    }
    let kernel = &image[header.setup_len as usize..(header.setup_len + header.kernel_len) as usize];
    if mem.write(start, kernel) != kernel.len() {
        return Err(BootError::MemoryUnavailable);
    }

    // The ramdisk goes to the top of the low RAM, as high as the kernel allows.
    let initrd = if initrd.is_empty() {
        None
    } else {
        let len = initrd.len() as u64;
        let limit = low_end.min(header.initrd_addr_max + 1);
        let at = limit.saturating_sub(len) & !(PAGE - 1);
        let hits_kernel = at < start + needed && start < at + len;
        if len > limit || at < FIRMWARE_END || hits_kernel {
            return Err(BootError::NoRoomForInitrd);
        }
        if mem.write(at, initrd) != initrd.len() {
            return Err(BootError::MemoryUnavailable);
        }
        Some((at, len))
    };

    // The kernel truncates a longer line itself; write what it would read.
    let max = (header.cmdline_size as usize).min(COMMAND_LINE_SIZE - 1);
    let line = &cmdline.as_bytes()[..cmdline.as_bytes().len().min(max)];
    let mut buffer = Vec::with_capacity(line.len() + 1);
    buffer.extend_from_slice(line);
    buffer.push(0);
    if mem.write(CMDLINE_ADDR, &buffer) != buffer.len() {
        return Err(BootError::MemoryUnavailable);
    }

    // The zero page: the setup header as the image carries it, then the
    // fields the loader has to fill in.
    let mut page = vec![0u8; BOOT_PARAMS_LEN];
    let h = off::SETUP_SECTS;
    page[h..h + header.header_len].copy_from_slice(&image[h..h + header.header_len]);
    // No loader id is assigned to this program.
    page[off::TYPE_OF_LOADER] = 0xff;
    page[off::LOADFLAGS] |= LOADED_HIGH | CAN_USE_HEAP;
    page[off::HEAP_END_PTR..off::HEAP_END_PTR + 2].copy_from_slice(&(0xe000u16 - 0x200).to_le_bytes());
    page[off::CMD_LINE_PTR..off::CMD_LINE_PTR + 4].copy_from_slice(&(CMDLINE_ADDR as u32).to_le_bytes());
    if let Some((at, len)) = initrd {
        page[off::RAMDISK_IMAGE..off::RAMDISK_IMAGE + 4].copy_from_slice(&(at as u32).to_le_bytes());
        page[off::RAMDISK_SIZE..off::RAMDISK_SIZE + 4].copy_from_slice(&(len as u32).to_le_bytes());
    }
    // Tells the kernel that the loader filled the page in as documented.
    page[off::SENTINEL] = 1;
    page[off::E820_ENTRIES] = e820.len() as u8;
    for (i, entry) in e820.iter().enumerate() {
        let at = off::E820_TABLE + i * 20;
        page[at + E820_ADDR..at + E820_ADDR + 8].copy_from_slice(&entry.addr.to_le_bytes());
        page[at + E820_SIZE..at + E820_SIZE + 8].copy_from_slice(&entry.size.to_le_bytes());
        page[at + E820_TYPE..at + E820_TYPE + 4].copy_from_slice(&entry.kind.to_le_bytes());
    }
    if mem.write(BOOT_PARAMS_ADDR, &page) != page.len() {
        return Err(BootError::MemoryUnavailable);
    }
    let gdt = boot_gdt();
    if mem.write(GDT_ADDR, &gdt) != gdt.len() {
        return Err(BootError::MemoryUnavailable);
    }
    if mem.write(PAGE_TABLES_ADDR, &tables) != tables.len() {
        return Err(BootError::MemoryUnavailable);
    }
    Ok(BootLayout {
        entry: start + 0x200,
        kernel_start: start,
        kernel_end: start + needed,
        boot_params: BOOT_PARAMS_ADDR,
        cmdline: CMDLINE_ADDR,
        initrd,
        gdt: GDT_ADDR,
        page_tables: PAGE_TABLES_ADDR,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kernel of the Android image, when the workspace has it.
    const ANDROID_KERNEL: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../work/ax86/kernel");

    fn zero_page(mem: &GuestMemory) -> Vec<u8> {
        mem.slice(BOOT_PARAMS_ADDR, BOOT_PARAMS_LEN as usize).unwrap().to_vec()
    }

    fn guest(ram: u64) -> GuestMemory {
        let mut mem = GuestMemory::new();
        mem.add_area(0, ram).unwrap();
        mem
    }

    /// A minimal bzImage: 32 sectors of setup holding the header of protocol
    /// 2.13, then 64 KiB of protected-mode code.
    fn bzimage() -> Vec<u8> {
        let mut image = vec![0u8; 33 * 512 + 64 * 1024];
        image[0x1f1] = 32;
        image[0x1fe..0x200].copy_from_slice(&0xaa55u16.to_le_bytes());
        image[0x200..0x202].copy_from_slice(&[0x3c, 0x10]); // jump over the header
        image[0x201] = 0x66;
        image[0x202..0x206].copy_from_slice(b"HdrS");
        image[0x206..0x208].copy_from_slice(&0x020du16.to_le_bytes());
        image[0x211] = 0x01; // loaded high
        image[0x1f4..0x1f8].copy_from_slice(&((64 * 1024 / 16) as u32).to_le_bytes());
        image[0x22c..0x230].copy_from_slice(&0x7fff_ffffu32.to_le_bytes());
        image[0x230..0x234].copy_from_slice(&0x20_0000u32.to_le_bytes());
        image[0x234] = 1; // relocatable
        image[0x236..0x238].copy_from_slice(&1u16.to_le_bytes()); // 64-bit entry
        image[0x238..0x23c].copy_from_slice(&0x7ffu32.to_le_bytes());
        image[0x258..0x260].copy_from_slice(&0x100_0000u64.to_le_bytes());
        image[0x260..0x264].copy_from_slice(&0x800_000u32.to_le_bytes());
        for (i, b) in image[33 * 512..].iter_mut().enumerate() {
            *b = (i * 7 % 251) as u8;
        }
        image
    }

    fn u8_at(page: &[u8], at: usize) -> u8 {
        page[at]
    }

    fn u32_at(page: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(page[at..at + 4].try_into().unwrap())
    }

    fn u64_at(bytes: &[u8], at: usize) -> u64 {
        u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
    }

    fn read(path: &str) -> Option<Vec<u8>> {
        std::fs::read(path).ok()
    }

    #[test]
    fn header_of_a_synthetic_image() {
        let h = SetupHeader::parse(&bzimage()).unwrap();
        assert_eq!(h.protocol, 0x020d);
        assert_eq!(h.setup_len, 33 * 512);
        assert_eq!(h.kernel_len, 64 * 1024);
        assert_eq!(h.header_len, 0x268);
        assert_eq!(h.initrd_addr_max, 0x7fff_ffff);
        assert_eq!(h.kernel_alignment, 0x20_0000);
        assert!(h.relocatable);
        assert_eq!(h.pref_address, 0x100_0000);
        assert_eq!(h.init_size, 0x800_000);
    }

    #[test]
    fn images_that_are_not_64_bit_kernels_are_refused() {
        assert_eq!(SetupHeader::parse(&[0u8; 100]), Err(BootError::Truncated { needed: 0x268 }));
        let mut image = bzimage();
        image[0x1fe] = 0;
        assert_eq!(SetupHeader::parse(&image), Err(BootError::NotALinuxKernel));
        let mut image = bzimage();
        image[0x206..0x208].copy_from_slice(&0x020bu16.to_le_bytes());
        assert_eq!(SetupHeader::parse(&image), Err(BootError::ProtocolTooOld(0x020b)));
        let mut image = bzimage();
        image[0x236..0x238].copy_from_slice(&0u16.to_le_bytes());
        assert_eq!(SetupHeader::parse(&image), Err(BootError::NotA64BitKernel));
        let mut image = bzimage();
        image[0x1f4..0x1f8].copy_from_slice(&0xffff_ffffu32.to_le_bytes());
        assert_eq!(SetupHeader::parse(&image), Err(BootError::Truncated { needed: 33 * 512 + 0xffff_ffff * 16 }));
        // Zero in setup_sects means four sectors.
        let mut image = bzimage();
        image[0x1f1] = 0;
        image[0x1f4..0x1f8].copy_from_slice(&(((33 - 5) * 512 / 16) as u32).to_le_bytes());
        assert_eq!(SetupHeader::parse(&image).unwrap().setup_len, 5 * 512);
    }

    #[test]
    fn kernel_is_loaded_at_its_preferred_address() {
        let mem = guest(2 << 30);
        let image = bzimage();
        let layout = load(&mem, &image, b"", "console=ttyS0").unwrap();
        assert_eq!(layout.kernel_start, 0x100_0000);
        assert_eq!(layout.entry, 0x100_0200);
        assert_eq!(layout.kernel_end, 0x100_0000 + 0x800_000);
        let loaded = mem.slice(0x100_0000, 64 * 1024).unwrap();
        assert!(loaded == &image[33 * 512..], "the protected-mode part is copied to the load address");
        assert_eq!(layout.boot_params, BOOT_PARAMS_ADDR);
        assert_eq!(layout.page_tables, PAGE_TABLES_ADDR);
        assert_eq!(layout.initrd, None);
    }

    #[test]
    fn kernel_without_room_is_refused_or_moved() {
        // 8 MiB cannot hold the 8 MiB kernel above 1 MiB.
        assert_eq!(load(&guest(8 << 20), &bzimage(), b"", ""), Err(BootError::NoRoomForKernel));
        // 20 MiB: the preferred address leaves too little room for the 8 MiB
        // the kernel claims, so it is loaded as high as it fits.
        let layout = load(&guest(20 << 20), &bzimage(), b"", "").unwrap();
        assert_eq!(layout.kernel_start, 0xc0_0000);
        // A kernel that cannot be moved fails instead.
        let mut image = bzimage();
        image[0x234] = 0;
        assert_eq!(load(&guest(20 << 20), &image, b"", ""), Err(BootError::NoRoomForKernel));
    }

    #[test]
    fn zero_page_holds_the_header_the_loader_fields_and_the_memory_map() {
        let mem = guest(2 << 30);
        let image = bzimage();
        let initrd: Vec<u8> = (0..100_000).map(|i| (i % 256) as u8).collect();
        let layout = load(&mem, &image, &initrd, "root=/dev/ram0 console=ttyS0").unwrap();
        let page = zero_page(&mem);
        // The fields the loader leaves alone are those of the image.
        for (from, to) in [(0x1f1, 0x210), (0x212, 0x218), (0x22c, 0x268)] {
            assert_eq!(&page[from..to], &image[from..to], "header bytes {from:#x}..{to:#x}");
        }
        assert_eq!(u8_at(&page, off::TYPE_OF_LOADER), 0xff);
        assert_eq!(u8_at(&page, off::LOADFLAGS), 0x81);
        assert_eq!(u16::from_le_bytes([page[off::HEAP_END_PTR], page[off::HEAP_END_PTR + 1]]), 0xde00);
        assert_eq!(u32_at(&page, off::CMD_LINE_PTR), CMDLINE_ADDR as u32);
        assert_eq!(u8_at(&page, off::SENTINEL), 1);
        assert_eq!(u8_at(&page, off::E820_ENTRIES), 3);
        let table = &page[off::E820_TABLE..];
        assert_eq!(u64_at(table, 0x00), 0);
        assert_eq!(u64_at(table, 0x08), 0x9_fc00);
        assert_eq!(u32_at(table, 0x10), E820_RAM);
        assert_eq!(u64_at(table, 0x14), 0x9_fc00);
        assert_eq!(u64_at(table, 0x1c), 0x6_0400);
        assert_eq!(u32_at(table, 0x24), E820_RESERVED);
        assert_eq!(u64_at(table, 0x28), 0x10_0000);
        assert_eq!(u64_at(table, 0x30), (2 << 30) - 0x10_0000);
        assert_eq!(u32_at(table, 0x38), E820_RAM);
        // The ramdisk sits at the top of the RAM, rounded down to a page.
        let (initrd_addr, initrd_len) = layout.initrd.unwrap();
        assert_eq!((initrd_addr, initrd_len), ((2 << 30) - 102_400, 100_000));
        assert_eq!(u32_at(&page, off::RAMDISK_IMAGE), initrd_addr as u32);
        assert_eq!(u32_at(&page, off::RAMDISK_SIZE), 100_000);
        assert_eq!(mem.slice(initrd_addr, 100_000).unwrap(), &initrd[..]);
        // The command line ends with a NUL.
        let line = mem.slice(CMDLINE_ADDR, 33).unwrap();
        assert_eq!(&line[..29], b"root=/dev/ram0 console=ttyS0\0");
    }

    #[test]
    fn ramdisk_that_does_not_fit_is_refused() {
        // The ramdisk must leave the 8 MiB the kernel claims at 16 MiB free.
        let mem = guest(64 << 20);
        let too_big = vec![0u8; 60 << 20];
        assert_eq!(load(&mem, &bzimage(), &too_big, ""), Err(BootError::NoRoomForInitrd));
        let fine = vec![0u8; 4096];
        assert_eq!(load(&mem, &bzimage(), &fine, "").unwrap().initrd, Some(((64 << 20) - 4096, 4096)));
    }

    #[test]
    fn long_command_lines_are_cut_to_what_the_kernel_reads() {
        let mem = guest(64 << 20);
        let line = "x".repeat(3000);
        load(&mem, &bzimage(), b"", &line).unwrap();
        let stored = mem.slice(CMDLINE_ADDR, 2048).unwrap();
        assert_eq!(&stored[..0x7ff], &line.as_bytes()[..0x7ff]);
        assert_eq!(stored[0x7ff], 0);
    }

    #[test]
    fn page_tables_map_the_ram_and_nothing_else() {
        let tables = page_tables(&[(0, 0xfec0_0000), (0x1_0000_0000, 20 << 20)]).unwrap();
        // One level-4, one level-3 and five level-2 tables: GiB 0 to 3 and
        // GiB 4, which starts at 4 GiB.
        assert_eq!(tables.len(), (7 * PAGE) as usize);
        let entry = |page: usize, i: usize| u64_at(&tables, page * PAGE as usize + i * 8);
        assert_eq!(entry(0, 0), PAGE_TABLES_ADDR + PAGE | 0x03);
        assert_eq!(entry(0, 1), 0);
        assert_eq!(entry(1, 0), PAGE_TABLES_ADDR + 2 * PAGE | 0x03);
        assert_eq!(entry(1, 3), PAGE_TABLES_ADDR + 5 * PAGE | 0x03);
        assert_eq!(entry(1, 4), PAGE_TABLES_ADDR + 6 * PAGE | 0x03);
        assert_eq!(entry(1, 5), 0);
        assert_eq!(entry(1, 511), 0);
        // Every 2 MiB page of the low RAM is a writable leaf, up to the end
        // of the area at 0xfec00000.
        assert_eq!(entry(2, 0), 0x83);
        assert_eq!(entry(2, 511), 0x3fe0_0000 | 0x83);
        assert_eq!(entry(5, 501), 0xfea0_0000 | 0x83);
        assert_eq!(entry(5, 502), 0);
        assert_eq!(entry(5, 511), 0);
        // RAM above 4 GiB is mapped again: GiB 4 has the fifth level-2 table.
        assert_eq!(entry(6, 0), 0x1_0000_0000 | 0x83);
        assert_eq!(entry(6, 9), 0x1_0120_0000 | 0x83);
        assert_eq!(entry(6, 10), 0);
        assert_eq!(page_tables(&[]), Err(BootError::TooMuchMemory));
        assert_eq!(page_tables(&[(0, 64 << 30)]), Err(BootError::TooMuchMemory));
        // 61 GiB-covering tables end at 0xe0000, where the firmware tables
        // begin; one more would run into them.
        let full = page_tables(&[(0, 61 << 30)]).unwrap();
        assert_eq!(PAGE_TABLES_ADDR + full.len() as u64, crate::firmware::RSDP_ADDR);
        assert_eq!(page_tables(&[(0, 62 << 30)]), Err(BootError::TooMuchMemory));
        assert_eq!(page_tables(&[(0x200_0000_0000, 1 << 20)]), Err(BootError::TooMuchMemory));
        assert_eq!(page_tables(&[(0, 1 << 30)]).unwrap().len(), (3 * PAGE) as usize);
    }

    #[test]
    fn boot_gdt_has_the_two_flat_segments() {
        let gdt = boot_gdt();
        assert_eq!(u64_at(&gdt, 0), 0);
        assert_eq!(u64_at(&gdt, 8), 0);
        // Code: 64-bit, execute/read, present, limit 4 GiB.
        assert_eq!(u64_at(&gdt, 16), 0x00af_9b00_0000_ffff);
        // Data: read/write, present, limit 4 GiB.
        assert_eq!(u64_at(&gdt, 24), 0x00cf_9300_0000_ffff);
    }

    #[test]
    fn memory_map_splits_the_firmware_area_out_of_the_ram() {
        let map = e820_map([(0, 0x8000_0000), (0x1_0000_0000, 6 << 30)]).unwrap();
        assert_eq!(
            map,
            vec![
                E820Entry { addr: 0, size: 0x9_fc00, kind: E820_RAM },
                E820Entry { addr: 0x9_fc00, size: 0x6_0400, kind: E820_RESERVED },
                E820Entry { addr: 0x10_0000, size: 0x8000_0000 - 0x10_0000, kind: E820_RAM },
                E820Entry { addr: 0x1_0000_0000, size: 6 << 30, kind: E820_RAM },
            ]
        );
    }

    #[test]
    fn the_kernel_of_the_android_image_loads() {
        let Some(image) = read(ANDROID_KERNEL) else {
            eprintln!("skipped: {} not present", ANDROID_KERNEL);
            return;
        };
        let h = SetupHeader::parse(&image).unwrap();
        assert_eq!(h.protocol, 0x020d);
        assert_eq!(h.setup_len, 33 * 512);
        assert_eq!(h.kernel_len, 0x725a00);
        assert_eq!(h.header_len, 0x268);
        assert_eq!(h.pref_address, 0x100_0000);
        assert_eq!(h.init_size, 0x19db_000);
        assert_eq!(h.kernel_alignment, 0x20_0000);
        assert_eq!(h.cmdline_size, 0x7ff);
        assert_eq!(h.handover_offset, 0x190);

        let mem = guest(2 << 30);
        let initrd = read(concat!(env!("CARGO_MANIFEST_DIR"), "/../work/ax86/initrd.img")).unwrap_or_default();
        let layout = load(&mem, &image, &initrd, "root=/dev/ram0 console=ttyS0").unwrap();
        assert_eq!(layout.entry, 0x100_0200);
        assert_eq!(layout.kernel_end, 0x100_0000 + 0x19db_000);
        // The 64-bit entry of this kernel: `xor eax, eax; mov ds, es, ss, eax`.
        assert_eq!(mem.slice(0x100_0200, 8).unwrap(), &[0x31, 0xc0, 0x8e, 0xd8, 0x8e, 0xc0, 0x8e, 0xd0]);
        let page = zero_page(&mem);
        assert_eq!(u8_at(&page, off::LOADFLAGS), 0x81);
        assert_eq!(u32_at(&page, off::RAMDISK_SIZE), initrd.len() as u32);
    }
}
