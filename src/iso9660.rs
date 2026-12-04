//! ISO9660 (ECMA-119) volume reader with the Rock Ridge entries it takes to
//! recover the real file names.
//!
//! The Android-x86 live image is such a volume. The emulator takes the kernel
//! and the initial ramdisk straight out of it, so the image stays one file the
//! user points the emulator at and never has to be mounted or unpacked.

use std::borrow::Cow;

/// Size of an ISO9660 sector in bytes.
const SECTOR: usize = 2048;
/// First sector of the volume descriptor set.
const FIRST_DESCRIPTOR: u32 = 16;
/// Volume descriptors searched before the image is declared unreadable.
const MAX_DESCRIPTORS: u32 = 64;
/// File flags of a directory record.
const FLAG_DIRECTORY: u8 = 1 << 1;
const FLAG_NOT_FINAL: u8 = 1 << 7;
/// Rock Ridge `NM` flag bits.
const NM_CONTINUE: u8 = 0x01;
const NM_CURRENT: u8 = 0x04;
const NM_PARENT: u8 = 0x08;
/// Continuation areas followed for a single directory record.
const MAX_CONTINUATIONS: u32 = 16;

/// A file or directory of the image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    /// Rock Ridge name, or the ISO9660 identifier without its version number.
    pub name: Vec<u8>,
    /// Data extents in file order: (first sector, length in bytes). More than
    /// one for a multi-extent file.
    pub extents: Vec<(u32, u32)>,
    pub is_dir: bool,
    /// Set while the directory is being read: the record is not the last one
    /// of the file.
    more: bool,
}

impl Entry {
    /// Size of the content in bytes.
    pub fn size(&self) -> u64 {
        self.extents.iter().map(|&(_, len)| u64::from(len)).sum()
    }

    /// The name as text; bytes that are not UTF-8 are replaced.
    pub fn name_str(&self) -> Cow<'_, str> {
        String::from_utf8_lossy(&self.name)
    }
}

/// An ISO9660 volume mapped in memory.
pub struct Iso<'a> {
    data: &'a [u8],
    /// Root directory record of the primary volume descriptor.
    root: Entry,
}

#[inline]
fn le32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn sector<'a>(data: &'a [u8], lba: u32) -> Option<&'a [u8]> {
    let start = lba as usize * SECTOR;
    data.get(start..start + SECTOR)
}

/// One directory record before the system use area is interpreted.
struct RawRecord<'a> {
    lba: u32,
    len: u32,
    flags: u8,
    /// ISO9660 identifier; empty for "." and 1 for "..".
    id: &'a [u8],
    /// System use area: the Rock Ridge entries.
    sys: &'a [u8],
}

fn parse_record(rec: &[u8]) -> Option<RawRecord<'_>> {
    if rec.len() < 34 {
        return None;
    }
    let name_len = rec[32] as usize;
    let id = rec.get(33..33 + name_len)?;
    // The identifier is followed by a padding byte when its length is even.
    let sys_start = 33 + name_len + usize::from(name_len % 2 == 0);
    Some(RawRecord {
        lba: le32(&rec[2..6]),
        len: le32(&rec[10..14]),
        flags: rec[25],
        id,
        sys: rec.get(sys_start..).unwrap_or(&[]),
    })
}

/// What the system use area of a directory record says about the file.
#[derive(Default)]
struct SystemUse {
    /// Name assembled from the `NM` entries.
    name: Vec<u8>,
    /// Set when a `NM` entry named the file at all.
    named: bool,
    /// `CL`: real first sector of a directory that was moved to `/rr_moved`.
    relocated: Option<u32>,
    /// `RE`: the record is the placeholder left behind by such a move.
    placeholder: bool,
}

/// Walks the entries of one system use area, following `CE` continuation
/// areas, and fills `out` with the name and relocation information.
fn scan_system_use(area: &[u8], data: &[u8], out: &mut SystemUse, depth: u32) {
    if depth > MAX_CONTINUATIONS {
        return;
    }
    let mut i = 0;
    while i + 4 <= area.len() {
        let len = area[i + 2] as usize;
        // An entry that does not fit ends the area.
        if len < 4 || i + len > area.len() {
            return;
        }
        let (sig, body) = (&area[i..i + 2], &area[i + 4..i + len]);
        if sig == b"NM" && body.len() >= 1 {
            let flags = body[0];
            if flags & (NM_CURRENT | NM_PARENT) == 0 {
                out.name.extend_from_slice(&body[1..]);
                out.named = true;
            }
        } else if sig == b"CE" && body.len() >= 12 {
            let start = le32(&body[0..4]) as usize * SECTOR + le32(&body[4..8]) as usize;
            if let Some(rest) = data.get(start..start + le32(&body[8..12]) as usize) {
                scan_system_use(rest, data, out, depth + 1);
            }
            // The continuation area takes over from this point.
            return;
        } else if sig == b"CL" && body.len() >= 4 {
            out.relocated = Some(le32(&body[0..4]));
        } else if sig == b"RE" {
            out.placeholder = true;
        } else if sig == b"ST" {
            return;
        }
        i += len;
    }
}

impl<'a> Iso<'a> {
    /// Finds the primary volume descriptor of the image.
    pub fn new(data: &'a [u8]) -> Option<Iso<'a>> {
        let mut lba = FIRST_DESCRIPTOR;
        while lba < FIRST_DESCRIPTOR + MAX_DESCRIPTORS {
            let sec = sector(data, lba)?;
            if &sec[1..6] != b"CD001" {
                return None;
            }
            if sec[0] == 1 {
                // The root directory is described by the record at offset 156.
                if sec[156] < 34 {
                    return None;
                }
                let root = parse_record(&sec[156..])?;
                let dir = root.flags & FLAG_DIRECTORY != 0 && root.len > 0;
                return dir.then(|| Iso {
                    data,
                    root: Entry {
                        name: Vec::new(),
                        extents: vec![(root.lba, root.len)],
                        is_dir: true,
                        more: false,
                    },
                });
            }
            // Type 255 is the terminator of the descriptor set.
            if sec[0] == 255 {
                return None;
            }
            lba += 1;
        }
        None
    }

    /// The root directory.
    pub fn root(&self) -> &Entry {
        &self.root
    }

    /// Lists a directory in the order the image records it.
    pub fn read_dir(&self, dir: &Entry) -> Option<Vec<Entry>> {
        if !dir.is_dir {
            return None;
        }
        let mut out = Vec::new();
        for &(lba, len) in &dir.extents {
            let start = lba as usize * SECTOR;
            let block = self.data.get(start..start + len as usize)?;
            self.parse_block(block, &mut out);
        }
        for e in out.iter_mut() {
            e.more = false;
        }
        Some(out)
    }

    /// Resolves an absolute or relative path with `/` separators, for example
    /// `/kernel` or `isolinux/isolinux.cfg`.
    pub fn lookup(&self, path: &str) -> Option<Entry> {
        let mut cur = self.root.clone();
        for part in path.split('/').filter(|p| !p.is_empty()) {
            cur = self.read_dir(&cur)?.into_iter().find(|e| e.name == part.as_bytes())?;
        }
        Some(cur)
    }

    /// The content of a file. A file in a single extent is returned as a view
    /// of the image; a multi-extent file is assembled.
    pub fn read(&self, entry: &Entry) -> Option<Cow<'a, [u8]>> {
        let extent = |lba: u32, len: u32| -> Option<&'a [u8]> {
            let start = lba as usize * SECTOR;
            self.data.get(start..start + len as usize)
        };
        let &(lba, len) = entry.extents.first()?;
        if entry.extents.len() == 1 {
            return Some(Cow::Borrowed(extent(lba, len)?));
        }
        let mut all = Vec::with_capacity(entry.size() as usize);
        for &(lba, len) in &entry.extents {
            all.extend_from_slice(extent(lba, len)?);
        }
        Some(Cow::Owned(all))
    }

    /// Turns the directory records of one extent into entries. Records never
    /// cross a sector boundary; a zero length byte runs to the next sector.
    fn parse_block(&self, block: &[u8], out: &mut Vec<Entry>) {
        let mut i = 0;
        while i < block.len() {
            let len = block[i] as usize;
            if len == 0 {
                i = (i / SECTOR + 1) * SECTOR;
                continue;
            }
            let Some(rec) = block.get(i..i + len) else { break };
            i += len;
            let Some(raw) = parse_record(rec) else { continue };
            // The records with an empty identifier and identifier 1 are "."
            // and "..".
            if raw.id.is_empty() || raw.id[0] <= 1 {
                continue;
            }
            let mut sys = SystemUse::default();
            scan_system_use(raw.sys, self.data, &mut sys, 0);
            // The placeholder of a relocated directory is listed under
            // /rr_moved; its real location is where the original name points.
            if sys.placeholder {
                continue;
            }
            let (lba, is_dir) = match sys.relocated {
                Some(lba) => (lba, true),
                None => (raw.lba, raw.flags & FLAG_DIRECTORY != 0),
            };
            let name = if sys.named {
                sys.name
            } else {
                // Without Rock Ridge the identifier carries a version suffix
                // such as "KERNEL.;1".
                let mut name = raw.id.to_vec();
                if name.ends_with(b";1") {
                    name.truncate(name.len() - 2);
                }
                name
            };
            let extent = (lba, raw.len);
            match out.last_mut() {
                // Records of a multi-extent file follow each other and share
                // their name.
                Some(prev) if prev.more && prev.name == name && prev.is_dir == is_dir => {
                    prev.extents.push(extent)
                }
                _ => out.push(Entry {
                    name,
                    extents: vec![extent],
                    is_dir,
                    more: raw.flags & FLAG_NOT_FINAL != 0,
                }),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIR: u8 = FLAG_DIRECTORY;

    fn nm(name: &[u8], flags: u8) -> Vec<u8> {
        let mut e = vec![b'N', b'M', 0, 1, flags];
        e.extend_from_slice(name);
        e[2] = e.len() as u8;
        e
    }

    /// A `CE` entry as it stands in a directory record: 28 bytes, of which
    /// the last 12 are reserved.
    fn ce(lba: u32, area: &[u8]) -> Vec<u8> {
        let mut e = vec![b'C', b'E', 28, 1];
        e.extend_from_slice(&lba.to_le_bytes());
        e.extend_from_slice(&0u32.to_le_bytes());
        e.extend_from_slice(&(area.len() as u32).to_le_bytes());
        e.resize(28, 0);
        e
    }

    fn record(name: &[u8], lba: u32, len: u32, flags: u8, sys: &[u8]) -> Vec<u8> {
        let mut r = vec![0u8; 33];
        r[2..6].copy_from_slice(&lba.to_le_bytes());
        r[6..10].copy_from_slice(&lba.to_be_bytes());
        r[10..14].copy_from_slice(&len.to_le_bytes());
        r[14..18].copy_from_slice(&len.to_be_bytes());
        r[25] = flags;
        // Volume sequence number 1, little and big endian.
        r[28] = 1;
        r[31] = 1;
        r[32] = name.len() as u8;
        r.extend_from_slice(name);
        if name.len() % 2 == 0 {
            r.push(0);
        }
        r.extend_from_slice(sys);
        r[0] = r.len() as u8;
        r
    }

    fn put(img: &mut [u8], lba: usize, off: usize, bytes: &[u8]) {
        let start = lba * SECTOR + off;
        img[start..start + bytes.len()].copy_from_slice(bytes);
    }

    /// A small image: a kernel whose name is split over a continuation area,
    /// an initrd, a two-extent system image and a subdirectory.
    fn image() -> Vec<u8> {
        let mut img = vec![0u8; 26 * SECTOR];
        let mut pvd = vec![0u8; SECTOR];
        pvd[0] = 1;
        pvd[1..6].copy_from_slice(b"CD001");
        pvd[6] = 1;
        let root = record(b"\0", 18, SECTOR as u32, DIR, &[]);
        pvd[156..156 + root.len()].copy_from_slice(&root);
        put(&mut img, 16, 0, &pvd);
        let mut term = vec![0u8; SECTOR];
        term[0] = 255;
        term[1..6].copy_from_slice(b"CD001");
        term[6] = 1;
        put(&mut img, 17, 0, &term);

        let mut dir = Vec::new();
        dir.extend(record(b"\0", 18, SECTOR as u32, DIR, &nm(b"", NM_CURRENT)));
        dir.extend(record(b"\x01", 18, SECTOR as u32, DIR, &nm(b"", NM_PARENT)));
        let mut kernel_sys = nm(b"ker", NM_CONTINUE);
        kernel_sys.extend(ce(24, &nm(b"nel", 0)));
        dir.extend(record(b"KERNEL.;1", 20, 12, 0, &kernel_sys));
        dir.extend(record(b"INITRD.;1", 21, 12, 0, &nm(b"initrd.img", 0)));
        dir.extend(record(b"SYSTEM.SFS;1", 22, SECTOR as u32, FLAG_NOT_FINAL, &nm(b"system.sfs", 0)));
        dir.extend(record(b"SYSTEM.SFS;1", 23, 5, 0, &nm(b"system.sfs", 0)));
        dir.extend(record(b"ISOLINUX", 19, SECTOR as u32, DIR, &nm(b"isolinux", 0)));
        put(&mut img, 18, 0, &dir);

        let mut sub = Vec::new();
        sub.extend(record(b"\0", 19, SECTOR as u32, DIR, &nm(b"", NM_CURRENT)));
        sub.extend(record(b"ISOLINUX.CFG;1", 25, 4, 0, &[]));
        put(&mut img, 19, 0, &sub);

        put(&mut img, 20, 0, b"kernel-bytes");
        put(&mut img, 21, 0, b"initrd-bytes");
        put(&mut img, 22, 0, b"PART1");
        put(&mut img, 23, 0, b"PART2");
        put(&mut img, 24, 0, &nm(b"nel", 0));
        put(&mut img, 25, 0, b"CFG!");
        img
    }

    #[test]
    fn reads_the_primary_volume() {
        let img = image();
        // The descriptor set is at sector 16; everything after it is data.
        assert!(Iso::new(&img[..17 * SECTOR]).is_some());
        assert!(Iso::new(&img).is_some());
        assert!(Iso::new(&img[..16 * SECTOR]).is_none(), "descriptors missing");
        assert!(Iso::new(&vec![0u8; 100 * SECTOR]).is_none(), "no descriptor");
    }

    #[test]
    fn resolves_names_and_content() {
        let img = image();
        let iso = Iso::new(&img).unwrap();
        // Entries come back in the order the image records them.
        let names: Vec<String> = iso.read_dir(iso.root()).unwrap().iter().map(|e| e.name_str().into_owned()).collect();
        assert_eq!(names, ["kernel", "initrd.img", "system.sfs", "isolinux"]);

        let kernel = iso.lookup("/kernel").unwrap();
        assert!(!kernel.is_dir);
        assert_eq!(kernel.size(), 12);
        let data = iso.read(&kernel).unwrap();
        assert!(matches!(&data, Cow::Borrowed(_)), "a single extent is a view of the image");
        assert_eq!(&*data, b"kernel-bytes");

        let initrd = iso.lookup("initrd.img").unwrap();
        assert_eq!(&*iso.read(&initrd).unwrap(), b"initrd-bytes");

        // Without a Rock Ridge name the identifier keeps its upper case.
        let cfg = iso.lookup("/isolinux/ISOLINUX.CFG").unwrap();
        assert_eq!(&*iso.read(&cfg).unwrap(), b"CFG!");
        assert!(iso.lookup("/isolinux").unwrap().is_dir);
    }

    #[test]
    fn joins_the_extents_of_a_large_file() {
        let img = image();
        let iso = Iso::new(&img).unwrap();
        let system = iso.lookup("/system.sfs").unwrap();
        assert_eq!(system.extents.len(), 2);
        assert_eq!(system.size(), SECTOR as u64 + 5);
        assert!(matches!(iso.read(&system), Some(Cow::Owned(_))));
        let mut expect = vec![0u8; SECTOR];
        expect[..5].copy_from_slice(b"PART1");
        expect.extend_from_slice(b"PART2");
        assert_eq!(&*iso.read(&system).unwrap(), &expect[..]);
    }

    #[test]
    fn missing_paths_are_not_found() {
        let img = image();
        let iso = Iso::new(&img).unwrap();
        assert!(iso.lookup("/missing").is_none());
        assert!(iso.lookup("/kernel/inside").is_none(), "a file is not a directory");
        assert!(iso.lookup("/isolinux/nothing").is_none());
        assert!(iso.read_dir(&iso.lookup("/initrd.img").unwrap()).is_none());
    }
}
