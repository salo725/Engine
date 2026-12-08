//! virtio-blk: the disk of the virtual machine.
//!
//! The disk is a file mapped into the emulator's address space, so a read is
//! a memory copy from the operating system's page cache into guest RAM and
//! costs no system call at all. A read-only image, which is what the
//! Android-x86 live image is, is mapped read-only and reported to the guest as
//! a read-only disk.

use std::ffi::CStr;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::atomic::AtomicUsize;
use std::sync::Arc;

use crate::bus::GuestMemory;
use crate::devices::{read_le, write_le};
use crate::sys;
use crate::virtio::{Desc, DescChain, VirtioDevice, DEVICE_ID_BLOCK};

/// Size of the blocks the guest addresses; virtio-blk fixes it at 512 bytes.
const SECTOR_SIZE: u64 = 512;

// Feature bits of virtio-blk.
const F_SIZE_MAX: u64 = 1 << 1;
const F_SEG_MAX: u64 = 1 << 2;
const F_RO: u64 = 1 << 5;
const F_BLK_SIZE: u64 = 1 << 6;
const F_FLUSH: u64 = 1 << 9;
const F_TOPOLOGY: u64 = 1 << 10;

/// Longest segment (one descriptor) the device promises to accept.
const SIZE_MAX: u32 = 1024 * 1024;
/// Segments per request; the Linux driver adds two for its header and status.
const SEG_MAX: u32 = 126;

// Request types.
const TYPE_IN: u32 = 0;
const TYPE_OUT: u32 = 1;
const TYPE_FLUSH: u32 = 4;
const TYPE_GET_ID: u32 = 8;

// Status byte that ends every request.
const STATUS_OK: u8 = 0;
const STATUS_IOERR: u8 = 1;
const STATUS_UNSUP: u8 = 2;

/// Size of the device configuration structure, up to and including `unused`.
const CONFIG_LEN: u32 = 34;
/// Size of the request header: type, reserved, first sector.
const HEADER_LEN: u32 = 16;
/// Length of the identification string of `GET_ID`.
const ID_LEN: u32 = 20;

/// Error numbers that mean "this image cannot be written, but it can be read".
const EACCES: i32 = 13;
const EROFS: i32 = 30;
/// The block device ioctl that reports the size of the device in bytes.
const BLKGETSIZE64: sys::c_ulong = 0x8008_1272;

/// A file mapped into memory. The mapping belongs to this value alone and
/// stays valid for every thread until the value is dropped.
struct Mapping(NonNull<u8>);

// SAFETY: a read-only mapping never changes. A writable mapping is only
// written through `write_at`, which copies through the pointer and hands out
// no reference, so no thread ever sees the bytes through a shared reference.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

/// A disk image: a regular file or a block device, mapped into memory.
pub struct DiskImage {
    map: Mapping,
    fd: sys::c_int,
    len: u64,
    writable: bool,
}

impl DiskImage {
    /// Maps `path` as a disk image.
    pub fn open(path: &Path, writable: bool) -> io::Result<DiskImage> {
        let name = path.as_os_str().as_bytes();
        if name.contains(&0) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "the path contains a NUL byte"));
        }
        let mut buf = Vec::with_capacity(name.len() + 1);
        buf.extend_from_slice(name);
        buf.push(0);
        let name = CStr::from_bytes_with_nul(&buf).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "bad path"))?;
        let flags = if writable { sys::O_RDWR } else { sys::O_RDONLY };
        let fd = sys::open_path(name, flags)?;
        match DiskImage::from_fd(fd, writable) {
            Ok(image) => Ok(image),
            Err(err) => {
                // SAFETY: the descriptor was just opened and is used nowhere else.
                unsafe {
                    sys::close(fd);
                }
                Err(err)
            }
        }
    }

    /// Maps `path` for reading and writing when the permissions allow it, and
    /// read-only otherwise.
    pub fn open_preferred(path: &Path) -> io::Result<DiskImage> {
        match DiskImage::open(path, true) {
            Err(err) if err.raw_os_error() == Some(EACCES) || err.raw_os_error() == Some(EROFS) => {
                DiskImage::open(path, false)
            }
            other => other,
        }
    }

    fn from_fd(fd: sys::c_int, writable: bool) -> io::Result<DiskImage> {
        let st = sys::fstat_fd(fd)?;
        let len = if st.is_blk() {
            // A block device has no meaningful file size; ask for its capacity.
            let mut bytes: u64 = 0;
            // SAFETY: the ioctl reads a u64 through a valid pointer.
            if unsafe { sys::ioctl(fd, BLKGETSIZE64, &mut bytes) } != 0 {
                return Err(io::Error::last_os_error());
            }
            bytes
        } else {
            st.st_size as u64
        };
        if len == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "the disk image is empty"));
        }
        let prot = sys::PROT_READ | if writable { sys::PROT_WRITE } else { 0 };
        // SAFETY: the kernel chooses the address; the descriptor is open as
        // long as the mapping exists.
        let ptr = unsafe { sys::mmap(std::ptr::null_mut(), len as usize, prot, sys::MAP_SHARED, fd, 0) };
        if ptr == sys::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let map = Mapping(NonNull::new(ptr as *mut u8).ok_or_else(|| io::Error::new(io::ErrorKind::OutOfMemory, "mapping"))?);
        Ok(DiskImage { map, fd, len, writable })
    }

    /// Size of the image in bytes.
    pub fn len(&self) -> u64 {
        self.len
    }

    /// True when the guest may write to the image.
    pub fn is_writable(&self) -> bool {
        self.writable
    }

    /// Capacity in 512-byte blocks, which is what the guest sees.
    pub fn capacity_sectors(&self) -> u64 {
        self.len / SECTOR_SIZE
    }

    /// The whole image as bytes, for a read-only image. A writable image
    /// returns an empty slice: its bytes are only reachable through `read_at`
    /// and `write_at`.
    pub fn data(&self) -> &[u8] {
        if self.writable {
            return &[];
        }
        // SAFETY: [ptr, ptr + len) is a readable mapping that is never
        // written while this value is shared.
        unsafe { std::slice::from_raw_parts(self.map.0.as_ptr(), self.len as usize) }
    }

    /// Copies the part of the image that starts at `offset` into `buf`; returns
    /// the number of bytes copied, which is shorter at the end of the image.
    pub fn read_at(&self, offset: u64, buf: &mut [u8]) -> usize {
        let n = self.fit(offset, buf.len());
        // SAFETY: [ptr + offset, + n) is inside the mapping and readable;
        // `buf` is a different allocation.
        unsafe { std::ptr::copy_nonoverlapping(self.map.0.as_ptr().add(offset as usize), buf.as_mut_ptr(), n) };
        n
    }

    /// Copies `buf` into the image at `offset`. Returns 0 for a read-only
    /// image and the number of bytes copied otherwise.
    pub fn write_at(&self, offset: u64, buf: &[u8]) -> usize {
        if !self.writable {
            return 0;
        }
        let n = self.fit(offset, buf.len());
        // SAFETY: [ptr + offset, + n) is inside the mapping and writable;
        // `buf` is a different allocation.
        unsafe { std::ptr::copy_nonoverlapping(buf.as_ptr(), self.map.0.as_ptr().add(offset as usize), n) };
        n
    }

    /// Number of bytes of a `want`-byte access at `offset` that lie inside the image.
    fn fit(&self, offset: u64, want: usize) -> usize {
        self.len.saturating_sub(offset).min(want as u64) as usize
    }
}

impl Drop for DiskImage {
    fn drop(&mut self) {
        // SAFETY: unmaps exactly the range that was mapped, then closes the
        // descriptor that belongs to this value.
        unsafe {
            sys::munmap(self.map.0.as_ptr() as *mut _, self.len as usize);
            sys::close(self.fd);
        }
    }
}

/// The disk behind a virtio-blk device.
pub struct VirtioBlk {
    disk: Arc<DiskImage>,
    features: u64,
}

impl VirtioBlk {
    pub fn new(disk: Arc<DiskImage>) -> VirtioBlk {
        let mut features = F_SIZE_MAX | F_SEG_MAX | F_BLK_SIZE | F_FLUSH | F_TOPOLOGY;
        if !disk.is_writable() {
            features |= F_RO;
        }
        VirtioBlk { disk, features }
    }

    /// The image behind the device, for the boot loader that reads the kernel
    /// and the ramdisk out of it.
    pub fn disk(&self) -> &Arc<DiskImage> {
        &self.disk
    }

    /// The device configuration structure as the guest reads it.
    fn config(&self) -> [u8; CONFIG_LEN as usize] {
        let mut c = [0u8; CONFIG_LEN as usize];
        write_le(&mut c, 0, self.disk.capacity_sectors(), 8);
        write_le(&mut c, 8, u64::from(SIZE_MAX), 4);
        write_le(&mut c, 12, u64::from(SEG_MAX), 4);
        // The geometry stays zero: the guest does not need it.
        write_le(&mut c, 20, SECTOR_SIZE, 4);
        // physical_block_exp and alignment_offset stay zero: the device has
        // no finer structure than its block, and no offset to align around.
        write_le(&mut c, 26, 1, 2); // minimum I/O size: one block
        // opt_io_size stays zero (no preference), so does wce: writes go
        // straight to the file and nothing is cached.
        c
    }

    /// Moves the data descriptors between the guest and the disk. A request
    /// has to lie completely inside the image.
    fn transfer(&self, mem: &GuestMemory, data: &[Desc], offset: u64, write: bool) -> u8 {
        let total: u64 = data.iter().map(|d| u64::from(d.len)).sum();
        let inside = offset.checked_add(total).map_or(false, |end| end <= self.disk.len());
        if (write && !self.disk.is_writable()) || !inside {
            return STATUS_IOERR;
        }
        let mut pos = 0u64;
        for d in data {
            // An output request carries readable descriptors, an input request
            // writable ones; anything else is not part of the data.
            if d.len == 0 || d.is_write() != !write {
                continue;
            }
            let len = d.len as usize;
            let at = offset + pos;
            let done = if write {
                match mem.slice(d.addr, len) {
                    Some(src) => self.disk.write_at(at, src),
                    None => {
                        // The buffer crosses two RAM areas: go through a copy.
                        let mut tmp = vec![0u8; len];
                        if mem.read(d.addr, &mut tmp) != len {
                            return STATUS_IOERR;
                        }
                        self.disk.write_at(at, &tmp)
                    }
                }
            } else {
                match self.disk.data().get(at as usize..) {
                    Some(rest) => mem.write(d.addr, &rest[..len]),
                    None => {
                        let mut tmp = vec![0u8; len];
                        self.disk.read_at(at, &mut tmp);
                        mem.write(d.addr, &tmp)
                    }
                }
            };
            if done != len {
                return STATUS_IOERR;
            }
            pos += len as u64;
        }
        STATUS_OK
    }

    /// Answers `GET_ID` with the name of the device.
    fn identify(&self, mem: &GuestMemory, data: &[Desc]) -> u8 {
        let id = b"Engine-disk-00000000";
        let mut rest: &[u8] = &id[..];
        for d in data {
            if !d.is_write() || rest.is_empty() {
                continue;
            }
            let n = (d.len as usize).min(rest.len());
            if mem.write(d.addr, &rest[..n]) != n {
                return STATUS_IOERR;
            }
            rest = &rest[n..];
        }
        STATUS_OK
    }
}

impl VirtioDevice for VirtioBlk {
    fn device_id(&self) -> u16 {
        DEVICE_ID_BLOCK
    }

    /// Mass storage controller of the SCSI subclass, which is what the Linux
    /// driver expects to see on a virtio disk.
    fn class_code(&self) -> u32 {
        0x01_00_00
    }

    fn features(&self) -> u64 {
        self.features
    }

    fn config_len(&self) -> u32 {
        CONFIG_LEN
    }

    fn read_config(&self, off: u32, size: u32) -> u64 {
        if off.checked_add(size).map_or(true, |end| end > CONFIG_LEN) {
            return 0;
        }
        read_le(&self.config(), off as usize, size)
    }

    fn handle_request(&self, mem: &GuestMemory, _queue: u16, chain: &DescChain) -> u32 {
        // A request is the header, the data and the status byte, in this order.
        let Some((status, body)) = chain.descs.split_last() else {
            Self::traced(format_args!("virtio-blk: a request with no descriptors is dropped"));
            return 0;
        };
        let Some((head, data)) = body.split_first() else {
            Self::traced(format_args!("virtio-blk: a request with one descriptor is dropped"));
            return 0;
        };
        if !status.is_write() || status.len == 0 || head.is_write() || head.len != HEADER_LEN {
            Self::traced(format_args!(
                "virtio-blk: a request whose header or status descriptor is malformed is dropped ({} descriptor(s), header {} byte(s) {}, status {} byte(s) {})",
                chain.descs.len(),
                head.len,
                if head.is_write() { "writable" } else { "readable" },
                status.len,
                if status.is_write() { "writable" } else { "readable" }
            ));
            return 0;
        }
        let mut hdr = [0u8; HEADER_LEN as usize];
        if mem.read(head.addr, &mut hdr) != hdr.len() {
            Self::traced(format_args!("virtio-blk: the header of a request lies outside RAM"));
            return 0;
        }

        let kind = read_le(&hdr, 0, 4) as u32;
        let sector = read_le(&hdr, 8, 8);
        let total: u32 = data.iter().map(|d| d.len).sum();
        let result = match kind {
            TYPE_IN => self.transfer(mem, data, sector * SECTOR_SIZE, false),
            TYPE_OUT => self.transfer(mem, data, sector * SECTOR_SIZE, true),
            // Nothing is cached in front of the file, so there is nothing to flush.
            TYPE_FLUSH => STATUS_OK,
            TYPE_GET_ID => self.identify(mem, data),
            // SCSI passthrough, discard and write zeroes are not offered.
            _ => STATUS_UNSUP,
        };
        let moved = match (result, kind) {
            (STATUS_OK, TYPE_IN) => total,
            (STATUS_OK, TYPE_GET_ID) => ID_LEN.min(total),
            _ => 0,
        };
        let written = mem.write(status.addr, &[result]);
        Self::traced(format_args!(
            "virtio-blk: request {} (type {kind}) at sector {sector}: {} byte(s) in {} descriptor(s), status byte {result} ({}), {written} byte(s) of it written, {moved} byte(s) of data",
            match kind {
                TYPE_IN => "read",
                TYPE_OUT => "write",
                TYPE_FLUSH => "flush",
                TYPE_GET_ID => "identify",
                _ => "unsupported",
            },
            total,
            data.len(),
            match result {
                STATUS_OK => "ok",
                STATUS_IOERR => "I/O error",
                _ => "unsupported",
            }
        ));
        moved + 1
    }
}

/// Requests reported to the device trace so far.
static REQUEST_TRACE: AtomicUsize = AtomicUsize::new(0);
/// How many requests the device trace holds.
const TRACE_REQUESTS: usize = 60;

impl VirtioBlk {
    /// One line of the device trace.
    fn traced(text: std::fmt::Arguments<'_>) {
        crate::devices::report(&REQUEST_TRACE, TRACE_REQUESTS, text);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::virtio::{DESC_F_NEXT, DESC_F_WRITE};
    use std::path::PathBuf;

    /// An image under the build directory, removed when the test ends.
    struct TestFile(PathBuf);

    impl Drop for TestFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// A 64 KiB image in which every byte of sector `i` holds `i`.
    fn image_file(name: &str) -> (TestFile, Vec<u8>) {
        let mut bytes = Vec::with_capacity(128 * 512);
        for i in 0..128u8 {
            bytes.extend(std::iter::repeat(i).take(512));
        }
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("target").join(name);
        std::fs::write(&path, &bytes).unwrap();
        (TestFile(path), bytes)
    }

    fn test_mem() -> GuestMemory {
        let mut mem = GuestMemory::new();
        mem.add_area(0, 2 * 1024 * 1024).unwrap();
        mem
    }

    /// Puts a request into guest memory: the header at 0x1000, the data
    /// descriptors at the addresses given, and the status byte at 0x3000.
    fn request(mem: &GuestMemory, kind: u32, sector: u64, data: &[(u64, u32, bool)]) -> DescChain {
        let mut hdr = [0u8; HEADER_LEN as usize];
        write_le(&mut hdr, 0, u64::from(kind), 4);
        write_le(&mut hdr, 8, sector, 8);
        mem.write(0x1000, &hdr);
        let mut descs = vec![Desc { addr: 0x1000, len: HEADER_LEN, flags: DESC_F_NEXT, next: 0 }];
        for (i, &(addr, len, writable)) in data.iter().enumerate() {
            descs.push(Desc { addr, len, flags: DESC_F_NEXT | if writable { DESC_F_WRITE } else { 0 }, next: (i + 2) as u16 });
        }
        descs.push(Desc { addr: 0x3000, len: 1, flags: DESC_F_WRITE, next: 0 });
        DescChain { id: 0, descs }
    }

    fn status(mem: &GuestMemory) -> u8 {
        mem.read_u8(0x3000)
    }

    #[test]
    fn a_read_only_image_describes_itself() {
        let (file, bytes) = image_file("blk-describe.img");
        let disk = Arc::new(DiskImage::open(&file.0, false).unwrap());
        assert!(!disk.is_writable());
        assert_eq!(disk.len(), bytes.len() as u64);
        assert_eq!(disk.data(), &bytes[..]);
        assert_eq!(disk.capacity_sectors(), 128);

        let dev = VirtioBlk::new(disk);
        assert_eq!(dev.device_id(), DEVICE_ID_BLOCK);
        assert_eq!(dev.features() & F_RO, F_RO);
        assert_eq!(dev.config_len(), CONFIG_LEN);
        assert_eq!(dev.read_config(0, 8), 128, "capacity in 512-byte blocks");
        assert_eq!(dev.read_config(8, 4), u64::from(SIZE_MAX));
        assert_eq!(dev.read_config(12, 4), u64::from(SEG_MAX));
        assert_eq!(dev.read_config(20, 4), SECTOR_SIZE, "block size");
        assert_eq!(dev.read_config(26, 2), 1, "minimum I/O size");
        assert_eq!(dev.read_config(33, 1), 0);
        assert_eq!(dev.read_config(34, 1), 0, "past the structure");
        assert_eq!(dev.read_config(0xffff_fff0, 32), 0, "an overflowing access");
    }

    #[test]
    fn reads_reach_guest_memory() {
        let (file, bytes) = image_file("blk-read.img");
        let dev = VirtioBlk::new(Arc::new(DiskImage::open(&file.0, false).unwrap()));
        let mem = test_mem();

        // One sector into one descriptor.
        let one = request(&mem, TYPE_IN, 2, &[(0x2000, 512, true)]);
        assert_eq!(dev.handle_request(&mem, 0, &one), 513, "512 bytes of data and the status byte");
        assert_eq!(mem.slice(0x2000, 512).unwrap(), &bytes[2 * 512..3 * 512]);
        assert_eq!(status(&mem), STATUS_OK);

        // Three sectors over two descriptors of different lengths.
        let many = request(&mem, TYPE_IN, 10, &[(0x4000, 512, true), (0x5000, 1024, true)]);
        assert_eq!(dev.handle_request(&mem, 0, &many), 1537);
        assert_eq!(mem.slice(0x4000, 512).unwrap(), &bytes[10 * 512..11 * 512]);
        assert_eq!(mem.slice(0x5000, 1024).unwrap(), &bytes[11 * 512..13 * 512]);

        // Reading past the end of the disk fails and leaves the buffer alone.
        let past = request(&mem, TYPE_IN, 127, &[(0x6000, 1024, true)]);
        mem.write(0x6000, &[0xee; 1024]);
        assert_eq!(dev.handle_request(&mem, 0, &past), 1);
        assert_eq!(status(&mem), STATUS_IOERR);
        assert_eq!(mem.slice(0x6000, 8).unwrap(), &[0xee; 8]);
    }

    #[test]
    fn a_read_only_disk_refuses_writes() {
        let (file, bytes) = image_file("blk-ro.img");
        let dev = VirtioBlk::new(Arc::new(DiskImage::open(&file.0, false).unwrap()));
        let mem = test_mem();
        mem.write(0x4000, &[0x5a; 512]);

        let out = request(&mem, TYPE_OUT, 4, &[(0x4000, 512, false)]);
        assert_eq!(dev.handle_request(&mem, 0, &out), 1);
        assert_eq!(status(&mem), STATUS_IOERR);
        assert_eq!(std::fs::read(&file.0).unwrap(), bytes, "the image is unchanged");

        // Flushes succeed, since nothing is cached.
        let flush = request(&mem, TYPE_FLUSH, 0, &[]);
        assert_eq!(dev.handle_request(&mem, 0, &flush), 1);
        assert_eq!(status(&mem), STATUS_OK);

        // Discard is not among the features the device offers.
        let discard = request(&mem, 11, 0, &[(0x2000, 8, true)]);
        assert_eq!(dev.handle_request(&mem, 0, &discard), 1);
        assert_eq!(status(&mem), STATUS_UNSUP);

        // The identification string goes into the data descriptor.
        let id = request(&mem, TYPE_GET_ID, 0, &[(0x2000, 20, true)]);
        assert_eq!(dev.handle_request(&mem, 0, &id), 21);
        assert_eq!(mem.slice(0x2000, 20).unwrap(), b"Engine-disk-00000000");
        assert_eq!(status(&mem), STATUS_OK);
    }

    #[test]
    fn a_writable_image_takes_writes() {
        let (file, _) = image_file("blk-rw.img");
        let disk = Arc::new(DiskImage::open(&file.0, true).unwrap());
        assert!(disk.is_writable());
        assert!(disk.data().is_empty(), "a writable image hands out no shared view");
        let dev = VirtioBlk::new(disk);
        assert_eq!(dev.features() & F_RO, 0);

        let mem = test_mem();
        let mut sector = vec![0u8; 512];
        sector[..5].copy_from_slice(b"hello");
        mem.write(0x4000, &sector);
        let out = request(&mem, TYPE_OUT, 3, &[(0x4000, 512, false)]);
        assert_eq!(dev.handle_request(&mem, 0, &out), 1);
        assert_eq!(status(&mem), STATUS_OK);

        // The write reached the file itself, and comes back through the device.
        assert_eq!(&std::fs::read(&file.0).unwrap()[3 * 512..3 * 512 + 5], b"hello");
        let back = request(&mem, TYPE_IN, 3, &[(0x2000, 512, true)]);
        assert_eq!(dev.handle_request(&mem, 0, &back), 513);
        assert_eq!(mem.slice(0x2000, 512).unwrap(), &sector[..]);
    }

    #[test]
    fn malformed_requests_are_dropped() {
        let (file, _) = image_file("blk-bad.img");
        let dev = VirtioBlk::new(Arc::new(DiskImage::open(&file.0, false).unwrap()));
        let mem = test_mem();

        // No room for data and a status byte after the header.
        let only_header = request(&mem, TYPE_IN, 0, &[]);
        let only_header = DescChain { descs: only_header.descs[..1].to_vec(), ..only_header };
        assert_eq!(dev.handle_request(&mem, 0, &only_header), 0);

        // A header shorter than the structure.
        let short = DescChain {
            id: 0,
            descs: vec![
                Desc { addr: 0x1000, len: 15, flags: 0, next: 0 },
                Desc { addr: 0x3000, len: 1, flags: DESC_F_WRITE, next: 0 },
            ],
        };
        assert_eq!(dev.handle_request(&mem, 0, &short), 0);
        assert_eq!(mem.read_u8(0x3000), 0, "no status was written");
    }

    #[test]
    fn a_missing_image_is_an_error() {
        assert!(DiskImage::open(Path::new("/nonexistent/engine-test.img"), false).is_err());
        let empty = Path::new(env!("CARGO_MANIFEST_DIR")).join("target").join("blk-empty.img");
        std::fs::write(&empty, []).unwrap();
        assert!(DiskImage::open(&empty, false).is_err(), "an empty file is not a disk");
        let _ = std::fs::remove_file(&empty);
    }
}
