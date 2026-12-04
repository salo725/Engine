//! virtio-gpu: the display of the virtual machine, in its plain
//! two-dimensional form (no 3D acceleration).
//!
//! The guest keeps its pictures in resources. It announces one, attaches
//! guest memory to it as the pixel storage, asks for rectangles to be copied
//! out of that memory ("transfer to host"), and names the resource shown on
//! the scanout and the rectangles that changed ("flush"). Requests on the
//! control queue are answered with a response header; cursor requests are not
//! answered at all.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use crate::bus::GuestMemory;
use crate::display::{Display, Picture, BYTES_PER_PIXEL};
use crate::devices::read_le;
use crate::virtio::{DescChain, VirtioDevice, DEVICE_ID_GPU};

const QUEUE_CONTROL: u16 = 0;
const QUEUE_CURSOR: u16 = 1;

// Commands of the control queue.
const CMD_GET_DISPLAY_INFO: u32 = 0x0100;
const CMD_RESOURCE_CREATE_2D: u32 = 0x0101;
const CMD_RESOURCE_UNREF: u32 = 0x0102;
const CMD_SET_SCANOUT: u32 = 0x0103;
const CMD_RESOURCE_FLUSH: u32 = 0x0104;
const CMD_TRANSFER_TO_HOST_2D: u32 = 0x0105;
const CMD_RESOURCE_ATTACH_BACKING: u32 = 0x0106;
const CMD_RESOURCE_DETACH_BACKING: u32 = 0x0107;

// Response codes.
const RESP_OK_NODATA: u32 = 0x1100;
const RESP_OK_DISPLAY_INFO: u32 = 0x1101;
const RESP_ERR_UNSPEC: u32 = 0x1200;
const RESP_ERR_OUT_OF_MEMORY: u32 = 0x1201;
const RESP_ERR_INVALID_SCANOUT_ID: u32 = 0x1202;
const RESP_ERR_INVALID_RESOURCE_ID: u32 = 0x1203;
const RESP_ERR_INVALID_PARAMETER: u32 = 0x1205;

// Pixel layouts of resources. Their names give the order of the bytes in
// guest memory; the display holds blue, green, red and alpha or padding.
const FORMAT_B8G8R8A8_UNORM: u32 = 1;
const FORMAT_B8G8R8X8_UNORM: u32 = 2;
const FORMAT_A8R8G8B8_UNORM: u32 = 3;
const FORMAT_X8R8G8B8_UNORM: u32 = 4;
const FORMAT_R8G8B8A8_UNORM: u32 = 67;
const FORMAT_X8B8G8R8_UNORM: u32 = 68;
const FORMAT_A8B8G8R8_UNORM: u32 = 121;
const FORMAT_R8G8B8X8_UNORM: u32 = 134;

/// Whether a pixel layout is one of the eight defined ones, and whether its
/// red and blue bytes have to be exchanged on the way to the display.
fn format_swaps_red_and_blue(format: u32) -> Option<bool> {
    match format {
        FORMAT_B8G8R8A8_UNORM | FORMAT_B8G8R8X8_UNORM => Some(false),
        FORMAT_A8R8G8B8_UNORM | FORMAT_X8R8G8B8_UNORM | FORMAT_R8G8B8A8_UNORM | FORMAT_X8B8G8R8_UNORM | FORMAT_A8B8G8R8_UNORM | FORMAT_R8G8B8X8_UNORM => Some(true),
        _ => None,
    }
}

/// Size of the header that starts every request and response.
const HDR: usize = 24;
/// Scanouts reported in the display information.
const MAX_SCANOUTS: usize = 16;
/// Largest request read out of the guest.
const MAX_REQUEST: u64 = 1 << 20;
/// Longest side of a resource.
const MAX_SIDE: u32 = 16384;
/// Largest pixel storage of one resource: 64 MiB.
const MAX_RESOURCE_PIXELS: u64 = 16 << 20;

/// A rectangle in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Rect {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

impl Rect {
    fn at(req: &[u8], off: usize) -> Option<Rect> {
        Some(Rect { x: u32at(req, off)?, y: u32at(req, off + 4)?, width: u32at(req, off + 8)?, height: u32at(req, off + 12)? })
    }

    /// The part of the rectangle that lies inside a picture of `width` by
    /// `height`; `None` when nothing does.
    fn inside(self, width: u32, height: u32) -> Option<Rect> {
        let (x, y) = (self.x.min(width), self.y.min(height));
        let right = (u64::from(self.x) + u64::from(self.width)).min(u64::from(width)) as u32;
        let bottom = (u64::from(self.y) + u64::from(self.height)).min(u64::from(height)) as u32;
        let cut = Rect { x, y, width: right - x, height: bottom - y };
        (cut.width > 0 && cut.height > 0).then_some(cut)
    }
}

fn u32at(bytes: &[u8], off: usize) -> Option<u32> {
    (off + 4 <= bytes.len()).then(|| read_le(bytes, off, 4) as u32)
}

fn u64at(bytes: &[u8], off: usize) -> Option<u64> {
    (off + 8 <= bytes.len()).then(|| read_le(bytes, off, 8))
}

/// One picture of the guest.
struct Resource {
    width: u32,
    height: u32,
    /// The guest stores red and blue the other way round.
    swap: bool,
    /// The transferred pixels: rows of `width` pixels in the display's layout.
    pixels: Box<[u8]>,
    /// Guest memory the pixels are transferred from: (guest address, length)
    /// in the order the guest listed them.
    backing: Vec<(u64, u32)>,
}

#[derive(Default)]
struct GpuState {
    resources: BTreeMap<u32, Resource>,
    /// Resource shown on the scanout, when one is.
    scanout: Option<u32>,
}

/// Copies the bytes of a resource at `offset` out of the guest memory behind
/// it into `buf`. Returns how many were copied, which is fewer at a gap in
/// the backing or past its end.
fn read_backing(mem: &GuestMemory, backing: &[(u64, u32)], offset: u64, mut buf: &mut [u8]) -> usize {
    let mut done = 0;
    // Offset of the current entry within the resource, and whether the entry
    // holding `offset` was reached.
    let (mut start, mut found) = (0, false);
    for &(addr, len) in backing {
        let len = u64::from(len);
        let skip = if found {
            0
        } else if offset < start + len {
            (offset - start) as usize
        } else {
            start += len;
            continue;
        };
        found = true;
        let n = (len as usize - skip).min(buf.len());
        let copied = mem.read(addr + skip as u64, &mut buf[..n]);
        done += copied;
        buf = &mut buf[n..];
        if copied < n || buf.is_empty() {
            break;
        }
        start += len;
    }
    done
}

/// The virtio-gpu device of one virtual machine.
pub struct VirtioGpu {
    display: Arc<Display>,
    state: Mutex<GpuState>,
}

impl VirtioGpu {
    pub fn new(display: Arc<Display>) -> VirtioGpu {
        VirtioGpu { display, state: Mutex::new(GpuState::default()) }
    }

    /// The display the device draws to.
    pub fn display(&self) -> &Arc<Display> {
        &self.display
    }

    fn lock(&self) -> MutexGuard<'_, GpuState> {
        // The lock is only held for plain memory work, which cannot panic.
        self.state.lock().unwrap_or_else(|err| err.into_inner())
    }

    fn create(&self, id: u32, format: u32, width: u32, height: u32) -> u32 {
        let mut state = self.lock();
        if id == 0 {
            return RESP_ERR_INVALID_RESOURCE_ID;
        }
        let pixels = u64::from(width) * u64::from(height);
        let Some(swap) = format_swaps_red_and_blue(format) else { return RESP_ERR_INVALID_PARAMETER };
        if width == 0 || height == 0 || width > MAX_SIDE || height > MAX_SIDE {
            return RESP_ERR_INVALID_PARAMETER;
        }
        if pixels > MAX_RESOURCE_PIXELS {
            return RESP_ERR_OUT_OF_MEMORY;
        }
        // Creating an id again replaces the picture, as the device model of
        // QEMU does.
        state.resources.insert(id, Resource { width, height, swap, pixels: vec![0; pixels as usize * BYTES_PER_PIXEL].into_boxed_slice(), backing: Vec::new() });
        RESP_OK_NODATA
    }

    fn unref(&self, id: u32) -> u32 {
        let mut state = self.lock();
        if state.resources.remove(&id).is_none() {
            return RESP_ERR_INVALID_RESOURCE_ID;
        }
        if state.scanout == Some(id) {
            state.scanout = None;
            self.show_black();
        }
        RESP_OK_NODATA
    }

    fn set_scanout(&self, scanout: u32, id: u32) -> u32 {
        let mut state = self.lock();
        if scanout != 0 {
            return RESP_ERR_INVALID_SCANOUT_ID;
        }
        if id == 0 {
            state.scanout = None;
            self.show_black();
            return RESP_OK_NODATA;
        }
        if !state.resources.contains_key(&id) {
            return RESP_ERR_INVALID_RESOURCE_ID;
        }
        state.scanout = Some(id);
        let res = &state.resources[&id];
        // The display takes the size of the picture the guest shows.
        if self.display.size() != (res.width, res.height) {
            self.display.resize(res.width, res.height);
        }
        self.display.blit(0, 0, res.width, res.height, &res.pixels, res.width as usize * BYTES_PER_PIXEL);
        RESP_OK_NODATA
    }

    /// Copies a rectangle of the resource's backing into the resource. The
    /// rows of the rectangle lie end to end in the backing from `offset`.
    fn transfer(&self, mem: &GuestMemory, id: u32, rect: Rect, offset: u64) -> u32 {
        let mut state = self.lock();
        let Some(res) = state.resources.get_mut(&id) else { return RESP_ERR_INVALID_RESOURCE_ID };
        let Some(rect) = rect.inside(res.width, res.height) else { return RESP_OK_NODATA };
        let row_bytes = rect.width as usize * BYTES_PER_PIXEL;
        let stride = res.width as usize * BYTES_PER_PIXEL;
        let mut row = vec![0u8; row_bytes];
        for line in 0..rect.height {
            let at = offset + u64::from(line) * row_bytes as u64;
            // Only what the backing holds is copied; the rest of the line
            // keeps what the resource had there.
            let copied = read_backing(mem, &res.backing, at, &mut row);
            if res.swap {
                for px in row[..copied].chunks_exact_mut(BYTES_PER_PIXEL) {
                    px.swap(0, 2);
                }
            }
            let to = (rect.y + line) as usize * stride + rect.x as usize * BYTES_PER_PIXEL;
            res.pixels[to..to + copied].copy_from_slice(&row[..copied]);
        }
        RESP_OK_NODATA
    }

    fn flush(&self, id: u32, rect: Rect) -> u32 {
        let state = self.lock();
        let Some(res) = state.resources.get(&id) else { return RESP_ERR_INVALID_RESOURCE_ID };
        // Only the resource on the scanout is visible; flushing another one
        // changes nothing on screen.
        if state.scanout == Some(id) {
            if let Some(rect) = rect.inside(res.width, res.height) {
                // The display reads the rectangle from its top left corner on.
                let stride = res.width as usize * BYTES_PER_PIXEL;
                let from = rect.y as usize * stride + rect.x as usize * BYTES_PER_PIXEL;
                self.display.blit(rect.x, rect.y, rect.width, rect.height, &res.pixels[from..], stride);
            }
        }
        RESP_OK_NODATA
    }

    fn attach(&self, id: u32, req: &[u8]) -> u32 {
        let Some(count) = u32at(req, HDR + 4) else { return RESP_ERR_INVALID_PARAMETER };
        // The entries follow the request body, 16 bytes each.
        let Some(end) = (count as usize).checked_mul(16).and_then(|n| (HDR + 8).checked_add(n)) else { return RESP_ERR_INVALID_PARAMETER };
        if end > req.len() {
            return RESP_ERR_INVALID_PARAMETER;
        }
        let mut backing = Vec::with_capacity(count as usize);
        for i in 0..count as usize {
            let at = HDR + 8 + i * 16;
            match (u64at(req, at), u32at(req, at + 8)) {
                (Some(addr), Some(size)) if size > 0 => backing.push((addr, size)),
                (Some(_), Some(0)) => {}
                _ => return RESP_ERR_INVALID_PARAMETER,
            }
        }
        match self.lock().resources.get_mut(&id) {
            Some(res) => {
                res.backing = backing;
                RESP_OK_NODATA
            }
            None => RESP_ERR_INVALID_RESOURCE_ID,
        }
    }

    fn detach(&self, id: u32) -> u32 {
        match self.lock().resources.get_mut(&id) {
            Some(res) => {
                res.backing.clear();
                RESP_OK_NODATA
            }
            None => RESP_ERR_INVALID_RESOURCE_ID,
        }
    }

    /// Shows a black picture: the scanout has no resource.
    fn show_black(&self) {
        let (width, height) = self.display.size();
        self.display.show(&Picture::new(width, height));
    }

    fn command(&self, mem: &GuestMemory, kind: u32, req: &[u8]) -> u32 {
        let resource = || u32at(req, HDR);
        let bad = RESP_ERR_INVALID_PARAMETER;
        match kind {
            CMD_GET_DISPLAY_INFO => RESP_OK_DISPLAY_INFO,
            CMD_RESOURCE_CREATE_2D => match (resource(), u32at(req, HDR + 4), u32at(req, HDR + 8), u32at(req, HDR + 12)) {
                (Some(id), Some(format), Some(width), Some(height)) => self.create(id, format, width, height),
                _ => bad,
            },
            CMD_RESOURCE_UNREF => resource().map_or(bad, |id| self.unref(id)),
            CMD_SET_SCANOUT => match (Rect::at(req, HDR), u32at(req, HDR + 16), u32at(req, HDR + 20)) {
                (Some(_), Some(scanout), Some(id)) => self.set_scanout(scanout, id),
                _ => bad,
            },
            CMD_RESOURCE_FLUSH => match (Rect::at(req, HDR), u32at(req, HDR + 16)) {
                (Some(rect), Some(id)) => self.flush(id, rect),
                _ => bad,
            },
            CMD_TRANSFER_TO_HOST_2D => match (Rect::at(req, HDR), u64at(req, HDR + 16), u32at(req, HDR + 24)) {
                (Some(rect), Some(offset), Some(id)) => self.transfer(mem, id, rect, offset),
                _ => bad,
            },
            CMD_RESOURCE_ATTACH_BACKING => resource().map_or(bad, |id| self.attach(id, req)),
            CMD_RESOURCE_DETACH_BACKING => resource().map_or(bad, |id| self.detach(id)),
            // Capability sets (3D), EDID and blob resources are not offered.
            _ => RESP_ERR_UNSPEC,
        }
    }
}

impl VirtioDevice for VirtioGpu {
    fn device_id(&self) -> u16 {
        DEVICE_ID_GPU
    }

    /// Display controller of the "other" subclass.
    fn class_code(&self) -> u32 {
        0x03_80_00
    }

    fn features(&self) -> u64 {
        0
    }

    fn num_queues(&self) -> u16 {
        2
    }

    fn config_len(&self) -> u32 {
        16
    }

    fn read_config(&self, off: u32, size: u32) -> u64 {
        if off.checked_add(size).map_or(true, |end| end > 16) {
            return 0;
        }
        let mut config = [0u8; 16];
        config[8..12].copy_from_slice(&1u32.to_le_bytes()); // one scanout
        read_le(&config, off as usize, size)
    }

    fn handle_request(&self, mem: &GuestMemory, queue: u16, chain: &DescChain) -> u32 {
        // A cursor request moves the mouse pointer, which is not drawn
        // separately, and gets no answer.
        if chain.read_len() > MAX_REQUEST || queue == QUEUE_CURSOR {
            return 0;
        }
        let mut req = vec![0u8; chain.read_len() as usize];
        if chain.read(mem, &mut req) != req.len() || req.len() < HDR {
            return 0;
        }
        let code = self.command(mem, read_le(&req, 0, 4) as u32, &req);
        let body = if code == RESP_OK_DISPLAY_INFO { MAX_SCANOUTS * 24 } else { 0 };
        let mut resp = vec![0u8; HDR + body];
        resp[0..4].copy_from_slice(&code.to_le_bytes());
        // The flags come back unchanged, and with them the fence flag: the
        // Linux driver reads the fence out of the response's own header.
        resp[4..8].copy_from_slice(&req[4..8]);
        resp[8..16].copy_from_slice(&req[8..16]);
        if body != 0 {
            let (width, height) = self.display.size();
            let first = &mut resp[HDR..HDR + 24];
            first[8..12].copy_from_slice(&width.to_le_bytes());
            first[12..16].copy_from_slice(&height.to_le_bytes());
            first[16..20].copy_from_slice(&1u32.to_le_bytes());
        }
        chain.write(mem, &resp) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::virtio::{Desc, DESC_F_NEXT, DESC_F_WRITE};

    const OK: u32 = RESP_OK_NODATA;
    const NO_RESOURCE: u32 = RESP_ERR_INVALID_RESOURCE_ID;
    const BAD: u32 = RESP_ERR_INVALID_PARAMETER;

    fn setup() -> (Arc<Display>, VirtioGpu, GuestMemory) {
        let display = Arc::new(Display::new(4, 2));
        let mut mem = GuestMemory::new();
        mem.add_area(0, 1024 * 1024).unwrap();
        let gpu = VirtioGpu::new(display.clone());
        (display, gpu, mem)
    }

    /// The header that starts every request.
    fn header(kind: u32, fence: u64) -> Vec<u8> {
        let mut h = vec![0u8; HDR];
        h[0..4].copy_from_slice(&kind.to_le_bytes());
        h[4..8].copy_from_slice(&1u32.to_le_bytes()); // a fence is wanted
        h[8..16].copy_from_slice(&fence.to_le_bytes());
        h
    }

    fn with(mut req: Vec<u8>, fields: &[u64]) -> Vec<u8> {
        for f in fields {
            req.extend_from_slice(&f.to_le_bytes()[..4]);
        }
        req
    }

    fn pixel(display: &Display, x: usize, y: usize) -> [u8; 4] {
        let picture = display.picture();
        picture.pixels[(y * picture.width as usize + x) * 4..(y * picture.width as usize + x) * 4 + 4].try_into().unwrap()
    }

    /// Sends a control request, optionally split over two readable
    /// descriptors, and returns what the device wrote for its answer.
    fn send(gpu: &VirtioGpu, mem: &GuestMemory, queue: u16, req: &[u8], split: Option<usize>) -> u32 {
        let mut descs = Vec::new();
        let mut next;
        match split {
            Some(at) => {
                descs.push(Desc { addr: 0x100, len: at as u32, flags: DESC_F_NEXT, next: 1 });
                descs.push(Desc { addr: 0x100 + at as u64, len: (req.len() - at) as u32, flags: DESC_F_NEXT, next: 2 });
                next = 2;
            }
            None => {
                descs.push(Desc { addr: 0x100, len: req.len() as u32, flags: DESC_F_NEXT, next: 1 });
                next = 1;
            }
        }
        descs.push(Desc { addr: 0x10000, len: 512, flags: DESC_F_WRITE, next });
        mem.write(0x100, req);
        mem.write(0x10000, &[0xee; 512]);
        gpu.handle_request(mem, queue, &DescChain { id: 0, descs })
    }

    /// The answer in guest memory: code, fence, the first scanout and the flags.
    fn answer(mem: &GuestMemory) -> (u32, u64, [u32; 6], u32) {
        let mut bytes = [0u8; 48];
        mem.read(0x10000, &mut bytes);
        let code = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        let flags = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        let fence = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        let fields: Vec<u32> = bytes[HDR..HDR + 24].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        (code, fence, [fields[0], fields[1], fields[2], fields[3], fields[4], fields[5]], flags)
    }

    #[test]
    fn display_information_names_the_scanout() {
        let (display, gpu, mem) = setup();
        assert_eq!(gpu.device_id(), DEVICE_ID_GPU);
        assert_eq!(gpu.num_queues(), 2);
        assert_eq!(gpu.config_len(), 16);
        assert_eq!(gpu.read_config(8, 4), 1, "one scanout");
        assert_eq!(gpu.read_config(12, 4), 0, "no capability sets");
        assert_eq!(gpu.read_config(0, 4), 0, "no pending events");
        assert_eq!(gpu.read_config(14, 4), 0, "past the end of the configuration");

        let written = send(&gpu, &mem, QUEUE_CONTROL, &header(CMD_GET_DISPLAY_INFO, 7), None);
        assert_eq!(written, HDR as u32 + 16 * 24);
        let (code, fence, first, flags) = answer(&mem);
        assert_eq!(code, RESP_OK_DISPLAY_INFO);
        assert_eq!(fence, 7, "the fence comes back");
        assert_eq!(flags, 1, "and the fence flag with it");
        assert_eq!(first, [0, 0, 4, 2, 1, 0], "x, y, width, height, enabled, flags");
        assert_eq!(display.generation(), 0, "nothing was drawn");
        assert_eq!(display.size(), (4, 2));
    }

    #[test]
    fn a_picture_travels_from_guest_memory_to_the_display() {
        let (display, gpu, mem) = setup();
        // A 4x2 picture, 16 bytes per row; blue differs per pixel so that
        // every pixel can be told apart.
        let mut src = Vec::new();
        for (y, (g, r, a)) in [(0x10u8, 0x20u8, 0xffu8), (0x11, 0x21, 0x80)].iter().enumerate() {
            for x in 0..4u8 {
                src.extend_from_slice(&[x + (y as u8) * 4, *g, *r, *a]);
            }
        }
        mem.write(0x20000, &src);

        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_RESOURCE_CREATE_2D, 1), &[1, u64::from(FORMAT_B8G8R8A8_UNORM), 4, 2]), None), HDR as u32);
        assert_eq!(answer(&mem).0, OK);
        {
            let state = gpu.lock();
            let res = &state.resources[&1];
            assert_eq!((res.width, res.height), (4, 2));
            assert_eq!(res.pixels.len(), 32);
        }

        // The backing entry is (guest address, length); the request is split
        // in the middle of the address field.
        let attach = with(header(CMD_RESOURCE_ATTACH_BACKING, 2), &[1, 1]);
        let attach = with(attach, &[0x20000, 0, 32, 0]);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &attach, Some(34)), HDR as u32);
        assert_eq!(gpu.lock().resources[&1].backing, vec![(0x20000, 32)]);

        // Showing the resource before anything was transferred shows black.
        let scanout = with(header(CMD_SET_SCANOUT, 3), &[0, 0, 0, 0, 0, 1]);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &scanout, None), HDR as u32);
        assert_eq!(answer(&mem).0, OK);
        assert_eq!(gpu.lock().scanout, Some(1));

        // Two pixels wide, two rows, starting at the second pixel. The rows of
        // the rectangle lie end to end in the backing from byte 4, so the
        // second row continues where the first one ended in the guest picture.
        let transfer = with(header(CMD_TRANSFER_TO_HOST_2D, 4), &[1, 0, 2, 2, 4, 0, 1, 0]);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &transfer, None), HDR as u32);
        assert_eq!(answer(&mem).0, OK);
        {
            let state = gpu.lock();
            let res = &state.resources[&1];
            assert_eq!(&res.pixels[0..4], &[0, 0, 0, 0], "the first pixel was not in the rectangle");
            assert_eq!(&res.pixels[4..12], &src[4..12], "row 0 of the rectangle");
            assert_eq!(&res.pixels[20..28], &src[12..20], "row 1 of the rectangle");
        }
        assert_eq!(pixel(&display, 1, 0), [0, 0, 0, 0], "not flushed yet");

        let flush = with(header(CMD_RESOURCE_FLUSH, 5), &[1, 0, 2, 2, 1, 0]);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &flush, None), HDR as u32);
        assert_eq!(pixel(&display, 1, 0), [1, 0x10, 0x20, 0xff]);
        assert_eq!(pixel(&display, 2, 0), [2, 0x10, 0x20, 0xff]);
        assert_eq!(pixel(&display, 1, 1), [3, 0x10, 0x20, 0xff]);
        assert_eq!(pixel(&display, 0, 0), [0, 0, 0, 0]);
        assert_eq!(pixel(&display, 3, 1), [0, 0, 0, 0]);
        assert_eq!(display.generation(), 2, "shown, then flushed");
    }

    #[test]
    fn the_display_takes_the_size_of_the_shown_picture() {
        let (display, gpu, mem) = setup();
        assert_eq!(display.size(), (4, 2));
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_RESOURCE_CREATE_2D, 1), &[1, 1, 3, 5]), None), HDR as u32);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_SET_SCANOUT, 2), &[0, 0, 0, 0, 0, 1]), None), HDR as u32);
        assert_eq!(display.size(), (3, 5), "the display follows the picture");
        assert!(display.picture().pixels.iter().all(|&b| b == 0));

        // A flush reaching past the picture's edge is cut to it.
        mem.write(0x20000, &[0x99; 60]);
        let attach = with(header(CMD_RESOURCE_ATTACH_BACKING, 3), &[1, 1]);
        let attach = with(attach, &[0x20000, 0, 60, 0]);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &attach, None), HDR as u32);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_TRANSFER_TO_HOST_2D, 4), &[0, 0, 3, 5, 0, 0, 1, 0]), None), HDR as u32);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_RESOURCE_FLUSH, 5), &[0, 0, 9, 9, 1, 0]), None), HDR as u32);
        assert_eq!(display.size(), (3, 5));
        assert_eq!(pixel(&display, 0, 0), [0x99; 4]);
        assert_eq!(pixel(&display, 2, 4), [0x99; 4]);

        // Only the rectangle named in a flush reaches the display.
        mem.write(0x20000, &[0x66; 4]);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_TRANSFER_TO_HOST_2D, 8), &[2, 4, 1, 1, 0, 0, 1, 0]), None), HDR as u32);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_RESOURCE_FLUSH, 9), &[2, 4, 1, 1, 1, 0]), None), HDR as u32);
        assert_eq!(pixel(&display, 2, 4), [0x66; 4]);
        assert_eq!(pixel(&display, 1, 4), [0x99; 4], "neighbour untouched");

        // The display information names the new size, and a scanout without a
        // resource keeps it and shows black.
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &header(CMD_GET_DISPLAY_INFO, 6), None), HDR as u32 + 16 * 24);
        assert_eq!(answer(&mem).2, [0, 0, 3, 5, 1, 0]);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_SET_SCANOUT, 7), &[0, 0, 0, 0, 0, 0]), None), HDR as u32);
        assert_eq!(display.size(), (3, 5));
        assert!(display.picture().pixels.iter().all(|&b| b == 0));
    }

    #[test]
    fn pixels_arrive_in_the_layout_of_the_display() {
        // Android's graphics allocator hands out buffers whose bytes are red,
        // green, blue and padding in memory, which is virtio-gpu layout 134.
        let (display, gpu, mem) = setup();
        let mut src = Vec::new();
        for n in 0..8u8 {
            src.extend_from_slice(&[n, 0x20, 0x30, 0x40 + n]);
        }
        mem.write(0x20000, &src);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_RESOURCE_CREATE_2D, 1), &[1, u64::from(FORMAT_R8G8B8X8_UNORM), 4, 2]), None), HDR as u32);
        let attach = with(header(CMD_RESOURCE_ATTACH_BACKING, 2), &[1, 1]);
        let attach = with(attach, &[0x20000, 0, 32, 0]);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &attach, None), HDR as u32);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_TRANSFER_TO_HOST_2D, 3), &[0, 0, 4, 2, 0, 0, 1, 0]), None), HDR as u32);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_SET_SCANOUT, 4), &[0, 0, 0, 0, 0, 1]), None), HDR as u32);
        assert_eq!(pixel(&display, 0, 0), [0x30, 0x20, 0, 0x40], "blue, green, red, padding");
        assert_eq!(pixel(&display, 3, 1), [0x30, 0x20, 7, 0x47]);

        // A layout already stored as blue, green, red is taken as it is.
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_RESOURCE_CREATE_2D, 5), &[2, u64::from(FORMAT_B8G8R8X8_UNORM), 4, 2]), None), HDR as u32);
        let attach = with(header(CMD_RESOURCE_ATTACH_BACKING, 6), &[2, 1]);
        let attach = with(attach, &[0x20000, 0, 32, 0]);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &attach, None), HDR as u32);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_TRANSFER_TO_HOST_2D, 7), &[0, 0, 4, 2, 0, 0, 2, 0]), None), HDR as u32);
        let state = gpu.lock();
        assert_eq!(&state.resources[&1].pixels[0..4], &[0x30, 0x20, 0, 0x40]);
        assert_eq!(&state.resources[&2].pixels[0..4], &[0, 0x20, 0x30, 0x40]);
        assert_eq!((state.resources[&1].swap, state.resources[&2].swap), (true, false));
    }

    #[test]
    fn the_backing_may_come_in_pieces() {
        let (_, gpu, mem) = setup();
        mem.write(0x20000, &[0xaa; 8]);
        mem.write(0x30000, &[0xbb; 8]);
        mem.write(0x30008, &[0xcc; 8]);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_RESOURCE_CREATE_2D, 1), &[7, 1, 4, 2]), None), HDR as u32);
        let attach = with(header(CMD_RESOURCE_ATTACH_BACKING, 2), &[7, 3]);
        let attach = with(attach, &[0x20000, 0, 8, 0]);
        let attach = with(attach, &[0x30000, 0, 8, 0]);
        let attach = with(attach, &[0x30008, 0, 8, 0]);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &attach, None), HDR as u32);

        let whole = with(header(CMD_TRANSFER_TO_HOST_2D, 3), &[0, 0, 4, 2, 0, 0, 7, 0]);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &whole, None), HDR as u32);
        let state = gpu.lock();
        let res = &state.resources[&7];
        assert_eq!(&res.pixels[0..8], &[0xaa; 8]);
        assert_eq!(&res.pixels[8..16], &[0xbb; 8]);
        assert_eq!(&res.pixels[16..24], &[0xcc; 8]);
        assert_eq!(&res.pixels[24..32], &[0; 8], "past the end of the backing: left as it was");

        // From an offset inside the second piece.
        drop(state);
        let part = with(header(CMD_TRANSFER_TO_HOST_2D, 4), &[0, 0, 2, 1, 12, 0, 7, 0]);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &part, None), HDR as u32);
        let state = gpu.lock();
        assert_eq!(&state.resources[&7].pixels[0..8], &[0xbb, 0xbb, 0xbb, 0xbb, 0xcc, 0xcc, 0xcc, 0xcc]);
    }

    #[test]
    fn bad_requests_are_refused_and_change_nothing() {
        let (display, gpu, mem) = setup();
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_RESOURCE_CREATE_2D, 1), &[1, 1, 4, 2]), None), HDR as u32);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_SET_SCANOUT, 2), &[0, 0, 0, 0, 0, 9]), None), HDR as u32);
        assert_eq!(answer(&mem).0, NO_RESOURCE, "a resource that does not exist");
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_SET_SCANOUT, 3), &[0, 0, 0, 0, 1, 1]), None), HDR as u32);
        assert_eq!(answer(&mem).0, RESP_ERR_INVALID_SCANOUT_ID, "there is one scanout");

        // A flush of a resource that is not shown is accepted and draws nothing.
        let flush = with(header(CMD_RESOURCE_FLUSH, 4), &[0, 0, 4, 2, 1, 0]);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &flush, None), HDR as u32);
        assert_eq!(answer(&mem).0, OK);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_RESOURCE_FLUSH, 5), &[0, 0, 4, 2, 3, 0]), None), HDR as u32);
        assert_eq!(answer(&mem).0, NO_RESOURCE);
        assert_eq!(display.generation(), 0);

        // Resource id 0, a strange pixel layout, absurd sizes, too many pixels.
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_RESOURCE_CREATE_2D, 6), &[0, 1, 4, 2]), None), HDR as u32);
        assert_eq!(answer(&mem).0, NO_RESOURCE);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_RESOURCE_CREATE_2D, 7), &[2, 5, 4, 2]), None), HDR as u32);
        assert_eq!(answer(&mem).0, BAD);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_RESOURCE_CREATE_2D, 8), &[2, 1, 0x10_000, 2]), None), HDR as u32);
        assert_eq!(answer(&mem).0, BAD);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_RESOURCE_CREATE_2D, 9), &[2, 1, 16384, 16384]), None), HDR as u32);
        assert_eq!(answer(&mem).0, RESP_ERR_OUT_OF_MEMORY);
        assert_eq!(gpu.lock().resources.len(), 1, "no resource was added");

        // Commands that are not offered, and bodies that are too short.
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &header(0x010a, 10), None), HDR as u32);
        assert_eq!(answer(&mem).0, RESP_ERR_UNSPEC);
        let short = with(header(CMD_SET_SCANOUT, 11), &[0, 0, 0, 0, 0]);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &short, None), HDR as u32);
        assert_eq!(answer(&mem).0, BAD);
        let entries = with(header(CMD_RESOURCE_ATTACH_BACKING, 12), &[1, 50]);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &entries, None), HDR as u32);
        assert_eq!(answer(&mem).0, BAD, "the entries are missing");

        // Cursor requests get no answer, whatever they say.
        assert_eq!(send(&gpu, &mem, QUEUE_CURSOR, &header(CMD_GET_DISPLAY_INFO, 13), None), 0);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &[0u8; 8], None), 0, "shorter than a header");
        assert_eq!(gpu.lock().resources.len(), 1);
    }

    #[test]
    fn rectangles_are_cut_to_the_picture() {
        let (display, gpu, mem) = setup();
        mem.write(0x20000, &[0x77; 64]);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_RESOURCE_CREATE_2D, 1), &[1, 1, 4, 2]), None), HDR as u32);
        let attach = with(header(CMD_RESOURCE_ATTACH_BACKING, 2), &[1, 1]);
        let attach = with(attach, &[0x20000, 0, 64, 0]);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &attach, None), HDR as u32);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_SET_SCANOUT, 3), &[0, 0, 0, 0, 0, 1]), None), HDR as u32);

        // Reaching over the right and bottom edge: only the corner that
        // exists is copied.
        let corner = with(header(CMD_TRANSFER_TO_HOST_2D, 4), &[3, 1, 5, 5, 0, 0, 1, 0]);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &corner, None), HDR as u32);
        let state = gpu.lock();
        assert_eq!(&state.resources[&1].pixels[28..32], &[0x77; 4]);
        assert_eq!(&state.resources[&1].pixels[24..28], &[0; 4]);
        drop(state);

        // Entirely outside, and with sizes that would overflow: no change.
        let outside = with(header(CMD_TRANSFER_TO_HOST_2D, 5), &[9, 9, 4, 4, 0, 0, 1, 0]);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &outside, None), HDR as u32);
        let flood = with(header(CMD_TRANSFER_TO_HOST_2D, 6), &[0xffff_fff0, 0, 0x100, 0x100, 0, 0, 1, 0]);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &flood, None), HDR as u32);
        assert_eq!(&gpu.lock().resources[&1].pixels[0..28], &[0; 28]);

        let flush = with(header(CMD_RESOURCE_FLUSH, 7), &[0, 0, 9, 9, 1, 0]);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &flush, None), HDR as u32);
        assert_eq!(pixel(&display, 3, 1), [0x77; 4]);
        assert_eq!(pixel(&display, 2, 1), [0, 0, 0, 0]);
    }

    #[test]
    fn removing_the_shown_resource_blanks_the_display() {
        let (display, gpu, mem) = setup();
        mem.write(0x20000, &[0x55; 32]);
        let show = |fence: u64| {
            assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_RESOURCE_CREATE_2D, fence), &[1, 1, 4, 2]), None), HDR as u32);
            let attach = with(header(CMD_RESOURCE_ATTACH_BACKING, fence + 1), &[1, 1]);
            let attach = with(attach, &[0x20000, 0, 32, 0]);
            assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &attach, None), HDR as u32);
            assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_SET_SCANOUT, fence + 2), &[0, 0, 0, 0, 0, 1]), None), HDR as u32);
            assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_TRANSFER_TO_HOST_2D, fence + 3), &[0, 0, 4, 2, 0, 0, 1, 0]), None), HDR as u32);
            assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_RESOURCE_FLUSH, fence + 4), &[0, 0, 4, 2, 1, 0]), None), HDR as u32);
        };
        show(10);
        assert_eq!(pixel(&display, 2, 1), [0x55; 4], "showing the resource draws it");

        // Without its backing nothing can be transferred any more.
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_RESOURCE_DETACH_BACKING, 20), &[1, 0]), None), HDR as u32);
        assert!(gpu.lock().resources[&1].backing.is_empty());

        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_RESOURCE_UNREF, 21), &[1, 0]), None), HDR as u32);
        assert!(gpu.lock().resources.is_empty());
        assert_eq!(gpu.lock().scanout, None);
        assert!(display.picture().pixels.iter().all(|&b| b == 0));
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_TRANSFER_TO_HOST_2D, 22), &[0, 0, 4, 2, 0, 0, 1, 0]), None), HDR as u32);
        assert_eq!(answer(&mem).0, NO_RESOURCE);

        // A scanout set to no resource is accepted too.
        show(30);
        assert_eq!(send(&gpu, &mem, QUEUE_CONTROL, &with(header(CMD_SET_SCANOUT, 40), &[0, 0, 0, 0, 0, 0]), None), HDR as u32);
        assert_eq!(answer(&mem).0, OK);
        assert!(display.picture().pixels.iter().all(|&b| b == 0));
    }
}
