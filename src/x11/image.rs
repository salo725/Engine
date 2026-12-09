//! Getting the guest's picture onto the screen: fitting it into the window,
//! and handing it to the X server, through a memory segment both processes
//! see when the server has the MIT-SHM extension, otherwise in `PutImage`
//! requests.

use std::io;
use std::ptr;

use super::wire::{Connection, Setup, pad, push_i16, push_u16, push_u32};
use crate::display::{BYTES_PER_PIXEL, Picture};
use crate::sys::{self, c_int};

// The usual Z-pixmap of `PutImage`: whole pixels, rows from the top.
const Z_PIXMAP: u8 = 2;
const PUT_IMAGE: u8 = 72;

// Requests of the MIT-SHM extension, by minor opcode.
const SHM_QUERY_VERSION: u8 = 0;
const SHM_ATTACH: u8 = 1;
const SHM_PUT_IMAGE: u8 = 3;

/// A rectangle in the window, in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub x: u16,
    pub y: u16,
    pub width: u16,
    pub height: u16,
}

/// The largest rectangle with the proportions of a `picture` that fits into
/// a window, in the middle of it. A picture is never stretched.
pub fn fit(picture: (u32, u32), window: (u16, u16)) -> Rect {
    let (columns, rows) = (u64::from(picture.0.max(1)), u64::from(picture.1.max(1)));
    let (width, height) = (u64::from(window.0.max(1)), u64::from(window.1.max(1)));
    // Either the width or the height of the window is used completely,
    // whichever leaves less room for the picture.
    let (width, height) = if width * rows <= height * columns { (width, width * rows / columns) } else { (height * columns / rows, height) };
    let width = width.max(1);
    let height = height.max(1);
    Rect {
        x: ((u64::from(window.0.max(1)) - width) / 2) as u16,
        y: ((u64::from(window.1.max(1)) - height) / 2) as u16,
        width: width as u16,
        height: height as u16,
    }
}

/// Writes `picture` into `out`, the image of a window `size` pixels big in
/// the pixel layout of `layout`: fitted in as [`fit`] says, on black. Returns
/// where the picture lies in the window.
pub fn compose(picture: &Picture, out: &mut [u8], size: (u16, u16), layout: &Setup) -> Rect {
    let rect = fit((picture.width, picture.height), size);
    let stride = usize::from(size.0) * BYTES_PER_PIXEL;
    let row_bytes = usize::from(rect.width) * BYTES_PER_PIXEL;
    let black = layout.pixel(0, 0, 0).to_le_bytes();
    for pixel in out.chunks_exact_mut(BYTES_PER_PIXEL) {
        pixel.copy_from_slice(&black);
    }
    // A scaled picture is read column by column and row by row from the
    // nearest pixel of the original.
    let columns: Vec<usize> = (0..rect.width).map(|x| usize::from(x) * picture.width as usize / usize::from(rect.width)).collect();
    for y in 0..rect.height as usize {
        let source_y = y * picture.height as usize / rect.height as usize;
        let from = &picture.pixels[source_y * picture.stride()..][..picture.width as usize * BYTES_PER_PIXEL];
        let to = &mut out[(usize::from(rect.y) + y) * stride + usize::from(rect.x) * BYTES_PER_PIXEL..][..row_bytes];
        if rect.width as u32 == picture.width {
            for (to, from) in to.chunks_exact_mut(BYTES_PER_PIXEL).zip(from.chunks_exact(BYTES_PER_PIXEL)) {
                to.copy_from_slice(&layout.pixel(from[2], from[1], from[0]).to_le_bytes());
            }
        } else {
            for (to, &x) in to.chunks_exact_mut(BYTES_PER_PIXEL).zip(&columns) {
                let from = &from[x * BYTES_PER_PIXEL..][..BYTES_PER_PIXEL];
                to.copy_from_slice(&layout.pixel(from[2], from[1], from[0]).to_le_bytes());
            }
        }
    }
    rect
}

/// A memory segment this process and the X server both see: the image is
/// copied into it, and the server reads it from there instead of the socket.
struct Segment {
    /// The server's name for the segment.
    resource: u32,
    /// The identifier the operating system gave the segment.
    id: c_int,
    /// Where it is mapped in this process.
    address: *mut u8,
    /// Bytes that fit into it.
    len: usize,
}

impl Segment {
    /// Makes a segment of at least `len` bytes and maps it.
    fn new(len: usize) -> io::Result<Segment> {
        let failed = |what: &str| io::Error::other(format!("{what}: {}", io::Error::last_os_error()));
        // SAFETY: plain system calls; the segment is created here and mapped once.
        let id = unsafe { sys::shmget(sys::IPC_PRIVATE, len, sys::IPC_CREAT | 0o600) };
        if id < 0 {
            return Err(failed("a shared memory segment cannot be made"));
        }
        // SAFETY: the identifier is valid; the system chooses the address.
        let address = unsafe { sys::shmat(id, ptr::null(), 0) } as *mut u8;
        if address as isize == -1 {
            // SAFETY: the segment is removed again, having no mapping.
            let err = failed("a shared memory segment cannot be mapped");
            unsafe {
                sys::shmctl(id, sys::IPC_RMID, ptr::null_mut());
            }
            return Err(err);
        }
        Ok(Segment { resource: 0, id, address, len })
    }

    /// Copies `bytes` into the segment.
    fn write(&self, bytes: &[u8]) {
        debug_assert!(bytes.len() <= self.len);
        // SAFETY: the mapping is `self.len` bytes long and only this thread
        // writes to it; the server reads only between two requests.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), self.address, bytes.len()) };
    }
}

impl Drop for Segment {
    fn drop(&mut self) {
        // The segment was marked for removal once the server had attached
        // it, so it goes away with this mapping.
        // SAFETY: the address came from `shmat` and is detached only here.
        unsafe {
            sys::shmdt(self.address.cast());
        }
    }
}

// The mapping belongs to whatever thread owns the window; it moves there once,
// when the window thread starts, and is used only there afterwards.
unsafe impl Send for Segment {}

/// Shows pictures in one window.
pub struct Painter {
    /// Major opcode of the MIT-SHM extension, when the server has it.
    shm: Option<u8>,
    segment: Option<Segment>,
    /// The image of the window in the layout of the server.
    image: Vec<u8>,
}

impl Painter {
    /// A painter that asks the server for shared memory.
    pub fn new(conn: &mut Connection) -> io::Result<Painter> {
        let mut shm = None;
        if let Some(opcode) = conn.extension("MIT-SHM")? {
            if shm_version(conn, opcode)? >= 1 {
                shm = Some(opcode);
            }
        }
        Ok(Painter { shm, segment: None, image: Vec::new() })
    }

    /// A painter that always sends the image through the socket.
    pub fn through_the_socket() -> Painter {
        Painter { shm: None, segment: None, image: Vec::new() }
    }

    /// Whether the last picture went through a memory segment.
    pub fn shares_memory(&self) -> bool {
        self.segment.is_some()
    }

    /// Shows `picture` in the window `drawable`, `size` pixels big. The
    /// call returns once the server has read the image, so the memory it was
    /// read from can be written again.
    pub fn draw(&mut self, conn: &mut Connection, drawable: u32, gc: u32, picture: &Picture, size: (u16, u16)) -> io::Result<()> {
        let len = usize::from(size.0) * usize::from(size.1) * BYTES_PER_PIXEL;
        if self.image.len() != len {
            self.image.resize(len, 0);
        }
        compose(picture, &mut self.image, size, &conn.setup);
        if self.shm.is_some() {
            match self.draw_shared(conn, drawable, gc, size) {
                Ok(()) => return Ok(()),
                // A server that has the extension may still be unable to
                // map the segment (a server in a container, a forwarded
                // display); the socket is used from now on.
                Err(err) => {
                    eprintln!("engine: shared memory with the X server does not work ({err}); the picture is sent through the socket");
                    self.shm = None;
                    self.segment = None;
                }
            }
        }
        put_image(conn, drawable, gc, &self.image, size)
    }

    /// The way of shared memory: the image goes into the segment, and the
    /// server is told to read it from there.
    fn draw_shared(&mut self, conn: &mut Connection, drawable: u32, gc: u32, size: (u16, u16)) -> io::Result<()> {
        let opcode = self.shm.expect("shared memory is in use");
        let len = self.image.len();
        if self.segment.as_ref().is_none_or(|segment| segment.len < len) {
            let mut segment = Segment::new(len)?;
            segment.resource = conn.new_id()?;
            shm_attach(conn, opcode, &segment)?;
            // From now on the segment disappears as soon as nobody maps it,
            // even after a crash; until the server attached it, it stayed.
            // SAFETY: the identifier is valid and nothing else is needed.
            unsafe {
                sys::shmctl(segment.id, sys::IPC_RMID, ptr::null_mut());
            }
            self.segment = Some(segment);
        }
        let segment = self.segment.as_ref().expect("the segment was just made");
        segment.write(&self.image);
        let mut req = vec![opcode, SHM_PUT_IMAGE, 0, 0];
        push_u32(&mut req, drawable);
        push_u32(&mut req, gc);
        push_u16(&mut req, size.0);
        push_u16(&mut req, size.1);
        push_u16(&mut req, 0);
        push_u16(&mut req, 0);
        push_u16(&mut req, size.0);
        push_u16(&mut req, size.1);
        push_i16(&mut req, 0);
        push_i16(&mut req, 0);
        req.push(conn.setup.depth);
        req.push(Z_PIXMAP);
        req.push(0);
        req.push(0);
        push_u32(&mut req, segment.resource);
        push_u32(&mut req, 0);
        conn.request(&req)?;
        // The server has read the segment when it answers anything.
        conn.sync()
    }
}

/// The major version of the server's MIT-SHM extension, or 0 when the
/// request fails.
fn shm_version(conn: &mut Connection, opcode: u8) -> io::Result<u16> {
    let sequence = conn.request(&[opcode, SHM_QUERY_VERSION, 0, 0])?;
    let reply = conn.round_trip(sequence)?;
    Ok(super::wire::u16_at(&reply, 8).unwrap_or(0))
}

/// Tells the server to map the segment too.
fn shm_attach(conn: &mut Connection, opcode: u8, segment: &Segment) -> io::Result<()> {
    let mut req = vec![opcode, SHM_ATTACH, 0, 0];
    push_u32(&mut req, segment.resource);
    push_u32(&mut req, segment.id as u32);
    // Not read only, then padding to the 16 bytes of the request.
    req.extend_from_slice(&[0; 4]);
    conn.request(&req)?;
    conn.sync()
}

/// Sends the image in `PutImage` requests that each fit the server's limit.
fn put_image(conn: &mut Connection, drawable: u32, gc: u32, image: &[u8], size: (u16, u16)) -> io::Result<()> {
    let stride = usize::from(size.0) * BYTES_PER_PIXEL;
    let rows = (conn.max_request - 20) / stride;
    if rows == 0 {
        return Err(io::Error::other("the window is too wide for the X server's requests"));
    }
    let mut y = 0;
    while y < u32::from(size.1) {
        let count = (u32::from(size.1) - y).min(rows as u32);
        let mut req = Vec::with_capacity(20 + count as usize * stride);
        req.extend_from_slice(&[PUT_IMAGE, Z_PIXMAP, 0, 0]);
        push_u32(&mut req, drawable);
        push_u32(&mut req, gc);
        push_u16(&mut req, size.0);
        push_u16(&mut req, count as u16);
        push_i16(&mut req, 0);
        push_i16(&mut req, y as i16);
        req.extend_from_slice(&[0, conn.setup.depth, 0, 0]);
        let from = y as usize * stride;
        req.extend_from_slice(&image[from..from + count as usize * stride]);
        pad(&mut req);
        conn.request(&req)?;
        y += count;
    }
    Ok(())
}
