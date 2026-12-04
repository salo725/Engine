//! What the virtual machine shows, and how a picture of it is written to a
//! file as a PNG image without any library.
//!
//! The display is one picture in the guest's own pixel layout: four bytes per
//! pixel in the order blue, green, red and an alpha or padding byte, which is
//! the layout virtio-gpu and every PC graphics card use in memory. The
//! graphics device writes to it, the window thread and the screenshot code
//! read it. A screen has no transparent parts, so the fourth byte is never
//! used as transparency.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

/// Bytes per pixel of the display.
pub const BYTES_PER_PIXEL: usize = 4;

/// The picture of one display, shared between the graphics device and whoever
/// shows or saves it.
pub struct Display {
    state: Mutex<Picture>,
    /// Number of changes so far; lets the window thread skip frames in which
    /// nothing moved.
    generation: AtomicU64,
}

/// Width, height and pixels of the display at one moment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Picture {
    pub width: u32,
    pub height: u32,
    /// Rows of `width * BYTES_PER_PIXEL` bytes, top row first.
    pub pixels: Box<[u8]>,
}

impl Picture {
    /// An all-black picture.
    pub fn new(width: u32, height: u32) -> Picture {
        let len = width as usize * height as usize * BYTES_PER_PIXEL;
        Picture { width, height, pixels: vec![0; len].into_boxed_slice() }
    }

    /// Bytes between the first pixel of two rows.
    pub fn stride(&self) -> usize {
        self.width as usize * BYTES_PER_PIXEL
    }

    /// The picture as a PNG file (8-bit red, green, blue, alpha; no interlacing).
    pub fn encode_png(&self) -> Vec<u8> {
        encode_png(self.width, self.height, &self.pixels, self.stride())
    }
}

impl Display {
    /// A black display of the given size.
    pub fn new(width: u32, height: u32) -> Display {
        Display {
            state: Mutex::new(Picture::new(width, height)),
            generation: AtomicU64::new(0),
        }
    }

    /// Gives access to the picture; the lock is held for the call.
    pub fn with_picture<R>(&self, f: impl FnOnce(&Picture) -> R) -> R {
        f(&self.lock())
    }

    /// The picture as it is now, copied.
    pub fn picture(&self) -> Picture {
        self.lock().clone()
    }

    /// Width and height in pixels.
    pub fn size(&self) -> (u32, u32) {
        let picture = self.lock();
        (picture.width, picture.height)
    }

    /// Number of changes so far.
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// Changes the size of the display; the picture starts black again.
    pub fn resize(&self, width: u32, height: u32) {
        let mut picture = self.lock();
        if picture.width != width || picture.height != height {
            *picture = Picture::new(width, height);
            self.changed();
        }
    }

    /// Copies a rectangle of `src`, a picture of the display's own layout
    /// whose rows are `src_stride` bytes apart, onto the display at (`x`, `y`).
    /// Parts outside the display are cut off.
    pub fn blit(&self, x: u32, y: u32, width: u32, height: u32, src: &[u8], src_stride: usize) {
        {
            let mut picture = self.lock();
            blit(&mut picture, x, y, width, height, src, src_stride);
        }
        self.changed();
    }

    /// Replaces the whole picture; the sizes have to match the display.
    pub fn show(&self, src: &Picture) {
        {
            let mut picture = self.lock();
            if picture.width == src.width && picture.height == src.height {
                picture.pixels.copy_from_slice(&src.pixels);
            } else {
                *picture = src.clone();
            }
        }
        self.changed();
    }

    fn lock(&self) -> MutexGuard<'_, Picture> {
        // The lock is only held for plain memory copies, which cannot panic.
        self.state.lock().unwrap_or_else(|err| err.into_inner())
    }

    fn changed(&self) {
        self.generation.fetch_add(1, Ordering::Release);
    }
}

/// Copies a rectangle of `src` into `dest`; see `Display::blit`.
fn blit(dest: &mut Picture, x: u32, y: u32, width: u32, height: u32, src: &[u8], src_stride: usize) {
    // Intersect the rectangle with the display and keep the source offset.
    let cut_left = x.saturating_sub(dest.width).min(width);
    let cut_top = y.saturating_sub(dest.height).min(height);
    let x = x.min(dest.width);
    let y = y.min(dest.height);
    let width = width - cut_left;
    let height = height - cut_top;
    let fit = |len: u32, at: u32, max: u32| len.min(max.saturating_sub(at));
    let width = fit(width, x, dest.width);
    let height = fit(height, y, dest.height);
    if width == 0 || height == 0 {
        return;
    }
    let row_bytes = width as usize * BYTES_PER_PIXEL;
    for row in 0..height as usize {
        let from = (row + cut_top as usize) * src_stride + cut_left as usize * BYTES_PER_PIXEL;
        let to = (y as usize + row) * dest.stride() + x as usize * BYTES_PER_PIXEL;
        if from + row_bytes > src.len() {
            break;
        }
        dest.pixels[to..to + row_bytes].copy_from_slice(&src[from..from + row_bytes]);
    }
}

/// Writes a picture given in the display's pixel layout (blue, green, red,
/// alpha) as a PNG file.
///
/// The PNG rules require zlib compression, so the file is a deflate stream;
/// it uses deflate's stored blocks, which carry the bytes unchanged. A
/// screenshot is therefore written in one pass, without the compressor a
/// library would provide, at the cost of a larger file.
pub fn encode_png(width: u32, height: u32, pixels: &[u8], stride: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(width as usize * height as usize * BYTES_PER_PIXEL + height as usize + 64);
    out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8 bits per sample, red green blue alpha, plain
    chunk(&mut out, b"IHDR", &ihdr);

    // Each scanline is preceded by the filter it uses: none.
    let mut raw = Vec::with_capacity(width as usize * BYTES_PER_PIXEL * height as usize + height as usize);
    for row in pixels.chunks(stride.max(1)).take(height as usize) {
        raw.push(0);
        for px in row.chunks_exact(BYTES_PER_PIXEL).take(width as usize) {
            // The screen is opaque: the guest's fourth byte may be an unused
            // padding byte.
            raw.extend_from_slice(&[px[2], px[1], px[0], 0xff]);
        }
    }

    // zlib: a two-byte header, the deflate blocks, and the Adler-32 check of
    // the uncompressed bytes.
    let mut idat = Vec::with_capacity(raw.len() + 6 + raw.len() / 65_535 * 5 + 5);
    idat.extend_from_slice(&[0x78, 0x01]);
    let mut rest = &raw[..];
    loop {
        let n = rest.len().min(65_535);
        let last = n == rest.len();
        idat.push(u8::from(last)); // final block flag, block type 0 (stored)
        idat.extend_from_slice(&(n as u16).to_le_bytes());
        idat.extend_from_slice(&(!(n as u16)).to_le_bytes());
        idat.extend_from_slice(&rest[..n]);
        rest = &rest[n..];
        if last {
            break;
        }
    }
    idat.extend_from_slice(&adler32(&raw).to_be_bytes());
    chunk(&mut out, b"IDAT", &idat);
    chunk(&mut out, b"IEND", &[]);
    out
}

/// Appends one PNG chunk: length, kind, data, and the check value over kind
/// and data.
fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    out.extend_from_slice(&crc32(&out[start..]).to_be_bytes());
}

/// The check value PNG uses for every chunk (CRC-32 of the PNG polynomial).
fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (i, entry) in table.iter_mut().enumerate() {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
        }
        *entry = c;
    }
    let mut crc = 0xffff_ffff;
    for &byte in data {
        crc = table[((crc ^ u32::from(byte)) & 0xff) as usize] ^ (crc >> 8);
    }
    crc ^ 0xffff_ffff
}

/// The check value that ends a zlib stream: two sums modulo 65521.
fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in data {
        a = (a + u32::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    (b << 16) | a
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pixels blue, green, red, alpha as the display holds them.
    const RED: [u8; 4] = [0, 0, 0xff, 0xff];
    const GREEN: [u8; 4] = [0, 0xff, 0, 0x80];
    const BLUE: [u8; 4] = [0xff, 0, 0, 0];

    fn picture_2x2() -> Picture {
        let mut p = Picture::new(2, 2);
        p.pixels[0..4].copy_from_slice(&RED);
        p.pixels[4..8].copy_from_slice(&GREEN);
        p.pixels[8..12].copy_from_slice(&BLUE);
        p.pixels[12..16].copy_from_slice(&[1, 2, 3, 4]);
        p
    }

    #[test]
    fn a_new_display_is_black_and_sized() {
        let d = Display::new(640, 480);
        assert_eq!(d.size(), (640, 480));
        assert_eq!(d.picture().pixels.len(), 640 * 480 * 4);
        assert!(d.picture().pixels.iter().all(|&b| b == 0));
        assert_eq!(d.generation(), 0);
        d.resize(800, 600);
        assert_eq!(d.size(), (800, 600));
        assert_eq!(d.generation(), 1);
        d.resize(800, 600);
        assert_eq!(d.generation(), 1, "the same size is not a change");
    }

    #[test]
    fn blit_copies_rows_and_cuts_at_the_edge() {
        let d = Display::new(4, 2);
        // A 2x2 source with a stride of 12 bytes (one pixel of padding).
        let src = [RED, GREEN, [9; 4], BLUE, [7; 4], [8; 4]].concat();
        d.blit(1, 0, 2, 2, &src, 12);
        let got = d.picture();
        assert_eq!(&got.pixels[0..4], &[0, 0, 0, 0], "pixel (0,0) untouched");
        assert_eq!(&got.pixels[4..8], &RED, "(1,0)");
        assert_eq!(&got.pixels[8..12], &GREEN, "(2,0)");
        assert_eq!(&got.pixels[12..16], &[0, 0, 0, 0], "(3,0)");
        assert_eq!(&got.pixels[16..20], &[0, 0, 0, 0], "(0,1)");
        assert_eq!(&got.pixels[20..24], &BLUE, "(1,1)");
        assert_eq!(&got.pixels[24..28], &[7, 7, 7, 7], "(2,1)");
        assert_eq!(d.generation(), 1);

        // A rectangle reaching past the right and bottom edge is cut off.
        d.blit(3, 1, 4, 4, &[0xaa; 64], 16);
        let got = d.picture();
        assert_eq!(&got.pixels[(1 * 4 + 3) * 4..(1 * 4 + 3) * 4 + 4], &[0xaa; 4]);
        assert_eq!(&got.pixels[16..20], &[0, 0, 0, 0]);
        // Entirely outside: nothing happens.
        let before = got.clone();
        d.blit(10, 10, 2, 2, &[0xbb; 16], 8);
        assert_eq!(d.picture(), before);
    }

    #[test]
    fn show_replaces_the_whole_picture() {
        let d = Display::new(2, 2);
        d.show(&picture_2x2());
        assert_eq!(d.picture(), picture_2x2());
        let mut other = Picture::new(3, 1);
        other.pixels[0..4].copy_from_slice(&BLUE);
        d.show(&other);
        assert_eq!(d.size(), (3, 1));
        assert_eq!(d.picture(), other);
        assert_eq!(d.generation(), 2);
    }

    #[test]
    fn the_check_values_match_their_definitions() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        assert_eq!(adler32(b"123456789"), 0x091e_01de);
        assert_eq!(adler32(b""), 1);
        assert_eq!(crc32(b"IEND"), 0xae42_6082);
    }

    /// Takes a PNG apart: signature, chunks with intact check values, and
    /// returns the header and the uncompressed image data.
    fn unpack(png: &[u8]) -> (Vec<u8>, Vec<u8>) {
        assert_eq!(&png[..8], &[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);
        let mut at = 8;
        let mut ihdr = Vec::new();
        let mut raw = Vec::new();
        let mut seen_iend = false;
        while at < png.len() {
            let len = u32::from_be_bytes(png[at..at + 4].try_into().unwrap()) as usize;
            let kind = &png[at + 4..at + 8];
            let data = &png[at + 8..at + 8 + len];
            let crc = u32::from_be_bytes(png[at + 8 + len..at + 12 + len].try_into().unwrap());
            assert_eq!(crc, crc32(&png[at + 4..at + 8 + len]), "check value of {kind:?}");
            match kind {
                b"IHDR" => ihdr = data.to_vec(),
                b"IDAT" => raw.extend_from_slice(&inflate_stored(data)),
                b"IEND" => seen_iend = true,
                _ => panic!("unexpected chunk {kind:?}"),
            }
            at += 12 + len;
        }
        assert!(seen_iend && at == png.len());
        (ihdr, raw)
    }

    /// Reverses what `encode_png` wrote: a zlib stream of stored blocks.
    fn inflate_stored(z: &[u8]) -> Vec<u8> {
        assert_eq!(&z[..2], &[0x78, 0x01], "zlib header");
        let mut out = Vec::new();
        let mut at = 2;
        loop {
            let last = z[at] & 1 != 0;
            assert_eq!(z[at] & 0x06, 0, "stored block");
            let len = u16::from_le_bytes([z[at + 1], z[at + 2]]) as usize;
            let nlen = u16::from_le_bytes([z[at + 3], z[at + 4]]);
            assert_eq!(nlen, !(len as u16));
            out.extend_from_slice(&z[at + 5..at + 5 + len]);
            at += 5 + len;
            if last {
                break;
            }
        }
        let check = u32::from_be_bytes(z[at..at + 4].try_into().unwrap());
        assert_eq!(check, adler32(&out), "zlib check value");
        assert_eq!(at + 4, z.len(), "nothing follows the zlib stream");
        out
    }

    #[test]
    fn png_has_the_documented_layout_and_pixels() {
        let p = picture_2x2();
        let png = p.encode_png();
        // Left in the build directory so that other decoders can be tried on it.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target").join("test-display.png");
        std::fs::write(&path, &png).unwrap();
        let (ihdr, raw) = unpack(&png);
        assert_eq!(&ihdr[..4], &2u32.to_be_bytes(), "width");
        assert_eq!(&ihdr[4..8], &2u32.to_be_bytes(), "height");
        assert_eq!(&ihdr[8..], &[8, 6, 0, 0, 0]);
        // One filter byte per scanline; the pixel order becomes red, green,
        // blue, and alpha is always opaque.
        let mut expect = vec![0];
        expect.extend_from_slice(&[0xff, 0, 0, 0xff]);
        expect.extend_from_slice(&[0, 0xff, 0, 0xff]);
        expect.extend_from_slice(&[0]);
        expect.extend_from_slice(&[0, 0, 0xff, 0xff]);
        expect.extend_from_slice(&[3, 2, 1, 0xff]);
        assert_eq!(raw, expect);
    }

    #[test]
    fn png_spills_over_several_stored_blocks() {
        // 300 rows of 300 pixels pass the 65535 bytes of one stored block.
        let width = 300usize;
        let p = Picture::new(300, 300);
        let (_, raw) = unpack(&p.encode_png());
        assert_eq!(raw.len(), 300 * (1 + width * 4));
        // Black, and opaque.
        for row in raw.chunks_exact(1 + width * 4) {
            assert_eq!(row[0], 0, "filter byte");
            assert!(row[1..].chunks_exact(4).all(|px| px == [0, 0, 0, 0xff]));
        }
        // An empty picture is still a valid file.
        let (ihdr, raw) = unpack(&Picture::new(0, 0).encode_png());
        assert_eq!(&ihdr[..4], &0u32.to_be_bytes());
        assert!(raw.is_empty());
    }
}
