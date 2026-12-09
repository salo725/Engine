//! The X11 wire protocol as the window uses it: finding the display's socket
//! and its authorization cookie, the handshake, and the reading and writing
//! of requests, replies and events. All of it is little endian, as every
//! x86-64 machine is.

use std::collections::VecDeque;
use std::io::{self, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::os::linux::net::SocketAddrExt;
use std::os::unix::io::AsRawFd;
use std::os::unix::net::{SocketAddr, UnixStream};
use std::time::{Duration, Instant};

use crate::sys;

/// Byte order mark of the handshake: little endian.
const LITTLE_ENDIAN: u8 = b'l';

/// The authorization protocol every display server of a Linux desktop uses.
const COOKIE_NAME: &str = "MIT-MAGIC-COOKIE-1";

/// How long a reply may take before the connection counts as lost.
pub const REPLY_TIMEOUT: Duration = Duration::from_secs(10);

// Opcodes of the core requests the connection itself needs.
const INTERN_ATOM: u8 = 16;
const GET_INPUT_FOCUS: u8 = 43;
const QUERY_EXTENSION: u8 = 98;

/// Appends a 16-bit word to a request.
pub fn push_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// Appends a 32-bit word to a request.
pub fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// Appends a signed 16-bit coordinate to a request.
pub fn push_i16(out: &mut Vec<u8>, value: i16) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// Pads a request to a multiple of four bytes.
pub fn pad(out: &mut Vec<u8>) {
    while out.len() % 4 != 0 {
        out.push(0);
    }
}

/// A 16-bit word of a message, or `None` when the message is too short.
pub fn u16_at(bytes: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?))
}

/// A 32-bit word of a message, or `None` when the message is too short.
pub fn u32_at(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

/// A signed 16-bit coordinate of a message, or `None` when it is too short.
pub fn i16_at(bytes: &[u8], at: usize) -> Option<i16> {
    Some(i16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?))
}

/// Where the display named by a `DISPLAY` value is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Location {
    /// This machine: the socket `/tmp/.X11-unix/X<n>` of display number `n`.
    Local(u32),
    /// A machine named in the value, on TCP port 6000 + `n`.
    Remote(String, u32),
}

/// Reads a `DISPLAY` value such as `:0`, `:1.0`, `host:2` or `unix:3`.
pub fn parse_display(name: &str) -> Option<Location> {
    let (host, rest) = name.split_once(':')?;
    let number: u32 = rest.split('.').next()?.parse().ok()?;
    if number > 65_535 - 6000 {
        return None;
    }
    Some(match host {
        "" | "unix" | "localhost" | "127.0.0.1" | "[::1]" | "::1" => Location::Local(number),
        _ => Location::Remote(host.to_owned(), number),
    })
}

/// The file with the authorization cookies of the displays: `$XAUTHORITY`,
/// or `.Xauthority` in the home directory.
fn authority_file() -> Option<std::path::PathBuf> {
    if let Some(path) = std::env::var_os("XAUTHORITY").filter(|path| !path.is_empty()) {
        return Some(std::path::PathBuf::from(path));
    }
    let home = std::env::var_os("HOME")?;
    Some(std::path::PathBuf::from(home).join(".Xauthority"))
}

/// One length-prefixed field of an authority file, and the offset after it.
/// The lengths of that file are big endian.
fn field(file: &[u8], at: usize) -> Option<(&[u8], usize)> {
    let len = usize::from(u16::from_be_bytes(file.get(at..at + 2)?.try_into().ok()?));
    let value = file.get(at + 2..at + 2 + len)?;
    Some((value, at + 2 + len))
}

/// The cookie of display number `number` in an authority file.
pub(super) fn find_cookie(file: &[u8], number: u32) -> Option<Vec<u8>> {
    let wanted = number.to_string();
    let mut at = 0;
    while at < file.len() {
        // The family comes as a plain 16-bit word: 256 is this machine, the
        // others name a host by its address, which does not have to match.
        let family = file.get(at..at + 2)?;
        let (address, next) = field(file, at + 2)?;
        let (display, next) = field(file, next)?;
        let (name, next) = field(file, next)?;
        let (data, next) = field(file, next)?;
        at = next;
        let _ = address;
        if display == wanted.as_bytes() && name == COOKIE_NAME.as_bytes() && (family == [1, 0] || data.len() == 16) {
            return Some(data.to_vec());
        }
    }
    None
}

/// The socket of the X server of this machine.
fn local_socket(number: u32) -> io::Result<UnixStream> {
    let path = format!("/tmp/.X11-unix/X{number}");
    let plain = UnixStream::connect(&path);
    match plain {
        Ok(stream) => Ok(stream),
        // A server may listen only in the abstract namespace of the network
        // stack, where the same name lives without a file.
        Err(err) => {
            let abstracted = SocketAddr::from_abstract_name(&path).and_then(|address| UnixStream::connect_addr(&address));
            match abstracted {
                Ok(stream) => Ok(stream),
                Err(_) => Err(io::Error::new(err.kind(), format!("{path}: {err}"))),
            }
        }
    }
}

/// The socket of an X server reached over TCP.
fn remote_socket(host: &str, number: u32) -> io::Result<TcpStream> {
    let port = (6000 + number) as u16;
    let mut last = io::Error::other(format!("{host}:{number}: the display server was not found"));
    for address in (host, port).to_socket_addrs()? {
        last = match TcpStream::connect_timeout(&address, Duration::from_secs(5)) {
            Ok(stream) => return Ok(stream),
            Err(err) => err,
        };
    }
    Err(last)
}

/// What the X server told about itself at the connection.
#[derive(Debug, Clone)]
pub struct Setup {
    /// The root window of the first screen; what is said to the window
    /// manager is sent to it.
    pub root: u32,
    /// Width and height of the screen in pixels.
    pub screen: (u16, u16),
    /// Colour depth of the screen and of the window, in bits.
    pub depth: u8,
    /// Bits of memory one pixel of the window's image takes: 32 for the
    /// usual 24-bit screens.
    pub bits_per_pixel: u8,
    /// The black of the screen.
    pub black: u32,
    /// For red, green and blue: the bits of a pixel that carry the colour.
    pub(super) masks: [u32; 3],
}

impl Setup {
    /// The pixel value of a colour in the layout of the server.
    pub fn pixel(&self, red: u8, green: u8, blue: u8) -> u32 {
        let mut value = 0;
        for (part, mask) in [red, green, blue].into_iter().zip(self.masks) {
            value |= (u32::from(part) << mask.trailing_zeros()) & mask;
        }
        value
    }
}

/// Reads the setup reply of the server: the root window, the size of the
/// screen and the layout of a pixel are what the window needs.
fn parse_setup(reply: &[u8]) -> io::Result<Setup> {
    let short = || io::Error::other("the X server sent an incomplete description of itself");
    let word = |at: usize| u16_at(reply, at).ok_or_else(short);
    let long = |at: usize| u32_at(reply, at).ok_or_else(short);
    let extra = 8 + usize::from(word(6)?) * 4;
    if reply.len() < extra || extra < 80 || reply[28] == 0 {
        return Err(short());
    }
    let reply = &reply[..extra];
    let vendor = usize::from(word(24)?);
    let formats = usize::from(reply[29]);
    // The first screen follows the vendor name and the list of pixmap formats.
    let formats_at = 40 + (vendor + 3) / 4 * 4;
    let screen = formats_at + formats * 8;
    if reply.len() < screen + 40 {
        return Err(short());
    }
    let mut setup = Setup {
        root: long(screen)?,
        screen: (word(screen + 20)?, word(screen + 22)?),
        depth: reply[screen + 38],
        bits_per_pixel: 0,
        black: long(screen + 12)?,
        masks: [0; 3],
    };
    for format in 0..formats {
        let at = formats_at + format * 8;
        if reply[at] == setup.depth {
            setup.bits_per_pixel = reply[at + 1];
        }
    }
    // Every depth of the screen lists its visuals; the one of the root
    // window says where the colours are in a pixel.
    let root_visual = long(screen + 32)?;
    let mut at = screen + 40;
    for _ in 0..reply[screen + 39] {
        let visuals = usize::from(word(at + 2)?);
        at += 8;
        for _ in 0..visuals {
            if reply.len() < at + 24 {
                return Err(short());
            }
            if long(at)? == root_visual {
                // Classes 4 and 5 are true colour and direct colour; the
                // others look colours up in a palette.
                if !matches!(reply[at + 4], 4 | 5) {
                    return Err(io::Error::other("the X server's screen has no true colour visual"));
                }
                setup.masks = [long(at + 8)?, long(at + 12)?, long(at + 16)?];
            }
            at += 24;
        }
    }
    if setup.bits_per_pixel != 32 || setup.masks.iter().any(|&mask| mask.count_ones() != 8) {
        let found = format!("{} bits deep, {} bits per pixel", setup.depth, setup.bits_per_pixel);
        return Err(io::Error::other(format!("the X server's screen is {found}; the window needs 24-bit true colour")));
    }
    Ok(setup)
}

/// How a core request is called in messages; the requests of extensions,
/// whose opcodes differ from server to server, keep their number.
pub fn request_name(opcode: u8) -> String {
    let name = match opcode {
        1 => "CreateWindow",
        8 => "MapWindow",
        12 => "ConfigureWindow",
        16 => "InternAtom",
        18 => "ChangeProperty",
        25 => "SendEvent",
        26 => "GrabPointer",
        27 => "UngrabPointer",
        31 => "GrabKeyboard",
        32 => "UngrabKeyboard",
        38 => "QueryPointer",
        41 => "WarpPointer",
        42 => "SetInputFocus",
        43 => "GetInputFocus",
        53 => "CreatePixmap",
        54 => "FreePixmap",
        55 => "CreateGC",
        60 => "FreeGC",
        70 => "PolyFillRectangle",
        73 => "GetImage",
        93 => "CreateCursor",
        98 => "QueryExtension",
        other => return format!("request {other}"),
    };
    name.to_owned()
}

/// The error the server sent for a request.
pub fn x11_error(message: &[u8]) -> io::Error {
    if std::env::var_os("ENGINE_X11_TRACE").is_some() {
        eprintln!("x11 error {message:02x?}");
    }
    const NAMES: [&str; 17] = [
        "request", "value", "window", "pixmap", "atom", "cursor", "font", "match", "drawable", "access", "memory", "colormap",
        "graphics context", "identifier", "name", "length", "implementation",
    ];
    let name = NAMES.get(usize::from(message[1]).saturating_sub(1)).copied().unwrap_or("unknown");
    // Bytes 8 to 11 name the request: its minor and major opcode.
    let request = match u16_at(message, 8) {
        Some(0) => request_name(message[10]),
        Some(minor) => format!("request {minor} of extension {}", message[10]),
        None => "a request".to_owned(),
    };
    let value = u32_at(message, 4).map_or(String::new(), |value| format!(" with value {value:#x}"));
    io::Error::other(format!("the X server rejected {request}{value} (bad {name})"))
}

trait Stream: Read + Write + AsRawFd + Send {
    /// Puts the socket in blocking or non-blocking mode.
    fn set_nonblocking(&self, on: bool) -> io::Result<()>;
}

impl<T: Read + Write + AsRawFd + Send> Stream for T {
    fn set_nonblocking(&self, on: bool) -> io::Result<()> {
        // SAFETY: the descriptor is open; F_SETFL takes the flags as its
        // only further argument.
        unsafe {
            let flags = sys::fcntl(self.as_raw_fd(), sys::F_GETFL);
            if flags < 0 {
                return Err(io::Error::last_os_error());
            }
            let flags = if on { flags | sys::O_NONBLOCK } else { flags & !sys::O_NONBLOCK };
            if sys::fcntl(self.as_raw_fd(), sys::F_SETFL, flags) < 0 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(())
    }
}

/// The connection to the X server.
pub struct Connection {
    stream: Box<dyn Stream>,
    /// What the server told about itself.
    pub setup: Setup,
    /// Resource identifiers grow from this base, in steps of the mask's
    /// lowest bit; `ids_left` counts what is still free.
    id_base: u32,
    id_mask: u32,
    id_next: u32,
    ids_left: u32,
    /// Sequence number of the last request.
    sequence: u16,
    /// Largest request the server accepts, in bytes.
    pub max_request: usize,
    /// Events that arrived while a reply was waited for.
    events: VecDeque<Vec<u8>>,
    /// Bytes read from the socket that belong to no complete message yet.
    incoming: Vec<u8>,
}

impl Connection {
    /// Connects to the display named by `display`, or by the `DISPLAY`
    /// variable of the environment when it is `None`.
    pub fn open(display: Option<&str>) -> io::Result<Connection> {
        let name = match display {
            Some(name) => name.to_owned(),
            None => std::env::var("DISPLAY").map_err(|_| io::Error::other("DISPLAY is not set"))?,
        };
        let Some(location) = parse_display(&name) else {
            return Err(io::Error::other(format!("{name:?} is not a display name, which looks like :0 or host:1")));
        };
        let number = match &location {
            Location::Local(number) | Location::Remote(_, number) => *number,
        };
        let cookie = authority_file()
            .and_then(|path| std::fs::read(path).ok())
            .and_then(|file| find_cookie(&file, number));
        let stream: Box<dyn Stream> = match &location {
            Location::Local(number) => Box::new(local_socket(*number)?),
            // A server named by its host may still be this machine's own,
            // which is also the way a forwarded display is reached.
            Location::Remote(host, number) => match local_socket(*number) {
                Ok(stream) => Box::new(stream),
                Err(_) => Box::new(remote_socket(host, *number)?),
            },
        };
        stream.set_nonblocking(true)?;
        Connection::handshake(stream, cookie.as_deref())
    }

    /// Sends the handshake and reads what the server answers.
    fn handshake(stream: Box<dyn Stream>, cookie: Option<&[u8]>) -> io::Result<Connection> {
        let protocol = if cookie.is_some() { COOKIE_NAME } else { "" };
        let mut hello = vec![LITTLE_ENDIAN, 0, 11, 0, 0, 0];
        push_u16(&mut hello, protocol.len() as u16);
        push_u16(&mut hello, cookie.map_or(0, <[u8]>::len) as u16);
        hello.extend_from_slice(&[0; 2]);
        hello.extend_from_slice(protocol.as_bytes());
        pad(&mut hello);
        hello.extend_from_slice(cookie.unwrap_or(&[]));
        pad(&mut hello);

        let mut conn = Connection {
            stream,
            setup: Setup { root: 0, screen: (0, 0), depth: 0, bits_per_pixel: 0, black: 0, masks: [0; 3] },
            id_base: 0,
            id_mask: 0,
            id_next: 0,
            ids_left: 0,
            sequence: 0,
            max_request: 16384,
            events: VecDeque::new(),
            incoming: Vec::new(),
        };
        conn.write_all(&hello)?;
        let deadline = Instant::now() + REPLY_TIMEOUT;
        conn.fill(8, deadline)?;
        // A refusal carries 16-bit words of reason instead of the setup.
        let refused = conn.incoming[0] == 0;
        let extra = usize::from(u16_at(&conn.incoming, 6).unwrap_or(0)) * if refused { 1 } else { 4 };
        conn.fill(8 + extra, deadline)?;
        let reply: Vec<u8> = conn.incoming.drain(..8 + extra).collect();
        if refused {
            let reason = String::from_utf8_lossy(&reply[8..]).trim().to_owned();
            let reason = if reason.is_empty() { "without saying why".to_owned() } else { reason };
            return Err(io::Error::other(format!("the X server refused the connection ({reason})")));
        }
        conn.setup = parse_setup(&reply)?;
        conn.id_base = u32_at(&reply, 12).unwrap_or(0);
        conn.id_mask = u32_at(&reply, 16).unwrap_or(0);
        let step = conn.id_mask & conn.id_mask.wrapping_neg();
        if step == 0 {
            return Err(io::Error::other("the X server offers no resource identifiers"));
        }
        conn.ids_left = conn.id_mask / step + 1;
        conn.id_next = 0;
        conn.max_request = usize::from(u16_at(&reply, 26).unwrap_or(0)) * 4;
        Ok(conn)
    }

    /// Width and height of the screen, in pixels.
    pub fn screen(&self) -> (u16, u16) {
        self.setup.screen
    }

    /// An identifier the server has not been told of yet.
    pub fn new_id(&mut self) -> io::Result<u32> {
        if self.ids_left == 0 {
            return Err(io::Error::other("the X server has no free resource identifiers left"));
        }
        let step = self.id_mask & self.id_mask.wrapping_neg();
        self.ids_left -= 1;
        let id = self.id_base | self.id_next;
        self.id_next = self.id_next.wrapping_add(step) & self.id_mask;
        Ok(id)
    }

    /// The atom with the name `name`, made when it does not exist yet.
    pub fn intern_atom(&mut self, name: &str) -> io::Result<u32> {
        let mut req = vec![INTERN_ATOM, 0, 0, 0];
        push_u16(&mut req, name.len() as u16);
        req.extend_from_slice(&[0; 2]);
        req.extend_from_slice(name.as_bytes());
        pad(&mut req);
        let sequence = self.request(&req)?;
        u32_at(&self.round_trip(sequence)?, 8).ok_or_else(|| io::Error::other("the X server sent no atom"))
    }

    /// Waits until the server has dealt with every request sent so far. An
    /// error of one of them is reported here.
    pub fn sync(&mut self) -> io::Result<()> {
        let sequence = self.request(&[GET_INPUT_FOCUS, 0, 0, 0])?;
        self.round_trip(sequence).map(|_| ())
    }

    /// The major opcode of an extension, or `None` when the server lacks it.
    pub fn extension(&mut self, name: &str) -> io::Result<Option<u8>> {
        let mut req = vec![QUERY_EXTENSION, 0, 0, 0];
        push_u16(&mut req, name.len() as u16);
        req.extend_from_slice(&[0; 2]);
        req.extend_from_slice(name.as_bytes());
        pad(&mut req);
        let sequence = self.request(&req)?;
        let reply = self.round_trip(sequence)?;
        Ok(if reply[8] != 0 { Some(reply[9]) } else { None })
    }

    /// Sends a request and returns its sequence number. The first four bytes
    /// of `bytes` carry the opcode and its data byte; the length goes in.
    pub fn request(&mut self, bytes: &[u8]) -> io::Result<u16> {
        if bytes.len() % 4 != 0 || bytes.len() < 4 || bytes.len() > self.max_request {
            return Err(io::Error::other("a request is longer than the X server accepts"));
        }
        let length = u16::try_from(bytes.len() / 4).map_err(|_| io::Error::other("a request is too long for the X server"))?;
        // With `ENGINE_X11_TRACE` set, every request is named as it goes out.
        if std::env::var_os("ENGINE_X11_TRACE").is_some() {
            eprintln!("x11 request {}: {} bytes, head {:02x?}", request_name(bytes[0]), bytes.len(), &bytes[..bytes.len().min(24)]);
        }
        let mut head = [bytes[0], bytes[1], 0, 0];
        head[2..4].copy_from_slice(&length.to_le_bytes());
        self.sequence = self.sequence.wrapping_add(1);
        let sequence = self.sequence;
        self.write_all(&head)?;
        self.write_all(&bytes[4..])?;
        Ok(sequence)
    }

    /// Waits for the reply to the request with the sequence number
    /// `sequence`; events that come first are kept for [`Connection::poll`].
    pub fn round_trip(&mut self, sequence: u16) -> io::Result<Vec<u8>> {
        let deadline = Instant::now() + REPLY_TIMEOUT;
        loop {
            let Some(message) = self.take_message(deadline)? else {
                return Err(io::Error::other("the X server did not answer in time"));
            };
            match message[0] {
                0 => return Err(x11_error(&message)),
                1 if u16_at(&message, 2) == Some(sequence) => return Ok(message),
                // The reply to a request that no one waits for any more.
                1 => {}
                _ => self.events.push_back(message),
            }
        }
    }

    /// The next event, or `None` when none arrived within `timeout`. Errors
    /// the server reports for requests that have no reply are printed.
    pub fn poll(&mut self, timeout: Duration) -> io::Result<Option<Vec<u8>>> {
        loop {
            let message = match self.events.pop_front() {
                Some(message) => message,
                None => match self.take_message(Instant::now() + timeout)? {
                    Some(message) => message,
                    None => return Ok(None),
                },
            };
            // An error that no reply carried comes as a message of its own.
            if message[0] == 0 {
                eprintln!("engine: {}", x11_error(&message));
                continue;
            }
            return Ok(Some(message));
        }
    }

    /// The next whole message of the server, or `None` at the deadline.
    fn take_message(&mut self, deadline: Instant) -> io::Result<Option<Vec<u8>>> {
        if !self.fill(32, deadline)? {
            return Ok(None);
        }
        let mut len = 32;
        // Replies and generic events (type 35) say how many 32-bit words
        // follow; MappingNotify, with its 34, looks like one but is short.
        if matches!(self.incoming[0], 1 | 35) {
            len += 4 * u32_at(&self.incoming, 4).unwrap_or(0) as usize;
        }
        if len > 256 << 20 {
            return Err(io::Error::other("the X server announced an impossibly long message"));
        }
        if !self.fill(len, deadline)? {
            return Err(io::Error::other(format!(
                "the X server sent an incomplete message (type {}, {} bytes of {}): {:02x?}",
                self.incoming[0],
                self.incoming.len(),
                len,
                &self.incoming[..self.incoming.len().min(96)]
            )));
        }
        Ok(Some(self.incoming.drain(..len).collect()))
    }

    /// Reads until at least `len` bytes are buffered; `false` at the deadline.
    fn fill(&mut self, len: usize, deadline: Instant) -> io::Result<bool> {
        let mut chunk = [0u8; 65536];
        while self.incoming.len() < len {
            match self.stream.read(&mut chunk) {
                Ok(0) => return Err(io::Error::other("the X server closed the connection")),
                Ok(got) => self.incoming.extend_from_slice(&chunk[..got]),
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                    if !self.wait(sys::POLLIN, deadline)? {
                        return Ok(false);
                    }
                }
                Err(err) => return Err(err),
            }
        }
        Ok(true)
    }

    /// Waits until the socket is ready for `events`, or the deadline passes.
    fn wait(&mut self, events: sys::c_short, deadline: Instant) -> io::Result<bool> {
        let left = deadline.saturating_duration_since(Instant::now()).as_millis().min(i32::MAX as u128) as i32;
        let mut fds = [sys::pollfd { fd: self.stream.as_raw_fd(), events, revents: 0 }];
        loop {
            // SAFETY: a valid pointer to one pollfd.
            let ready = unsafe { sys::poll(fds.as_mut_ptr(), 1, left) };
            if ready >= 0 {
                return Ok(ready > 0);
            }
            let err = io::Error::last_os_error();
            if err.kind() != io::ErrorKind::Interrupted {
                return Err(err);
            }
        }
    }

    /// Writes everything, waiting when the server has not read yet.
    fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
        let mut sent = 0;
        while sent < bytes.len() {
            match self.stream.write(&bytes[sent..]) {
                Ok(0) => return Err(io::Error::other("the X server closed the connection")),
                Ok(n) => sent += n,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                    if !self.wait(sys::POLLOUT, Instant::now() + REPLY_TIMEOUT)? {
                        return Err(io::Error::other("the X server stopped reading"));
                    }
                }
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }
}
