//! The window of the virtual machine on the X Window System, as a client that
//! speaks the X11 wire protocol itself over the socket of the display: no
//! library is involved.
//!
//! [`Connection`] is the protocol: the handshake with the display's
//! authorization cookie, numbered requests, replies and events. [`Window`] is
//! the frame on the screen: it turns the guest's picture into an image the X
//! server shows, and the events of the server into [`Input`]. The module
//! knows nothing about virtual machines; `window.rs` connects it to the
//! guest's keyboard and mouse.

mod image;
#[cfg(test)]
mod tests;
mod wire;

use std::io;
use std::time::Duration;

use crate::display::{BYTES_PER_PIXEL, Picture};
use image::{Painter, fit};
use wire::{Connection, i16_at, pad, push_i16, push_u16, push_u32, u16_at, u32_at};

// Opcodes of the core requests, as /usr/include/X11/Xproto.h numbers them.
const CREATE_WINDOW: u8 = 1;
const MAP_WINDOW: u8 = 8;
const CONFIGURE_WINDOW: u8 = 12;
const CHANGE_PROPERTY: u8 = 18;
const SEND_EVENT: u8 = 25;
const GRAB_POINTER: u8 = 26;
const UNGRAB_POINTER: u8 = 27;
const GRAB_KEYBOARD: u8 = 31;
const UNGRAB_KEYBOARD: u8 = 32;
const QUERY_POINTER: u8 = 38;
const WARP_POINTER: u8 = 41;
const SET_INPUT_FOCUS: u8 = 42;
const CREATE_PIXMAP: u8 = 53;
const FREE_PIXMAP: u8 = 54;
const CREATE_GC: u8 = 55;
const FREE_GC: u8 = 60;
const POLY_FILL_RECTANGLE: u8 = 70;
const GET_IMAGE: u8 = 73;
const CREATE_CURSOR: u8 = 93;

// Window attributes given when a window is made.
const CW_BACK_PIXEL: u32 = 1 << 1;
const CW_OVERRIDE_REDIRECT: u32 = 1 << 9;
const CW_EVENT_MASK: u32 = 1 << 11;

// Geometry a ConfigureWindow request may set.
const CW_WIDTH: u16 = 1 << 2;
const CW_HEIGHT: u16 = 1 << 3;

// What the window asks to be told about.
const EVENTS: u32 = 1 << 0 // a key is pressed
    | 1 << 1 // a key is released
    | 1 << 2 // a pointer button is pressed
    | 1 << 3 // a pointer button is released
    | 1 << 4 // the pointer enters the window
    | 1 << 5 // the pointer leaves the window
    | 1 << 6 // the pointer moves
    | 1 << 15 // part of the window has to be drawn again
    | 1 << 17 // the window is resized, mapped or unmapped
    | 1 << 21; // the keyboard focus comes or goes

// What a pointer grab asks to be told about.
const POINTER_EVENTS: u16 = (1 << 2 | 1 << 3 | 1 << 6) as u16;

/// Where messages for the window manager go.
const SUBSTRUCTURE: u32 = 1 << 19 | 1 << 20;

// Event types, without the bit that marks events sent by a client.
const EV_KEY_PRESS: u8 = 2;
const EV_KEY_RELEASE: u8 = 3;
const EV_BUTTON_PRESS: u8 = 4;
const EV_BUTTON_RELEASE: u8 = 5;
const EV_MOTION: u8 = 6;
const EV_ENTER: u8 = 7;
const EV_LEAVE: u8 = 8;
const EV_FOCUS_IN: u8 = 9;
const EV_FOCUS_OUT: u8 = 10;
const EV_EXPOSE: u8 = 12;
const EV_DESTROY: u8 = 17;
const EV_CONFIGURE: u8 = 22;
const EV_CLIENT_MESSAGE: u8 = 33;

// The usual Z-pixmap of `GetImage`: whole pixels, rows from the top.
const Z_PIXMAP: u8 = 2;

// The foreground colour of a graphics context.
const GC_FOREGROUND: u32 = 1 << 2;

// Predefined atoms.
const ATOM_ATOM: u32 = 4;
const ATOM_STRING: u32 = 31;
const ATOM_WM_NAME: u32 = 39;
const ATOM_WM_CLASS: u32 = 67;

/// What happened to the window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Input {
    /// A key was pressed or released. `code` is the key code of the X
    /// server, which is the key code of Linux plus 8.
    Key { code: u8, pressed: bool },
    /// A pointer button was pressed or released: 1 is the left button, 2
    /// the middle one, 3 the right one, 4 and 5 the wheel.
    Button { button: u8, pressed: bool },
    /// The pointer moved to `x`, `y`, counted from the top left corner of
    /// the window.
    Motion { x: i16, y: i16 },
    /// The pointer entered the window at `x`, `y`.
    Inside { x: i16, y: i16 },
    /// The pointer left the window.
    Outside,
    /// The keyboard of the server belongs to the window now, or no longer
    /// does.
    Focus(bool),
    /// The window is `width` by `height` pixels now.
    Resized { width: u16, height: u16 },
    /// Part of the window was uncovered and has to be drawn again.
    Exposed,
    /// The window manager asks for the window to be closed, or the window is
    /// gone.
    Close,
}

/// The names of the atoms the window needs.
struct Atoms {
    protocols: u32,
    delete_window: u32,
    net_wm_state: u32,
    net_wm_state_fullscreen: u32,
}

/// The frame on the screen that shows the guest's display.
pub struct Window {
    conn: Connection,
    /// The window as the server knows it.
    id: u32,
    /// How images are drawn into the window.
    gc: u32,
    /// A cursor that shows nothing: the guest draws its own pointer.
    cursor: u32,
    atoms: Atoms,
    painter: Painter,
    /// Size of the window as the server last said.
    size: (u16, u16),
    /// Whether the pointer and the keyboard are grabbed.
    grabbed: bool,
    /// Whether the window was last asked to be full screen.
    fullscreen: bool,
}

impl Window {
    /// Opens a window for a display of `picture` pixels. It is as large as
    /// the picture, unless the screen is too small for it; the window
    /// manager may still place and decorate it as it likes.
    pub fn open(title: &str, picture: (u32, u32)) -> io::Result<Window> {
        let conn = Connection::open(None)?;
        // Room for the decorations of the window manager and the panels of
        // the desktop.
        let (width, height) = conn.screen();
        let room = (width.saturating_sub(40).max(160), height.saturating_sub(120).max(120));
        let size = fit(picture, room);
        Window::make(conn, title, (size.width, size.height), false)
    }

    /// Makes a window of `size` pixels on the display of `conn`. Without a
    /// window manager (`unmanaged`) the window is at the top left corner of
    /// the screen at once, which is what the tests need.
    pub fn make(mut conn: Connection, title: &str, size: (u16, u16), unmanaged: bool) -> io::Result<Window> {
        let atoms = Atoms {
            protocols: conn.intern_atom("WM_PROTOCOLS")?,
            delete_window: conn.intern_atom("WM_DELETE_WINDOW")?,
            net_wm_state: conn.intern_atom("_NET_WM_STATE")?,
            net_wm_state_fullscreen: conn.intern_atom("_NET_WM_STATE_FULLSCREEN")?,
        };
        let net_wm_name = conn.intern_atom("_NET_WM_NAME")?;
        let utf8 = conn.intern_atom("UTF8_STRING")?;

        let id = conn.new_id()?;
        let mut req = vec![CREATE_WINDOW, 0, 0, 0];
        push_u32(&mut req, id);
        push_u32(&mut req, conn.setup.root);
        push_i16(&mut req, 0);
        push_i16(&mut req, 0);
        push_u16(&mut req, size.0);
        push_u16(&mut req, size.1);
        push_u16(&mut req, 0);
        push_u16(&mut req, 1);
        push_u32(&mut req, 0);
        let mut attributes = CW_BACK_PIXEL | CW_EVENT_MASK;
        if unmanaged {
            attributes |= CW_OVERRIDE_REDIRECT;
        }
        // The values follow in the order of the bits of the mask.
        push_u32(&mut req, attributes);
        push_u32(&mut req, conn.setup.black);
        if unmanaged {
            push_u32(&mut req, 1);
        }
        push_u32(&mut req, EVENTS);
        conn.request(&req)?;

        // The name, in the old Latin-1 property and in the newer UTF-8 one,
        // and the class a window manager groups by.
        if title.is_ascii() {
            set_property(&mut conn, id, ATOM_WM_NAME, ATOM_STRING, title.as_bytes())?;
        }
        set_property(&mut conn, id, net_wm_name, utf8, title.as_bytes())?;
        set_property(&mut conn, id, ATOM_WM_CLASS, ATOM_STRING, b"Engine\0Engine\0")?;
        set_property_words(&mut conn, id, atoms.protocols, ATOM_ATOM, &[atoms.delete_window])?;

        let gc = conn.new_id()?;
        let mut req = vec![CREATE_GC, 0, 0, 0];
        push_u32(&mut req, gc);
        push_u32(&mut req, id);
        push_u32(&mut req, 0);
        conn.request(&req)?;
        let cursor = invisible_cursor(&mut conn, id)?;

        let mut req = vec![MAP_WINDOW, 0, 0, 0];
        push_u32(&mut req, id);
        conn.request(&req)?;
        // Without a window manager nobody gives the window the keyboard; the
        // window has to be on screen before it can take the focus.
        let mut req = vec![SET_INPUT_FOCUS, 1, 0, 0];
        push_u32(&mut req, id);
        push_u32(&mut req, 0);
        conn.request(&req)?;

        let painter = Painter::new(&mut conn)?;
        conn.sync()?;
        Ok(Window { conn, id, gc, cursor, atoms, painter, size, grabbed: false, fullscreen: false })
    }

    /// Size of the window, in pixels.
    pub fn size(&self) -> (u16, u16) {
        self.size
    }

    /// Asks for a window of `size` pixels; the window manager decides.
    pub fn resize(&mut self, size: (u16, u16)) -> io::Result<()> {
        let mut req = vec![CONFIGURE_WINDOW, 0, 0, 0];
        push_u32(&mut req, self.id);
        push_u16(&mut req, CW_WIDTH | CW_HEIGHT);
        push_u16(&mut req, 0);
        push_u32(&mut req, u32::from(size.0));
        push_u32(&mut req, u32::from(size.1));
        self.conn.request(&req).map(|_| ())
    }

    /// Shows `picture` in the window.
    pub fn draw(&mut self, picture: &Picture) -> io::Result<()> {
        self.painter.draw(&mut self.conn, self.id, self.gc, picture, self.size)
    }

    /// Whether the pictures go to the server through shared memory.
    pub fn shares_memory(&self) -> bool {
        self.painter.shares_memory()
    }

    /// The next thing that happened to the window, or `None` when nothing
    /// did within `timeout`.
    pub fn poll(&mut self, timeout: Duration) -> io::Result<Option<Input>> {
        loop {
            let Some(message) = self.conn.poll(timeout)? else {
                return Ok(None);
            };
            if let Some(input) = self.input(&message) {
                if let Input::Resized { width, height } = input {
                    self.size = (width, height);
                }
                return Ok(Some(input));
            }
        }
    }

    /// Reads one message of the server as an input, when it concerns the
    /// window.
    fn input(&self, message: &[u8]) -> Option<Input> {
        // Key, button and pointer events name the window they were asked
        // for; the others name the window itself.
        let asked = u32_at(message, 12) == Some(self.id);
        let itself = u32_at(message, 4) == Some(self.id);
        let window = u32_at(message, 8) == Some(self.id);
        let (x, y) = (i16_at(message, 24)?, i16_at(message, 26)?);
        Some(match message[0] & 0x7f {
            EV_KEY_PRESS if asked => Input::Key { code: message[1], pressed: true },
            EV_KEY_RELEASE if asked => Input::Key { code: message[1], pressed: false },
            EV_BUTTON_PRESS if asked => Input::Button { button: message[1], pressed: true },
            EV_BUTTON_RELEASE if asked => Input::Button { button: message[1], pressed: false },
            EV_MOTION if asked => Input::Motion { x, y },
            EV_ENTER if asked => Input::Inside { x, y },
            EV_LEAVE if asked => Input::Outside,
            EV_FOCUS_IN if itself => Input::Focus(true),
            EV_FOCUS_OUT if itself => Input::Focus(false),
            EV_EXPOSE if itself => Input::Exposed,
            EV_CONFIGURE if window => Input::Resized { width: u16_at(message, 24)?, height: u16_at(message, 26)? },
            EV_CLIENT_MESSAGE if itself && u32_at(message, 8) == Some(self.atoms.protocols) && u32_at(message, 12) == Some(self.atoms.delete_window) => {
                Input::Close
            }
            EV_DESTROY if window => Input::Close,
            _ => return None,
        })
    }

    /// Takes the pointer and the keyboard for the window: the pointer cannot
    /// leave it, shows nothing and is put into its centre. `Ok(false)` when
    /// the server or another client holds a grab.
    pub fn grab(&mut self) -> io::Result<bool> {
        let mut req = vec![GRAB_POINTER, 0, 0, 0];
        push_u32(&mut req, self.id);
        push_u16(&mut req, POINTER_EVENTS);
        req.extend_from_slice(&[1, 1]);
        push_u32(&mut req, self.id);
        push_u32(&mut req, self.cursor);
        push_u32(&mut req, 0);
        let sequence = self.conn.request(&req)?;
        if self.conn.round_trip(sequence)?[1] != 0 {
            return Ok(false);
        }
        let mut req = vec![GRAB_KEYBOARD, 0, 0, 0];
        push_u32(&mut req, self.id);
        push_u32(&mut req, 0);
        req.extend_from_slice(&[1, 1, 0, 0]);
        let sequence = self.conn.request(&req)?;
        if self.conn.round_trip(sequence)?[1] != 0 {
            self.ungrab()?;
            return Ok(false);
        }
        self.grabbed = true;
        self.centre_pointer()?;
        Ok(true)
    }

    /// Gives the pointer and the keyboard back.
    pub fn ungrab(&mut self) -> io::Result<()> {
        let mut req = vec![UNGRAB_POINTER, 0, 0, 0];
        push_u32(&mut req, 0);
        self.conn.request(&req)?;
        let mut req = vec![UNGRAB_KEYBOARD, 0, 0, 0];
        push_u32(&mut req, 0);
        self.conn.request(&req)?;
        self.grabbed = false;
        Ok(())
    }

    /// Whether the pointer and the keyboard are grabbed.
    pub fn is_grabbed(&self) -> bool {
        self.grabbed
    }

    /// Puts the pointer into the centre of the window.
    pub fn centre_pointer(&mut self) -> io::Result<bool> {
        self.place_pointer(self.size.0 as i16 / 2, self.size.1 as i16 / 2)
    }

    /// Moves the pointer to `x`, `y`, counted from the window's top left
    /// corner. The server moves the pointer only by a difference from where it
    /// is, so the position is asked for first. `Ok(false)` when the pointer is
    /// on another screen, where the window is not.
    pub fn place_pointer(&mut self, x: i16, y: i16) -> io::Result<bool> {
        let Some((now_x, now_y)) = self.pointer()? else {
            return Ok(false);
        };
        let mut req = vec![WARP_POINTER, 0, 0, 0];
        // No source window: the pointer moves from wherever it is.
        push_u32(&mut req, 0);
        push_i16(&mut req, 0);
        push_i16(&mut req, 0);
        push_u16(&mut req, 0);
        push_u16(&mut req, 0);
        push_u32(&mut req, self.id);
        push_i16(&mut req, x.wrapping_sub(now_x));
        push_i16(&mut req, y.wrapping_sub(now_y));
        self.conn.request(&req)?;
        Ok(true)
    }

    /// Where the pointer is, counted from the window's top left corner, or
    /// `None` when it is on another screen.
    pub fn pointer(&mut self) -> io::Result<Option<(i16, i16)>> {
        let mut req = vec![QUERY_POINTER, 0, 0, 0];
        push_u32(&mut req, self.id);
        let sequence = self.conn.request(&req)?;
        let reply = self.conn.round_trip(sequence)?;
        let short = || io::Error::other("the X server sent an incomplete answer");
        Ok(if reply[1] != 0 { Some((i16_at(&reply, 20).ok_or_else(short)?, i16_at(&reply, 22).ok_or_else(short)?)) } else { None })
    }

    /// Asks the window manager to make the window full screen, or to give it
    /// its normal size back. Without a window manager nothing happens.
    pub fn set_fullscreen(&mut self, on: bool) -> io::Result<()> {
        // The highest bit marks an event that a client sent.
        let mut message = vec![EV_CLIENT_MESSAGE | 0x80, 32, 0, 0];
        push_u32(&mut message, self.id);
        push_u32(&mut message, self.atoms.net_wm_state);
        push_u32(&mut message, u32::from(on));
        push_u32(&mut message, self.atoms.net_wm_state_fullscreen);
        message.extend_from_slice(&[0; 12]);
        let mut req = vec![SEND_EVENT, 0, 0, 0];
        push_u32(&mut req, self.conn.setup.root);
        push_u32(&mut req, SUBSTRUCTURE);
        req.extend_from_slice(&message);
        self.fullscreen = on;
        self.conn.request(&req).map(|_| ())
    }

    /// Whether the window was last asked to be full screen.
    pub fn is_fullscreen(&self) -> bool {
        self.fullscreen
    }

    /// The window as the screen shows it: `width * height` pixels in the
    /// layout of the server, rows from the top. Only a window that is on the
    /// screen and not covered can be read, which is why only tests use this.
    pub fn image(&mut self) -> io::Result<Vec<u8>> {
        let mut req = vec![GET_IMAGE, Z_PIXMAP, 0, 0];
        push_u32(&mut req, self.id);
        push_i16(&mut req, 0);
        push_i16(&mut req, 0);
        push_u16(&mut req, self.size.0);
        push_u16(&mut req, self.size.1);
        push_u32(&mut req, u32::MAX);
        let sequence = self.conn.request(&req)?;
        let reply = self.conn.round_trip(sequence)?;
        let len = usize::from(self.size.0) * usize::from(self.size.1) * BYTES_PER_PIXEL;
        // The pixels are the last field of the reply.
        let start = reply.len().checked_sub(len).ok_or_else(|| io::Error::other("the X server sent a shorter image than the window"))?;
        Ok(reply[start..].to_vec())
    }

    /// Sends the pictures through the socket from now on, without shared
    /// memory. The tests use it to try this way too.
    pub fn send_through_the_socket(&mut self) {
        self.painter = Painter::through_the_socket();
    }

    /// For the tests: the major opcode of an extension of the server.
    #[cfg(test)]
    pub fn extension(&mut self, name: &str) -> io::Result<Option<u8>> {
        self.conn.extension(name)
    }

    /// For the tests: waits until the server has dealt with every request.
    #[cfg(test)]
    pub fn settle(&mut self) -> io::Result<()> {
        self.conn.sync()
    }

    /// For the tests: a colour as the server lays a pixel out.
    #[cfg(test)]
    pub fn pixel(&self, red: u8, green: u8, blue: u8) -> u32 {
        self.conn.setup.pixel(red, green, blue)
    }

    /// For the tests: makes the server act as if a key, a pointer button or
    /// the pointer itself had been used, through its XTEST extension. `kind`
    /// is the type of the event (2 and 3 keys, 4 and 5 buttons, 6 motion),
    /// `detail` the key or the button, and `x` and `y` the position on the
    /// screen for a motion.
    #[cfg(test)]
    pub fn fake_input(&mut self, xtest: u8, kind: u8, detail: u8, x: i16, y: i16) -> io::Result<()> {
        let mut req = vec![xtest, 2, 0, 0];
        req.extend_from_slice(&[kind, detail, 0, 0]);
        push_u32(&mut req, 0);
        push_u32(&mut req, self.conn.setup.root);
        req.extend_from_slice(&[0; 8]);
        push_i16(&mut req, x);
        push_i16(&mut req, y);
        req.extend_from_slice(&[0; 8]);
        self.conn.request(&req).map(|_| ())
    }

    /// For the tests: sends the window the message a window manager sends
    /// when its close button is used.
    #[cfg(test)]
    pub fn fake_close(&mut self) -> io::Result<()> {
        // The highest bit marks an event that a client sent.
        let mut message = vec![EV_CLIENT_MESSAGE | 0x80, 32, 0, 0];
        push_u32(&mut message, self.id);
        push_u32(&mut message, self.atoms.protocols);
        push_u32(&mut message, self.atoms.delete_window);
        message.extend_from_slice(&[0; 16]);
        let mut req = vec![SEND_EVENT, 0, 0, 0];
        push_u32(&mut req, self.id);
        push_u32(&mut req, 0);
        req.extend_from_slice(&message);
        self.conn.request(&req).map(|_| ())
    }
}

/// Sets a property of the window to a list of bytes.
fn set_property(conn: &mut Connection, window: u32, property: u32, ty: u32, data: &[u8]) -> io::Result<()> {
    let mut req = vec![CHANGE_PROPERTY, 0, 0, 0];
    push_u32(&mut req, window);
    push_u32(&mut req, property);
    push_u32(&mut req, ty);
    req.push(8);
    req.extend_from_slice(&[0; 3]);
    push_u32(&mut req, data.len() as u32);
    req.extend_from_slice(data);
    pad(&mut req);
    conn.request(&req).map(|_| ())
}

/// Sets a property of the window to a list of 32-bit words, as a list of atoms is.
fn set_property_words(conn: &mut Connection, window: u32, property: u32, ty: u32, words: &[u32]) -> io::Result<()> {
    let mut req = vec![CHANGE_PROPERTY, 0, 0, 0];
    push_u32(&mut req, window);
    push_u32(&mut req, property);
    push_u32(&mut req, ty);
    req.push(32);
    req.extend_from_slice(&[0; 3]);
    push_u32(&mut req, words.len() as u32);
    for word in words {
        push_u32(&mut req, *word);
    }
    conn.request(&req).map(|_| ())
}

/// Makes a cursor that shows nothing: every bit of its source and its mask is zero.
fn invisible_cursor(conn: &mut Connection, drawable: u32) -> io::Result<u32> {
    let source = conn.new_id()?;
    let mask = conn.new_id()?;
    for pixmap in [source, mask] {
        let mut req = vec![CREATE_PIXMAP, 1, 0, 0];
        push_u32(&mut req, pixmap);
        push_u32(&mut req, drawable);
        push_u16(&mut req, 1);
        push_u16(&mut req, 1);
        conn.request(&req)?;
    }
    // A pixmap starts with undefined content; both are filled with zeros.
    let gc = conn.new_id()?;
    let mut req = vec![CREATE_GC, 0, 0, 0];
    push_u32(&mut req, gc);
    push_u32(&mut req, source);
    push_u32(&mut req, GC_FOREGROUND);
    push_u32(&mut req, 0);
    conn.request(&req)?;
    for pixmap in [source, mask] {
        let mut req = vec![POLY_FILL_RECTANGLE, 0, 0, 0];
        push_u32(&mut req, pixmap);
        push_u32(&mut req, gc);
        push_i16(&mut req, 0);
        push_i16(&mut req, 0);
        push_u16(&mut req, 1);
        push_u16(&mut req, 1);
        conn.request(&req)?;
    }
    let cursor = conn.new_id()?;
    let mut req = vec![CREATE_CURSOR, 0, 0, 0];
    push_u32(&mut req, cursor);
    push_u32(&mut req, source);
    push_u32(&mut req, mask);
    for _ in 0..6 {
        push_u16(&mut req, 0);
    }
    push_u16(&mut req, 0);
    push_u16(&mut req, 0);
    conn.request(&req)?;
    let mut req = vec![FREE_GC, 0, 0, 0];
    push_u32(&mut req, gc);
    conn.request(&req)?;
    for pixmap in [source, mask] {
        let mut req = vec![FREE_PIXMAP, 0, 0, 0];
        push_u32(&mut req, pixmap);
        conn.request(&req)?;
    }
    Ok(cursor)
}
