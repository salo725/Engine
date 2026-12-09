//! The window of the machine: a thread that shows the guest's display and
//! carries the keyboard and the mouse of the host into the guest.
//!
//! The thread owns the [`Window`] of the X11 client. It draws the guest's
//! picture whenever the display reports a new one, turns the key codes and
//! pointer positions of the X server into the scan codes and mouse packets of
//! the guest's PS/2 devices, and answers the hotkeys: Ctrl+Alt+G takes and
//! releases the pointer, Ctrl+Alt+F asks for the full screen, Ctrl+Alt+S
//! writes a screenshot, Ctrl+Alt+Q ends the run. Closing the window presses
//! the guest's power button; closing it a second time ends the run at once.
//!
//! The input methods can be called from any thread, so a test can feed the
//! same translation a stand-in guest device and compare what it receives.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::display::Display;
use crate::x11::{Input, Window};

/// What the guest's devices take: implemented by the PS/2 controller and by
/// the recording stand-in of the tests.
pub trait GuestInput: Send + Sync {
    /// Reports a key press or release; `code` is the scan set 2 make code.
    fn key(&self, extended: bool, code: u8, pressed: bool);
    /// Queues scan set 2 bytes as they are (Pause, Print Screen).
    fn sequence(&self, bytes: &[u8]);
    /// Moves the mouse, `y` towards the bottom of the screen.
    fn mouse_move(&self, dx: i32, dy: i32);
    /// Sets the mouse buttons: bit 0 left, bit 1 right, bit 2 middle.
    fn mouse_buttons(&self, buttons: u8);
    /// Scrolls `steps` notches; positive values scroll upwards.
    fn mouse_wheel(&self, steps: i32);
}

impl GuestInput for crate::devices::i8042::Ps2Controller {
    fn key(&self, extended: bool, code: u8, pressed: bool) {
        crate::devices::i8042::Ps2Controller::key(self, extended, code, pressed)
    }
    fn sequence(&self, bytes: &[u8]) {
        crate::devices::i8042::Ps2Controller::sequence(self, bytes)
    }
    fn mouse_move(&self, dx: i32, dy: i32) {
        crate::devices::i8042::Ps2Controller::mouse_move(self, dx, dy)
    }
    fn mouse_buttons(&self, buttons: u8) {
        crate::devices::i8042::Ps2Controller::mouse_buttons(self, buttons)
    }
    fn mouse_wheel(&self, steps: i32) {
        crate::devices::i8042::Ps2Controller::mouse_wheel(self, steps)
    }
}

/// The Linux key codes of the keys the hotkeys need.
mod key {
    pub const CONTROL: u8 = 29;
    pub const ALT: u8 = 56;
    pub const Q: u8 = 16;
    pub const S: u8 = 31;
    pub const G: u8 = 34;
    pub const F: u8 = 33;
}

/// The Linux key code of a key of the X server (its key code minus 8), or 0
/// for a key code the window was not told about.
fn linux_of_x(code: u8) -> u8 {
    code.wrapping_sub(8)
}

/// How long to wait for the next event of the X server before checking the
/// stop flag.
const WAIT: Duration = Duration::from_millis(100);
/// How often a new picture is looked for, at most.
const FRAME: Duration = Duration::from_millis(16);

/// What the thread of the window does with the keys.
struct Keys {
    /// The guest the keys go to.
    guest: Arc<dyn GuestInput>,
    /// Which Linux key codes are held down.
    held: [bool; 256],
    /// Which Linux key codes were used by a hotkey; their release goes
    /// nowhere.
    swallowed: [bool; 256],
}

impl Keys {
    fn new(guest: Arc<dyn GuestInput>) -> Keys {
        Keys { guest, held: [false; 256], swallowed: [false; 256] }
    }

    /// Gives the guest back, for a test that reads what it received.
    fn take_guest(self) -> Arc<dyn GuestInput> {
        self.guest
    }

    /// A key was pressed or released.
    fn key(&mut self, code: u8, pressed: bool) -> Action {
        let code = usize::from(linux_of_x(code));
        if code == 0 {
            return Action::Nothing;
        }
        if self.swallowed[code] {
            if pressed {
                return Action::Nothing;
            }
            self.swallowed[code] = false;
            return Action::Nothing;
        }
        if pressed {
            if self.held[code] {
                // The X server reports an auto-repeat press for a key that is
                // already down; the controller repeats by itself.
                return Action::Nothing;
            }
            self.held[code] = true;
            if self.held[usize::from(key::CONTROL)] && self.held[usize::from(key::ALT)] {
                let action = match code as u8 {
                    key::G => Action::Grab,
                    key::F => Action::Fullscreen,
                    key::S => Action::Screenshot,
                    key::Q => Action::Quit,
                    _ => Action::Nothing,
                };
                if !matches!(action, Action::Nothing) {
                    self.swallowed[code] = true;
                    return action;
                }
            }
        } else {
            self.held[code] = false;
        }
        self.send(code as u8, pressed);
        Action::Nothing
    }

    /// Sends a key to the guest.
    fn send(&self, code: u8, pressed: bool) {
        match code {
            99 => {
                // Print Screen: a sequence the controller has no make/break
                // pair for.
                if pressed {
                    self.guest.sequence(&[0xe0, 0x12, 0xe0, 0x7c]);
                } else {
                    self.guest.sequence(&[0xe0, 0xf0, 0x7c, 0xe0, 0xf0, 0x12]);
                }
            }
            119 => {
                // Pause: sent once, on the press.
                if pressed {
                    self.guest.sequence(&[0xe1, 0x14, 0x77, 0xe1, 0xf0, 0x14, 0xf0, 0x77]);
                }
            }
            code => {
                let set1 = set1_of_linux(code);
                if set1 != 0 {
                    let set2 = crate::devices::i8042::set2_of_set1(set1);
                    if set2 != 0 {
                        let extended = EXTENDED_OF_LINUX.contains(&code);
                        self.guest.key(extended, set2, pressed);
                    }
                }
            }
        }
    }

    /// Releases every held key, when the window loses the keyboard.
    fn release_all(&mut self) {
        for code in 0..self.held.len() {
            if self.held[code] {
                self.held[code] = false;
                self.send(code as u8, false);
            }
            self.swallowed[code] = false;
        }
    }
}

/// The scan set 1 code of the Linux key code `code`, or 0 when the guest's
/// keyboard has no such key. Codes 1..=83 are the scan set 1 codes
/// themselves; the rest is the list of the keys that differ, from the tables
/// of the `atkbd` driver of the image's kernel.
fn set1_of_linux(code: u8) -> u8 {
    if (1..=83).contains(&code) {
        return code;
    }
    const OTHER: [(u8, u8); 33] = [
        (85, 0x76), (86, 0x56), (87, 0x57), (88, 0x58), (89, 0x73), (90, 0x78), (91, 0x77),
        (92, 0x79), (93, 0x70), (94, 0x7b), (95, 0x5c), (96, 0x1c), (97, 0x1d), (98, 0x35),
        (100, 0x38), (112, 0x4c), (113, 0x20), (114, 0x2e), (115, 0x30), (116, 0x5e),
        (117, 0x59), (118, 0x4e), (121, 0x7e), (124, 0x7d), (125, 0x5b), (126, 0x5c),
        (127, 0x5d), (140, 0x21), (142, 0x5f), (143, 0x63), (183, 0x5d), (184, 0x5e), (185, 0x5f),
    ];
    const ARROWS: [(u8, u8); 10] = [
        (102, 0x47), (103, 0x48), (104, 0x49), (105, 0x4b), (106, 0x4d), (107, 0x4f),
        (108, 0x50), (109, 0x51), (110, 0x52), (111, 0x53),
    ];
    OTHER
        .iter()
        .chain(ARROWS.iter())
        .find(|&&(key, _)| key == code)
        .map_or(0, |&(_, set1)| set1)
}

/// The Linux key codes that are sent with the E0 prefix: the keys that do not
/// exist on the original keyboard share the code of the key they extend. (The
/// arrow keys are 102..=111, whose scan set 1 codes are 0x47..0x53.)
const EXTENDED_OF_LINUX: [u8; 25] = [
    96, 97, 98, 100, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 113, 114, 115, 116, 118,
    125, 126, 127, 140, 142, 143,
];

/// What the thread of the window does with the pointer.
struct Mouse {
    /// The guest the mouse goes to.
    guest: Arc<dyn GuestInput>,
    /// Whether the pointer is grabbed: the guest sees movements, not places.
    grabbed: bool,
    /// The buttons as the guest last saw them.
    buttons: u8,
    /// The last position the window saw, counted from its top left corner;
    /// `None` between an `Outside` and the next `Inside`.
    seen: Option<(i16, i16)>,
    /// Whether the next move to the centre is the warp of the grab rather
    /// than a move of the host's mouse.
    warp_back: bool,
    /// The centre of the window, where the pointer goes back to after every
    /// move while it is grabbed.
    centre: (i16, i16),
}

impl Mouse {
    fn new(guest: Arc<dyn GuestInput>) -> Mouse {
        Mouse { guest, grabbed: false, buttons: 0, seen: None, warp_back: false, centre: (0, 0) }
    }

    fn resized(&mut self, width: u16, height: u16) {
        self.centre = (width as i16 / 2, height as i16 / 2);
    }

    /// A button was pressed or released: 1 left, 2 middle, 3 right, 4 and 5
    /// the wheel. The first click while the pointer is not grabbed takes the
    /// grab and goes nowhere, as does its release.
    fn button(&mut self, button: u8, pressed: bool) -> Action {
        match button {
            1..=3 => {
                let bit = 1u8 << (button - 1);
                if pressed {
                    if !self.grabbed {
                        return Action::Grab;
                    }
                    self.buttons |= bit;
                } else if self.buttons & bit == 0 {
                    // A release of a button the guest never saw pressed, like
                    // the click that took the grab.
                    return Action::Nothing;
                } else {
                    self.buttons &= !bit;
                }
                self.guest.mouse_buttons(self.buttons);
            }
            4 => {
                if pressed {
                    self.guest.mouse_wheel(1);
                }
            }
            5 => {
                if pressed {
                    self.guest.mouse_wheel(-1);
                }
            }
            _ => {}
        }
        Action::Nothing
    }

    /// The pointer moved, was seen inside or left the window.
    fn moved(&mut self, at: Option<(i16, i16)>) {
        if self.grabbed {
            let Some((x, y)) = at else { return };
            // After every real move the pointer is warped back to the centre,
            // and that warp is a move of its own: it is where the next move is
            // counted from, not a move of the guest.
            if self.is_centre(x, y) && self.warp_back {
                self.seen = Some((x, y));
                self.warp_back = false;
                return;
            }
            let (last_x, last_y) = self.seen.unwrap_or((x, y));
            let dx = i32::from(x) - i32::from(last_x);
            let dy = i32::from(y) - i32::from(last_y);
            self.seen = Some((x, y));
            if dx != 0 || dy != 0 {
                self.guest.mouse_move(dx, dy);
            }
            // The warp that follows is recognised by its position.
            self.warp_back = true;
        } else {
            match (self.seen, at) {
                (Some((last_x, last_y)), Some((x, y))) => {
                    let dx = i32::from(x) - i32::from(last_x);
                    let dy = i32::from(y) - i32::from(last_y);
                    if dx != 0 || dy != 0 {
                        self.guest.mouse_move(dx, dy);
                    }
                }
                _ => {}
            }
            self.seen = at;
        }
    }

    /// Whether `x`, `y` is the centre of the window, where the warp of the
    /// grab leaves the pointer. The centre is a square of a few pixels around
    /// the middle, because odd sizes halve to halves.
    fn is_centre(&self, x: i16, y: i16) -> bool {
        (x - self.centre.0).abs() <= 1 && (y - self.centre.1).abs() <= 1
    }

    /// The grab was taken or released.
    fn set_grabbed(&mut self, grabbed: bool) {
        self.grabbed = grabbed;
        self.seen = None;
        self.warp_back = false;
        if !grabbed {
            self.buttons = 0;
            self.guest.mouse_buttons(0);
        }
    }
}

/// What a key or a button asked the thread to do.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Action {
    Nothing,
    Grab,
    Fullscreen,
    Screenshot,
    Quit,
}

/// Where the screenshot of a hotkey goes: `engine-YYYYMMDD-HHMMSS.png` in the
/// working directory, named after the time it was taken.
fn screenshot_name(now_ns: u64) -> String {
    let seconds = now_ns / 1_000_000_000;
    let days = seconds / 86_400;
    let (year, month, day) = civil_of_days(days as i64);
    let time_of_day = seconds % 86_400;
    format!(
        "engine-{:04}{:02}{:02}-{:02}{:02}{:02}.png",
        year,
        month,
        day,
        time_of_day / 3600,
        time_of_day % 3600 / 60,
        time_of_day % 60
    )
}

/// The calendar date of a day count since 1970-01-01 (Howard Hinnant's
/// `civil_from_days`).
fn civil_of_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m as u32, d as u32)
}

/// The thread of the window, started by `main` before the machine runs. It
/// stops by itself when the machine stops or the window connection ends.
pub struct WindowThread {
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl WindowThread {
    /// Opens the window of the machine. `title` is its name; `display` is the
    /// guest's display, `guest` its keyboard and mouse, `power` its power
    /// button, `quit` asks the machine to end the run. The window only comes
    /// when the environment names a display server, and the run goes on
    /// without one: `Ok(None)` then, and when the server refuses the
    /// connection the reason is printed and the run goes on too.
    pub fn start(
        title: &str,
        display: Arc<Display>,
        guest: Arc<dyn GuestInput>,
        power: Arc<crate::devices::pm::AcpiPm>,
        quit: Arc<dyn Fn() + Send + Sync>,
    ) -> io::Result<Option<WindowThread>> {
        let mut window = match Window::open(title, display.size()) {
            Ok(window) => window,
            Err(err) => {
                eprintln!("engine: no window ({err}); the run goes on without one");
                return Ok(None);
            }
        };
        eprintln!(
            "engine: window {}x{}{}",
            window.size().0,
            window.size().1,
            if window.shares_memory() { ", pictures through shared memory" } else { "" }
        );
        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = Arc::clone(&stop);
        let wake = Arc::new(Wake::default());
        let thread_wake = Arc::clone(&wake);
        let thread = std::thread::Builder::new()
            .name("window".into())
            .spawn(move || {
                // The wake-up signal is for the processor thread only.
                let _ = crate::sys::thread_mask(crate::sys::SIG_BLOCK, crate::sys::WAKE_SIGNAL);
                run(&mut window, &display, &guest, &power, &*quit, &thread_wake, &thread_stop);
            })
            .map_err(io::Error::other)?;
        Ok(Some(WindowThread { stop, thread: Some(thread) }))
    }

    /// Waits for the thread to end.
    pub fn join(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl Drop for WindowThread {
    fn drop(&mut self) {
        self.join();
    }
}

/// Wakes the virtual processor for input: the flag makes the machine loop run
/// its device work, the signal ends a halted run so the loop comes round.
#[derive(Default)]
pub struct Wake {
    processor: std::sync::atomic::AtomicU64,
    pending: AtomicBool,
}

impl Wake {
    /// Where the flag is checked, set by the machine before it runs.
    pub fn set_processor(&self, thread: crate::sys::c_ulong) {
        self.processor.store(thread, Ordering::Release);
    }

    /// Whether device work is waiting, and clears the flag.
    pub fn take(&self) -> bool {
        self.pending.swap(false, Ordering::AcqRel)
    }

    /// Notifies the processor thread that input arrived.
    pub fn poke(&self) {
        self.pending.store(true, Ordering::Release);
        let thread = self.processor.load(Ordering::Acquire);
        if thread != 0 {
            crate::sys::thread_signal(thread, crate::sys::WAKE_SIGNAL);
        }
    }
}

/// The loop of the thread: draw the guest's picture and answer its events.
fn run(
    window: &mut Window,
    display: &Display,
    guest: &Arc<dyn GuestInput>,
    power: &crate::devices::pm::AcpiPm,
    quit: &(dyn Fn() + Send + Sync),
    wake: &Wake,
    stop: &AtomicBool,
) {
    let mut keys = Keys::new(Arc::clone(guest));
    let mut mouse = Mouse::new(Arc::clone(guest));
    mouse.resized(window.size().0, window.size().1);
    let mut generation = u64::MAX; // Draw the first picture whatever it is.
    let mut drawn_at = Instant::now() - FRAME; // Draw the first picture at once.
    let mut close_once = false;
    let mut closed = false;
    let mut redraw = true;
    while !stop.load(Ordering::Acquire) && !closed {
        // The guest's picture, at most every frame.
        let now = Instant::now();
        if (redraw || (display.generation() != generation && now.duration_since(drawn_at) >= FRAME))
            && now.duration_since(drawn_at) >= FRAME
        {
            let picture = display.picture();
            if window.draw(&picture).is_ok() {
                generation = display.generation();
                drawn_at = now;
                redraw = false;
            }
        }
        let input = match window.poll(WAIT) {
            Ok(input) => input,
            Err(err) => {
                eprintln!("engine: the window connection ended ({err}); the run goes on without it");
                break;
            }
        };
        let Some(input) = input else { continue };
        let mut action = Action::Nothing;
        match input {
            Input::Key { code, pressed } => action = keys.key(code, pressed),
            Input::Button { button, pressed } => action = mouse.button(button, pressed),
            Input::Motion { x, y } => mouse.moved(Some((x, y))),
            Input::Inside { x, y } => mouse.moved(Some((x, y))),
            Input::Outside => mouse.moved(None),
            Input::Focus(false) => keys.release_all(),
            Input::Focus(true) => {}
            Input::Resized { width, height } => {
                mouse.resized(width, height);
                redraw = true;
            }
            Input::Exposed => redraw = true,
            Input::Close => {
                if close_once {
                    closed = true;
                } else {
                    close_once = true;
                    eprintln!("engine: the window was closed; the guest's power button is pressed (close again to end the run)");
                    power.press_power_button();
                }
            }
        }
        match action {
            Action::Nothing => {}
            Action::Grab => {
                if mouse.grabbed {
                    if let Err(err) = window.ungrab() {
                        eprintln!("engine: the pointer could not be given back: {err}");
                    }
                    mouse.set_grabbed(false);
                } else {
                    match window.grab() {
                        Ok(true) => mouse.set_grabbed(true),
                        Ok(false) => eprintln!("engine: the pointer cannot be taken (another client holds it)"),
                        Err(err) => eprintln!("engine: the pointer cannot be taken: {err}"),
                    }
                }
            }
            Action::Fullscreen => {
                if let Err(err) = window.set_fullscreen(!window.is_fullscreen()) {
                    eprintln!("engine: the full screen cannot be asked for: {err}");
                }
            }
            Action::Screenshot => {
                let name = screenshot_name(crate::sys::realtime_ns());
                match std::fs::write(&name, display.picture().encode_png()) {
                    Ok(()) => eprintln!("engine: screenshot written to {name}"),
                    Err(err) => eprintln!("engine: {name}: {err}"),
                }
            }
            Action::Quit => {
                quit();
                closed = true;
            }
        }
        if !matches!(action, Action::Nothing) || matches!(input, Input::Key { .. } | Input::Button { .. } | Input::Motion { .. }) {
            wake.poke();
        }
    }
    // Give everything back before the window goes.
    keys.release_all();
    mouse.set_grabbed(false);
    let _ = window.ungrab();
}

use std::io;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// A guest that writes down everything it was told.
    struct Recording(Mutex<Vec<String>>);

    impl Recording {
        fn new() -> Arc<Recording> {
            Arc::new(Recording(Mutex::new(Vec::new())))
        }

        fn says(&self, text: String) {
            self.0.lock().unwrap().push(text);
        }

        fn said(&self) -> Vec<String> {
            self.0.lock().unwrap().clone()
        }
    }

    impl GuestInput for Recording {
        fn key(&self, extended: bool, code: u8, pressed: bool) {
            self.says(format!("key {} {:02x} {}", if extended { "e0" } else { "  " }, code, pressed));
        }
        fn sequence(&self, bytes: &[u8]) {
            self.says(format!("sequence {:02x?}", bytes));
        }
        fn mouse_move(&self, dx: i32, dy: i32) {
            self.says(format!("move {dx} {dy}"));
        }
        fn mouse_buttons(&self, buttons: u8) {
            self.says(format!("buttons {buttons}"));
        }
        fn mouse_wheel(&self, steps: i32) {
            self.says(format!("wheel {steps}"));
        }
    }

    fn keys(recording: &Arc<Recording>) -> Keys {
        Keys::new(Arc::clone(recording) as Arc<dyn GuestInput>)
    }

    fn mouse(recording: &Arc<Recording>) -> Mouse {
        Mouse::new(Arc::clone(recording) as Arc<dyn GuestInput>)
    }

    /// The X key code of a Linux key code.
    fn x(linux: u8) -> u8 {
        linux + 8
    }

    #[test]
    fn keys_reach_the_guest_as_scan_codes() {
        let recording = Recording::new();
        let mut keys = keys(&recording);
        // A: Linux key code 30, scan set 2 0x1c.
        assert_eq!(keys.key(x(30), true), Action::Nothing);
        assert_eq!(keys.key(x(30), false), Action::Nothing);
        // A key the X server reports as auto-repeat: the second press of the
        // held key goes nowhere, and the one release at the end is passed on.
        keys.key(x(30), true);
        assert_eq!(keys.key(x(30), true), Action::Nothing);
        assert_eq!(keys.key(x(30), false), Action::Nothing);
        // The right arrow key: Linux 106, extended, set 2 0x74.
        keys.key(x(106), true);
        keys.key(x(106), false);
        // Print Screen and Pause are sequences.
        keys.key(x(99), true);
        keys.key(x(99), false);
        keys.key(x(119), true);
        assert_eq!(
            recording.said(),
            [
                "key    1c true",
                "key    1c false",
                "key    1c true",
                "key    1c false",
                "key e0 74 true",
                "key e0 74 false",
                "sequence [e0, 12, e0, 7c]",
                "sequence [e0, f0, 7c, e0, f0, 12]",
                "sequence [e1, 14, 77, e1, f0, 14, f0, 77]",
            ]
        );
    }

    #[test]
    fn hotkeys_do_not_reach_the_guest() {
        let recording = Recording::new();
        let mut keys = keys(&recording);
        // Ctrl+Alt+G takes the grab; the three keys go nowhere.
        keys.key(x(key::CONTROL), true);
        keys.key(x(key::ALT), true);
        assert_eq!(keys.key(x(key::G), true), Action::Grab);
        // The release of the hotkey key is swallowed as well.
        assert_eq!(keys.key(x(key::G), false), Action::Nothing);
        assert_eq!(keys.key(x(key::S), true), Action::Screenshot);
        assert_eq!(keys.key(x(key::Q), true), Action::Quit);
        // The modifiers still reach the guest when they are released.
        keys.key(x(key::CONTROL), false);
        assert_eq!(recording.said(), ["key    14 true", "key    11 true", "key    14 false"]);
    }

    #[test]
    fn every_held_key_is_released_when_the_focus_is_lost() {
        let recording = Recording::new();
        let mut keys = keys(&recording);
        keys.key(x(42), true); // left shift
        keys.key(x(30), true); // A
        keys.release_all();
        assert_eq!(
            recording.said(),
            ["key    12 true", "key    1c true", "key    1c false", "key    12 false"]
        );
        // Releasing again says nothing.
        recording.0.lock().unwrap().clear();
        keys.release_all();
        assert_eq!(recording.said(), Vec::<String>::new());
    }

    #[test]
    fn the_pointer_moves_by_differences() {
        let recording = Recording::new();
        let mut mouse = mouse(&recording);
        mouse.moved(Some((10, 10)));
        mouse.moved(Some((25, 18)));
        assert_eq!(recording.said(), ["move 15 8"]);
        // Leaving the window forgets the position.
        mouse.moved(None);
        mouse.moved(Some((40, 40)));
        assert_eq!(recording.said(), ["move 15 8"]);
    }

    #[test]
    fn a_grabbed_pointer_reports_movement_around_the_centre() {
        let recording = Recording::new();
        let mut mouse = mouse(&recording);
        mouse.resized(100, 80);
        mouse.set_grabbed(true);
        // The first move after the grab counts from wherever the pointer is.
        mouse.moved(Some((50, 40)));
        // A real move counts from the last place.
        mouse.moved(Some((60, 45)));
        assert_eq!(recording.said(), ["move 10 5"]);
        // The warp back to the centre that follows is not a move of the guest.
        mouse.moved(Some((50, 40)));
        assert_eq!(recording.said(), ["move 10 5"]);
        // After the warp, a move to the centre by hand is a move again.
        mouse.moved(Some((50, 41)));
        mouse.moved(Some((60, 45)));
        assert_eq!(recording.said(), ["move 10 5", "move 0 1", "move 10 4"]);
    }

    #[test]
    fn buttons_and_the_wheel_reach_the_guest() {
        let recording = Recording::new();
        let mut mouse = mouse(&recording);
        mouse.set_grabbed(true);
        assert_eq!(mouse.button(1, true), Action::Nothing);
        assert_eq!(mouse.button(3, true), Action::Nothing);
        assert_eq!(mouse.button(1, false), Action::Nothing);
        assert_eq!(mouse.button(4, true), Action::Nothing);
        assert_eq!(mouse.button(5, true), Action::Nothing);
        assert_eq!(
            recording.said(),
            ["buttons 1", "buttons 5", "buttons 4", "wheel 1", "wheel -1"]
        );
        // Giving the grab back releases every button.
        mouse.set_grabbed(false);
        assert_eq!(recording.said().last(), Some(&"buttons 0".to_string()));
    }

    #[test]
    fn the_first_click_takes_the_grab_and_goes_nowhere() {
        let recording = Recording::new();
        let mut mouse = mouse(&recording);
        assert_eq!(mouse.button(1, true), Action::Grab);
        // The caller takes the grab, which starts with every button up; the
        // guest heard nothing of the click, and the release of that click
        // finds all buttons up already, so it is not passed on either.
        mouse.set_grabbed(true);
        assert_eq!(mouse.button(1, false), Action::Nothing);
        assert_eq!(recording.said(), Vec::<String>::new());
    }

    #[test]
    fn screenshots_are_named_after_the_time() {
        // 2026-12-09 01:02:03 UTC is 1796778123 seconds since the epoch.
        assert_eq!(screenshot_name(1_796_778_123_000_000_000), "engine-20261209-010203.png");
        assert_eq!(screenshot_name(0), "engine-19700101-000000.png");
        // A leap-year day: 2024-02-29 23:59:59 UTC is 1709251199.
        assert_eq!(screenshot_name(1_709_251_199_000_000_000), "engine-20240229-235959.png");
    }

    #[test]
    fn every_key_of_the_mapping_reaches_the_guest() {
        // Every Linux key code with a scan set 1 code must end in a scan set 2
        // code the controller knows, or in a sequence.
        let recording = Recording::new();
        let _keys = keys(&recording);
        for code in 1..=255u8 {
            let set1 = set1_of_linux(code);
            if set1 == 0 {
                assert!(!EXTENDED_OF_LINUX.contains(&code), "code {code} needs a scan code");
                continue;
            }
            if code == 99 || code == 119 {
                continue; // sequences
            }
            let set2 = crate::devices::i8042::set2_of_set1(set1);
            assert_ne!(set2, 0, "code {code} has scan set 1 {set1:#02x} but no scan set 2 code");
        }
    }

    /// The keyboard of a real controller, read through the ports of the
    /// guest. The controller translates its scan set 2 codes into the scan
    /// set 1 codes the guest asked for, so the bytes at the data port are
    /// scan set 1: the right arrow key E0 4D, the A key 0x1e and 0x9e.
    #[test]
    fn the_controller_receives_the_same_codes() {
        use crate::devices::test_support::{RecordingChip, RecordingControl};
        let kbc = Arc::new(crate::devices::i8042::Ps2Controller::new(
            Arc::new(RecordingChip::default()),
            Arc::new(RecordingControl::default()),
        ));
        let mut keys = Keys::new(Arc::clone(&kbc) as Arc<dyn GuestInput>);
        // The right arrow key, then the A key: press and release.
        keys.key(x(106), true);
        keys.key(x(106), false);
        keys.key(x(30), true);
        keys.key(x(30), false);
        let mut bytes = Vec::new();
        kbc_drain(kbc.as_ref(), &mut bytes);
        assert_eq!(bytes, [0xe0, 0x4d, 0xe0, 0xcd, 0x1e, 0x9e]);
    }

    /// Reads every byte the controller holds for the guest.
    fn kbc_drain(kbc: &crate::devices::i8042::Ps2Controller, out: &mut Vec<u8>) {
        use crate::devices::PortDevice;
        const STATUS: u16 = 0x64;
        const DATA: u16 = 0x60;
        const OUTPUT_FULL: u8 = 0x01;
        while kbc.read(u64::from(STATUS), 1) as u8 & OUTPUT_FULL != 0 {
            out.push(kbc.read(u64::from(DATA), 1) as u8);
        }
    }
}
