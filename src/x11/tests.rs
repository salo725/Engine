//! The tests of the X11 client. The names of displays, the cookie file and
//! the fitting of a picture need no server. The picture on the window, the
//! events and the pointer grab are tried against the display server that the
//! `DISPLAY` of the environment names, when there is one; without one those
//! tests say so and end.

use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use super::image::{Rect, compose};
use super::wire::{Location, Setup, find_cookie, parse_display};
use super::*;

/// The display server has one pointer and one keyboard, so the tests that use
/// them take turns.
static TURNS: Mutex<()> = Mutex::new(());

/// A connection to the display server of the environment, or `None` when
/// there is none. The turn is held until the connection is dropped.
fn server() -> Option<(Connection, MutexGuard<'static, ()>)> {
    let turn = TURNS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    match Connection::open(None) {
        Ok(conn) => Some((conn, turn)),
        Err(err) => {
            eprintln!("no display server for this test ({err})");
            None
        }
    }
}

/// A picture of 80 by 60 pixels: red above, blue below, one green pixel.
fn test_picture() -> Picture {
    let mut picture = Picture::new(80, 60);
    for (pixel, red) in picture.pixels.chunks_exact_mut(4).zip((0..60).flat_map(|row| [row < 30; 80])) {
        // The layout of the display is blue, green, red.
        pixel[..3].copy_from_slice(&[if red { 0 } else { 255 }, 0, if red { 255 } else { 0 }]);
    }
    picture.pixels[(20 * 80 + 10) * 4..(20 * 80 + 10) * 4 + 3].copy_from_slice(&[0, 255, 0]);
    picture
}

#[test]
fn display_names_name_a_socket_or_a_port() {
    assert_eq!(parse_display(":0"), Some(Location::Local(0)));
    assert_eq!(parse_display(":12.1"), Some(Location::Local(12)));
    assert_eq!(parse_display("unix:3"), Some(Location::Local(3)));
    assert_eq!(parse_display("localhost:10.0"), Some(Location::Local(10)));
    assert_eq!(parse_display("desk.example:1"), Some(Location::Remote("desk.example".into(), 1)));
    assert_eq!(parse_display("0"), None);
    assert_eq!(parse_display(":many"), None);
}

#[test]
fn the_cookie_of_the_display_is_read_from_the_authority_file() {
    /// One entry of an authority file, whose lengths are big endian.
    fn entry(out: &mut Vec<u8>, family: u16, display: &str, name: &str, data: &[u8]) {
        fn field(out: &mut Vec<u8>, value: &[u8]) {
            out.extend_from_slice(&(value.len() as u16).to_be_bytes());
            out.extend_from_slice(value);
        }
        out.extend_from_slice(&family.to_be_bytes());
        field(out, b"address");
        field(out, display.as_bytes());
        field(out, name.as_bytes());
        field(out, data);
    }
    let mut file = Vec::new();
    entry(&mut file, 256, "0", "MIT-MAGIC-COOKIE-1", &[7; 16]);
    entry(&mut file, 0, "1", "MIT-MAGIC-COOKIE-1", &[9; 16]);
    entry(&mut file, 256, "2", "XDM-AUTHORIZATION-1", &[1; 16]);
    assert_eq!(find_cookie(&file, 0), Some(vec![7; 16]));
    assert_eq!(find_cookie(&file, 1), Some(vec![9; 16]));
    assert_eq!(find_cookie(&file, 2), None);
    // A file that ends in the middle of an entry is not an error.
    assert_eq!(find_cookie(&file[..20], 0), None);
}

#[test]
fn a_picture_is_fitted_without_being_stretched() {
    assert_eq!(fit((640, 480), (1280, 720)), Rect { x: 160, y: 0, width: 960, height: 720 });
    assert_eq!(fit((640, 480), (640, 480)), Rect { x: 0, y: 0, width: 640, height: 480 });
    assert_eq!(fit((1920, 1080), (640, 480)), Rect { x: 0, y: 60, width: 640, height: 360 });
}

#[test]
fn the_image_of_the_window_shows_the_picture_on_black() {
    let layout = Setup { root: 0, screen: (0, 0), depth: 24, bits_per_pixel: 32, black: 0, masks: [0xff_0000, 0xff_00, 0xff] };
    let red = layout.pixel(255, 0, 0).to_le_bytes();
    let blue = layout.pixel(0, 0, 255).to_le_bytes();
    // Two pixels: red on the left, blue on the right.
    let mut picture = Picture::new(2, 1);
    picture.pixels[..4].copy_from_slice(&[0, 0, 255, 0]);
    picture.pixels[4..8].copy_from_slice(&[255, 0, 0, 0]);
    // In a window of the size of the picture.
    let mut image = vec![0u8; 8];
    let whole = Rect { x: 0, y: 0, width: 2, height: 1 };
    assert_eq!(compose(&picture, &mut image, (2, 1), &layout), whole);
    assert_eq!(image[..4], red);
    assert_eq!(image[4..], blue);
    // Doubled in a window twice as wide and twice as high.
    let mut image = vec![0xff; 32];
    assert_eq!(compose(&picture, &mut image, (4, 2), &layout), Rect { x: 0, y: 0, width: 4, height: 2 });
    for row in 0..2 {
        assert_eq!(&image[row * 16..row * 16 + 8], &red.repeat(2));
        assert_eq!(&image[row * 16 + 8..row * 16 + 16], &blue.repeat(2));
    }
    // In a window that is too wide, with black on both sides.
    let mut image = vec![0xff; 16];
    assert_eq!(compose(&picture, &mut image, (4, 1), &layout), Rect { x: 1, y: 0, width: 2, height: 1 });
    let expected = [[0; 4], red, blue, [0; 4]].concat();
    assert_eq!(image, expected);
}

#[test]
fn a_picture_reaches_the_screen() {
    // The two ways of sending the picture: a memory segment the server
    // reads itself, and the socket.
    for through_the_socket in [false, true] {
        let Some((conn, _turn)) = server() else {
        return;
    };
        let mut window = Window::make(conn, "engine test", (80, 60), true).unwrap();
        if through_the_socket {
            window.send_through_the_socket();
        }
        window.draw(&test_picture()).unwrap();
        assert_eq!(window.shares_memory(), !through_the_socket, "the picture goes the way the test asks for");
        let image = window.image().unwrap();
        let at = |x: usize, y: usize| u32::from_le_bytes(image[(y * 80 + x) * 4..(y * 80 + x) * 4 + 4].try_into().unwrap());
        assert_eq!(at(0, 0), window.pixel(255, 0, 0), "the top left corner is red");
        assert_eq!(at(79, 29), window.pixel(255, 0, 0), "the red reaches down to the middle");
        assert_eq!(at(0, 30), window.pixel(0, 0, 255), "the lower half is blue");
        assert_eq!(at(79, 59), window.pixel(0, 0, 255), "the bottom right corner is blue");
        assert_eq!(at(10, 20), window.pixel(0, 255, 0), "the green pixel is where it was drawn");
        assert_eq!(at(11, 20), window.pixel(255, 0, 0), "and only there");
    }
}

#[test]
fn keys_and_pointer_events_reach_the_window() {
    let Some((conn, _turn)) = server() else {
        return;
    };
    let mut window = Window::make(conn, "engine test", (80, 60), true).unwrap();
    let Some(xtest) = window.extension("XTEST").unwrap() else {
        eprintln!("the display server has no XTEST extension; the test of the events ends here");
        return;
    };
    // The window is at the top left corner of the screen, so screen
    // positions are window positions.
    window.fake_input(xtest, 6, 0, 30, 40).unwrap();
    window.fake_input(xtest, 2, 38, 0, 0).unwrap();
    window.fake_input(xtest, 3, 38, 0, 0).unwrap();
    window.fake_input(xtest, 4, 1, 0, 0).unwrap();
    window.fake_input(xtest, 5, 1, 0, 0).unwrap();
    window.fake_input(xtest, 6, 0, 35, 45).unwrap();
    window.fake_close().unwrap();
    window.settle().unwrap();

    let mut seen = Vec::new();
    while let Some(input) = window.poll(Duration::from_millis(500)).unwrap() {
        seen.push(input);
        if input == Input::Close {
            break;
        }
    }
    let key = |pressed| Input::Key { code: 38, pressed };
    let button = |pressed| Input::Button { button: 1, pressed };
    for wanted in [key(true), key(false), button(true), button(false), Input::Motion { x: 35, y: 45 }, Input::Close] {
        assert!(seen.contains(&wanted), "{wanted:?} is missing from {seen:?}");
    }
}

#[test]
fn the_grab_keeps_the_pointer_in_the_window() {
    let Some((conn, _turn)) = server() else {
        return;
    };
    let mut window = Window::make(conn, "engine test", (80, 60), true).unwrap();
    assert!(!window.is_grabbed());
    assert!(window.grab().unwrap(), "nothing else holds the pointer of the display server");
    assert!(window.is_grabbed());
    assert_eq!(window.pointer().unwrap(), Some((40, 30)), "the pointer is put into the middle of the window");
    window.ungrab().unwrap();
    assert!(!window.is_grabbed());
    window.set_fullscreen(true).unwrap();
    assert!(window.is_fullscreen());
}
