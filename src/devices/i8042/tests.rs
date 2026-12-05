//! The tests replay what the Linux 4.19 drivers do to the devices: the
//! `i8042` controller probe, the `atkbd` keyboard probe and the `psmouse`
//! detection sequence, then the behaviour the drivers rely on afterwards.

use std::sync::Arc;

use super::*;
use crate::devices::test_support::{RecordingChip, RecordingControl};

const AUX_LOOP: u8 = 0xd3;

fn build() -> (Ps2Controller, Arc<RecordingChip>, Arc<RecordingControl>) {
    let irq = Arc::new(RecordingChip::default());
    let control = Arc::new(RecordingControl::default());
    (Ps2Controller::new(irq.clone(), control.clone()), irq, control)
}

fn out(kbc: &Ps2Controller, port: u64, byte: u8) {
    kbc.write(port, 1, byte as u64);
}

fn status(kbc: &Ps2Controller) -> u8 {
    kbc.read(STATUS_PORT, 1) as u8
}

/// Reads the output register the way the interrupt handlers do: one byte,
/// and only when the status register says there is one.
fn read_data(kbc: &Ps2Controller) -> u8 {
    assert_ne!(status(kbc) & OUTPUT_FULL, 0, "the output register is empty");
    assert_eq!(status(kbc) & INPUT_FULL, 0);
    kbc.read(DATA_PORT, 1) as u8
}

fn drain(kbc: &Ps2Controller) -> Vec<u8> {
    let mut bytes = Vec::new();
    while status(kbc) & OUTPUT_FULL != 0 {
        bytes.push(kbc.read(DATA_PORT, 1) as u8);
    }
    bytes
}

/// `__i8042_command()`: the command to port 0x64, its parameters to port
/// 0x60, then `receive` bytes from the output register.
fn controller_command(kbc: &Ps2Controller, command: u8, parameters: &[u8], receive: usize) -> Vec<u8> {
    out(kbc, STATUS_PORT, command);
    for parameter in parameters {
        out(kbc, DATA_PORT, *parameter);
    }
    (0..receive).map(|_| read_data(kbc)).collect()
}

/// `ps2_command()` to the keyboard: writes the bytes to the data port and
/// returns the whole reply, acknowledgements included.
fn keyboard_command(kbc: &Ps2Controller, bytes: &[u8]) -> Vec<u8> {
    for byte in bytes {
        out(kbc, DATA_PORT, *byte);
    }
    drain(kbc)
}

/// `ps2_command()` to the mouse: every byte goes through the controller's
/// 0xd4 command.
fn mouse_command(kbc: &Ps2Controller, bytes: &[u8]) -> Vec<u8> {
    for byte in bytes {
        out(kbc, STATUS_PORT, WRITE_TO_MOUSE);
        out(kbc, DATA_PORT, *byte);
    }
    drain(kbc)
}

/// The last `count` bytes of `bytes`.
fn tail(bytes: &[u8], count: usize) -> &[u8] {
    &bytes[bytes.len() - count..]
}

/// Number of interrupt line changes recorded so far.
fn irq_log_len(irq: &RecordingChip) -> usize {
    irq.0.lock().unwrap().len()
}

/// Levels driven on `gsi` since the log had `from` entries.
fn levels_since(irq: &RecordingChip, from: usize, gsi: u32) -> Vec<bool> {
    irq.0.lock().unwrap()[from..].iter().filter(|(g, _)| *g == gsi).map(|(_, level)| *level).collect()
}

/// Leaves the mouse as `psmouse_connect()` does: detected as IntelliMouse,
/// 100 samples per second, resolution 3, 1:1 scaling, reporting enabled.
fn connect_mouse(kbc: &Ps2Controller) {
    mouse_command(kbc, &[MOUSE_ID]);
    mouse_command(kbc, &[REPORTING_DISABLE]);
    mouse_command(kbc, &[RESET]);
    mouse_command(kbc, &[SET_SAMPLE_RATE, 200, SET_SAMPLE_RATE, 100, SET_SAMPLE_RATE, 80]);
    mouse_command(kbc, &[MOUSE_ID]);
    mouse_command(kbc, &[SET_SAMPLE_RATE, 100, SET_RESOLUTION, 0x03, SET_SCALE_1_TO_1, REPORTING_ENABLE]);
}

#[test]
fn linux_controller_probe_finds_both_ports() {
    let (kbc, irq, _control) = build();

    // i8042_controller_init(): two reads of the control byte must agree, then
    // the keyboard port is disabled and its interrupt turned off.
    let first = controller_command(&kbc, READ_CONTROL, &[], 1)[0];
    let second = controller_command(&kbc, READ_CONTROL, &[], 1)[0];
    assert_eq!((first, second), (INITIAL_CONTROL, INITIAL_CONTROL), "control byte is not stable");
    let mut control = (INITIAL_CONTROL & !KEYBOARD_INTERRUPT) | KEYBOARD_DISABLED;
    controller_command(&kbc, WRITE_CONTROL, &[control], 0);
    assert_eq!(status(&kbc) & (OUTPUT_FULL | INPUT_FULL), 0, "the flush finds nothing");
    assert_ne!(status(&kbc) & KEYBOARD_UNLOCKED, 0, "Linux would warn about a keylock");

    // i8042_check_aux(): the auxiliary port loops a byte back with the
    // auxiliary status bit set.
    out(&kbc, STATUS_PORT, AUX_LOOP);
    out(&kbc, DATA_PORT, 0x5a);
    assert_ne!(status(&kbc) & AUXILIARY_DATA, 0);
    assert_eq!(read_data(&kbc), 0x5a);

    // Disabling and enabling the port must show in the control byte.
    out(&kbc, STATUS_PORT, DISABLE_MOUSE);
    assert_ne!(controller_command(&kbc, READ_CONTROL, &[], 1)[0] & MOUSE_DISABLED, 0);
    out(&kbc, STATUS_PORT, ENABLE_MOUSE);
    assert_eq!(controller_command(&kbc, READ_CONTROL, &[], 1)[0] & MOUSE_DISABLED, 0);

    // The interrupt test: a loopback with the auxiliary interrupt on raises
    // interrupt 12, and the byte carries the auxiliary status bit.
    control = (control & !MOUSE_DISABLED) | MOUSE_INTERRUPT;
    controller_command(&kbc, WRITE_CONTROL, &[control], 0);
    out(&kbc, STATUS_PORT, AUX_LOOP);
    out(&kbc, DATA_PORT, 0xa5);
    assert_eq!(irq.level(MOUSE_IRQ), Some(true));
    assert_ne!(status(&kbc) & AUXILIARY_DATA, 0);
    assert_eq!(read_data(&kbc), 0xa5);
    assert_eq!(irq.level(MOUSE_IRQ), Some(false));

    // i8042_check_mux(): a controller without multiplexer returns the test
    // byte unchanged, which ends the check.
    assert_eq!(controller_command(&kbc, AUX_LOOP, &[0xf0], 1), [0xf0]);
    assert_eq!(controller_command(&kbc, AUX_LOOP, &[0x56], 1), [0x56]);
    assert_eq!(controller_command(&kbc, AUX_LOOP, &[0xa4], 1), [0xa4]);

    // i8042_setup_aux() and i8042_setup_kbd(): both ports end up enabled with
    // their interrupts on, translation still set.
    control = (control & !(MOUSE_DISABLED | KEYBOARD_DISABLED)) | MOUSE_INTERRUPT | KEYBOARD_INTERRUPT;
    controller_command(&kbc, WRITE_CONTROL, &[control], 0);
    assert_eq!(controller_command(&kbc, READ_CONTROL, &[], 1), [control]);
    assert_eq!(control & (TRANSLATION | KEYBOARD_DISABLED | MOUSE_DISABLED), TRANSLATION);
    assert_eq!(irq.levels(KEYBOARD_IRQ), [], "no keyboard byte has arrived");
}

#[test]
fn keyboard_answers_the_linux_atkbd_probe() {
    let (kbc, _irq, _control) = build();

    // atkbd_probe(): reset, read the id, deactivate.
    assert_eq!(keyboard_command(&kbc, &[RESET]), [ACK, BAT_PASSED]);
    assert_eq!(keyboard_command(&kbc, &[KEYBOARD_ID]), [ACK, 0xab, 0x83]);
    assert_eq!(keyboard_command(&kbc, &[DISABLE_SCANNING]), [ACK]);

    // atkbd_activate(): LEDs and the repeat rate take one parameter each, then
    // scanning is switched on.
    assert_eq!(keyboard_command(&kbc, &[SET_LEDS, 0x07]), [ACK, ACK]);
    assert_eq!(keyboard_command(&kbc, &[SET_REPEAT, 0x00]), [ACK, ACK]);
    assert_eq!(keyboard_command(&kbc, &[ENABLE_SCANNING]), [ACK]);

    // Commands the driver may send at any time.
    assert_eq!(keyboard_command(&kbc, &[RESEND]), [ACK], "RESEND repeats the last byte");
    assert_eq!(keyboard_command(&kbc, &[SELECT_SCAN_SET, 0x02]), [ACK, ACK]);
    assert_eq!(keyboard_command(&kbc, &[SELECT_SCAN_SET, 0x00]), [ACK, ACK, 0x41], "read the scan set back");
    // The set number 2 is translated like every other byte below 0x80, as on a real controller.
    assert_eq!(keyboard_command(&kbc, &[SET_DEFAULTS]), [ACK]);
    // An unknown command is refused, which makes the driver keep its defaults.
    assert_eq!(keyboard_command(&kbc, &[0x12]), [NAK]);
    assert_eq!(keyboard_command(&kbc, &[ECHO]), [ECHO]);
}

#[test]
fn key_codes_are_translated_to_scan_set_1() {
    let (kbc, _irq, _control) = build();

    kbc.key(false, 0x1c, true); // A
    kbc.key(false, 0x1c, false);
    kbc.key(true, 0x14, true); // right control
    kbc.key(true, 0x14, false);
    kbc.key(false, 0x6c, true); // keypad 7
    kbc.sequence(&[0xe1, 0x14, 0x77, 0xe1, 0xf0, 0x14, 0xf0, 0x77]); // Pause
    assert_eq!(
        drain(&kbc),
        [
            0x1e, 0x9e, // make and break of A
            0xe0, 0x1d, 0xe0, 0x9d, // right control
            0x47, // keypad 7
            0xe1, 0x1d, 0x45, 0xe1, 0x9d, 0xc5, // Pause
        ]
    );

    // Without translation the guest gets scan set 2 as it is.
    let control = (INITIAL_CONTROL & !TRANSLATION) | KEYBOARD_DISABLED;
    controller_command(&kbc, WRITE_CONTROL, &[control], 0);
    out(&kbc, STATUS_PORT, ENABLE_KEYBOARD);
    kbc.key(false, 0x1c, true);
    kbc.sequence(&[0xe1, 0x14, 0x77, 0xe1, 0xf0, 0x14, 0xf0, 0x77]);
    assert_eq!(drain(&kbc), [0x1c, 0xe1, 0x14, 0x77, 0xe1, 0xf0, 0x14, 0xf0, 0x77]);
}

#[test]
fn translation_table_pairs_every_scan_set_2_key_code() {
    let mut seen = [false; 128];
    for &set2 in &SET2_OF_SET1[1..] {
        assert_ne!(set2, 0, "a key maps to 0");
        assert!(!seen[set2 as usize], "code {set2} is mapped twice");
        seen[set2 as usize] = true;
    }
    assert_eq!(set1_of_set2(0x1c), 0x1e); // A
    assert_eq!(set1_of_set2(0x25), 0x05); // 4
    assert_eq!(set1_of_set2(0x6c), 0x47); // keypad 7
    assert_eq!(set1_of_set2(0x14), 0x1d); // control
    assert_eq!(set1_of_set2(0x83), 0, "the keyboard id is not a key");
}

#[test]
fn every_byte_is_a_new_interrupt() {
    let (kbc, irq, _control) = build();

    kbc.key(true, 0x75, true); // up arrow: two bytes
    assert_eq!(irq.levels(KEYBOARD_IRQ), [true]);
    assert_eq!(read_data(&kbc), 0xe0);
    assert_eq!(irq.levels(KEYBOARD_IRQ), [true, false, true], "the line is pulsed for the second byte");
    assert_eq!(read_data(&kbc), 0x48);
    assert_eq!(irq.levels(KEYBOARD_IRQ), [true, false, true, false]);
    assert_eq!(status(&kbc) & OUTPUT_FULL, 0);

    // The interrupt can be turned off; the data is still there to be polled.
    controller_command(&kbc, WRITE_CONTROL, &[INITIAL_CONTROL & !KEYBOARD_INTERRUPT], 0);
    kbc.key(false, 0x1c, true);
    assert_eq!(status(&kbc) & OUTPUT_FULL, OUTPUT_FULL);
    assert_eq!(irq.levels(KEYBOARD_IRQ), [true, false, true, false]);
    assert_eq!(read_data(&kbc), 0x1e);
}

#[test]
fn held_keys_repeat_with_the_programmed_rate() {
    let (kbc, _irq, _control) = build();
    // Delay 250 ms, 30 repeats per second (33 ms).
    assert_eq!(keyboard_command(&kbc, &[SET_REPEAT, 0x00]), [ACK, ACK]);

    let pressed_at = 1_000_000_000;
    kbc.key_at(false, 0x1c, true, pressed_at);
    assert_eq!(drain(&kbc), [0x1e]);
    kbc.tick(pressed_at + 249_999_999);
    assert_eq!(status(&kbc) & OUTPUT_FULL, 0, "repeated before the delay");
    kbc.tick(pressed_at + 250_000_000);
    assert_eq!(drain(&kbc), [0x1e], "first repeat");
    kbc.tick(pressed_at + 282_999_999);
    assert_eq!(status(&kbc) & OUTPUT_FULL, 0);
    kbc.tick(pressed_at + 283_000_000);
    assert_eq!(drain(&kbc), [0x1e], "second repeat");

    // An extended key repeats with its prefix, and only the key pressed last
    // repeats.
    let pressed_at = 2_000_000_000;
    kbc.key_at(true, 0x75, true, pressed_at);
    assert_eq!(drain(&kbc), [0xe0, 0x48]);
    kbc.tick(pressed_at + 249_999_999);
    assert_eq!(status(&kbc) & OUTPUT_FULL, 0);
    kbc.tick(pressed_at + 250_000_000);
    assert_eq!(drain(&kbc), [0xe0, 0x48]);

    // Releasing the key ends the repeats.
    kbc.key_at(true, 0x75, false, pressed_at + 250_000_000);
    assert_eq!(drain(&kbc), [0xe0, 0xc8]);
    kbc.tick(pressed_at + 10_000_000_000);
    assert_eq!(status(&kbc) & OUTPUT_FULL, 0, "a released key does not repeat");

    // A second delay/rate pair: 1 s and 500 ms (rate index 0x1f, delay 3).
    assert_eq!(keyboard_command(&kbc, &[SET_REPEAT, 0xdf]), [ACK, ACK]);
    let pressed_at = 20_000_000_000;
    kbc.key_at(false, 0x1c, true, pressed_at);
    assert_eq!(drain(&kbc), [0x1e]);
    kbc.tick(pressed_at + 999_999_999);
    assert_eq!(status(&kbc) & OUTPUT_FULL, 0);
    kbc.tick(pressed_at + 1_000_000_000);
    assert_eq!(drain(&kbc), [0x1e]);
    kbc.tick(pressed_at + 1_499_999_999);
    assert_eq!(status(&kbc) & OUTPUT_FULL, 0);
    kbc.tick(pressed_at + 1_500_000_000);
    assert_eq!(drain(&kbc), [0x1e]);
    kbc.key_at(false, 0x1c, false, pressed_at);
    assert_eq!(drain(&kbc), [0x9e]);

    // While scanning is disabled nothing is reported.
    keyboard_command(&kbc, &[DISABLE_SCANNING]);
    kbc.key(false, 0x23, true);
    kbc.tick(sys::now_ns() + 10_000_000_000);
    assert_eq!(status(&kbc) & OUTPUT_FULL, 0);
    assert_eq!(keyboard_command(&kbc, &[ENABLE_SCANNING]), [ACK]);
    assert_eq!(status(&kbc) & OUTPUT_FULL, 0);
}

#[test]
fn modifiers_do_not_repeat() {
    let (kbc, _irq, _control) = build();
    let pressed_at = 1_000_000_000;
    kbc.key_at(false, 0x12, true, pressed_at); // left shift
    kbc.key_at(false, 0x58, true, pressed_at); // caps lock
    assert_eq!(drain(&kbc), [0x2a, 0x3a]);
    kbc.tick(pressed_at + 5_000_000_000);
    assert_eq!(status(&kbc) & OUTPUT_FULL, 0);
}

#[test]
fn mouse_is_detected_as_intellimouse() {
    let (kbc, irq, _control) = build();

    // psmouse_probe(): the id of a plain PS/2 mouse, then reporting off.
    assert_eq!(mouse_command(&kbc, &[MOUSE_ID]), [ACK, 0x00]);
    assert_eq!(mouse_command(&kbc, &[REPORTING_DISABLE]), [ACK]);

    // The status request answers buttons, resolution and sample rate.
    assert_eq!(mouse_command(&kbc, &[STATUS_REQUEST]), [ACK, 0x00, 0x02, 100]);

    // Synaptics would answer the information request with 0x47 in the
    // second byte.
    let info = mouse_command(
        &kbc,
        &[SET_RESOLUTION, 0x00, SET_RESOLUTION, 0x00, SET_RESOLUTION, 0x00, SET_RESOLUTION, 0x00, STATUS_REQUEST],
    );
    assert_eq!(tail(&info, 4), [ACK, 0x00, 0x00, 100]);

    // The ALPS E6 report passes for a plain mouse as well (0, 0, 100), but
    // the E7 report that follows is not in the ALPS table.
    let e6 = mouse_command(
        &kbc,
        &[SET_RESOLUTION, 0x00, SET_SCALE_1_TO_1, SET_SCALE_1_TO_1, SET_SCALE_1_TO_1, STATUS_REQUEST],
    );
    assert_eq!(tail(&e6, 3), [0x00, 0x00, 100]);
    let e7 = mouse_command(
        &kbc,
        &[SET_RESOLUTION, 0x02, SET_SCALE_2_TO_1, SET_SCALE_2_TO_1, SET_SCALE_2_TO_1, STATUS_REQUEST],
    );
    assert_eq!(tail(&e7, 3), [0x00, 0x02, 100]);
    assert_eq!(mouse_command(&kbc, &[REPORTING_DISABLE]), [ACK], "alps_exit_command_mode()");

    // Genius, Logitech and ThinkingMouse look for other signatures.
    let genius = mouse_command(
        &kbc,
        &[SET_RESOLUTION, 0x03, SET_SCALE_1_TO_1, SET_SCALE_1_TO_1, SET_SCALE_1_TO_1, STATUS_REQUEST],
    );
    assert_eq!(tail(&genius, 3), [0x00, 0x03, 100], "not (0, 0x33, 0x55)");
    let logitech = mouse_command(
        &kbc,
        &[SET_RESOLUTION, 0x00, SET_SCALE_2_TO_1, SET_SCALE_2_TO_1, SET_SCALE_2_TO_1, STATUS_REQUEST],
    );
    assert_eq!(tail(&logitech, 3), [0x00, 0x00, 100], "model 0: not a Logitech");
    assert_eq!(mouse_command(&kbc, &[SET_SCALE_1_TO_1]), [ACK]);
    let thinking = mouse_command(
        &kbc,
        &[
            SET_SAMPLE_RATE, 20, SET_SAMPLE_RATE, 60, SET_SAMPLE_RATE, 40, SET_SAMPLE_RATE, 20, SET_SAMPLE_RATE, 20,
            SET_SAMPLE_RATE, 60, SET_SAMPLE_RATE, 40, SET_SAMPLE_RATE, 20, SET_SAMPLE_RATE, 20, MOUSE_ID,
        ],
    );
    assert_eq!(tail(&thinking, 2), [ACK, 0x00], "not a ThinkingMouse");

    // psmouse_extensions(): reset, then the sample rate knocks. Only the
    // second one turns the mouse into an IntelliMouse.
    assert_eq!(mouse_command(&kbc, &[REPORTING_DISABLE]), [ACK]);
    assert_eq!(mouse_command(&kbc, &[RESET]), [ACK, BAT_PASSED, 0x00]);
    let explorer = mouse_command(
        &kbc,
        &[SET_SAMPLE_RATE, 200, SET_SAMPLE_RATE, 200, SET_SAMPLE_RATE, 80, MOUSE_ID],
    );
    assert_eq!(tail(&explorer, 2), [ACK, 0x00], "not an Explorer");
    let wheel = mouse_command(&kbc, &[SET_SAMPLE_RATE, 200, SET_SAMPLE_RATE, 100, SET_SAMPLE_RATE, 80, MOUSE_ID]);
    assert_eq!(tail(&wheel, 2), [ACK, 0x03], "IntelliMouse: \"Generic Wheel Mouse\"");

    // psmouse_initialize() and psmouse_activate().
    let set_up = mouse_command(
        &kbc,
        &[SET_SAMPLE_RATE, 100, SET_RESOLUTION, 0x03, SET_SCALE_1_TO_1, REPORTING_ENABLE],
    );
    assert_eq!(set_up, [ACK; 6]);
    assert_eq!(mouse_command(&kbc, &[STATUS_REQUEST]), [ACK, 0x00, 0x03, 100]);
    let interrupts = irq_log_len(&irq);
    kbc.tick(0);
    assert_eq!(irq_log_len(&irq), interrupts, "an idle mouse raises no interrupt");
    assert_eq!(mouse_command(&kbc, &[0x5a]), [NAK], "unknown commands are refused");
}

#[test]
fn mouse_reports_movement_buttons_and_wheel() {
    let (kbc, irq, _control) = build();
    connect_mouse(&kbc);
    let interrupts = irq_log_len(&irq);
    assert_eq!(status(&kbc) & OUTPUT_FULL, 0, "an idle mouse sends nothing");

    // Right 3 and up 2 with the left button, one notch upwards: one packet
    // for everything that arrived before the tick.
    kbc.mouse_move(3, -2);
    kbc.mouse_buttons(1);
    kbc.mouse_wheel(1);
    assert_eq!(status(&kbc) & OUTPUT_FULL, 0, "nothing is reported before the tick");
    kbc.tick(0);
    assert_ne!(status(&kbc) & AUXILIARY_DATA, 0);
    assert_eq!(irq.level(MOUSE_IRQ), Some(true));
    assert_eq!(read_data(&kbc), 0x08 | 0x01);
    assert_eq!(levels_since(&irq, interrupts, MOUSE_IRQ), [true, false, true]);
    assert_eq!(read_data(&kbc), 3);
    assert_eq!(read_data(&kbc), 2);
    assert_eq!(read_data(&kbc), 0xff);
    assert_eq!(irq.level(MOUSE_IRQ), Some(false));
    assert_eq!(status(&kbc) & OUTPUT_FULL, 0);

    // Down 1, right button, one notch downwards.
    kbc.mouse_move(0, 1);
    kbc.mouse_buttons(2);
    kbc.mouse_wheel(-1);
    kbc.tick(0);
    assert_eq!(drain(&kbc), [0x08 | 0x20 | 0x02, 0, 0xff, 0x01]);

    // Left 5: negative counts are sign extended in the byte.
    kbc.mouse_buttons(0);
    kbc.mouse_move(-5, 0);
    kbc.tick(0);
    assert_eq!(drain(&kbc), [0x08 | 0x10, 0xfb, 0, 0]);

    // Two wheel notches become two packets.
    kbc.mouse_wheel(2);
    kbc.tick(0);
    assert_eq!(drain(&kbc), [0x08, 0, 0, 0xff, 0x08, 0, 0, 0xff]);

    // Large movements are split over several packets.
    kbc.mouse_move(600, 0);
    kbc.tick(0);
    assert_eq!(drain(&kbc), [0x08, 255, 0, 0, 0x08, 255, 0, 0, 0x08, 90, 0, 0]);

    // A button press without movement is a packet on its own.
    kbc.mouse_buttons(4);
    kbc.tick(0);
    assert_eq!(drain(&kbc), [0x08 | 0x04, 0, 0, 0]);
    kbc.mouse_buttons(0);
    kbc.tick(0);
    assert_eq!(drain(&kbc), [0x08, 0, 0, 0], "and so is the release");

    // In stream mode movement is reported at once; a poll then finds nothing.
    kbc.mouse_move(1, 0);
    kbc.tick(0);
    assert_eq!(drain(&kbc), [0x08, 1, 0, 0]);
    assert_eq!(mouse_command(&kbc, &[POLL]), [ACK, 0x08, 0, 0, 0]);

    // Resolution and sample rate only matter to the guest; 2:1 scaling does.
    assert_eq!(mouse_command(&kbc, &[SET_SCALE_2_TO_1]), [ACK]);
    kbc.mouse_move(4, 0);
    kbc.tick(0);
    assert_eq!(drain(&kbc), [0x08, 6, 0, 0]);
    assert_eq!(mouse_command(&kbc, &[SET_SCALE_1_TO_1]), [ACK]);
}

#[test]
fn mouse_only_reports_when_enabled_and_polled() {
    let (kbc, irq, _control) = build();
    // After reset the mouse is in stream mode but does not report.
    assert_eq!(mouse_command(&kbc, &[RESET]), [ACK, BAT_PASSED, 0x00]);
    kbc.mouse_move(4, 0);
    kbc.tick(0);
    assert_eq!(status(&kbc) & OUTPUT_FULL, 0);

    // In remote mode it answers polls with the movement since the last one.
    assert_eq!(mouse_command(&kbc, &[REPORTING_ENABLE, REMOTE_MODE]), [ACK, ACK]);
    kbc.mouse_move(4, 0);
    kbc.tick(0);
    assert_eq!(status(&kbc) & OUTPUT_FULL, 0, "remote mode waits for a poll");
    assert_eq!(mouse_command(&kbc, &[POLL]), [ACK, 0x08, 4, 0, 0]);
    assert_eq!(mouse_command(&kbc, &[POLL]), [ACK, 0x08, 0, 0, 0]);
    assert_eq!(mouse_command(&kbc, &[RESEND]), [0x08, 0, 0, 0], "RESEND repeats the last packet");

    // Reporting off stops the stream: no byte, no interrupt.
    assert_eq!(mouse_command(&kbc, &[STREAM_MODE, REPORTING_DISABLE]), [ACK, ACK]);
    let interrupts = irq.0.lock().unwrap().len();
    kbc.mouse_move(4, 0);
    kbc.tick(0);
    assert_eq!(status(&kbc) & OUTPUT_FULL, 0);
    assert_eq!(irq.0.lock().unwrap().len(), interrupts);

    // A disabled auxiliary port holds the bytes back, an enabled one passes them.
    assert_eq!(mouse_command(&kbc, &[REPORTING_ENABLE]), [ACK]);
    out(&kbc, STATUS_PORT, DISABLE_MOUSE);
    kbc.mouse_move(4, 0);
    kbc.tick(0);
    assert_eq!(status(&kbc) & OUTPUT_FULL, 0);
    out(&kbc, STATUS_PORT, ENABLE_MOUSE);
    assert_eq!(drain(&kbc), [0x08, 4, 0, 0]);
}

#[test]
fn output_port_resets_the_machine_and_switches_a20() {
    let (kbc, _irq, control) = build();
    assert!(kbc.a20_is_enabled());
    out(&kbc, STATUS_PORT, A20_OFF);
    assert!(!kbc.a20_is_enabled());
    assert_eq!(controller_command(&kbc, READ_OUTPUT_PORT, &[], 1), [0x3d]);
    out(&kbc, STATUS_PORT, A20_ON);
    assert_eq!(controller_command(&kbc, READ_OUTPUT_PORT, &[], 1), [0x3f]);

    assert_eq!(controller_command(&kbc, TEST_CONTROLLER, &[], 1), [0x55]);
    assert_eq!(controller_command(&kbc, TEST_KEYBOARD, &[], 1), [0x00]);
    assert_eq!(controller_command(&kbc, TEST_MOUSE, &[], 1), [0x00]);
    assert_eq!(controller_command(&kbc, DIAGNOSTIC_PULSE, &[], 1), [ECHO]);
    assert_ne!(status(&kbc) & LAST_WRITE_WAS_COMMAND, 0);
    assert!(control.requests().is_empty());

    // Writing the output port without the reset bit holds the machine in
    // reset; pulsing the reset line restarts it (the reboot=k path).
    controller_command(&kbc, WRITE_OUTPUT_PORT, &[0x02], 0);
    assert_eq!(control.requests(), ["reset"]);
    out(&kbc, STATUS_PORT, 0xfe);
    assert_eq!(control.requests(), ["reset", "reset"]);
    out(&kbc, STATUS_PORT, 0xfd);
    out(&kbc, STATUS_PORT, 0xfb);
    assert_eq!(control.requests(), ["reset", "reset"], "other lines may be pulsed");
    controller_command(&kbc, WRITE_OUTPUT_PORT, &[0x03], 0);
    assert_eq!(control.requests(), ["reset", "reset"]);
    assert!(kbc.a20_is_enabled());
}

#[test]
fn disabled_ports_pass_no_data() {
    let (kbc, irq, _control) = build();

    out(&kbc, STATUS_PORT, DISABLE_KEYBOARD);
    let control = controller_command(&kbc, READ_CONTROL, &[], 1)[0];
    assert_ne!(control & KEYBOARD_DISABLED, 0);
    kbc.key(false, 0x1c, true);
    kbc.sequence(&[0xe0, 0x1f]);
    kbc.tick(0);
    assert_eq!(status(&kbc) & OUTPUT_FULL, 0);
    assert_eq!(irq.levels(KEYBOARD_IRQ), []);

    out(&kbc, STATUS_PORT, ENABLE_KEYBOARD);
    assert_eq!(status(&kbc) & OUTPUT_FULL, 0, "nothing was kept from the disabled port");
    kbc.key(false, 0x1c, true);
    assert_eq!(read_data(&kbc), 0x1e);
    assert_eq!(irq.level(KEYBOARD_IRQ), Some(false));
}

#[test]
fn write_buffer_commands_reach_the_guest_as_device_data() {
    let (kbc, irq, _control) = build();
    // 0xd2: a byte "from the keyboard" into the output register, untranslated.
    controller_command(&kbc, WRITE_KEYBOARD_BUFFER, &[0x1e], 0);
    assert_eq!(status(&kbc) & (OUTPUT_FULL | AUXILIARY_DATA), OUTPUT_FULL);
    assert_eq!(irq.level(KEYBOARD_IRQ), Some(true));
    assert_eq!(read_data(&kbc), 0x1e);
    assert_eq!(irq.level(KEYBOARD_IRQ), Some(false));

    // 0xd3: a byte "from the mouse", with the auxiliary status bit.
    controller_command(&kbc, WRITE_MOUSE_BUFFER, &[0xfa], 0);
    assert_eq!(status(&kbc) & (OUTPUT_FULL | AUXILIARY_DATA), OUTPUT_FULL | AUXILIARY_DATA);
    assert_eq!(irq.level(MOUSE_IRQ), Some(true));
    assert_eq!(read_data(&kbc), 0xfa);

    // Keyboard data is served before mouse data, and each keeps its own line.
    controller_command(&kbc, WRITE_KEYBOARD_BUFFER, &[0x1e], 0);
    controller_command(&kbc, WRITE_MOUSE_BUFFER, &[0x08], 0);
    assert_eq!(read_data(&kbc), 0x1e);
    assert_eq!(irq.level(KEYBOARD_IRQ), Some(false));
    assert_eq!(irq.level(MOUSE_IRQ), Some(true));
    assert_eq!(read_data(&kbc), 0x08);
    assert_eq!(irq.level(MOUSE_IRQ), Some(false));
}
