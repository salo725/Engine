# Engine

Engine is a virtual machine monitor for Linux, written from scratch in Rust with no
external crates. It boots Android-x86 system images (or another Linux live image) and
shows them in a window.

Everything is its own implementation: the Linux boot protocol loader, the KVM back end
that drives the virtualisation extensions of the processor, the PCI bus with a virtio
disk and a virtio graphics adapter, the firmware tables the kernel parses (ACPI, SMBIOS),
the serial port, the real-time clock, the power management registers, the PS/2 keyboard
and mouse controller, and the X11 client that speaks the display protocol over the
socket — no Xlib, no virtio framework, no kernel modules of the host.

## Requirements

- Linux on x86-64, with `/dev/kvm` (the virtualisation interface of the kernel).
  Without it the engine says so and stops.
- An X display server for the window (`DISPLAY` names it). Without one the run goes on
  without a window, headless.

## Build

```
cargo build --release
```

The binary is `target/release/engine`. It needs no installation; the repository also
builds it on every push (GitHub Actions: build, tests, and a job that boots the
Android-x86 image).

## Run

```
engine run android-x86_64-9.0-r2.iso
```

That boots the image as its own boot menu boots it: the kernel with its ramdisk, then
the image's start-up. The window opens as large as the guest's display, fitted to the
screen, and shows what the guest draws. Options:

| Option | Meaning |
| --- | --- |
| `--memory <MiB>` | Guest memory (default 2048). |
| `--append <text>` | Added to the kernel command line. |
| `--serial-log <file>` | Where the guest's serial output is written at the end. |
| `--timeout <seconds>` | The run ends when this much time has passed (exit code 124). |
| `--until <text>` | The run ends with success once the serial output contains this text. |
| `--screenshot <file>` | Where a picture of the display is written at the end. |
| `--keep-awake <seconds>` | Press a harmless key every so often, so a guest that blanks its screen and sleeps without user input stays awake. |
| `--headless` | No window; nothing is shown and no input is taken. |

Example — boot with the serial output kept, a screenshot after five minutes:

```
engine run android-x86_64-9.0-r2.iso --serial-log serial.txt --timeout 300 --screenshot screen.png
```

### The window

The guest's display is redrawn whenever the guest draws something new, at most 60 times
a second. The keyboard and the mouse of the host go to the guest; the keys arrive as the
scan codes of a PS/2 keyboard, the mouse as the packets of a PS/2 mouse.

- **Ctrl+Alt+G** — take the pointer and the keyboard (the pointer cannot leave the
  window, the cursor hides, and the guest sees every movement). The first click into
  the window takes the grab as well. The same keys give them back.
- **Ctrl+Alt+F** — full screen and back (the window manager decides).
- **Ctrl+Alt+S** — write a screenshot to `engine-YYYYMMDD-HHMMSS.png` in the working
  directory.
- **Ctrl+Alt+Q** — end the run.
- **Closing the window** — presses the guest's power button, so Android shuts itself
  down. Close it a second time to end the run at once.

Without a grab the pointer moves the guest's mouse by the distance it moved in the
window; the wheel and the three buttons always work.

### Android images and their modules

The Android-x86 live image keeps its graphics, keyboard and mouse drivers as modules on
the image itself. The engine's CI boots it with these on the kernel command line:

```
--append 'EXTMOD="virtio-gpu atkbd psmouse"'
```

which makes the image's start-up load exactly those three modules. With them the guest
draws through the engine's virtio-gpu device and takes input through the engine's PS/2
controller.

## Inspect

```
engine inspect android-x86_64-9.0-r2.iso
```

Lists what the boot loader will find in an image: the volume, the files, and whether
the pieces the Android image boots from are there. No virtual machine is started.

## Tests

```
cargo test
```

The unit tests cover the boot protocol, the PCI bus, both virtio devices, the firmware
tables, the PS/2 controller (byte-for-byte replays of what the Linux 4.19 drivers ask),
the X11 client (against a running display server; they end at once without one) and the
window input translation.

## Layout

```
src/boot.rs       Linux boot protocol (bzImage, ramdisk, command line, start state)
src/cpu/          the KVM back end
src/machine.rs    the machine: RAM, devices, the run loop
src/bus.rs        port and memory-mapped I/O, interrupt lines
src/devices/      PCI, virtio-blk, virtio-gpu, serial, RTC, ACPI PM, PS/2, reset ports
src/firmware/     ACPI and SMBIOS tables
src/virtio/       the virtio 1.0 transport (rings, features, interrupts)
src/display.rs    the display buffer and the PNG encoder
src/x11/          the X11 wire-protocol client
src/window.rs     the window thread: pictures in, keyboard and mouse out
src/iso9660.rs    the ISO9660 reader
src/main.rs       the command line
```

The interpreter back end (for machines without `/dev/kvm`) is not written yet; the
kernel's own `/dev/kvm` is the only processor back end.
