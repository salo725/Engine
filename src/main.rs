//! Engine: a virtual machine monitor written from scratch in Rust.
//!
//! It boots an Android-x86 system image (or another Linux image) in a
//! virtual machine and shows its screen in a window, on Linux, using either
//! the hardware virtualisation extensions of the CPU (`/dev/kvm`) or the
//! interpreter written in this crate when those are not available.

mod boot;
mod bus;
mod cpu;
mod devices;
mod display;
mod firmware;
mod iso9660;
#[cfg(target_arch = "x86_64")]
mod machine;
mod virtio;
mod sys;
#[cfg(target_arch = "x86_64")]
mod window;
mod x11;

use std::path::Path;
use std::process::ExitCode;
use std::time::Duration;

use devices::blk::DiskImage;
use iso9660::Iso;

#[cfg(target_arch = "x86_64")]
use machine::{Config, Limits, Machine, Outcome, SerialLog};

const USAGE: &str = "usage: engine inspect <image.iso>\n       engine run <image.iso> [--memory <MiB>] [--append <text>] [--serial-log <file>] [--timeout <seconds>] [--until <text>] [--screenshot <file>] [--keep-awake <seconds>] [--headless]";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        None => {
            println!("engine {} ({})", env!("CARGO_PKG_VERSION"), env!("ENGINE_GIT"));
            ExitCode::SUCCESS
        }
        Some("inspect") if args.len() == 2 => inspect(Path::new(&args[1])),
        #[cfg(target_arch = "x86_64")]
        Some("run") if args.len() >= 2 => run(&args[1..]),
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

/// What `engine run` was asked to do.
#[cfg(target_arch = "x86_64")]
#[derive(Debug)]
struct RunOptions {
    /// The image, booted as the live system boots it.
    image: String,
    config: Config,
    /// Text added to the kernel command line.
    append: String,
    /// Where the serial output is written at the end of the run.
    serial_log: Option<String>,
    /// How long the guest may run.
    timeout: Option<Duration>,
    /// The run ends with success once the serial output contains this text.
    until: Option<String>,
    /// Where a picture of the display is written at the end of the run.
    screenshot: Option<String>,
    /// No window: the run shows nothing and takes no input.
    headless: bool,
    /// Press a harmless key every this often, so a guest that blanks its
    /// screen and sleeps without user input stays awake.
    keep_awake: Option<Duration>,
}

#[cfg(target_arch = "x86_64")]
fn parse_run(args: &[String]) -> Result<RunOptions, String> {
    let mut options = RunOptions {
        image: args[0].clone(),
        config: Config::default(),
        append: String::new(),
        serial_log: None,
        timeout: None,
        until: None,
        screenshot: None,
        headless: false,
        keep_awake: None,
    };
    let mut i = 1;
    while i < args.len() {
        let name = args[i].as_str();
        if name == "--headless" {
            options.headless = true;
            i += 1;
            continue;
        }
        let Some(value) = args.get(i + 1).filter(|v| !v.starts_with("--")) else {
            return Err(format!("{name} needs a value"));
        };
        match name {
            "--memory" => {
                let mib: u64 = value.parse().map_err(|_| format!("{name} needs a number of MiB, not {value}"))?;
                options.config.memory_mib = mib;
            }
            "--append" => options.append = value.clone(),
            "--serial-log" => options.serial_log = Some(value.clone()),
            "--timeout" => {
                let seconds: u64 = value.parse().map_err(|_| format!("{name} needs a number of seconds, not {value}"))?;
                options.timeout = Some(Duration::from_secs(seconds));
            }
            "--until" => options.until = Some(value.clone()),
            "--screenshot" => options.screenshot = Some(value.clone()),
            "--keep-awake" => {
                let seconds: u64 = value.parse().map_err(|_| format!("{name} needs a number of seconds, not {value}"))?;
                options.keep_awake = Some(Duration::from_secs(seconds));
            }
            other => return Err(format!("unknown option {other}")),
        }
        i += 2;
    }
    Ok(options)
}

/// Boots an image in a virtual machine without a window and runs it until it
/// ends by itself or a limit is reached.
#[cfg(target_arch = "x86_64")]
fn run(args: &[String]) -> ExitCode {
    let options = match parse_run(args) {
        Ok(options) => options,
        Err(err) => {
            eprintln!("engine: {err}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let path = Path::new(&options.image);
    let disk = match DiskImage::open(path, false) {
        Ok(disk) => disk,
        Err(err) => {
            eprintln!("engine: {}: {err}", path.display());
            return ExitCode::FAILURE;
        }
    };
    let Some(iso) = Iso::new(disk.data()) else {
        eprintln!("engine: {}: not an ISO9660 image", path.display());
        return ExitCode::FAILURE;
    };
    let file = |name: &str| match iso.lookup(name).and_then(|entry| iso.read(&entry)) {
        Some(data) => Ok(data.into_owned()),
        None => Err(format!("the image has no {name} to boot")),
    };
    let kernel = match file("/kernel") {
        Ok(data) => data,
        Err(err) => {
            eprintln!("engine: {}: {err}", path.display());
            return ExitCode::FAILURE;
        }
    };
    let initrd = file("/initrd.img").unwrap_or_default();

    // The command line of the image's own boot menu ("Live CD"), with the
    // kernel messages on the serial port instead of the `quiet` of the menu.
    let mut cmdline = String::from("root=/dev/ram0 SRC= DATA= console=ttyS0");
    if !options.append.is_empty() {
        cmdline.push(' ');
        cmdline.push_str(&options.append);
    }
    let serial_log = std::sync::Arc::new(SerialLog::new(options.until.as_deref(), true));
    let disk = std::sync::Arc::new(disk);
    let mut machine = match Machine::new(options.config, disk, std::sync::Arc::clone(&serial_log)) {
        Ok(machine) => machine,
        Err(err) => {
            eprintln!("engine: {err}");
            if matches!(err, machine::MachineError::NoKvm(_)) {
                eprintln!("engine: this build runs guests on the virtualisation interface of the kernel (/dev/kvm)");
            }
            return ExitCode::FAILURE;
        }
    };
    if let Err(err) = machine.start(&kernel, &initrd, &cmdline) {
        eprintln!("engine: {err}");
        return ExitCode::FAILURE;
    }
    let areas = machine.ram.iter().map(|&(start, len)| format!("{start:#x}+{len:#x}")).collect::<Vec<_>>().join(", ");
    eprintln!("engine: {} ({} MiB in {} area(s): {areas})", options.image, options.config.memory_mib, machine.ram.len());
    eprintln!("engine: kernel command line: {cmdline}");

    // The window, unless the run was asked to show nothing. It ends the run
    // through the quit closure; without a display server the run simply goes
    // on without a window.
    let mut window = None;
    if !options.headless {
        let quit = {
            let control = machine.control();
            let wake = std::sync::Arc::clone(&machine.wake);
            move || {
                control.quit();
                wake.poke();
            }
        };
        window = match window::WindowThread::start(
            "Engine",
            std::sync::Arc::clone(&machine.display),
            std::sync::Arc::clone(&machine.devices.kbc) as std::sync::Arc<dyn window::GuestInput>,
            std::sync::Arc::clone(&machine.devices.pm),
            std::sync::Arc::new(quit),
        ) {
            Ok(window) => window,
            Err(err) => {
                eprintln!("engine: the window cannot be started: {err}");
                return ExitCode::FAILURE;
            }
        };
    }

    let limits = Limits { timeout: options.timeout };
    // A keep-awake thread: Android blanks the screen and suspends the machine
    // after a few minutes without user input, which ends a headless run long
    // before anything can be seen. A harmless key press every so often counts
    // as user activity; left shift is sent because no launcher reacts to it.
    let mut keep_awake = None;
    if let Some(every) = options.keep_awake {
        let kbc = std::sync::Arc::clone(&machine.devices.kbc);
        let wake = std::sync::Arc::clone(&machine.wake);
        keep_awake = Some(std::thread::Builder::new()
            .name("keep-awake".into())
            .spawn(move || {
                let mut pressed = false;
                loop {
                    std::thread::sleep(every);
                    // The left shift key: scan set 2 code 0x12.
                    kbc.key(false, 0x12, pressed);
                    wake.poke();
                    pressed = !pressed;
                }
            })
            .ok());
    }
    let outcome = loop {
        let outcome = machine.run(&limits);
        match outcome {
            // A suspended guest wakes on its power button, which the window
            // presses when it is closed.
            Outcome::Suspended if window.is_some() => {
                eprintln!("engine: the guest went to sleep; its power button wakes it (close the window again)");
                continue;
            }
            outcome => break outcome,
        }
    };
    if let Some(thread) = keep_awake.take() {
        // The thread sleeps; the process ends when the main one does.
        drop(thread);
    }
    if let Some(mut window) = window.take() {
        window.join();
    }
    let text = serial_log.text();
    if let Some(path) = &options.serial_log {
        if let Err(err) = std::fs::write(path, &text) {
            eprintln!("engine: {}: {err}", path);
        }
    }
    if let Some(path) = &options.screenshot {
        match std::fs::write(path, machine.display.picture().encode_png()) {
            Ok(()) => {}
            Err(err) => eprintln!("engine: {}: {err}", path),
        }
    }
    let unanswered = machine.devices.unmapped_accesses();
    if !unanswered.is_empty() {
        eprintln!("engine: accesses no device answered:");
        for line in unanswered.iter().take(12) {
            eprintln!("engine:   {line}");
        }
        if unanswered.len() > 12 {
            eprintln!("engine:   and {} more", unanswered.len() - 12);
        }
    }
    match outcome {
        Outcome::PoweredOff => {
            eprintln!("engine: the guest switched itself off");
            ExitCode::SUCCESS
        }
        Outcome::Reached => {
            eprintln!("engine: the serial output reached the stop text");
            ExitCode::SUCCESS
        }
        Outcome::Suspended => {
            eprintln!("engine: the guest went to sleep");
            ExitCode::SUCCESS
        }
        Outcome::Quit => {
            eprintln!("engine: the window was closed");
            ExitCode::SUCCESS
        }
        Outcome::Reset => {
            eprintln!("engine: the guest asked for a restart");
            ExitCode::FAILURE
        }
        Outcome::TimedOut => {
            eprintln!("engine: the time limit passed");
            ExitCode::from(124)
        }
        Outcome::Failed(text) => {
            eprintln!("engine: {text}");
            ExitCode::FAILURE
        }
    }
}

/// Lists what the boot loader will find in an image. It checks that the image
/// is an ISO9660 volume and that the files the Android image boots from are
/// there, without starting a virtual machine.
fn inspect(path: &Path) -> ExitCode {
    let disk = match DiskImage::open(path, false) {
        Ok(disk) => disk,
        Err(err) => {
            eprintln!("engine: {}: {err}", path.display());
            return ExitCode::FAILURE;
        }
    };
    println!("image: {}", path.display());
    println!("size:  {} bytes, {} blocks of 512", disk.len(), disk.capacity_sectors());
    let Some(iso) = Iso::new(disk.data()) else {
        eprintln!("engine: {}: not an ISO9660 image", path.display());
        return ExitCode::FAILURE;
    };
    for entry in iso.read_dir(iso.root()).into_iter().flatten() {
        if entry.is_dir {
            println!("dir  {}", entry.name_str());
            for child in iso.read_dir(&entry).into_iter().flatten().take(16) {
                let slash = if child.is_dir { "/" } else { "" };
                println!("       {}{} ({} bytes)", child.name_str(), slash, child.size());
            }
        } else {
            println!("file {} ({} bytes)", entry.name_str(), entry.size());
        }
    }
    for name in ["/kernel", "/initrd.img", "/ramdisk.img", "/system.sfs"] {
        match iso.lookup(name) {
            Some(found) => println!("boot  {name}: {} bytes in {} extent(s)", found.size(), found.extents.len()),
            None => println!("boot  {name}: not found"),
        }
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(text: &str) -> Vec<String> {
        text.split_whitespace().map(str::to_owned).collect()
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn run_options_are_read_from_the_command_line() {
        let line = r#"android.iso --memory 4096 --append debug --serial-log serial.txt --timeout 90 --until login: --screenshot screen.png --keep-awake 60 --headless"#;
        let options = parse_run(&words(line)).unwrap();
        assert_eq!(options.image, "android.iso");
        assert_eq!(options.config.memory_mib, 4096);
        assert_eq!(options.append, "debug");
        assert_eq!(options.serial_log.as_deref(), Some("serial.txt"));
        assert_eq!(options.timeout, Some(Duration::from_secs(90)));
        assert_eq!(options.until.as_deref(), Some("login:"));
        assert_eq!(options.screenshot.as_deref(), Some("screen.png"));
        assert_eq!(options.keep_awake, Some(Duration::from_secs(60)));
        assert!(options.headless);
        let plain = parse_run(&words("android.iso")).unwrap();
        assert_eq!(plain.config.memory_mib, Config::default().memory_mib);
        assert!(plain.timeout.is_none());
        assert!(!plain.headless);
        // The only option without a value sits anywhere in the line.
        let headless_first = parse_run(&words("android.iso --headless --timeout 5")).unwrap();
        assert!(headless_first.headless);
        assert_eq!(headless_first.timeout, Some(Duration::from_secs(5)));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn run_refuses_what_it_does_not_understand() {
        assert_eq!(parse_run(&words("android.iso --memory")).unwrap_err(), "--memory needs a value");
        assert_eq!(parse_run(&words("android.iso --until --timeout 5")).unwrap_err(), "--until needs a value");
        assert_eq!(parse_run(&words("android.iso --memory many")).unwrap_err(), "--memory needs a number of MiB, not many");
        assert!(parse_run(&words("android.iso --timeout later")).unwrap_err().starts_with("--timeout needs a number of seconds"));
        assert!(parse_run(&words("android.iso --keep-awake often")).unwrap_err().starts_with("--keep-awake needs a number of seconds"));
        assert_eq!(parse_run(&words("android.iso --colour red")).unwrap_err(), "unknown option --colour");
    }
}
