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
mod virtio;
mod sys;

use std::path::Path;
use std::process::ExitCode;

use devices::blk::DiskImage;
use iso9660::Iso;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        None => {
            println!("engine {} ({})", env!("CARGO_PKG_VERSION"), env!("ENGINE_GIT"));
            ExitCode::SUCCESS
        }
        Some("inspect") if args.len() == 2 => inspect(Path::new(&args[1])),
        _ => {
            eprintln!("usage: engine inspect <image.iso>");
            ExitCode::from(2)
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
