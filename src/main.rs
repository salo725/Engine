//! Engine: a virtual machine monitor written from scratch in Rust.
//!
//! It boots an Android-x86 system image (or another Linux image) in a
//! virtual machine and shows its screen in a window, on Linux, using either
//! the hardware virtualisation extensions of the CPU (`/dev/kvm`) or the
//! interpreter written in this crate when those are not available.

mod bus;
mod cpu;
mod devices;
mod virtio;
mod sys;

fn main() {
    println!("engine {} ({})", env!("CARGO_PKG_VERSION"), env!("ENGINE_GIT"));
}
