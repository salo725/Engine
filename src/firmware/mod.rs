//! The tables a PC firmware leaves in guest memory before it starts the boot
//! loader: the ACPI tables and the SMBIOS structures.
//!
//! The machine has no firmware code of its own, so this module builds the
//! tables from the configuration of the virtual machine (processors, memory,
//! MMIO window) and the constants of the devices.

pub mod acpi;
pub mod aml;
