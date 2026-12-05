//! A byte-level writer for AML, the language the ACPI tables `DSDT` and `SSDT`
//! are written in.
//!
//! The machine description is assembled directly in the binary encoding of the
//! ACPI specification (section 20.2) instead of being compiled from ASL source:
//! the crate may not depend on external tools and there is no ASL compiler in
//! the sandbox. Only the encodings the machine needs are implemented: integers,
//! names, packages, buffers, the `Scope` and `Device` terms and the resource
//! descriptors of a PCI root bridge. The byte layout of every encoding follows
//! the builder of QEMU (`hw/acpi/aml-build.c`), which the Linux interpreter is
//! known to load, and `drivers/acpi/acpica` of Linux 4.19 was read for each
//! value that the interpreter validates.

/// Appends the shortest encoding of an integer constant: `Zero`, `One`,
/// `ByteConst`, `WordConst`, `DWordConst` or `QWordConst`.
pub fn push_integer(out: &mut Vec<u8>, value: u64) {
    match value {
        0 => out.push(0x00),
        1 => out.push(0x01),
        0x2..=0xff => {
            out.push(0x0a);
            out.push(value as u8);
        }
        0x100..=0xffff => {
            out.push(0x0b);
            out.extend_from_slice(&(value as u16).to_le_bytes());
        }
        0x1_0000..=0xffff_ffff => {
            out.push(0x0c);
            out.extend_from_slice(&(value as u32).to_le_bytes());
        }
        _ => {
            out.push(0x0e);
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
}

/// Appends a `PkgLength` for `data_len` bytes. The field counts itself (but
/// not the opcode before it): one byte for up to 62 bytes of data, then the
/// two most significant bits of the first byte say how many more bytes follow.
pub fn push_pkg_length(out: &mut Vec<u8>, data_len: usize) {
    let n = if data_len + 1 <= 0x3f {
        1
    } else if data_len + 2 <= 0xfff {
        2
    } else if data_len + 3 <= 0xf_ffff {
        3
    } else {
        4
    };
    let value = data_len + n;
    match n {
        1 => out.push(value as u8),
        2 => {
            out.push(0x40 | (value & 0xf) as u8);
            out.push((value >> 4) as u8);
        }
        3 => {
            out.push(0x80 | (value & 0xf) as u8);
            out.push(((value >> 4) & 0xff) as u8);
            out.push((value >> 12) as u8);
        }
        _ => {
            out.push(0xc0 | (value & 0xf) as u8);
            out.push(((value >> 4) & 0xff) as u8);
            out.push(((value >> 12) & 0xff) as u8);
            out.push((value >> 20) as u8);
        }
    }
}

/// Appends a name segment: up to four characters, padded with `_`.
pub fn push_name_seg(out: &mut Vec<u8>, name: &str) {
    let b = name.as_bytes();
    assert!(
        !b.is_empty() && b.len() <= 4,
        "a name segment has 1 to 4 characters: {name}"
    );
    let mut seg = [b'_'; 4];
    seg[..b.len()].copy_from_slice(b);
    out.extend_from_slice(&seg);
}

/// Appends a name string: an optional root prefix `\` and one name segment.
pub fn push_name_string(out: &mut Vec<u8>, name: &str) {
    if let Some(rest) = name.strip_prefix('\\') {
        out.push(0x5c);
        push_name_seg(out, rest);
    } else {
        push_name_seg(out, name);
    }
}

/// Appends an EISA ID such as `PNP0A03` as an integer constant. The value is
/// the compressed ID (letters in bits 31:16, hex digits in bits 15:0) stored
/// with its most significant byte first; the interpreter swaps it back
/// (`acpi_ex_eisa_id_to_string`).
pub fn push_eisa_id(out: &mut Vec<u8>, id: &str) {
    let b = id.as_bytes();
    assert_eq!(b.len(), 7, "an EISA ID has 7 characters: {id}");
    let hex = |c: u8| (c as char).to_digit(16).expect("EISA ID digits are hexadecimal") as u32;
    let value = ((b[0] - b'@') as u32) << 26
        | ((b[1] - b'@') as u32) << 21
        | ((b[2] - b'@') as u32) << 16
        | hex(b[3]) << 12
        | hex(b[4]) << 8
        | hex(b[5]) << 4
        | hex(b[6]);
    out.push(0x0c);
    out.extend_from_slice(&value.to_be_bytes());
}

/// Appends `Name (name, object)`.
pub fn push_name(out: &mut Vec<u8>, name: &str, object: &[u8]) {
    out.push(0x08);
    push_name_string(out, name);
    out.extend_from_slice(object);
}

/// Appends `Name (name, integer)`.
pub fn push_name_integer(out: &mut Vec<u8>, name: &str, value: u64) {
    let mut object = Vec::new();
    push_integer(&mut object, value);
    push_name(out, name, &object);
}

/// Appends a term with a name and a body: `Scope (name) { body }`.
pub fn push_scope(out: &mut Vec<u8>, name: &str, body: impl FnOnce(&mut Vec<u8>)) {
    push_term(out, &[0x10], name, body);
}

/// Appends `Device (name) { body }`.
pub fn push_device(out: &mut Vec<u8>, name: &str, body: impl FnOnce(&mut Vec<u8>)) {
    push_term(out, &[0x5b, 0x82], name, body);
}

fn push_term(
    out: &mut Vec<u8>,
    opcode: &[u8],
    name: &str,
    body: impl FnOnce(&mut Vec<u8>),
) {
    let mut inner = Vec::new();
    push_name_string(&mut inner, name);
    body(&mut inner);
    out.extend_from_slice(opcode);
    push_pkg_length(out, inner.len());
    out.extend_from_slice(&inner);
}

/// Returns `Package () { elements }`.
pub fn package(elements: &[Vec<u8>]) -> Vec<u8> {
    assert!(elements.len() <= 0xfe, "more than 254 elements need VarPackage");
    let mut out = vec![0x12];
    let data_len = 1 + elements.iter().map(Vec::len).sum::<usize>();
    push_pkg_length(&mut out, data_len);
    out.push(elements.len() as u8);
    for element in elements {
        out.extend_from_slice(element);
    }
    out
}

/// Returns `Buffer () { data }`.
pub fn buffer(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x11];
    let mut size = Vec::new();
    push_integer(&mut size, data.len() as u64);
    push_pkg_length(&mut out, size.len() + data.len());
    out.extend_from_slice(&size);
    out.extend_from_slice(data);
    out
}

// Address space resource types.
pub const RESOURCE_MEMORY: u8 = 0x00;
pub const RESOURCE_IO: u8 = 0x01;
pub const RESOURCE_BUS_NUMBER: u8 = 0x02;

// Flags common to the address space descriptors.
pub const MIN_FIXED: u8 = 1 << 2;
pub const MAX_FIXED: u8 = 1 << 3;

// Type-specific flags of a memory descriptor.
pub const READ_WRITE: u8 = 1;
pub const NON_CACHEABLE: u8 = 0;

// Type-specific flags of an I/O descriptor: every range, no translation.
pub const ENTIRE_RANGE: u8 = 0x03;

fn push_address(
    out: &mut Vec<u8>,
    tag: u8,
    item_len: usize,
    resource_type: u8,
    flags: u8,
    specific: u8,
    fields: [u64; 5],
) {
    let body_len = 3 + item_len * fields.len();
    out.extend_from_slice(&[tag, body_len as u8, (body_len >> 8) as u8]);
    out.extend_from_slice(&[resource_type, flags, specific]);
    for f in fields {
        for i in 0..item_len {
            out.push((f >> (8 * i)) as u8);
        }
    }
}

macro_rules! address_descriptor {
    ($name:ident, $tag:expr, $item:literal, $t:ty) => {
        /// Appends an address space resource descriptor (16- or 32-bit fields).
        pub fn $name(out: &mut Vec<u8>, resource_type: u8, flags: u8, specific: u8, granularity: $t, min: $t, max: $t, translation: $t, length: $t) {
            push_address(
                out,
                $tag,
                $item,
                resource_type,
                flags,
                specific,
                [
                    granularity as u64,
                    min as u64,
                    max as u64,
                    translation as u64,
                    length as u64,
                ],
            );
        }
    };
}

address_descriptor!(push_word_address, 0x88, 2, u16);
address_descriptor!(push_dword_address, 0x87, 4, u32);

/// Appends an I/O port descriptor: a fixed range of 16-bit port numbers. The
/// descriptor is 8 bytes; the tag carries its length in its low three bits,
/// and alignment and length are single bytes.
pub fn push_io_port(out: &mut Vec<u8>, min: u16, max: u16, alignment: u8, length: u8) {
    out.extend_from_slice(&[0x47, 0x01]); // 7 bytes follow, 16-bit decoding
    out.extend_from_slice(&min.to_le_bytes());
    out.extend_from_slice(&max.to_le_bytes());
    out.extend_from_slice(&[alignment, length]);
}

/// Appends the end tag that closes a resource template.
pub fn push_end_tag(out: &mut Vec<u8>) {
    out.extend_from_slice(&[0x79, 0x00]);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reads back a `PkgLength` the way the interpreter does.
    fn pkg_length(bytes: &[u8]) -> (usize, usize) {
        let lead = bytes[0];
        let extra = ((lead >> 6) & 3) as usize;
        let mut value = (lead & 0x3f) as usize;
        for i in 0..extra {
            value |= (bytes[1 + i] as usize) << (4 + 8 * i);
        }
        (value, 1 + extra)
    }

    #[test]
    fn package_length_round_trips_over_all_boundaries() {
        for data_len in [0usize, 1, 12, 61, 62, 63, 4092, 4093, 4094, 1_048_572, 1_048_573, 4_000_000] {
            let mut out = Vec::new();
            push_pkg_length(&mut out, data_len);
            let (value, used) = pkg_length(&out);
            assert_eq!(value, data_len + used, "data length {data_len}");
            assert_eq!(used, out.len());
        }
    }

    #[test]
    fn integers_use_the_shortest_form() {
        let mut out = Vec::new();
        for v in [0u64, 1, 2, 0xff, 0x100, 0xffff, 0x1_0000, 0xffff_ffff, 0x1_0000_0000] {
            push_integer(&mut out, v);
        }
        assert_eq!(
            out,
            vec![
                0x00, 0x01, 0x0a, 0x02, 0x0a, 0xff, 0x0b, 0x00, 0x01, 0x0b, 0xff, 0xff, 0x0c, 0x00,
                0x00, 0x01, 0x00, 0x0c, 0xff, 0xff, 0xff, 0xff, 0x0e, 0x00, 0x00, 0x00, 0x00, 0x01,
                0x00, 0x00, 0x00
            ]
        );
    }

    #[test]
    fn eisa_ids_match_the_compressed_values() {
        let mut out = Vec::new();
        push_eisa_id(&mut out, "PNP0A03");
        push_eisa_id(&mut out, "PNP0C0C");
        assert_eq!(out, vec![0x0c, 0x41, 0xd0, 0x0a, 0x03, 0x0c, 0x41, 0xd0, 0x0c, 0x0c]);
    }

    #[test]
    fn names_are_padded_and_may_carry_a_root_prefix() {
        let mut out = Vec::new();
        push_name_string(&mut out, "_S0");
        push_name_string(&mut out, "\\_SB");
        push_name_string(&mut out, "PCI0");
        assert_eq!(
            out,
            vec![
                0x5f, 0x53, 0x30, 0x5f, // _S0_
                0x5c, 0x5f, 0x53, 0x42, 0x5f, // \_SB
                0x50, 0x43, 0x49, 0x30 // PCI0
            ]
        );
    }

    #[test]
    fn package_and_buffer_lengths_count_the_length_field_itself() {
        let elements = [vec![0x00], vec![0x01]];
        let p = package(&elements);
        // opcode, length 4 (itself + count + two elements), count, elements
        assert_eq!(p, vec![0x12, 0x04, 0x02, 0x00, 0x01]);

        let b = buffer(&[0xaa, 0xbb, 0xcc]);
        // opcode, length 6 (itself + size + three bytes), size 3, data
        assert_eq!(b, vec![0x11, 0x06, 0x0a, 0x03, 0xaa, 0xbb, 0xcc]);
        let (value, _) = pkg_length(&b[1..]);
        assert_eq!(1 + value, b.len());
    }

    #[test]
    fn a_long_package_uses_two_length_bytes() {
        let elements: Vec<Vec<u8>> = (0..100).map(|_| vec![0x00]).collect();
        let p = package(&elements);
        // 101 bytes of data + 2 length bytes = 103 = 0x67: lead byte 0x40 | 7, then 6
        assert_eq!(&p[..3], &[0x12, 0x47, 0x06]);
        let (value, used) = pkg_length(&p[1..]);
        assert_eq!(value, 103);
        assert_eq!(used, 2);
        assert_eq!(p.len(), 1 + value);
        assert_eq!(p[3], 100);
    }

    #[test]
    fn scope_and_device_lay_out_opcode_length_name_body() {
        let mut out = Vec::new();
        push_scope(&mut out, "\\_SB", |sb| {
            push_device(sb, "PCI0", |pci0| push_name_integer(pci0, "_UID", 0));
        });
        assert_eq!(
            out,
            vec![
                0x10, 0x13, 0x5c, 0x5f, 0x53, 0x42, 0x5f, // Scope (\_SB): 18 bytes of data + the length byte = 19
                0x5b, 0x82, 0x0b, 0x50, 0x43, 0x49, 0x30, // Device (PCI0): 10 bytes of data + the length byte = 11
                0x08, 0x5f, 0x55, 0x49, 0x44, 0x00 // Name (_UID, Zero)
            ]
        );
    }

    #[test]
    fn address_descriptors_have_the_length_the_interpreter_expects() {
        let mut out = Vec::new();
        push_word_address(&mut out, RESOURCE_BUS_NUMBER, MIN_FIXED | MAX_FIXED, 0, 0, 0, 0xff, 0, 0x100);
        assert_eq!(
            out,
            vec![
                0x88, 0x0d, 0x00, 0x02, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0x00, 0x00,
                0x00, 0x01
            ]
        );
        assert_eq!(out.len(), 3 + u16::from_le_bytes([out[1], out[2]]) as usize);

        let mut out = Vec::new();
        push_dword_address(&mut out, RESOURCE_MEMORY, MIN_FIXED | MAX_FIXED, READ_WRITE, 0, 0xc000_0000, 0xfebf_ffff, 0, 0x3ec0_0000);
        assert_eq!(out.len(), 26);
        assert_eq!((out[1], out[2]), (23, 0));
        assert_eq!(&out[3..6], &[0x00, 0x0c, 0x01]);
        assert_eq!(&out[10..14], &0xc000_0000u32.to_le_bytes());

        let mut out = Vec::new();
        push_io_port(&mut out, 0x0cf8, 0x0cf8, 1, 8);
        assert_eq!(out, vec![0x47, 0x01, 0xf8, 0x0c, 0xf8, 0x0c, 0x01, 0x08]);
        assert_eq!(out.len(), (out[0] & 7) as usize + 1, "the length bits count the bytes after the tag");
    }
}
