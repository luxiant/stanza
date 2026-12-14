//! Pure-Rust RFC 1321 MD5 streaming checksums and rolling-release verification
//! for Stanford Stanza resource manifests.
//!
//! # Security Notice
//!
//! MD5 is cryptographically broken and must **not** be used for password hashing,
//! digital signatures, or collision-resistant security guarantees. This module
//! exists exclusively to verify artifact integrity against the `md5`,
//! `alternate_md5`, `default_md5`, and `alternate_default_md5` digests published
//! in Stanford Stanza `resources_<ver>.json` manifests.

// DD:DQ-4 — Enforces pure safe Rust without unsafe blocks.
// DD:DQ-61 — Implements RFC 1321 MD5 purely with std to avoid external crypto crate sprawl.
// DD:DQ-67 — Provides streaming Md5Hasher, HashingWriter, md5_file, and rolling alternate_md5 verification.

use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;

use stanza_resf_infra::error::{Result, StanzaError};

/// Length of a raw MD5 digest in bytes.
pub const MD5_DIGEST_LEN: usize = 16;

/// Length of a lowercase hexadecimal MD5 digest string.
pub const MD5_HEX_LEN: usize = 32;

/// Streaming I/O buffer size (128 KiB) shared across resource checksum and download operations.
pub const STREAM_BUFFER_SIZE: usize = 128 * 1024;

const MD5_BLOCK_LEN: usize = 64;

const INIT_STATE: [u32; 4] = [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];

const SHIFTS: [u32; 64] = [
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, // Round 1
    5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, // Round 2
    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, // Round 3
    6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, // Round 4
];

const K: [u32; 64] = [
    0xd76a_a478,
    0xe8c7_b756,
    0x2420_70db,
    0xc1bd_ceee,
    0xf57c_0faf,
    0x4787_c62a,
    0xa830_4613,
    0xfd46_9501,
    0x6980_98d8,
    0x8b44_f7af,
    0xffff_5bb1,
    0x895c_d7be,
    0x6b90_1122,
    0xfd98_7193,
    0xa679_438e,
    0x49b4_0821,
    0xf61e_2562,
    0xc040_b340,
    0x265e_5a51,
    0xe9b6_c7aa,
    0xd62f_105d,
    0x0244_1453,
    0xd8a1_e681,
    0xe7d3_fbc8,
    0x21e1_cde6,
    0xc337_07d6,
    0xf4d5_0d87,
    0x455a_14ed,
    0xa9e3_e905,
    0xfcef_a3f8,
    0x676f_02d9,
    0x8d2a_4c8a,
    0xfffa_3942,
    0x8771_f681,
    0x6d9d_6122,
    0xfde5_380c,
    0xa4be_ea44,
    0x4bde_cfa9,
    0xf6bb_4b60,
    0xbebf_bc70,
    0x289b_7ec6,
    0xeaa1_27fa,
    0xd4ef_3085,
    0x0488_1d05,
    0xd9d4_d039,
    0xe6db_99e5,
    0x1fa2_7cf8,
    0xc4ac_5665,
    0xf429_2244,
    0x432a_ff97,
    0xab94_23a7,
    0xfc93_a039,
    0x655b_59c3,
    0x8f0c_cc92,
    0xffef_f47d,
    0x8584_5dd1,
    0x6fa8_7e4f,
    0xfe2c_e6e0,
    0xa301_4314,
    0x4e08_11a1,
    0xf753_7e82,
    0xbd3a_f235,
    0x2ad7_d2bb,
    0xeb86_d391,
];

/// Streaming RFC 1321 MD5 hasher implemented purely with `std`.
///
/// Intended solely for Stanza manifest integrity verification, not cryptographic security.
#[derive(Debug, Clone)]
pub struct Md5Hasher {
    state: [u32; 4],
    total_bytes: u64,
    buffer: [u8; MD5_BLOCK_LEN],
    buffer_len: usize,
}

impl Default for Md5Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Md5Hasher {
    /// Creates a new RFC 1321 MD5 hasher initialized to the standard IV.
    pub const fn new() -> Self {
        Self {
            state: INIT_STATE,
            total_bytes: 0,
            buffer: [0u8; MD5_BLOCK_LEN],
            buffer_len: 0,
        }
    }

    /// Feeds additional input bytes into the streaming hash state.
    pub fn update(&mut self, mut input: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(input.len() as u64);

        if self.buffer_len > 0 {
            let needed = MD5_BLOCK_LEN - self.buffer_len;
            if input.len() < needed {
                self.buffer[self.buffer_len..self.buffer_len + input.len()].copy_from_slice(input);
                self.buffer_len += input.len();
                return;
            }
            self.buffer[self.buffer_len..MD5_BLOCK_LEN].copy_from_slice(&input[..needed]);
            let block = self.buffer;
            compress_block(&mut self.state, &block);
            self.buffer_len = 0;
            input = &input[needed..];
        }

        while input.len() >= MD5_BLOCK_LEN {
            let mut block = [0u8; MD5_BLOCK_LEN];
            block.copy_from_slice(&input[..MD5_BLOCK_LEN]);
            compress_block(&mut self.state, &block);
            input = &input[MD5_BLOCK_LEN..];
        }

        if !input.is_empty() {
            self.buffer[..input.len()].copy_from_slice(input);
            self.buffer_len = input.len();
        }
    }

    /// Consumes the hasher and returns the raw 16-byte MD5 digest.
    pub fn finalize(mut self) -> [u8; MD5_DIGEST_LEN] {
        let total_bits = self.total_bytes.wrapping_mul(8);

        self.buffer[self.buffer_len] = 0x80;
        self.buffer_len += 1;

        if self.buffer_len > 56 {
            for byte in &mut self.buffer[self.buffer_len..MD5_BLOCK_LEN] {
                *byte = 0;
            }
            let block = self.buffer;
            compress_block(&mut self.state, &block);
            self.buffer = [0u8; MD5_BLOCK_LEN];
            self.buffer_len = 0;
        }

        for byte in &mut self.buffer[self.buffer_len..56] {
            *byte = 0;
        }
        self.buffer[56..MD5_BLOCK_LEN].copy_from_slice(&total_bits.to_le_bytes());
        let final_block = self.buffer;
        compress_block(&mut self.state, &final_block);

        let mut digest = [0u8; MD5_DIGEST_LEN];
        for (idx, word) in self.state.iter().enumerate() {
            let start = idx * 4;
            digest[start..start + 4].copy_from_slice(&word.to_le_bytes());
        }
        digest
    }

    /// Consumes the hasher and returns the 32-character lowercase hexadecimal MD5 digest.
    pub fn finalize_hex(self) -> String {
        encode_hex(&self.finalize())
    }
}

impl Write for Md5Hasher {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.update(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Single-pass [`Write`] adapter that hashes every written byte while forwarding to an inner writer.
#[derive(Debug)]
pub struct HashingWriter<W> {
    inner: W,
    hasher: Md5Hasher,
    bytes_written: u64,
}

impl<W> HashingWriter<W> {
    /// Wraps `inner` in a single-pass MD5 hashing writer.
    pub const fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: Md5Hasher::new(),
            bytes_written: 0,
        }
    }

    /// Returns the total number of bytes forwarded to the inner writer.
    pub const fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    /// Returns a shared reference to the inner writer.
    pub const fn inner(&self) -> &W {
        &self.inner
    }

    /// Returns a mutable reference to the inner writer.
    pub fn inner_mut(&mut self) -> &mut W {
        &mut self.inner
    }

    /// Consumes the adapter and returns the inner writer alongside the raw 16-byte MD5 digest.
    pub fn into_inner_and_digest(self) -> (W, [u8; MD5_DIGEST_LEN]) {
        (self.inner, self.hasher.finalize())
    }

    /// Consumes the adapter and returns the inner writer alongside the 32-char lowercase hex digest.
    pub fn into_inner_and_hex(self) -> (W, String) {
        (self.inner, self.hasher.finalize_hex())
    }
}

impl<W: Write> Write for HashingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let written = self.inner.write(buf)?;
        self.hasher.update(&buf[..written]);
        self.bytes_written = self.bytes_written.saturating_add(written as u64);
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

/// Computes the 32-character lowercase hexadecimal MD5 digest of an in-memory byte slice.
///
/// Intended solely for Stanza manifest integrity verification, not cryptographic security.
pub fn md5_bytes(data: &[u8]) -> String {
    let mut hasher = Md5Hasher::new();
    hasher.update(data);
    hasher.finalize_hex()
}

/// Computes the 32-character lowercase hexadecimal MD5 digest of a file using 128 KiB streaming reads.
///
/// Intended solely for Stanza manifest integrity verification, not cryptographic security.
///
/// # Errors
///
/// Returns [`StanzaError::Io`] (`E001`) if opening or reading `path` fails.
pub fn md5_file(path: impl AsRef<Path>) -> Result<String> {
    let path_ref = path.as_ref();
    let mut file = File::open(path_ref).map_err(|err| {
        StanzaError::io(
            "open file for MD5 verification",
            Some(path_ref.to_path_buf()),
            err,
        )
    })?;

    let mut hasher = Md5Hasher::new();
    let mut buf = vec![0u8; STREAM_BUFFER_SIZE];
    loop {
        let read = file.read(&mut buf).map_err(|err| {
            StanzaError::io(
                "read file for MD5 verification",
                Some(path_ref.to_path_buf()),
                err,
            )
        })?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }

    Ok(hasher.finalize_hex())
}

/// Normalizes and validates a manifest MD5 hex string (trims whitespace, lowercases, and enforces
/// exactly 32 ASCII hexadecimal characters).
///
/// # Errors
///
/// Returns [`StanzaError::Manifest`] (`E202`) if `raw` is not a valid 32-character hex digest.
pub fn normalize_md5_hex(raw: &str, field_label: &str) -> Result<String> {
    let normalized = raw.trim().to_ascii_lowercase();
    if normalized.len() != MD5_HEX_LEN || !normalized.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(StanzaError::manifest(format!(
            "invalid MD5 hex digest for {field_label}: expected 32 ASCII hex characters, got '{raw}'"
        )));
    }
    Ok(normalized)
}

/// Verifies `actual` against the primary `expected` MD5 digest and optional rolling-release
/// `alternate` MD5 digest.
///
/// # Errors
///
/// - Returns [`StanzaError::Manifest`] (`E202`) if `expected` or `alternate` is not a valid
///   32-character ASCII hexadecimal digest.
/// - Returns [`StanzaError::Checksum`] (`E204`) if `actual` matches neither `expected` nor
///   `alternate`.
pub fn verify_md5(
    actual: &str,
    expected: &str,
    alternate: Option<&str>,
    target_label: &str,
) -> Result<()> {
    let expected_norm = normalize_md5_hex(expected, &format!("{target_label} expected md5"))?;
    let alternate_norm = match alternate {
        Some(alt) => Some(normalize_md5_hex(
            alt,
            &format!("{target_label} alternate md5"),
        )?),
        None => None,
    };

    let actual_norm = actual.trim().to_ascii_lowercase();
    if actual_norm == expected_norm {
        return Ok(());
    }
    if let Some(alt_norm) = &alternate_norm
        && actual_norm == *alt_norm
    {
        return Ok(());
    }

    let expected_summary = match &alternate_norm {
        Some(alt) => format!("{expected_norm} or {alt}"),
        None => expected_norm,
    };

    Err(StanzaError::checksum(
        expected_summary,
        actual_norm,
        format!("MD5 checksum mismatch for {target_label}"),
    ))
}

fn compress_block(state: &mut [u32; 4], block: &[u8; MD5_BLOCK_LEN]) {
    let mut words = [0u32; 16];
    for (idx, word) in words.iter_mut().enumerate() {
        let offset = idx * 4;
        *word = u32::from_le_bytes([
            block[offset],
            block[offset + 1],
            block[offset + 2],
            block[offset + 3],
        ]);
    }

    let mut a = state[0];
    let mut b = state[1];
    let mut c = state[2];
    let mut d = state[3];

    for i in 0..64 {
        let (f, g) = match i {
            0..=15 => ((b & c) | (!b & d), i),
            16..=31 => ((d & b) | (!d & c), (5 * i + 1) % 16),
            32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
            _ => (c ^ (b | !d), (7 * i) % 16),
        };

        let temp = d;
        d = c;
        c = b;
        let sum = a.wrapping_add(f).wrapping_add(K[i]).wrapping_add(words[g]);
        b = b.wrapping_add(sum.rotate_left(SHIFTS[i]));
        a = temp;
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
}

fn encode_hex(digest: &[u8; MD5_DIGEST_LEN]) -> String {
    const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(MD5_HEX_LEN);
    for &byte in digest {
        out.push(HEX_DIGITS[(byte >> 4) as usize] as char);
        out.push(HEX_DIGITS[(byte & 0x0f) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn unique_temp_path(label: &str) -> std::path::PathBuf {
        let seq = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "stanza_checksum_test_{}_{}_{}",
            std::process::id(),
            seq,
            label
        ))
    }

    #[test]
    fn checksum_types_are_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Md5Hasher>();
        assert_send_sync::<HashingWriter<Vec<u8>>>();
    }

    #[test]
    fn rfc_1321_official_test_vectors_match() {
        let vectors = [
            ("", "d41d8cd98f00b204e9800998ecf8427e"),
            ("a", "0cc175b9c0f1b6a831c399e269772661"),
            ("abc", "900150983cd24fb0d6963f7d28e17f72"),
            ("message digest", "f96b697d7cb7938d525a2f31aaf161d0"),
            (
                "abcdefghijklmnopqrstuvwxyz",
                "c3fcd3d76192e4007dfb496cca67e13b",
            ),
            (
                "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
                "d174ab98d277d9f5a5611c2c9f419d9f",
            ),
            (
                "12345678901234567890123456789012345678901234567890123456789012345678901234567890",
                "57edf4a22be3c955ac49da2e2107b67a",
            ),
        ];

        for (input, expected) in vectors {
            assert_eq!(md5_bytes(input.as_bytes()), expected, "input={input:?}");
        }
    }

    #[test]
    fn chunked_streaming_and_hashing_writer_match_single_pass() {
        let mut payload = Vec::new();
        for i in 0..500u32 {
            payload.extend_from_slice(&i.to_le_bytes());
        }
        let expected = md5_bytes(&payload);

        for chunk_size in [1usize, 3, 7, 55, 56, 63, 64, 65, 128, 257] {
            let mut hasher = Md5Hasher::new();
            for chunk in payload.chunks(chunk_size) {
                hasher.update(chunk);
            }
            assert_eq!(hasher.finalize_hex(), expected, "chunk_size={chunk_size}");
        }

        let mut writer = HashingWriter::new(Vec::new());
        for chunk in payload.chunks(19) {
            writer.write_all(chunk).unwrap();
        }
        writer.flush().unwrap();
        assert_eq!(writer.bytes_written(), payload.len() as u64);
        let (written, hex) = writer.into_inner_and_hex();
        assert_eq!(written, payload);
        assert_eq!(hex, expected);
    }

    #[test]
    fn md5_file_streams_large_files_and_maps_io_error() {
        let path = unique_temp_path("large.bin");
        let data = vec![b'S'; STREAM_BUFFER_SIZE + 4096 + 17];
        std::fs::write(&path, &data).unwrap();

        let expected = md5_bytes(&data);
        let actual = md5_file(&path).unwrap();
        assert_eq!(actual, expected);
        std::fs::remove_file(&path).unwrap();

        let missing = unique_temp_path("does_not_exist.bin");
        let err = md5_file(&missing).unwrap_err();
        assert_eq!(err.code(), "E001");
    }

    #[test]
    fn verify_md5_handles_primary_alternate_case_mismatch_and_invalid_hex() {
        let primary = "900150983cd24fb0d6963f7d28e17f72";
        let alternate = "0cc175b9c0f1b6a831c399e269772661";

        verify_md5(
            "  900150983CD24FB0D6963F7D28E17F72 \n",
            primary,
            None,
            "test",
        )
        .unwrap();
        verify_md5(
            alternate,
            primary,
            Some(" 0CC175B9C0F1B6A831C399E269772661 "),
            "test",
        )
        .unwrap();

        let mismatch = verify_md5(
            "d41d8cd98f00b204e9800998ecf8427e",
            primary,
            Some(alternate),
            "en/pos/ewt.pt",
        )
        .unwrap_err();
        assert_eq!(mismatch.code(), "E204");
        assert!(mismatch.to_string().contains("en/pos/ewt.pt"));

        let bad_expected =
            verify_md5(primary, "not-a-valid-md5", None, "en/pos/ewt.pt").unwrap_err();
        assert_eq!(bad_expected.code(), "E202");

        let bad_alt = verify_md5(primary, primary, Some("zzzz"), "en/pos/ewt.pt").unwrap_err();
        assert_eq!(bad_alt.code(), "E202");
    }
}
