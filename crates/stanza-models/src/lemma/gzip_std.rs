//! Pure-`std`, `#![deny(unsafe_code)]` RFC 1952 (GZIP) + RFC 1951 (DEFLATE Inflate) decoder
//! with CRC32, ISIZE verification, and bounded decompression limits for Stanza v3 lemma dicts.

// DD:DQ-136 — Avoids adding external decompression crates by implementing pure-std RFC 1952+1951 Inflate.
// DD:DQ-141 — Safely decompresses Stanza v1.15.1 dicts_version == 3 gzip+JSON lemma dictionaries with size and CRC32 guards.

use stanza_resf_infra::{Result, StanzaError};

/// Default maximum decompressed payload size permitted for a v3 gzip lemma dictionary (256 MiB).
pub const DEFAULT_MAX_GZIP_OUTPUT_BYTES: usize = 256 * 1024 * 1024;

const GZIP_ID1: u8 = 0x1f;
const GZIP_ID2: u8 = 0x8b;
const GZIP_METHOD_DEFLATE: u8 = 0x08;
const FFLAG_FHCRC: u8 = 0x02;
const FFLAG_FEXTRA: u8 = 0x04;
const FFLAG_FNAME: u8 = 0x08;
const FFLAG_FCOMMENT: u8 = 0x10;
const FFLAG_RESERVED: u8 = 0xe0;

const CODE_LEN_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

const LENGTH_BASE: [usize; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];

const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

const DIST_BASE: [usize; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];

const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// Returns `true` if `data` starts with the RFC 1952 GZIP magic bytes (`0x1f 0x8b`).
pub fn is_gzip_bytes(data: &[u8]) -> bool {
    data.len() >= 2 && data[0] == GZIP_ID1 && data[1] == GZIP_ID2
}

/// Computes the IEEE 802.3 CRC32 checksum used in RFC 1952 GZIP trailers.
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xffff_ffff;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xedb8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

/// Decompresses an RFC 1952 GZIP stream while enforcing `max_output_bytes`, CRC32, and ISIZE.
///
/// Returns [`StanzaError::Checkpoint`] (`E403`) on malformed headers, invalid DEFLATE streams,
/// output size limit violations, or trailer checksum/size mismatches.
pub fn gunzip_with_limit(input: &[u8], max_output_bytes: usize) -> Result<Vec<u8>> {
    if input.len() < 18 {
        return Err(StanzaError::checkpoint(
            "gzip stream truncated (shorter than 18-byte minimum header+trailer)",
        ));
    }
    if input[0] != GZIP_ID1 || input[1] != GZIP_ID2 {
        return Err(StanzaError::checkpoint("invalid gzip magic header"));
    }
    if input[2] != GZIP_METHOD_DEFLATE {
        return Err(StanzaError::checkpoint(format!(
            "unsupported gzip compression method {}",
            input[2]
        )));
    }
    let flags = input[3];
    if (flags & FFLAG_RESERVED) != 0 {
        return Err(StanzaError::checkpoint(
            "gzip header has non-zero reserved flag bits",
        ));
    }

    let mut pos = 10usize;
    let payload_end = input.len() - 8;

    if (flags & FFLAG_FEXTRA) != 0 {
        if pos + 2 > payload_end {
            return Err(StanzaError::checkpoint("truncated gzip FEXTRA length"));
        }
        let xlen = usize::from(u16::from_le_bytes([input[pos], input[pos + 1]]));
        pos += 2;
        if pos + xlen > payload_end {
            return Err(StanzaError::checkpoint("truncated gzip FEXTRA payload"));
        }
        pos += xlen;
    }
    if (flags & FFLAG_FNAME) != 0 {
        pos = skip_cstring(input, pos, payload_end, "FNAME")?;
    }
    if (flags & FFLAG_FCOMMENT) != 0 {
        pos = skip_cstring(input, pos, payload_end, "FCOMMENT")?;
    }
    if (flags & FFLAG_FHCRC) != 0 {
        if pos + 2 > payload_end {
            return Err(StanzaError::checkpoint("truncated gzip FHCRC field"));
        }
        let expected_hcrc = u16::from_le_bytes([input[pos], input[pos + 1]]);
        let actual_hcrc = (crc32(&input[..pos]) & 0xffff) as u16;
        if expected_hcrc != actual_hcrc {
            return Err(StanzaError::checkpoint("gzip header CRC16 mismatch"));
        }
        pos += 2;
    }

    let deflate_slice = &input[pos..payload_end];
    let output = inflate_deflate(deflate_slice, max_output_bytes)?;

    let expected_crc = u32::from_le_bytes([
        input[payload_end],
        input[payload_end + 1],
        input[payload_end + 2],
        input[payload_end + 3],
    ]);
    let expected_isize = u32::from_le_bytes([
        input[payload_end + 4],
        input[payload_end + 5],
        input[payload_end + 6],
        input[payload_end + 7],
    ]);
    let actual_crc = crc32(&output);
    let actual_isize = output.len() as u32;
    if actual_crc != expected_crc {
        return Err(StanzaError::checkpoint(format!(
            "gzip CRC32 mismatch (expected {expected_crc:#010x}, actual {actual_crc:#010x})"
        )));
    }
    if actual_isize != expected_isize {
        return Err(StanzaError::checkpoint(format!(
            "gzip ISIZE mismatch (expected {expected_isize}, actual {actual_isize})"
        )));
    }
    Ok(output)
}

fn skip_cstring(data: &[u8], mut pos: usize, limit: usize, field: &str) -> Result<usize> {
    while pos < limit {
        if data[pos] == 0 {
            return Ok(pos + 1);
        }
        pos += 1;
    }
    Err(StanzaError::checkpoint(format!(
        "unterminated gzip {field} string"
    )))
}

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_count: u8,
}

impl<'a> BitReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    fn ensure_bits(&mut self, n: u8) -> Result<()> {
        while self.bit_count < n {
            if self.byte_pos >= self.data.len() {
                return Err(StanzaError::checkpoint(
                    "unexpected end of DEFLATE bitstream",
                ));
            }
            self.bit_buf |= u64::from(self.data[self.byte_pos]) << self.bit_count;
            self.byte_pos += 1;
            self.bit_count += 8;
        }
        Ok(())
    }

    fn read_bits(&mut self, n: u8) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure_bits(n)?;
        let mask = (1u64 << n) - 1;
        let val = (self.bit_buf & mask) as u32;
        self.bit_buf >>= n;
        self.bit_count -= n;
        Ok(val)
    }

    fn align_to_byte(&mut self) {
        let discard = self.bit_count % 8;
        self.bit_buf >>= discard;
        self.bit_count -= discard;
    }

    fn read_aligned_u16(&mut self) -> Result<u16> {
        self.align_to_byte();
        let lo = self.read_bits(8)? as u8;
        let hi = self.read_bits(8)? as u8;
        Ok(u16::from_le_bytes([lo, hi]))
    }

    fn read_aligned_bytes(&mut self, len: usize, out: &mut Vec<u8>, max_out: usize) -> Result<()> {
        self.align_to_byte();
        if out.len().saturating_add(len) > max_out {
            return Err(StanzaError::checkpoint(format!(
                "gzip decompressed size exceeds safety limit ({max_out} bytes)"
            )));
        }
        let mut remaining = len;
        while remaining > 0 && self.bit_count >= 8 {
            out.push((self.bit_buf & 0xff) as u8);
            self.bit_buf >>= 8;
            self.bit_count -= 8;
            remaining -= 1;
        }
        if self.byte_pos + remaining > self.data.len() {
            return Err(StanzaError::checkpoint(
                "truncated stored DEFLATE block payload",
            ));
        }
        out.extend_from_slice(&self.data[self.byte_pos..self.byte_pos + remaining]);
        self.byte_pos += remaining;
        Ok(())
    }
}

/// Canonical Huffman decoder supporting RFC 1951 code lengths up to 15 bits.
struct HuffmanTable {
    max_bits: u8,
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffmanTable {
    fn from_lengths(lengths: &[u8]) -> Result<Self> {
        let mut counts = [0u16; 16];
        let mut max_bits = 0u8;
        for &len in lengths {
            if len > 15 {
                return Err(StanzaError::checkpoint(format!(
                    "invalid Huffman code length {len} (> 15)"
                )));
            }
            if len > 0 {
                counts[usize::from(len)] += 1;
                if len > max_bits {
                    max_bits = len;
                }
            }
        }
        if max_bits == 0 {
            return Ok(Self {
                max_bits: 0,
                counts,
                symbols: Vec::new(),
            });
        }

        // Check for oversubscribed Huffman tree.
        let mut left: i32 = 1;
        for &count in counts.iter().take(usize::from(max_bits) + 1).skip(1) {
            left = (left << 1) - i32::from(count);
            if left < 0 {
                return Err(StanzaError::checkpoint("oversubscribed Huffman tree"));
            }
        }

        let mut offsets = [0usize; 16];
        let mut total = 0usize;
        for bits in 1..=usize::from(max_bits) {
            offsets[bits] = total;
            total += usize::from(counts[bits]);
        }

        let mut symbols = vec![0u16; total];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let l = usize::from(len);
                symbols[offsets[l]] = sym as u16;
                offsets[l] += 1;
            }
        }

        Ok(Self {
            max_bits,
            counts,
            symbols,
        })
    }

    fn decode(&self, reader: &mut BitReader<'_>) -> Result<u16> {
        if self.max_bits == 0 {
            return Err(StanzaError::checkpoint(
                "attempted to decode from empty Huffman table",
            ));
        }
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: usize = 0;
        for bits in 1..=usize::from(self.max_bits) {
            code |= reader.read_bits(1)? as i32;
            let count = i32::from(self.counts[bits]);
            if code - count < first {
                let sym_idx = index + (code - first) as usize;
                return Ok(self.symbols[sym_idx]);
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(StanzaError::checkpoint(
            "invalid Huffman code in DEFLATE stream",
        ))
    }
}

fn fixed_tables() -> Result<(HuffmanTable, HuffmanTable)> {
    let mut lit_lens = [0u8; 288];
    lit_lens[0..144].fill(8);
    lit_lens[144..256].fill(9);
    lit_lens[256..280].fill(7);
    lit_lens[280..288].fill(8);
    let dist_lens = [5u8; 32];
    Ok((
        HuffmanTable::from_lengths(&lit_lens)?,
        HuffmanTable::from_lengths(&dist_lens)?,
    ))
}

fn dynamic_tables(reader: &mut BitReader<'_>) -> Result<(HuffmanTable, HuffmanTable)> {
    let hlit = (reader.read_bits(5)? as usize) + 257;
    let hdist = (reader.read_bits(5)? as usize) + 1;
    let hclen = (reader.read_bits(4)? as usize) + 4;
    if hlit > 286 || hdist > 30 {
        return Err(StanzaError::checkpoint(format!(
            "invalid dynamic DEFLATE header counts (hlit={hlit}, hdist={hdist})"
        )));
    }

    let mut code_lens = [0u8; 19];
    for i in 0..hclen {
        code_lens[CODE_LEN_ORDER[i]] = reader.read_bits(3)? as u8;
    }
    let code_table = HuffmanTable::from_lengths(&code_lens)?;

    let total = hlit + hdist;
    let mut lengths = Vec::with_capacity(total);
    while lengths.len() < total {
        let sym = code_table.decode(reader)?;
        match sym {
            0..=15 => lengths.push(sym as u8),
            16 => {
                let Some(&prev) = lengths.last() else {
                    return Err(StanzaError::checkpoint(
                        "DEFLATE repeat code 16 with no previous length",
                    ));
                };
                let repeat = (reader.read_bits(2)? as usize) + 3;
                if lengths.len() + repeat > total {
                    return Err(StanzaError::checkpoint(
                        "DEFLATE dynamic code length repeat exceeds header count",
                    ));
                }
                for _ in 0..repeat {
                    lengths.push(prev);
                }
            }
            17 => {
                let repeat = (reader.read_bits(3)? as usize) + 3;
                if lengths.len() + repeat > total {
                    return Err(StanzaError::checkpoint(
                        "DEFLATE zero repeat 17 exceeds header count",
                    ));
                }
                lengths.resize(lengths.len() + repeat, 0);
            }
            18 => {
                let repeat = (reader.read_bits(7)? as usize) + 11;
                if lengths.len() + repeat > total {
                    return Err(StanzaError::checkpoint(
                        "DEFLATE zero repeat 18 exceeds header count",
                    ));
                }
                lengths.resize(lengths.len() + repeat, 0);
            }
            other => {
                return Err(StanzaError::checkpoint(format!(
                    "invalid DEFLATE code-length symbol {other}"
                )));
            }
        }
    }

    let lit_table = HuffmanTable::from_lengths(&lengths[..hlit])?;
    let dist_table = HuffmanTable::from_lengths(&lengths[hlit..])?;
    Ok((lit_table, dist_table))
}

fn inflate_deflate(input: &[u8], max_output_bytes: usize) -> Result<Vec<u8>> {
    let mut reader = BitReader::new(input);
    let mut output = Vec::new();

    loop {
        let bfinal = reader.read_bits(1)?;
        let btype = reader.read_bits(2)?;
        match btype {
            0 => {
                let len = reader.read_aligned_u16()?;
                let nlen = reader.read_aligned_u16()?;
                if len != !nlen {
                    return Err(StanzaError::checkpoint(
                        "DEFLATE stored block LEN/NLEN complement mismatch",
                    ));
                }
                reader.read_aligned_bytes(usize::from(len), &mut output, max_output_bytes)?;
            }
            1 => {
                let (lit_table, dist_table) = fixed_tables()?;
                decode_huffman_block(
                    &mut reader,
                    &lit_table,
                    &dist_table,
                    &mut output,
                    max_output_bytes,
                )?;
            }
            2 => {
                let (lit_table, dist_table) = dynamic_tables(&mut reader)?;
                decode_huffman_block(
                    &mut reader,
                    &lit_table,
                    &dist_table,
                    &mut output,
                    max_output_bytes,
                )?;
            }
            _ => {
                return Err(StanzaError::checkpoint(
                    "invalid reserved DEFLATE block type 3",
                ));
            }
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(output)
}

fn decode_huffman_block(
    reader: &mut BitReader<'_>,
    lit_table: &HuffmanTable,
    dist_table: &HuffmanTable,
    output: &mut Vec<u8>,
    max_output_bytes: usize,
) -> Result<()> {
    loop {
        let sym = lit_table.decode(reader)?;
        match sym {
            0..=255 => {
                if output.len() >= max_output_bytes {
                    return Err(StanzaError::checkpoint(format!(
                        "gzip decompressed size exceeds safety limit ({max_output_bytes} bytes)"
                    )));
                }
                output.push(sym as u8);
            }
            256 => break,
            257..=285 => {
                let len_idx = usize::from(sym - 257);
                let extra_len = reader.read_bits(LENGTH_EXTRA[len_idx])? as usize;
                let match_len = LENGTH_BASE[len_idx] + extra_len;

                let dist_sym = dist_table.decode(reader)?;
                if dist_sym >= 30 {
                    return Err(StanzaError::checkpoint(format!(
                        "invalid DEFLATE distance code {dist_sym}"
                    )));
                }
                let dist_idx = usize::from(dist_sym);
                let extra_dist = reader.read_bits(DIST_EXTRA[dist_idx])? as usize;
                let distance = DIST_BASE[dist_idx] + extra_dist;

                if distance == 0 || distance > output.len() {
                    return Err(StanzaError::checkpoint(format!(
                        "DEFLATE distance {distance} exceeds current output buffer ({})",
                        output.len()
                    )));
                }
                if output.len().saturating_add(match_len) > max_output_bytes {
                    return Err(StanzaError::checkpoint(format!(
                        "gzip decompressed size exceeds safety limit ({max_output_bytes} bytes)"
                    )));
                }
                for _ in 0..match_len {
                    let b = output[output.len() - distance];
                    output.push(b);
                }
            }
            other => {
                return Err(StanzaError::checkpoint(format!(
                    "invalid DEFLATE literal/length symbol {other}"
                )));
            }
        }
    }
    Ok(())
}

/// Helper used in tests and canonical serialization to wrap a stored (uncompressed) GZIP member.
#[cfg(test)]
pub(crate) fn gzip_stored_for_test(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 24);
    out.extend_from_slice(&[
        GZIP_ID1,
        GZIP_ID2,
        GZIP_METHOD_DEFLATE,
        0,
        0,
        0,
        0,
        0,
        0,
        255,
    ]);
    let mut offset = 0usize;
    if payload.is_empty() {
        out.push(0x01); // BFINAL=1, BTYPE=00
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(!0u16).to_le_bytes());
    } else {
        while offset < payload.len() {
            let chunk_len = (payload.len() - offset).min(65535);
            let is_final = offset + chunk_len == payload.len();
            out.push(u8::from(is_final));
            let len16 = chunk_len as u16;
            out.extend_from_slice(&len16.to_le_bytes());
            out.extend_from_slice(&(!len16).to_le_bytes());
            out.extend_from_slice(&payload[offset..offset + chunk_len]);
            offset += chunk_len;
        }
    }
    out.extend_from_slice(&crc32(payload).to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gunzip_handles_stored_and_real_dynamic_huffman_streams() {
        let payload = br#"{"*":{"cats":"cat","running":"run"},"VERB":{"saw":"see"}}"#;
        let stored_gz = gzip_stored_for_test(payload);
        assert!(is_gzip_bytes(&stored_gz));
        assert_eq!(
            gunzip_with_limit(&stored_gz, DEFAULT_MAX_GZIP_OUTPUT_BYTES).unwrap(),
            payload
        );

        // Real RFC 1952 fixed-Huffman stream generated by Python gzip.compress(b"hello hello hello", compresslevel=9, mtime=0).
        let fixed_gz: [u8; 28] = [
            31, 139, 8, 0, 0, 0, 0, 0, 2, 255, 203, 72, 205, 201, 201, 87, 200, 64, 144, 0, 128,
            136, 249, 229, 17, 0, 0, 0,
        ];
        assert_eq!(
            gunzip_with_limit(&fixed_gz, DEFAULT_MAX_GZIP_OUTPUT_BYTES).unwrap(),
            b"hello hello hello"
        );

        // Real RFC 1952 dynamic-Huffman (BTYPE=2) stream generated by Python gzip.compress(..., compresslevel=9, mtime=0).
        let dynamic_expected = br#"{"*":{"cats":"cat","dogs":"dog","running":"run","ran":"run","runs":"run","mice":"mouse","better":"good","best":"good","went":"go","going":"go","gone":"go","studies":"study","studied":"study","studying":"study"},"VERB":{"saw":"see","leaves":"leave","left":"leave","rose":"rise","wound":"wind","lay":"lie","bound":"bind"},"NOUN":{"leaves":"leaf","rose":"rose","wound":"wound","saw":"saw"}}"#;
        let dynamic_gz: [u8; 201] = [
            31, 139, 8, 0, 0, 0, 0, 0, 2, 255, 93, 143, 75, 10, 195, 48, 12, 68, 239, 226, 101,
            201, 9, 178, 44, 116, 155, 66, 161, 221, 59, 177, 98, 12, 137, 4, 254, 212, 132, 146,
            187, 87, 114, 190, 237, 198, 154, 55, 178, 53, 242, 71, 93, 84, 253, 81, 157, 142, 65,
            213, 82, 84, 165, 12, 89, 1, 46, 12, 62, 33, 58, 180, 204, 172, 132, 53, 30, 58, 97,
            216, 97, 116, 29, 48, 140, 148, 2, 48, 182, 16, 35, 120, 54, 44, 145, 41, 28, 226, 65,
            25, 112, 33, 214, 150, 150, 249, 43, 32, 108, 58, 196, 100, 28, 72, 130, 168, 105, 119,
            204, 159, 51, 45, 239, 23, 107, 174, 212, 235, 246, 184, 202, 167, 130, 206, 98, 131,
            172, 51, 128, 126, 151, 81, 69, 20, 163, 143, 39, 244, 20, 36, 215, 187, 178, 124, 166,
            132, 146, 146, 29, 202, 182, 131, 158, 228, 170, 43, 255, 90, 91, 173, 180, 56, 172,
            185, 63, 27, 9, 59, 7, 244, 167, 129, 244, 59, 176, 212, 106, 91, 141, 207, 121, 254,
            2, 164, 119, 158, 200, 131, 1, 0, 0,
        ];
        assert_eq!(
            gunzip_with_limit(&dynamic_gz, DEFAULT_MAX_GZIP_OUTPUT_BYTES).unwrap(),
            dynamic_expected
        );
    }

    #[test]
    fn gunzip_rejects_bad_crc_and_size_limit_exceeded() {
        let payload = b"{\"*\":{\"dogs\":\"dog\"}}";
        let mut bad_crc = gzip_stored_for_test(payload);
        let last_crc_byte = bad_crc.len() - 5;
        bad_crc[last_crc_byte] ^= 0xff;
        assert_eq!(
            gunzip_with_limit(&bad_crc, DEFAULT_MAX_GZIP_OUTPUT_BYTES)
                .unwrap_err()
                .code(),
            "E403"
        );

        let valid = gzip_stored_for_test(payload);
        assert_eq!(gunzip_with_limit(&valid, 5).unwrap_err().code(), "E403");
    }
}
