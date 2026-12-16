//! Minimal zero-dependency CBOR codec compatible with Typst's `cbor` builtin.

use std::fmt;

/// Subset of CBOR values exchanged with Typst.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CborValue {
    Null,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Text(String),
    Bytes(Vec<u8>),
    Array(Vec<Self>),
    Map(Vec<(String, Self)>),
}

impl CborValue {
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Text(s) => Some(s),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::UInt(n) => Some(*n),
            Self::Int(n) => u64::try_from(*n).ok(),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().and_then(|n| usize::try_from(n).ok())
    }

    #[must_use]
    pub fn as_map(&self) -> Option<&[(String, Self)]> {
        match self {
            Self::Map(entries) => Some(entries),
            _ => None,
        }
    }

    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Self> {
        self.as_map()?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeError(String);

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DecodeError {}

const MAX_CBOR_DEPTH: usize = 128;

#[must_use]
pub fn encode(value: &CborValue) -> Vec<u8> {
    let mut out = Vec::new();
    encode_into(value, &mut out);
    out
}

fn encode_into(value: &CborValue, out: &mut Vec<u8>) {
    match value {
        CborValue::Null => out.push(0xf6),
        CborValue::Bool(false) => out.push(0xf4),
        CborValue::Bool(true) => out.push(0xf5),
        CborValue::UInt(n) => write_type_arg(0, *n, out),
        CborValue::Int(n) => {
            if *n >= 0 {
                write_type_arg(0, n.cast_unsigned(), out);
            } else {
                // -1 - n = -(n + 1), safe even for i64::MIN
                let mag = n.wrapping_add(1).wrapping_neg().cast_unsigned();
                write_type_arg(1, mag, out);
            }
        }
        CborValue::Bytes(bytes) => {
            write_type_arg(2, bytes.len() as u64, out);
            out.extend_from_slice(bytes);
        }
        CborValue::Text(text) => {
            write_type_arg(3, text.len() as u64, out);
            out.extend_from_slice(text.as_bytes());
        }
        CborValue::Array(items) => {
            write_type_arg(4, items.len() as u64, out);
            for item in items {
                encode_into(item, out);
            }
        }
        CborValue::Map(entries) => {
            write_type_arg(5, entries.len() as u64, out);
            for (key, val) in entries {
                write_type_arg(3, key.len() as u64, out);
                out.extend_from_slice(key.as_bytes());
                encode_into(val, out);
            }
        }
    }
}

fn write_type_arg(major: u8, val: u64, out: &mut Vec<u8>) {
    let prefix = major << 5;
    if val < 24 {
        #[allow(clippy::cast_possible_truncation)]
        out.push(prefix | (val as u8));
    } else if let Ok(v) = u8::try_from(val) {
        out.push(prefix | 0x18);
        out.push(v);
    } else if let Ok(v) = u16::try_from(val) {
        out.push(prefix | 0x19);
        out.extend_from_slice(&v.to_be_bytes());
    } else if let Ok(v) = u32::try_from(val) {
        out.push(prefix | 0x1a);
        out.extend_from_slice(&v.to_be_bytes());
    } else {
        out.push(prefix | 0x1b);
        out.extend_from_slice(&val.to_be_bytes());
    }
}

/// Decodes a CBOR byte slice into a [`CborValue`].
///
/// # Errors
/// Returns [`DecodeError`] on truncated, unsupported, or trailing CBOR input.
pub fn decode(bytes: &[u8]) -> Result<CborValue, DecodeError> {
    let mut decoder = Decoder { bytes, pos: 0 };
    let val = decoder.read_value(0)?;
    if decoder.pos != bytes.len() {
        return Err(DecodeError("trailing CBOR bytes".into()));
    }
    Ok(val)
}

struct Decoder<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Decoder<'a> {
    fn read_byte(&mut self) -> Result<u8, DecodeError> {
        let byte = self
            .bytes
            .get(self.pos)
            .copied()
            .ok_or_else(|| DecodeError("unexpected end of CBOR input".into()))?;
        self.pos += 1;
        Ok(byte)
    }

    fn read_exact(&mut self, len: usize) -> Result<&'a [u8], DecodeError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| DecodeError("CBOR length overflow".into()))?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| DecodeError("unexpected end of CBOR slice".into()))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_arg(&mut self, info: u8) -> Result<u64, DecodeError> {
        match info {
            0..=23 => Ok(u64::from(info)),
            24 => Ok(u64::from(self.read_byte()?)),
            25 => {
                let s = self.read_exact(2)?;
                Ok(u64::from(u16::from_be_bytes([s[0], s[1]])))
            }
            26 => {
                let s = self.read_exact(4)?;
                Ok(u64::from(u32::from_be_bytes([s[0], s[1], s[2], s[3]])))
            }
            27 => {
                let s = self.read_exact(8)?;
                Ok(u64::from_be_bytes([
                    s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
                ]))
            }
            _ => Err(DecodeError(format!(
                "unsupported CBOR additional info {info}"
            ))),
        }
    }

    fn read_len(&mut self, info: u8) -> Result<usize, DecodeError> {
        let n = self.read_arg(info)?;
        usize::try_from(n).map_err(|_| DecodeError("CBOR length exceeds usize".into()))
    }

    fn read_value(&mut self, depth: usize) -> Result<CborValue, DecodeError> {
        if depth > MAX_CBOR_DEPTH {
            return Err(DecodeError("CBOR nesting depth exceeded".into()));
        }
        let initial = self.read_byte()?;
        let major = initial >> 5;
        let info = initial & 0x1f;
        match major {
            0 => {
                let n = self.read_arg(info)?;
                Ok(i64::try_from(n).map_or(CborValue::UInt(n), CborValue::Int))
            }
            1 => {
                let n = self.read_arg(info)?;
                let signed = i64::try_from(n)
                    .ok()
                    .and_then(|v| (-1_i64).checked_sub(v))
                    .ok_or_else(|| DecodeError("CBOR negative integer overflow".into()))?;
                Ok(CborValue::Int(signed))
            }
            2 => self.read_bytes(info, depth),
            3 => self.read_text(info, depth),
            4 => self.read_array(info, depth),
            5 => self.read_map(info, depth),
            6 => {
                let _tag = self.read_arg(info)?;
                self.read_value(depth + 1)
            }
            7 => match info {
                20 => Ok(CborValue::Bool(false)),
                21 => Ok(CborValue::Bool(true)),
                22 | 23 => Ok(CborValue::Null),
                _ => Err(DecodeError(format!("unsupported CBOR simple value {info}"))),
            },
            _ => Err(DecodeError("unreachable CBOR major type".into())),
        }
    }

    fn read_bytes(&mut self, info: u8, depth: usize) -> Result<CborValue, DecodeError> {
        if info == 31 {
            let mut all = Vec::new();
            while self.bytes.get(self.pos) != Some(&0xff) {
                let CborValue::Bytes(chunk) = self.read_value(depth + 1)? else {
                    return Err(DecodeError("invalid indefinite CBOR byte chunk".into()));
                };
                all.extend(chunk);
            }
            self.pos += 1;
            return Ok(CborValue::Bytes(all));
        }
        let len = self.read_len(info)?;
        Ok(CborValue::Bytes(self.read_exact(len)?.to_vec()))
    }

    fn read_text(&mut self, info: u8, depth: usize) -> Result<CborValue, DecodeError> {
        if info == 31 {
            let mut all = String::new();
            while self.bytes.get(self.pos) != Some(&0xff) {
                let CborValue::Text(chunk) = self.read_value(depth + 1)? else {
                    return Err(DecodeError("invalid indefinite CBOR text chunk".into()));
                };
                all.push_str(&chunk);
            }
            self.pos += 1;
            return Ok(CborValue::Text(all));
        }
        let len = self.read_len(info)?;
        let slice = self.read_exact(len)?;
        let s = std::str::from_utf8(slice)
            .map_err(|_| DecodeError("invalid UTF-8 in CBOR text".into()))?;
        Ok(CborValue::Text(s.to_owned()))
    }

    fn read_array(&mut self, info: u8, depth: usize) -> Result<CborValue, DecodeError> {
        let mut items = Vec::new();
        if info == 31 {
            while self.bytes.get(self.pos) != Some(&0xff) {
                items.push(self.read_value(depth + 1)?);
            }
            self.pos += 1;
        } else {
            let len = self.read_len(info)?;
            items.reserve(len.min(1024));
            for _ in 0..len {
                items.push(self.read_value(depth + 1)?);
            }
        }
        Ok(CborValue::Array(items))
    }

    fn read_map(&mut self, info: u8, depth: usize) -> Result<CborValue, DecodeError> {
        let mut entries = Vec::new();
        if info == 31 {
            while self.bytes.get(self.pos) != Some(&0xff) {
                let CborValue::Text(key) = self.read_value(depth + 1)? else {
                    return Err(DecodeError("CBOR map key must be text".into()));
                };
                let val = self.read_value(depth + 1)?;
                entries.push((key, val));
            }
            self.pos += 1;
        } else {
            let len = self.read_len(info)?;
            entries.reserve(len.min(1024));
            for _ in 0..len {
                let CborValue::Text(key) = self.read_value(depth + 1)? else {
                    return Err(DecodeError("CBOR map key must be text".into()));
                };
                let val = self.read_value(depth + 1)?;
                entries.push((key, val));
            }
        }
        Ok(CborValue::Map(entries))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_values() {
        let val = CborValue::Map(vec![
            ("ok".into(), CborValue::Bool(true)),
            ("neg".into(), CborValue::Int(-42)),
            ("big".into(), CborValue::UInt(u64::MAX)),
            (
                "items".into(),
                CborValue::Array(vec![CborValue::Null, CborValue::Text("λx. x".into())]),
            ),
        ]);
        let encoded = encode(&val);
        assert_eq!(decode(&encoded).unwrap(), val);
    }

    #[test]
    fn decodes_indefinite_map_and_array() {
        // { "a": [1, 2] } in indefinite-length CBOR
        let raw = [0xbf, 0x61, b'a', 0x9f, 0x01, 0x02, 0xff, 0xff];
        let decoded = decode(&raw).unwrap();
        assert_eq!(
            decoded.get("a"),
            Some(&CborValue::Array(vec![
                CborValue::Int(1),
                CborValue::Int(2)
            ]))
        );
    }
}
