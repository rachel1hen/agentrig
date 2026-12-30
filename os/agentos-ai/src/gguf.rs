//! Zero-copy GGUF v2/v3 parser for bare-metal `no_std` environments.
//!
//! Reads headers, metadata KV pairs, and tensor descriptors directly from a
//! contiguous byte slice mapped inside the AgentOS Tensor Arena without copying
//! any tensor weight payloads.

use alloc::string::String;
use alloc::vec::Vec;

pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
pub const DEFAULT_ALIGNMENT: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q8_0 = 8,
    Q4K = 12,
    Q6K = 14,
    Unknown = 255,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            8 => Self::Q8_0,
            12 => Self::Q4K,
            14 => Self::Q6K,
            _ => Self::Unknown,
        }
    }

    pub fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::F16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q8_0 => 32,
            Self::Q4K | Self::Q6K => 256,
            Self::Unknown => 1,
        }
    }

    pub fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::Q4_0 => 18, // 2-byte f16 scale + 16-byte 4-bit weights
            Self::Q4_1 => 20, // 2-byte f16 scale + 2-byte f16 min + 16-byte weights
            Self::Q8_0 => 34, // 2-byte f16 scale + 32-byte i8 weights
            Self::Q4K => 144,
            Self::Q6K => 210,
            Self::Unknown => 0,
        }
    }
}

#[derive(Debug, Clone)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    ArrayStr(Vec<String>),
    ArraySkipped(usize),
}

impl MetaValue {
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U32(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u32),
            Self::U64(v) => Some(v as u32),
            Self::I64(v) if v >= 0 => Some(v as u32),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    pub offset: u64,
    pub byte_len: usize,
}

impl TensorInfo {
    pub fn n_elems(&self) -> usize {
        self.dims.iter().fold(1usize, |acc, &d| acc.saturating_mul(d as usize))
    }
}

#[derive(Debug, Clone)]
pub struct GgufModel<'a> {
    pub version: u32,
    pub alignment: usize,
    pub data_offset: usize,
    pub metadata: Vec<(String, MetaValue)>,
    pub tensors: Vec<TensorInfo>,
    raw: &'a [u8],
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], &'static str> {
        let end = self.pos.checked_add(n).ok_or("gguf offset overflow")?;
        if end > self.buf.len() {
            return Err("unexpected EOF while parsing GGUF");
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, &'static str> { Ok(self.take(1)?[0]) }
    fn i8(&mut self) -> Result<i8, &'static str> { Ok(self.take(1)?[0] as i8) }
    fn u16(&mut self) -> Result<u16, &'static str> { Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap())) }
    fn i16(&mut self) -> Result<i16, &'static str> { Ok(i16::from_le_bytes(self.take(2)?.try_into().unwrap())) }
    fn u32(&mut self) -> Result<u32, &'static str> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn i32(&mut self) -> Result<i32, &'static str> { Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn u64(&mut self) -> Result<u64, &'static str> { Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
    fn i64(&mut self) -> Result<i64, &'static str> { Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
    fn f32(&mut self) -> Result<f32, &'static str> { Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn f64(&mut self) -> Result<f64, &'static str> { Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap())) }

    fn string(&mut self) -> Result<String, &'static str> {
        let len = self.u64()? as usize;
        let bytes = self.take(len)?;
        let s = core::str::from_utf8(bytes).map_err(|_| "invalid UTF-8 in GGUF string")?;
        Ok(String::from(s))
    }

    fn skip_scalar(&mut self, vtype: u32) -> Result<(), &'static str> {
        match vtype {
            0 | 1 | 7 => { self.take(1)?; }
            2 | 3 => { self.take(2)?; }
            4 | 5 | 6 => { self.take(4)?; }
            8 => { let l = self.u64()? as usize; self.take(l)?; }
            10 | 11 | 12 => { self.take(8)?; }
            _ => return Err("unknown GGUF array element type"),
        }
        Ok(())
    }

    fn value(&mut self, key: &str, vtype: u32) -> Result<MetaValue, &'static str> {
        Ok(match vtype {
            0 => MetaValue::U8(self.u8()?),
            1 => MetaValue::I8(self.i8()?),
            2 => MetaValue::U16(self.u16()?),
            3 => MetaValue::I16(self.i16()?),
            4 => MetaValue::U32(self.u32()?),
            5 => MetaValue::I32(self.i32()?),
            6 => MetaValue::F32(self.f32()?),
            7 => MetaValue::Bool(self.u8()? != 0),
            8 => MetaValue::Str(self.string()?),
            9 => {
                let elem_type = self.u32()?;
                let count = self.u64()? as usize;
                // Only materialize string vocabulary arrays (keep kernel heap tiny)
                if elem_type == 8 && key == "tokenizer.ggml.tokens" && count <= 262_144 {
                    let mut out = Vec::with_capacity(count);
                    for _ in 0..count {
                        out.push(self.string()?);
                    }
                    MetaValue::ArrayStr(out)
                } else {
                    for _ in 0..count {
                        self.skip_scalar(elem_type)?;
                    }
                    MetaValue::ArraySkipped(count)
                }
            }
            10 => MetaValue::U64(self.u64()?),
            11 => MetaValue::I64(self.i64()?),
            12 => MetaValue::F64(self.f64()?),
            _ => return Err("unsupported GGUF metadata value type"),
        })
    }
}

impl<'a> GgufModel<'a> {
    pub fn parse(raw: &'a [u8]) -> Result<Self, &'static str> {
        let mut cur = Cursor::new(raw);
        let magic = cur.take(4)?;
        if magic != GGUF_MAGIC {
            return Err("invalid GGUF magic header");
        }
        let version = cur.u32()?;
        if version < 2 || version > 3 {
            return Err("unsupported GGUF version (expected 2 or 3)");
        }
        let n_tensors = cur.u64()? as usize;
        let n_kv = cur.u64()? as usize;
        if n_tensors > 65_536 || n_kv > 65_536 {
            return Err("implausible GGUF header counts");
        }

        let mut alignment = DEFAULT_ALIGNMENT;
        let mut metadata = Vec::with_capacity(n_kv);
        for _ in 0..n_kv {
            let key = cur.string()?;
            let vtype = cur.u32()?;
            let val = cur.value(&key, vtype)?;
            if key == "general.alignment" {
                if let Some(a) = val.as_u32() {
                    if a >= 1 && a.is_power_of_two() {
                        alignment = a as usize;
                    }
                }
            }
            metadata.push((key, val));
        }

        let mut tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = cur.string()?;
            let n_dims = cur.u32()? as usize;
            if n_dims > 8 {
                return Err("too many tensor dimensions");
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cur.u64()?);
            }
            let ggml_type = GgmlType::from_u32(cur.u32()?);
            let offset = cur.u64()?;
            let n_elems = dims.iter().fold(1usize, |a, &d| a.saturating_mul(d as usize));
            let b_el = ggml_type.block_elems();
            let b_sz = ggml_type.block_bytes();
            let n_blocks = n_elems.checked_add(b_el - 1).ok_or("tensor element count overflows")? / b_el;
            let byte_len = n_blocks.saturating_mul(b_sz);
            tensors.push(TensorInfo { name, dims, ggml_type, offset, byte_len });
        }

        let rem = cur.pos % alignment;
        let data_offset = if rem == 0 { cur.pos } else { cur.pos + (alignment - rem) };
        if data_offset > raw.len() {
            return Err("GGUF data section offset exceeds buffer");
        }

        Ok(Self { version, alignment, data_offset, metadata, tensors, raw })
    }

    pub fn meta(&self, key: &str) -> Option<&MetaValue> {
        self.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn arch(&self) -> &str {
        self.meta("general.architecture").and_then(|v| v.as_str()).unwrap_or("llama")
    }

    pub fn vocab(&self) -> Option<&[String]> {
        match self.meta("tokenizer.ggml.tokens") {
            Some(MetaValue::ArrayStr(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    pub fn tensor_bytes(&self, info: &TensorInfo) -> Result<&'a [u8], &'static str> {
        let start = self.data_offset.checked_add(info.offset as usize).ok_or("tensor start overflow")?;
        let end = start.checked_add(info.byte_len).ok_or("tensor end overflow")?;
        if end > self.raw.len() {
            return Err("tensor payload out of bounds");
        }
        Ok(&self.raw[start..end])
    }
}
