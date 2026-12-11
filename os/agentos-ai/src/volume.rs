//! Minimal zero-filesystem raw block volume framing for AgentOS VirtIO-Blk.
//!
//! Layout (all little-endian, sector = 512 bytes, header = 4096 bytes = 8 sectors):
//!   [0..8]     magic = b"AGENTOS1"
//!   [8..12]    version = 1 (u32)
//!   [12..16]   mode: 0 = selftest, 1 = gguf_infer, 2 = simd_bench (u32)
//!   [16..24]   payload_len in bytes (u64)
//!   [24..28]   payload_crc32 (u32)
//!   [28..32]   max_tokens (u32)
//!   [32..36]   prompt_len (u32, <= 512)
//!   [36..40]   reserved (u32)
//!   [40..552]  prompt UTF-8 / token hint bytes
//!   [552..4096] zero padding
//!   [4096..]   raw GGUF model bytes

pub const VOLUME_MAGIC: [u8; 8] = *b"AGENTOS1";
pub const VOLUME_HEADER_SIZE: usize = 4096;
pub const SECTOR_SIZE: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkloadMode {
    SelfTest = 0,
    GgufInfer = 1,
    SimdBench = 2,
}

impl WorkloadMode {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::GgufInfer,
            2 => Self::SimdBench,
            _ => Self::SelfTest,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::SelfTest => "selftest",
            Self::GgufInfer => "gguf_infer",
            Self::SimdBench => "simd_bench",
        }
    }
}

#[derive(Debug, Clone)]
pub struct VolumeHeader {
    pub version: u32,
    pub mode: WorkloadMode,
    pub payload_len: u64,
    pub payload_crc32: u32,
    pub max_tokens: u32,
    pub prompt_len: usize,
    pub prompt_buf: [u8; 512],
}

impl VolumeHeader {
    pub fn parse(raw: &[u8]) -> Result<Self, &'static str> {
        if raw.len() < 552 {
            return Err("volume header buffer too small");
        }
        if raw[0..8] != VOLUME_MAGIC {
            return Err("invalid AGENTOS1 volume magic");
        }
        let version = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        if version != 1 {
            return Err("unsupported volume version");
        }
        let mode = WorkloadMode::from_u32(u32::from_le_bytes(raw[12..16].try_into().unwrap()));
        let payload_len = u64::from_le_bytes(raw[16..24].try_into().unwrap());
        let payload_crc32 = u32::from_le_bytes(raw[24..28].try_into().unwrap());
        let max_tokens = u32::from_le_bytes(raw[28..32].try_into().unwrap());
        let prompt_len = (u32::from_le_bytes(raw[32..36].try_into().unwrap()) as usize).min(512);
        let mut prompt_buf = [0u8; 512];
        prompt_buf[..prompt_len].copy_from_slice(&raw[40..40 + prompt_len]);
        Ok(Self {
            version,
            mode,
            payload_len,
            payload_crc32,
            max_tokens,
            prompt_len,
            prompt_buf,
        })
    }

    pub fn prompt_bytes(&self) -> &[u8] {
        &self.prompt_buf[..self.prompt_len]
    }
}

/// Standard IEEE 802.3 CRC32 (tableless bit-by-bit, zero extra memory).
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}
