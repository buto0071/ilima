use std::fs::File;
use std::io::{BufReader, Read, Seek};

/// Lightweight GGUF header metadata used for KV cache sizing and MoE overflow planning.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GgufMeta {
    pub architecture: String,
    pub block_count: u32,
    pub head_count_kv: u32,
    pub key_length: u32,
    pub value_length: u32,
    pub embedding_length: u32,
    pub expert_count: u32,
    pub expert_used_count: u32,
    pub full_attention_interval: u32,
}

impl GgufMeta {
    pub fn is_moe(&self) -> bool {
        self.expert_count > 1
    }

    /// Number of layers that hold a full attention KV cache.
    /// Hybrid recurrent/attention models (e.g. Qwen3.5/3.8) store KV only every
    /// `full_attention_interval` blocks.
    pub fn kv_layer_count(&self) -> u32 {
        if self.full_attention_interval > 1 {
            (self.block_count / self.full_attention_interval).max(1)
        } else {
            self.block_count
        }
    }
}

const MAX_KV_COUNT: u64 = 65_536;
const MAX_STRING_LEN: u64 = 16 * 1024 * 1024;

fn read_u32_le<R: Read>(r: &mut R) -> Option<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).ok()?;
    Some(u32::from_le_bytes(b))
}

fn read_u64_le<R: Read>(r: &mut R) -> Option<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).ok()?;
    Some(u64::from_le_bytes(b))
}

fn read_gguf_string<R: Read>(r: &mut R) -> Option<String> {
    let len = read_u64_le(r)?;
    if len > MAX_STRING_LEN {
        return None;
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf).ok()?;
    String::from_utf8(buf).ok()
}

fn skip_gguf_string<R: Read + Seek>(r: &mut R) -> Option<()> {
    let len = read_u64_le(r)?;
    if len > i64::MAX as u64 {
        return None;
    }
    r.seek_relative(len as i64).ok()
}

fn scalar_size(vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => Some(1),  // u8, i8, bool
        2 | 3 => Some(2),      // u16, i16
        4 | 5 | 6 => Some(4),  // u32, i32, f32
        10 | 11 | 12 => Some(8), // u64, i64, f64
        _ => None,
    }
}

fn read_uint_scalar<R: Read>(r: &mut R, vtype: u32) -> Option<u32> {
    match vtype {
        0 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b).ok()?;
            Some(b[0] as u32)
        }
        1 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b).ok()?;
            Some((b[0] as i8).max(0) as u32)
        }
        2 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b).ok()?;
            Some(u16::from_le_bytes(b) as u32)
        }
        3 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b).ok()?;
            Some(i16::from_le_bytes(b).max(0) as u32)
        }
        4 => read_u32_le(r),
        5 => {
            let mut b = [0u8; 4];
            r.read_exact(&mut b).ok()?;
            Some(i32::from_le_bytes(b).max(0) as u32)
        }
        10 => read_u64_le(r).map(|v| v.min(u32::MAX as u64) as u32),
        11 => {
            let mut b = [0u8; 8];
            r.read_exact(&mut b).ok()?;
            let v = i64::from_le_bytes(b);
            Some(v.max(0).min(u32::MAX as i64) as u32)
        }
        _ => None,
    }
}

fn skip_gguf_value<R: Read + Seek>(r: &mut R, vtype: u32, depth: u8) -> Option<()> {
    if depth > 8 {
        return None;
    }
    if let Some(sz) = scalar_size(vtype) {
        return r.seek_relative(sz as i64).ok();
    }
    match vtype {
        8 => skip_gguf_string(r),
        9 => {
            let elem_type = read_u32_le(r)?;
            let count = read_u64_le(r)?;
            if let Some(sz) = scalar_size(elem_type) {
                let bytes = count.checked_mul(sz)?;
                if bytes > i64::MAX as u64 {
                    return None;
                }
                r.seek_relative(bytes as i64).ok()
            } else {
                for _ in 0..count {
                    skip_gguf_value(r, elem_type, depth + 1)?;
                }
                Some(())
            }
        }
        _ => None,
    }
}

/// Reads architecture, layer/KV head dims, and MoE expert metadata from a GGUF v2/v3 header.
/// Returns `None` if the file does not exist, is not valid GGUF, or has an unexpected encoding.
pub fn read_gguf_meta(path: &str) -> Option<GgufMeta> {
    let file = File::open(path).ok()?;
    let mut r = BufReader::with_capacity(64 * 1024, file);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).ok()?;
    if &magic != b"GGUF" {
        return None;
    }

    let version = read_u32_le(&mut r)?;
    if version != 2 && version != 3 {
        return None;
    }

    let _tensor_count = read_u64_le(&mut r)?;
    let kv_count = read_u64_le(&mut r)?;
    if kv_count > MAX_KV_COUNT {
        return None;
    }

    let mut meta = GgufMeta::default();

    for _ in 0..kv_count {
        let key = read_gguf_string(&mut r)?;
        let vtype = read_u32_le(&mut r)?;

        if key == "general.architecture" && vtype == 8 {
            meta.architecture = read_gguf_string(&mut r)?;
        } else if key.ends_with(".block_count") {
            if let Some(v) = read_uint_scalar(&mut r, vtype) {
                meta.block_count = v;
            } else {
                skip_gguf_value(&mut r, vtype, 0)?;
            }
        } else if key.ends_with(".attention.head_count_kv") {
            if let Some(v) = read_uint_scalar(&mut r, vtype) {
                meta.head_count_kv = v;
            } else {
                skip_gguf_value(&mut r, vtype, 0)?;
            }
        } else if key.ends_with(".attention.key_length") {
            if let Some(v) = read_uint_scalar(&mut r, vtype) {
                meta.key_length = v;
            } else {
                skip_gguf_value(&mut r, vtype, 0)?;
            }
        } else if key.ends_with(".attention.value_length") {
            if let Some(v) = read_uint_scalar(&mut r, vtype) {
                meta.value_length = v;
            } else {
                skip_gguf_value(&mut r, vtype, 0)?;
            }
        } else if key.ends_with(".embedding_length") {
            if let Some(v) = read_uint_scalar(&mut r, vtype) {
                meta.embedding_length = v;
            } else {
                skip_gguf_value(&mut r, vtype, 0)?;
            }
        } else if key.ends_with(".expert_count") {
            if let Some(v) = read_uint_scalar(&mut r, vtype) {
                meta.expert_count = v;
            } else {
                skip_gguf_value(&mut r, vtype, 0)?;
            }
        } else if key.ends_with(".expert_used_count") {
            if let Some(v) = read_uint_scalar(&mut r, vtype) {
                meta.expert_used_count = v;
            } else {
                skip_gguf_value(&mut r, vtype, 0)?;
            }
        } else if key.ends_with(".full_attention_interval") {
            if let Some(v) = read_uint_scalar(&mut r, vtype) {
                meta.full_attention_interval = v;
            } else {
                skip_gguf_value(&mut r, vtype, 0)?;
            }
        } else {
            skip_gguf_value(&mut r, vtype, 0)?;
        }
    }

    // Common GGUF fallback when head_count_kv is specified without explicit key/value length
    if meta.head_count_kv > 0 {
        if meta.key_length == 0 {
            meta.key_length = 128;
        }
        if meta.value_length == 0 {
            meta.value_length = 128;
        }
    }

    Some(meta)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn push_kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
        push_str(buf, key);
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(buf, val);
    }

    fn push_kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
        push_str(buf, key);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    }

    fn push_kv_u32_array(buf: &mut Vec<u8>, key: &str, vals: &[u32]) {
        push_str(buf, key);
        buf.extend_from_slice(&9u32.to_le_bytes()); // array
        buf.extend_from_slice(&4u32.to_le_bytes()); // u32 elem
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn push_kv_str_array(buf: &mut Vec<u8>, key: &str, vals: &[&str]) {
        push_str(buf, key);
        buf.extend_from_slice(&9u32.to_le_bytes()); // array
        buf.extend_from_slice(&8u32.to_le_bytes()); // string elem
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for v in vals {
            push_str(buf, v);
        }
    }

    fn write_temp_gguf(name: &str, kv_count: u64, kv_bytes: &[u8]) -> std::path::PathBuf {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("ilima_gguf_{}_{}.gguf", name, stamp));
        let mut f = File::create(&path).unwrap();
        f.write_all(b"GGUF").unwrap();
        f.write_all(&3u32.to_le_bytes()).unwrap(); // version 3
        f.write_all(&0u64.to_le_bytes()).unwrap(); // tensor count
        f.write_all(&kv_count.to_le_bytes()).unwrap();
        f.write_all(kv_bytes).unwrap();
        path
    }

    #[test]
    fn test_read_gguf_meta_dense() {
        let mut kv = Vec::new();
        push_kv_str(&mut kv, "general.architecture", "qwen2");
        push_kv_u32(&mut kv, "qwen2.block_count", 64);
        push_kv_u32(&mut kv, "qwen2.attention.head_count_kv", 8);
        push_kv_u32(&mut kv, "qwen2.attention.key_length", 128);
        push_kv_u32(&mut kv, "qwen2.attention.value_length", 128);
        push_kv_u32(&mut kv, "qwen2.embedding_length", 5120);

        let path = write_temp_gguf("dense", 6, &kv);
        let meta = read_gguf_meta(&path.to_string_lossy()).expect("dense gguf meta");
        let _ = std::fs::remove_file(&path);

        assert_eq!(meta.architecture, "qwen2");
        assert_eq!(meta.block_count, 64);
        assert_eq!(meta.head_count_kv, 8);
        assert_eq!(meta.key_length, 128);
        assert_eq!(meta.value_length, 128);
        assert_eq!(meta.embedding_length, 5120);
        assert_eq!(meta.expert_count, 0);
        assert!(!meta.is_moe());
    }

    #[test]
    fn test_read_gguf_meta_moe_with_arrays() {
        let mut kv = Vec::new();
        push_kv_str(&mut kv, "general.architecture", "qwen3moe");
        push_kv_u32_array(&mut kv, "tokenizer.ggml.scores", &[1, 2, 3, 4]);
        push_kv_str_array(&mut kv, "tokenizer.ggml.tokens", &["<a>", "<b>"]);
        push_kv_u32(&mut kv, "qwen3moe.block_count", 48);
        push_kv_u32(&mut kv, "qwen3moe.attention.head_count_kv", 4);
        push_kv_u32(&mut kv, "qwen3moe.expert_count", 128);
        push_kv_u32(&mut kv, "qwen3moe.expert_used_count", 8);

        let path = write_temp_gguf("moe", 7, &kv);
        let meta = read_gguf_meta(&path.to_string_lossy()).expect("moe gguf meta");
        let _ = std::fs::remove_file(&path);

        assert_eq!(meta.architecture, "qwen3moe");
        assert_eq!(meta.block_count, 48);
        assert_eq!(meta.head_count_kv, 4);
        assert_eq!(meta.key_length, 128); // fallback default
        assert_eq!(meta.value_length, 128); // fallback default
        assert_eq!(meta.expert_count, 128);
        assert_eq!(meta.expert_used_count, 8);
        assert!(meta.is_moe());
    }

    #[test]
    fn test_read_gguf_meta_hybrid_full_attention_interval() {
        let mut kv = Vec::new();
        push_kv_str(&mut kv, "general.architecture", "qwen35");
        push_kv_u32(&mut kv, "qwen35.block_count", 65);
        push_kv_u32(&mut kv, "qwen35.attention.head_count_kv", 4);
        push_kv_u32(&mut kv, "qwen35.attention.key_length", 256);
        push_kv_u32(&mut kv, "qwen35.attention.value_length", 256);
        push_kv_u32(&mut kv, "qwen35.full_attention_interval", 4);

        let path = write_temp_gguf("hybrid", 6, &kv);
        let meta = read_gguf_meta(&path.to_string_lossy()).expect("hybrid gguf meta");
        let _ = std::fs::remove_file(&path);

        assert_eq!(meta.architecture, "qwen35");
        assert_eq!(meta.block_count, 65);
        assert_eq!(meta.full_attention_interval, 4);
        assert_eq!(meta.kv_layer_count(), 16);
    }
}
