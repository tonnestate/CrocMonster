//! Translation of stored German facts into the processing language zh (owner 2026-12-31, ledger/q16 §8): long German
//! inputs need ~26 % fewer Qwen tokens in Chinese. Translated once per fact text (`crocmonster translate-facts`), so the
//! cost is paid at import, not per question. Engine: OPUS-MT de→zh (Helsinki-NLP/opus-mt-de-ZH, Apache-2.0, Marian
//! 6+6 layers) run by candle-transformers (Apache-2.0/MIT), greedy decoding, sentence by sentence. The owner accepts
//! translation errors (the model has to cope); the German text stays the searched and quoted source.
//! Model files in DIR: config.json, vocab.json, source.spm, model.safetensors (provisioned by install.sh, CROC_MT=DIR).
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_transformers::models::marian::{Config, MTModel};
use std::collections::HashMap;
use unicode_normalization::UnicodeNormalization;

pub struct Translator { model: MTModel, cfg: Config, vocab: HashMap<String, u32>, inv: HashMap<u32, String>, pieces: HashMap<String, f32>, prefix: u32 }

fn varint(b: &[u8], i: &mut usize) -> Option<u64> {
    let (mut v, mut s) = (0u64, 0);
    loop { let x = *b.get(*i)?; *i += 1; v |= ((x & 0x7f) as u64) << s; if x < 0x80 { return Some(v) } s += 7 }
}
/// Pieces of a SentencePiece ModelProto (field 1: piece {1: text, 2: score, 3: type}); normal (1) and user (4) pieces.
fn spm(b: &[u8]) -> Option<HashMap<String, f32>> {
    let (mut i, mut out) = (0, HashMap::new());
    while i < b.len() {
        let k = varint(b, &mut i)?;
        match k & 7 {
            0 => { varint(b, &mut i)?; }
            1 => i += 8,
            5 => i += 4,
            2 => {
                let n = varint(b, &mut i)? as usize; let m = b.get(i..i + n)?; i += n;
                if k >> 3 != 1 { continue }
                let (mut j, mut p) = (0, (String::new(), 0f32, 1u64));
                while j < m.len() {
                    let k = varint(m, &mut j)?;
                    match (k >> 3, k & 7) {
                        (1, 2) => { let n = varint(m, &mut j)? as usize; p.0 = String::from_utf8_lossy(m.get(j..j + n)?).into(); j += n }
                        (2, 5) => { p.1 = f32::from_le_bytes(m.get(j..j + 4)?.try_into().ok()?); j += 4 }
                        (3, 0) => p.2 = varint(m, &mut j)?,
                        (_, 0) => { varint(m, &mut j)?; }
                        (_, 5) => j += 4,
                        (_, 1) => j += 8,
                        _ => { let n = varint(m, &mut j)? as usize; j += n }
                    }
                }
                if p.2 == 1 || p.2 == 4 { out.insert(p.0, p.1); }
            }
            _ => return None,
        }
    }
    Some(out)
}
/// Unigram Viterbi segmentation (SentencePiece), NFKC as an approximation of the model's normalizer.
fn segment(text: &str, pieces: &HashMap<String, f32>) -> Vec<String> {
    let s = format!("▁{}", text.nfkc().collect::<String>().split_whitespace().collect::<Vec<_>>().join("▁"));
    let c: Vec<char> = s.chars().collect();
    let mut best = vec![(f32::NEG_INFINITY, 0usize); c.len() + 1];
    best[0].0 = 0.0;
    for e in 1..=c.len() {
        for b in e.saturating_sub(24)..e {
            let w: String = c[b..e].iter().collect();
            let sc = match pieces.get(&w) { Some(&v) => v, None if e - b == 1 => -100.0, None => continue };
            if best[b].0 + sc > best[e].0 { best[e] = (best[b].0 + sc, b) }
        }
    }
    let (mut e, mut out) = (c.len(), vec![]);
    while e > 0 { let b = best[e].1; out.push(c[b..e].iter().collect::<String>()); e = b }
    out.reverse();
    out
}
/// Sentences of one paragraph: split after . ! ? when the next word starts with an upper-case letter.
pub fn sentences(p: &str) -> Vec<&str> {
    let (mut out, mut start) = (vec![], 0);
    let ch: Vec<(usize, char)> = p.char_indices().collect();
    for w in ch.windows(3) {
        if matches!(w[0].1, '.' | '!' | '?') && w[1].1.is_whitespace() && (w[2].1.is_uppercase() || w[2].1 == '„') {
            out.push(p[start..w[1].0].trim()); start = w[2].0;
        }
    }
    out.push(p[start..].trim());
    out.into_iter().filter(|s| !s.is_empty()).collect()
}

impl Translator {
    pub fn load(dir: &str) -> Result<Translator, String> {
        let rd = |f: &str| std::fs::read(format!("{dir}/{f}")).map_err(|e| format!("{dir}/{f}: {e}"));
        let cj: serde_json::Value = serde_json::from_slice(&rd("config.json")?).map_err(|e| e.to_string())?;
        let u = |k: &str| cj[k].as_u64().map(|x| x as usize).ok_or(format!("config.json: {k}"));
        let cfg = Config {
            vocab_size: u("vocab_size")?, decoder_vocab_size: Some(u("decoder_vocab_size").or(u("vocab_size"))?), max_position_embeddings: u("max_position_embeddings")?,
            encoder_layers: u("encoder_layers")?, encoder_ffn_dim: u("encoder_ffn_dim")?, encoder_attention_heads: u("encoder_attention_heads")?,
            decoder_layers: u("decoder_layers")?, decoder_ffn_dim: u("decoder_ffn_dim")?, decoder_attention_heads: u("decoder_attention_heads")?,
            use_cache: true, is_encoder_decoder: true, activation_function: candle_nn::Activation::Silu, d_model: u("d_model")?,
            decoder_start_token_id: u("decoder_start_token_id")? as u32, scale_embedding: true, pad_token_id: u("pad_token_id")? as u32,
            eos_token_id: u("eos_token_id")? as u32, forced_eos_token_id: 0, share_encoder_decoder_embeddings: true };
        // SAFETY: the weights file is memory-mapped read-only and not modified while the translator lives
        let vb = unsafe { candle_nn::VarBuilder::from_mmaped_safetensors(&[format!("{dir}/model.safetensors")], DType::F32, &Device::Cpu) }.map_err(|e| e.to_string())?;
        let model = MTModel::new(&cfg, vb).map_err(|e| e.to_string())?;
        let vocab: HashMap<String, u32> = serde_json::from_slice(&rd("vocab.json")?).map_err(|e| e.to_string())?;
        let inv = vocab.iter().map(|(k, v)| (*v, k.clone())).collect();
        let pieces = spm(&rd("source.spm")?).ok_or("source.spm: not a SentencePiece model")?;
        let prefix = *vocab.get(">>zh_cn<<").ok_or("vocab.json: no >>zh_cn<< target token")?;
        Ok(Translator { model, cfg, vocab, inv, pieces, prefix })
    }
    /// One sentence, greedy; output length capped at twice the input pieces + 16.
    pub fn sentence(&mut self, s: &str) -> Result<String, String> {
        let e = |x: candle_core::Error| x.to_string();
        let unk = self.vocab.get("<unk>").copied().unwrap_or(1);
        let mut ids = vec![self.prefix];
        ids.extend(segment(s, &self.pieces).iter().map(|p| *self.vocab.get(p).unwrap_or(&unk)));
        ids.push(self.cfg.eos_token_id);
        let enc = self.model.encoder().forward(&Tensor::new(ids.as_slice(), &Device::Cpu).map_err(e)?.unsqueeze(0).map_err(e)?, 0).map_err(e)?;
        let (mut out, mut toks) = (vec![self.cfg.decoder_start_token_id], vec![]);
        for step in 0..2 * ids.len() + 16 {
            let ctx = if step == 0 { &out[..] } else { &out[out.len() - 1..] };
            let logits = self.model.decode(&Tensor::new(ctx, &Device::Cpu).map_err(e)?.unsqueeze(0).map_err(e)?, &enc, out.len() - ctx.len()).map_err(e)?;
            let l = logits.squeeze(0).map_err(e)?;
            let mut v: Vec<f32> = l.i(l.dim(0).map_err(e)? - 1).map_err(e)?.to_vec1().map_err(e)?;
            v[self.cfg.pad_token_id as usize] = f32::NEG_INFINITY;
            let nx = v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|x| x.0 as u32).unwrap_or(self.cfg.eos_token_id);
            if nx == self.cfg.eos_token_id { break }
            out.push(nx); toks.push(nx);
        }
        self.model.reset_kv_cache();
        Ok(toks.iter().filter_map(|t| self.inv.get(t)).cloned().collect::<String>().replace('▁', " ").trim().to_string())
    }
    /// A whole text: paragraphs kept, sentences translated one by one and joined without spaces (Chinese).
    pub fn text(&mut self, t: &str) -> Result<String, String> {
        let mut out = vec![];
        for p in t.lines() {
            let mut q = String::new();
            for s in sentences(p) { q.push_str(&self.sentence(s)?); }
            out.push(q);
        }
        Ok(out.join("\n"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sentences_split_at_sentence_ends_only() {
        assert_eq!(sentences("Der Rhein ist 1.232,7 km lang. Er mündet u. a. in die Nordsee. Quelle: Graubünden"),
                   ["Der Rhein ist 1.232,7 km lang.", "Er mündet u. a. in die Nordsee.", "Quelle: Graubünden"]);
    }
    /// With the model (CROC_MT=DIR): one sentence keeps its number.
    #[test]
    #[ignore]
    fn translates_with_model() {
        let mut t = Translator::load(&std::env::var("CROC_MT").unwrap()).unwrap();
        assert!(t.sentence("Der Rhein ist 1232 Kilometer lang.").unwrap().contains("1232"));
    }
}
