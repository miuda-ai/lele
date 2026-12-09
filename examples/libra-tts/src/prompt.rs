//! The Qwen text tokenizer (via the HF `tokenizers` crate) and the
//! two-channel prompt of one utterance.
//!
//! Every prompt position carries a text-channel id and/or a codec-channel
//! id. Layout, P positions:
//!   [style]                                  text = style ids,   codec = -
//!   <|im_start|> assistant \n                text = role ids,    codec = -
//!   6 control positions                      codec = think think_bos lang think_eos voice pad
//!   N text tokens + tts_eos                  codec = pad * (N + 1)
//!   1 position                               codec = bos

use serde_json::Value;

pub struct Tokenizer {
    tok: tokenizers::Tokenizer,
    im_start: i64,
    im_end: i64,
    tts_pad: i64,
    tts_bos: i64,
    tts_eos: i64,
}

impl Tokenizer {
    pub fn new(path: &str, tokens: &Value) -> Self {
        let tok = tokenizers::Tokenizer::from_file(path).expect("tokenizer.json");
        let t = |k: &str| tokens[k].as_i64().expect("token id");
        Self {
            tok,
            im_start: t("im_start"),
            im_end: t("im_end"),
            tts_pad: t("tts_pad"),
            tts_bos: t("tts_bos"),
            tts_eos: t("tts_eos"),
        }
    }

    /// Ids of `<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n`.
    pub fn encode(&self, text: &str) -> Vec<i64> {
        let enc = self
            .tok
            .encode(format!("<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"), false)
            .expect("encode");
        enc.get_ids().iter().map(|&v| v as i64).collect()
    }

    /// Ids of `<|im_start|>user\n{instruction}<|im_end|>\n`.
    pub fn encode_style(&self, instruction: &str) -> Vec<i64> {
        let enc = self
            .tok
            .encode(format!("<|im_start|>user\n{instruction}<|im_end|>\n"), false)
            .expect("encode style");
        enc.get_ids().iter().map(|&v| v as i64).collect()
    }

    pub fn piece_ids(&self, s: &str) -> Vec<i64> {
        let enc = self.tok.encode(s, false).expect("piece encode");
        enc.get_ids().iter().map(|&v| v as i64).collect()
    }

    pub fn token_text(&self, t: i64) -> String {
        self.tok
            .decode(&[t as u32], false)
            .unwrap_or_default()
    }
}

/// The two-channel prompt of one utterance.
pub struct Prompt {
    pub text_ids: Vec<i64>,
    pub text_mask: Vec<f32>,
    pub codec_ids: Vec<i64>,
    pub codec_mask: Vec<f32>,
}

/// `ids`: the Tokenizer.encode output (with the Chinese split applied);
/// `style_ids`: the encode_style output.
pub fn build_prompt(
    ids: &[i64],
    voice_id: i64,
    lang_id: i64,
    style_ids: Option<&[i64]>,
    codec: &Value,
    t: &Tokenizer,
) -> Prompt {
    let (think, think_bos, think_eos, pad, bos) = (
        codec["think"].as_i64().expect("think"),
        codec["think_bos"].as_i64().expect("think_bos"),
        codec["think_eos"].as_i64().expect("think_eos"),
        codec["pad"].as_i64().expect("pad"),
        codec["bos"].as_i64().expect("bos"),
    );
    let mut a = ids.to_vec();
    assert!(a[0] == t.im_start && a[a.len() - 5] == t.im_end, "unexpected template");
    let mut role: Vec<i64> = style_ids.unwrap_or(&[]).to_vec();
    role.extend_from_slice(&a[..3]);
    let text = a[3..a.len() - 5].to_vec();

    let codec_ctrl = [think, think_bos, lang_id, think_eos, voice_id, pad];
    let mut text_ctrl = vec![t.tts_pad; codec_ctrl.len() - 1];
    text_ctrl.push(t.tts_bos);

    let mut t_ids = role.clone();
    t_ids.extend_from_slice(&text_ctrl);
    t_ids.extend_from_slice(&text);
    t_ids.push(t.tts_eos);
    t_ids.push(t.tts_pad);

    let mut c_ids = vec![0i64; role.len()];
    c_ids.extend_from_slice(&codec_ctrl);
    for _ in 0..=text.len() {
        c_ids.push(pad);
    }
    c_ids.push(bos);

    let mut c_mask = vec![0.0f32; role.len()];
    c_mask.extend(std::iter::repeat(1.0f32).take(c_ids.len() - role.len()));

    Prompt {
        text_ids: t_ids.clone(),
        text_mask: vec![1.0f32; t_ids.len()],
        codec_ids: c_ids.clone(),
        codec_mask: c_mask,
    }
}
