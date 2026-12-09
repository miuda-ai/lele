//! Loads the Kaldi `am.mvn` global mean/variance file that SenseVoice was
//! trained with: an `<AddShift>` row holding the negated feature means and a
//! `<Rescale>` row holding the per-dimension scales (1/std). Only the first
//! `d` values are used (the file tiles the 80-dim fbank stats to the spliced
//! width).

use std::fs;

fn row_values(text: &str, tag: &str) -> Option<Vec<f32>> {
    // The values follow the `<LearnRateCoef> 0 [ ... ]` line after `tag`.
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        if line.trim_start().starts_with(tag) {
            let values = lines.next()?;
            let start = values.find('[')?;
            let end = values.find(']')?;
            let out: Vec<f32> = values[start + 1..end]
                .split_whitespace()
                .filter_map(|t| t.parse().ok())
                .collect();
            return Some(out);
        }
    }
    None
}

/// Returns `(mean, std)` of length `d` (560 for SenseVoice's spliced fbank).
/// `mean` is the negated `<AddShift>` row; `std` is the reciprocal of the
/// `<Rescale>` row, so `apply_with_stats` computes `(x - mean) / std`.
pub fn load_am_mvn(path: &str) -> Result<(Vec<f32>, Vec<f32>), Box<dyn std::error::Error>> {
    let text = fs::read_to_string(path)?;
    let shift = row_values(&text, "<AddShift>").ok_or("am.mvn: no <AddShift> row")?;
    let rescale = row_values(&text, "<Rescale>").ok_or("am.mvn: no <Rescale> row")?;
    let d = shift.len().min(rescale.len());
    if d == 0 {
        return Err("am.mvn: empty rows".into());
    }
    let mean: Vec<f32> = shift[..d].iter().map(|&v| -v).collect();
    let std: Vec<f32> = rescale[..d].iter().map(|&v| 1.0 / v).collect();
    Ok((mean, std))
}
