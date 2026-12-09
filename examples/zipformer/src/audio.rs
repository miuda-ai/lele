use std::fs::File;
use std::io::Read;

/// Simple WAV file reader for 16kHz mono PCM audio
pub struct WavReader;

impl WavReader {
    /// Load a WAV file and return the audio samples as f32 in [-1, 1] range
    pub fn load(path: &str) -> Result<(Vec<f32>, u32), Box<dyn std::error::Error>> {
        let mut file = File::open(path)?;
        let mut header = vec![0u8; 44]; // Standard WAV header is 44 bytes
        file.read_exact(&mut header)?;

        // Verify RIFF header
        if &header[0..4] != b"RIFF" {
            return Err("Not a valid WAV file (missing RIFF)".into());
        }

        if &header[8..12] != b"WAVE" {
            return Err("Not a valid WAV file (missing WAVE)".into());
        }

        // Parse audio format (bytes 20-21: 1=PCM)
        let audio_format = u16::from_le_bytes([header[20], header[21]]);
        if audio_format != 1 {
            return Err(format!(
                "Unsupported audio format: {} (only PCM supported)",
                audio_format
            )
            .into());
        }

        // Parse number of channels (bytes 22-23)
        let num_channels = u16::from_le_bytes([header[22], header[23]]);

        // Parse sample rate (bytes 24-27)
        let sample_rate = u32::from_le_bytes([header[24], header[25], header[26], header[27]]);

        // Parse bits per sample (bytes 34-35)
        let bits_per_sample = u16::from_le_bytes([header[34], header[35]]);
        if bits_per_sample != 16 {
            return Err(format!(
                "Unsupported bits per sample: {} (only 16-bit PCM supported)",
                bits_per_sample
            )
            .into());
        }

        // Read the data chunk
        let mut data = Vec::new();
        file.read_to_end(&mut data)?;

        // The data chunk header is at bytes 36-39 ("data"), size at 40-43
        if data.len() < 4 {
            return Err("WAV file too short".into());
        }
        let samples_i16: Vec<i16> = data
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();

        // Convert to mono if needed
        let samples_f32: Vec<f32> = if num_channels == 1 {
            samples_i16.iter().map(|&s| s as f32 / 32768.0).collect()
        } else {
            samples_i16
                .chunks(num_channels as usize)
                .map(|ch| {
                    let sum: f32 = ch.iter().map(|&s| s as f32 / 32768.0).sum();
                    sum / num_channels as f32
                })
                .collect()
        };

        Ok((samples_f32, sample_rate))
    }
}
