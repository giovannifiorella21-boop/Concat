// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Jareer Abdullah

//! Who spoke: speaker embeddings of the clip's sound, clustered, and each
//! caption attributed to a speaker.
//!
//! Concat already ships ONNX Runtime (`concat-infer`) and downloads ONNX
//! graphs the k2-fsa project publishes for sherpa-onnx. Speaker recognition
//! uses that same path: no extra native library, and a Windows x86_64
//! build stays the CPU ONNX Runtime the rest of the app already links.
//!
//! The model is 3D-Speaker's CAM++ trained on Chinese and English
//! (`speech_campplus_sv_zh_en_16k-common_advanced`), about 28 MB, Apache-2.0.
//! It takes 80-bin Kaldi fbank frames and returns a 192-d embedding. Nearby
//! windows of speech are embedded, clustered by cosine distance, and each
//! transcribed segment takes the speaker of the windows that overlap it.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

use concat_core::Halt;
use concat_host::AppDirs;
use concat_infer::ort::value::TensorRef;
use concat_infer::{Model, Options};
use realfft::RealFftPlanner;

use crate::DownloadProgress;
use crate::transcribe::Segment;

/// The model's id, as Settings names it.
pub const ID: &str = "campplus-zh-en-16k";

/// The file on the mirror and on disk.
const FILE: &str = "campplus-zh-en-16k.onnx";

/// Where the bytes come from when Concat's own mirror does not have them.
const UPSTREAM: &str = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx";

/// Size of the download, for the settings row and a missing Content-Length.
pub const BYTES: u64 = 28_281_165;

/// SHA-256 of those bytes.
pub const SHA256: &str = "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b";

/// Sample rate the model hears.
const RATE: usize = 16_000;
/// 25 ms frames.
const FRAME: usize = 400;
/// 10 ms hop.
const HOP: usize = 160;
/// FFT length Kaldi uses for 16 kHz.
const N_FFT: usize = 512;
/// Mel bins.
const MELS: usize = 80;
/// Embedding width.
const DIM: usize = 192;
/// Seconds of sound one embedding is taken from.
const WINDOW: f64 = 1.5;
/// Seconds between those windows.
const HOP_SECONDS: f64 = 0.75;
/// Cosine similarity at which two windows are the same speaker.
const SAME: f32 = 0.55;
/// Speakers a clip is allowed: more than this is almost always a split of one voice.
const MOST_SPEAKERS: usize = 8;

/// Where the model lives: beside the other speech models.
pub fn file(dirs: &AppDirs) -> PathBuf {
    dirs.data.join("whisper-models").join(FILE)
}

/// Whether the model is on disk, whole.
pub fn installed(dirs: &AppDirs) -> bool {
    std::fs::metadata(file(dirs)).is_ok_and(|meta| meta.len() == BYTES)
}

/// The file's name and addresses, for a person who fetches it in a browser.
pub fn sources() -> (String, Vec<String>) {
    (
        FILE.to_owned(),
        concat_host::models::sources(FILE, UPSTREAM),
    )
}

/// Fetches the model if it is not on disk. Blocks: run it on its own thread.
pub fn download(
    dirs: &AppDirs,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(DownloadProgress),
) -> Result<(), Halt> {
    concat_vision::runtime::ready()?;
    let target = file(dirs);
    if installed(dirs) {
        progress(DownloadProgress {
            id: ID.to_owned(),
            received: BYTES,
            total: BYTES,
            unpacking: false,
            done: true,
        });
        return Ok(());
    }
    if let Some(folder) = target.parent() {
        std::fs::create_dir_all(folder)
            .map_err(|error| format!("could not create {}: {error}", folder.display()))?;
    }
    let partial = target.with_extension("onnx.part");
    crate::fetch_model(
        FILE, UPSTREAM, &partial, ID, BYTES, SHA256, cancel, progress,
    )?;
    std::fs::rename(&partial, &target)
        .map_err(|error| format!("could not finish {}: {error}", target.display()))?;
    progress(DownloadProgress {
        id: ID.to_owned(),
        received: BYTES,
        total: BYTES,
        unpacking: false,
        done: true,
    });
    Ok(())
}

/// Removes the model.
pub fn delete(dirs: &AppDirs) -> Result<(), String> {
    let path = file(dirs);
    concat_infer::forget(&path);
    if path.is_file() {
        std::fs::remove_file(&path)
            .map_err(|error| format!("could not remove {}: {error}", path.display()))?;
    }
    Ok(())
}

/// Attributes each segment, and its words, to a speaker heard in `pcm`.
///
/// Speakers are numbered from 1 in the order they first speak. A clip with
/// no usable speech is left as one speaker.
pub fn label(
    dirs: &AppDirs,
    pcm: &[f32],
    segments: &mut [Segment],
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
) -> Result<(), Halt> {
    if segments.is_empty() {
        return Ok(());
    }
    if !installed(dirs) {
        return Err(
            "the speaker recognition model is not downloaded - see Settings > Transcriber".into(),
        );
    }
    concat_vision::runtime::ready()?;
    let path = file(dirs);
    let mut model = Model::open(&path, Options::cpu(concat_infer::threads().min(4)))
        .map_err(|error| format!("could not load the speaker model: {error}"))?;
    let windows = windows_of(pcm, segments);
    if windows.is_empty() {
        for segment in segments.iter_mut() {
            paint(segment, 1);
        }
        return Ok(());
    }
    let fbank = Fbank::new();
    let mut embeddings = Vec::with_capacity(windows.len());
    for (index, window) in windows.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(Halt::Cancelled);
        }
        let start = (window.0 * RATE as f64) as usize;
        let end = ((window.1 * RATE as f64) as usize).min(pcm.len());
        let slice = if start < end { &pcm[start..end] } else { &[] };
        embeddings.push(embed(&mut model, &fbank, slice)?);
        progress((index + 1) as f32 / windows.len() as f32);
    }
    let labels = cluster(&embeddings);
    let speakers = remap(&windows, &labels);
    for segment in segments.iter_mut() {
        let speaker = speaker_of(segment.start, segment.end, &windows, &speakers);
        paint(segment, speaker);
    }
    Ok(())
}

fn paint(segment: &mut Segment, speaker: u32) {
    segment.speaker = Some(speaker);
    for word in &mut segment.words {
        word.speaker = Some(speaker);
    }
}

/// Windows covering the transcribed speech, each `(start, end)` in seconds.
fn windows_of(pcm: &[f32], segments: &[Segment]) -> Vec<(f64, f64)> {
    let duration = pcm.len() as f64 / RATE as f64;
    let mut spans: Vec<(f64, f64)> = segments
        .iter()
        .map(|segment| (segment.start.max(0.0), segment.end.min(duration)))
        .filter(|(start, end)| end - start >= 0.25)
        .collect();
    if spans.is_empty() {
        return Vec::new();
    }
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut merged: Vec<(f64, f64)> = Vec::new();
    for span in spans {
        if let Some(last) = merged.last_mut()
            && span.0 <= last.1 + 0.3
        {
            last.1 = last.1.max(span.1);
        } else {
            merged.push(span);
        }
    }
    let mut windows = Vec::new();
    for (start, end) in merged {
        if end - start <= WINDOW {
            windows.push((start, end));
            continue;
        }
        let mut at = start;
        while at + 0.4 < end {
            let stop = (at + WINDOW).min(end);
            windows.push((at, stop));
            if stop >= end {
                break;
            }
            at += HOP_SECONDS;
        }
    }
    windows
}

fn speaker_of(start: f64, end: f64, windows: &[(f64, f64)], speakers: &[u32]) -> u32 {
    let mut votes = [0.0f64; MOST_SPEAKERS + 1];
    for (window, speaker) in windows.iter().zip(speakers) {
        let overlap = (end.min(window.1) - start.max(window.0)).max(0.0);
        if overlap > 0.0 {
            let slot = (*speaker as usize).min(MOST_SPEAKERS);
            votes[slot] += overlap;
        }
    }
    votes
        .iter()
        .enumerate()
        .skip(1)
        .max_by(|a, b| a.1.total_cmp(b.1))
        .filter(|(_, vote)| **vote > 0.0)
        .map(|(speaker, _)| speaker as u32)
        .unwrap_or(1)
}

fn embed(model: &mut Model, fbank: &Fbank, pcm: &[f32]) -> Result<Vec<f32>, Halt> {
    let (frames, count) = fbank.features(pcm);
    if count == 0 {
        return Ok(vec![0.0; DIM]);
    }
    model
        .run(|session| {
            let fail = |error: concat_infer::ort::Error| format!("speakers: {error}");
            let outputs = session
                .run(concat_infer::ort::inputs![
                    TensorRef::from_array_view(([1usize, count, MELS], frames.as_slice()))
                        .map_err(fail)?,
                ])
                .map_err(fail)?;
            let (_shape, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|error| format!("speakers: {error}"))?;
            let mut out = data.iter().copied().take(DIM).collect::<Vec<_>>();
            if out.len() < DIM {
                out.resize(DIM, 0.0);
            }
            l2_normalize(&mut out);
            Ok(out)
        })
        .map_err(Halt::from)
}

fn l2_normalize(values: &mut [f32]) {
    let norm = values.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 1e-8 {
        for value in values {
            *value /= norm;
        }
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Agglomerative clustering: merge the closest pair while they still sound
/// like one speaker, and never keep more than [`MOST_SPEAKERS`] voices.
fn cluster(embeddings: &[Vec<f32>]) -> Vec<usize> {
    let n = embeddings.len();
    let mut parent: Vec<usize> = (0..n).collect();
    loop {
        let roots = roots_of(&parent);
        let groups = unique_count(&roots);
        let mut best = None;
        for i in 0..n {
            for j in (i + 1)..n {
                if roots[i] == roots[j] {
                    continue;
                }
                let sim = cluster_similarity(embeddings, &roots, roots[i], roots[j]);
                if best.is_none_or(|(_, _, score)| sim > score) {
                    best = Some((roots[i], roots[j], sim));
                }
            }
        }
        let Some((a, b, sim)) = best else {
            break;
        };
        if sim < SAME && groups <= MOST_SPEAKERS {
            break;
        }
        parent[b] = a;
        if groups <= 1 {
            break;
        }
    }
    roots_of(&parent)
}

fn roots_of(parent: &[usize]) -> Vec<usize> {
    (0..parent.len())
        .map(|mut i| {
            while parent[i] != i {
                i = parent[i];
            }
            i
        })
        .collect()
}

fn unique_count(roots: &[usize]) -> usize {
    let mut seen = roots.to_vec();
    seen.sort_unstable();
    seen.dedup();
    seen.len()
}

fn cluster_similarity(embeddings: &[Vec<f32>], roots: &[usize], a: usize, b: usize) -> f32 {
    let mut sum = 0.0;
    let mut count = 0.0;
    for i in 0..embeddings.len() {
        if roots[i] != a {
            continue;
        }
        for j in 0..embeddings.len() {
            if roots[j] != b {
                continue;
            }
            sum += cosine(&embeddings[i], &embeddings[j]);
            count += 1.0;
        }
    }
    if count == 0.0 { 0.0 } else { sum / count }
}

/// Cluster ids as speakers numbered from 1 in the order they first speak.
fn remap(windows: &[(f64, f64)], labels: &[usize]) -> Vec<u32> {
    let mut order = Vec::new();
    let mut out = Vec::with_capacity(labels.len());
    let mut indexed: Vec<(usize, f64)> = windows
        .iter()
        .enumerate()
        .map(|(i, window)| (i, window.0))
        .collect();
    indexed.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut assigned = vec![0u32; labels.len()];
    for (index, _) in indexed {
        let label = labels[index];
        let speaker = if let Some(found) = order.iter().position(|seen| *seen == label) {
            (found + 1) as u32
        } else {
            order.push(label);
            order.len() as u32
        };
        assigned[index] = speaker.min(MOST_SPEAKERS as u32);
    }
    out.extend(assigned);
    out
}

/// Kaldi-style 80-bin log fbank, global-mean normalised: what CAM++ was trained on.
struct Fbank {
    window: Vec<f32>,
    filters: Vec<Vec<f32>>,
    fft: std::sync::Arc<dyn realfft::RealToComplex<f32>>,
}

impl Fbank {
    fn new() -> Fbank {
        // Povey window: Hann raised to 0.85, Kaldi's default.
        let window = (0..FRAME)
            .map(|i| {
                let hann =
                    0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (FRAME - 1) as f64).cos();
                hann.powf(0.85) as f32
            })
            .collect();
        Fbank {
            window,
            filters: kaldi_filters(),
            fft: RealFftPlanner::<f32>::new().plan_fft_forward(N_FFT),
        }
    }

    /// `[frames, MELS]` row-major, and the frame count.
    fn features(&self, pcm: &[f32]) -> (Vec<f32>, usize) {
        if pcm.len() < FRAME {
            return (Vec::new(), 0);
        }
        // Kaldi hears 16-bit samples, not ±1.
        let mut samples: Vec<f32> = pcm
            .iter()
            .map(|sample| {
                if sample.is_finite() {
                    *sample * 32768.0
                } else {
                    0.0
                }
            })
            .collect();
        let mean = samples.iter().sum::<f32>() / samples.len() as f32;
        for sample in &mut samples {
            *sample -= mean;
        }
        let frames = 1 + (samples.len() - FRAME) / HOP;
        let mut out = vec![0.0f32; frames * MELS];
        let mut input = self.fft.make_input_vec();
        let mut spectrum = self.fft.make_output_vec();
        let mut scratch = self.fft.make_scratch_vec();
        let mut power = vec![0.0f32; N_FFT / 2 + 1];
        for frame in 0..frames {
            input.iter_mut().for_each(|x| *x = 0.0);
            let start = frame * HOP;
            let mut previous = samples[start];
            for k in 0..FRAME {
                let sample = samples[start + k];
                let emphasised = if k == 0 {
                    sample - 0.97 * sample
                } else {
                    sample - 0.97 * previous
                };
                previous = sample;
                input[k] = emphasised * self.window[k];
            }
            if self
                .fft
                .process_with_scratch(&mut input, &mut spectrum, &mut scratch)
                .is_err()
            {
                continue;
            }
            for (p, c) in power.iter_mut().zip(&spectrum) {
                *p = c.re * c.re + c.im * c.im;
            }
            for (bin, filter) in self.filters.iter().enumerate() {
                let energy: f32 = filter.iter().zip(&power).map(|(w, p)| w * p).sum();
                out[frame * MELS + bin] = energy.max(1e-10).ln();
            }
        }
        // Global mean over time, per bin: 3D-Speaker's `feature_normalize_type`.
        for bin in 0..MELS {
            let mut sum = 0.0;
            for frame in 0..frames {
                sum += out[frame * MELS + bin];
            }
            let mean = sum / frames as f32;
            for frame in 0..frames {
                out[frame * MELS + bin] -= mean;
            }
        }
        (out, frames)
    }
}

fn kaldi_filters() -> Vec<Vec<f32>> {
    let nyquist = RATE as f32 / 2.0;
    let low = 20.0f32;
    let high = nyquist;
    let mel = |hz: f32| 1127.0 * (1.0 + hz / 700.0).ln();
    let low_mel = mel(low);
    let high_mel = mel(high);
    let bins = N_FFT / 2 + 1;
    let mut filters = vec![vec![0.0f32; bins]; MELS];
    let hz_of = |bin: usize| bin as f32 * RATE as f32 / N_FFT as f32;
    for (m, filter) in filters.iter_mut().enumerate() {
        let left = low_mel + (high_mel - low_mel) * m as f32 / (MELS + 1) as f32;
        let centre = low_mel + (high_mel - low_mel) * (m + 1) as f32 / (MELS + 1) as f32;
        let right = low_mel + (high_mel - low_mel) * (m + 2) as f32 / (MELS + 1) as f32;
        for (bin, weight) in filter.iter_mut().enumerate() {
            let hz_mel = mel(hz_of(bin));
            *weight = if hz_mel > left && hz_mel < right {
                if hz_mel <= centre {
                    (hz_mel - left) / (centre - left)
                } else {
                    (right - hz_mel) / (right - centre)
                }
            } else {
                0.0
            };
        }
    }
    filters
}

/// The checker's engine table: `id` is the file name, `sha256` the digest.
#[allow(dead_code)]
struct KnownModel {
    id: &'static str,
    sha256: &'static str,
}

#[allow(dead_code)]
const FILES: &[KnownModel] = &[KnownModel {
    id: "campplus-zh-en-16k.onnx",
    sha256: "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b",
}];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::words::Word;

    #[test]
    fn fbank_of_a_tone_has_eighty_bins() {
        let pcm: Vec<f32> = (0..RATE)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / RATE as f32).sin() * 0.2)
            .collect();
        let (frames, count) = Fbank::new().features(&pcm);
        assert!(count > 90);
        assert_eq!(frames.len(), count * MELS);
        assert!(frames.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn two_distant_voices_become_two_speakers() {
        let mut a = vec![1.0, 0.0, 0.0];
        let mut b = vec![0.0, 1.0, 0.0];
        l2_normalize(&mut a);
        l2_normalize(&mut b);
        let labels = cluster(&[a.clone(), a.clone(), b.clone(), b]);
        assert_eq!(labels[0], labels[1]);
        assert_eq!(labels[2], labels[3]);
        assert_ne!(labels[0], labels[2]);
    }

    #[test]
    fn speakers_are_numbered_in_the_order_they_first_speak() {
        let windows = [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)];
        let speakers = remap(&windows, &[7, 7, 3]);
        assert_eq!(speakers, vec![1, 1, 2]);
    }

    #[test]
    fn a_segment_takes_the_speaker_who_covers_most_of_it() {
        let windows = [(0.0, 1.0), (0.8, 2.0)];
        let speakers = [1, 2];
        assert_eq!(speaker_of(0.0, 0.7, &windows, &speakers), 1);
        assert_eq!(speaker_of(1.1, 2.0, &windows, &speakers), 2);
    }

    #[test]
    fn painting_a_segment_paints_its_words() {
        let mut segment = Segment {
            start: 0.0,
            end: 1.0,
            text: "Hello".into(),
            words: vec![Word {
                start: 0.0,
                end: 1.0,
                text: "Hello".into(),
                confidence: 1.0,
                keyword: false,
                speaker: None,
            }],
            speaker: None,
        };
        paint(&mut segment, 2);
        assert_eq!(segment.speaker, Some(2));
        assert_eq!(segment.words[0].speaker, Some(2));
    }
}
