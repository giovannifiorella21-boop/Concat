// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Jareer Abdullah

//! Caption translation through an external LLM: natural spoken dialogue,
//! not a word-for-word gloss, with the original timings kept.
//!
//! Gemini is the default: a free key from Google AI Studio is enough for
//! occasional use. Groq is the other free preset, on its OpenAI-compatible
//! endpoint. OpenAI, Anthropic and a custom OpenAI-compatible server
//! (Ollama, LM Studio) sit beside them. The key is kept in a file only
//! this account can read, never in the settings JSON.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use concat_core::Halt;
use concat_host::AppDirs;
use concat_host::net::{self, Trust};
use serde::{Deserialize, Serialize};

use crate::transcribe::Segment;

/// Connect timeout for a translation request.
const CONNECT: Duration = Duration::from_secs(20);
/// Read timeout: a chunk of dialogue can take a while on a free tier.
const READ: Duration = Duration::from_secs(90);
/// Lines sent in one request.
const CHUNK: usize = 24;
/// Lines of overlap so a chunk still sees the conversation around it.
const OVERLAP: usize = 4;

/// Who translates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Provider {
    /// Google Gemini, free tier via Google AI Studio.
    Gemini,
    /// Groq, free tier, OpenAI-compatible.
    Groq,
    /// OpenAI.
    OpenAi,
    /// Anthropic Claude.
    Anthropic,
    /// Any OpenAI-compatible server: Ollama, LM Studio, a gateway.
    Custom,
}

impl Provider {
    /// Every provider, in the order Settings lists them.
    pub const ALL: [Provider; 5] = [
        Provider::Gemini,
        Provider::Groq,
        Provider::OpenAi,
        Provider::Anthropic,
        Provider::Custom,
    ];

    /// The name a preferences file stores.
    pub fn id(self) -> &'static str {
        match self {
            Provider::Gemini => "gemini",
            Provider::Groq => "groq",
            Provider::OpenAi => "openai",
            Provider::Anthropic => "anthropic",
            Provider::Custom => "custom",
        }
    }

    /// The provider `id` names; Gemini when it names none.
    pub fn parse(id: Option<&str>) -> Provider {
        match id.unwrap_or("gemini") {
            "groq" => Provider::Groq,
            "openai" => Provider::OpenAi,
            "anthropic" => Provider::Anthropic,
            "custom" => Provider::Custom,
            _ => Provider::Gemini,
        }
    }

    /// A model that is cheap, current, and good enough for dialogue.
    pub fn default_model(self) -> &'static str {
        match self {
            Provider::Gemini => "gemini-2.5-flash",
            Provider::Groq => "llama-3.3-70b-versatile",
            Provider::OpenAi => "gpt-4.1-mini",
            Provider::Anthropic => "claude-sonnet-4-5",
            Provider::Custom => "llama3.2",
        }
    }

    /// The OpenAI-compatible base URL, when the provider has one.
    pub fn default_base(self) -> &'static str {
        match self {
            Provider::Groq => "https://api.groq.com/openai/v1",
            Provider::OpenAi => "https://api.openai.com/v1",
            Provider::Custom => "http://127.0.0.1:11434/v1",
            Provider::Gemini | Provider::Anthropic => "",
        }
    }

    /// Where a person gets a key, for the Settings hint.
    pub fn key_page(self) -> &'static str {
        match self {
            Provider::Gemini => "https://aistudio.google.com/apikey",
            Provider::Groq => "https://console.groq.com/keys",
            Provider::OpenAi => "https://platform.openai.com/api-keys",
            Provider::Anthropic => "https://console.anthropic.com/settings/keys",
            Provider::Custom => "",
        }
    }
}

/// What a translation run needs.
#[derive(Clone, Debug)]
pub struct Request {
    /// Who translates.
    pub provider: Provider,
    /// API key; empty is refused before a request is made. Custom servers
    /// may run without one.
    pub api_key: String,
    /// Model name.
    pub model: String,
    /// Target language, as a person would name it ("Italian") or a code ("it").
    pub language: String,
    /// Custom or override base URL for OpenAI-compatible providers.
    pub base_url: String,
}

/// One caption line sent to the model.
#[derive(Clone, Debug, Serialize)]
struct Line {
    id: usize,
    start: f64,
    end: f64,
    speaker: String,
    text: String,
}

/// Where the API key is kept.
pub fn key_path(dirs: &AppDirs) -> PathBuf {
    dirs.config.join("translate-key")
}

/// The key kept, if one is.
pub fn load_key(dirs: &AppDirs) -> Option<String> {
    let key = std::fs::read_to_string(key_path(dirs)).ok()?;
    let key = key.trim();
    (!key.is_empty()).then(|| key.to_owned())
}

/// Keeps `key`, or forgets it when it is empty.
pub fn save_key(dirs: &AppDirs, key: &str) -> Result<(), String> {
    let path = key_path(dirs);
    let key = key.trim();
    if key.is_empty() {
        if path.is_file() {
            std::fs::remove_file(&path).map_err(|error| error.to_string())?;
        }
        return Ok(());
    }
    if let Some(folder) = path.parent() {
        std::fs::create_dir_all(folder).map_err(|error| error.to_string())?;
    }
    write_private(&path, key).map_err(|error| error.to_string())
}

fn write_private(path: &Path, text: &str) -> std::io::Result<()> {
    std::fs::write(path, text)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    }
    Ok(())
}

/// Translates `segments` in place: same count, same times, new words.
pub fn translate(
    request: &Request,
    segments: &mut [Segment],
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(f32),
) -> Result<(), Halt> {
    if segments.is_empty() {
        return Ok(());
    }
    if request.provider != Provider::Custom && request.api_key.trim().is_empty() {
        return Err("add an API key in Settings > Translation before translating captions".into());
    }
    let language = language_name(&request.language);
    let lines: Vec<Line> = segments
        .iter()
        .enumerate()
        .map(|(id, segment)| Line {
            id,
            start: segment.start,
            end: segment.end,
            speaker: speaker_name(segment.speaker),
            text: segment.text.clone(),
        })
        .collect();
    let chunks = chunks_of(lines.len());
    let mut translated = vec![None; lines.len()];
    for (index, range) in chunks.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(Halt::Cancelled);
        }
        let context_from = range.0.saturating_sub(OVERLAP);
        let context_to = (range.1 + OVERLAP).min(lines.len());
        let prompt = prompt_for(
            &language,
            &lines[context_from..range.0],
            &lines[range.0..range.1],
            &lines[range.1..context_to],
        );
        let answer = ask(request, &prompt)?;
        let parsed = parse_lines(&answer, range.1 - range.0)?;
        for (offset, text) in parsed.into_iter().enumerate() {
            translated[range.0 + offset] = Some(text);
        }
        progress((index + 1) as f32 / chunks.len() as f32);
    }
    for (segment, text) in segments.iter_mut().zip(translated) {
        let Some(text) = text else {
            return Err("the translator left a caption empty".into());
        };
        apply_text(segment, text);
    }
    Ok(())
}

fn speaker_name(speaker: Option<u32>) -> String {
    match speaker {
        Some(id) => format!("Speaker {id}"),
        None => "Speaker".to_owned(),
    }
}

fn language_name(language: &str) -> String {
    let trimmed = language.trim();
    if trimmed.is_empty() {
        "Italian".to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// Inclusive-exclusive ranges covering `count` lines.
pub fn chunks_of(count: usize) -> Vec<(usize, usize)> {
    if count == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut at = 0;
    while at < count {
        let end = (at + CHUNK).min(count);
        out.push((at, end));
        at = end;
    }
    out
}

fn prompt_for(language: &str, before: &[Line], body: &[Line], after: &[Line]) -> String {
    let dump =
        |lines: &[Line]| serde_json::to_string_pretty(lines).unwrap_or_else(|_| "[]".to_owned());
    format!(
        "You translate video dialogue into natural, idiomatic spoken {language}.\n\
         Write how people actually talk in {language}: contractions, tone, and rhythm of speech.\n\
         Do not translate word for word. Do not add notes, stage directions, or speaker names unless they were spoken.\n\
         Keep every line: same ids, same order, same number of lines. Do not merge or split lines.\n\
         Keep each line short enough to read as a subtitle (about two short sentences at most).\n\
         Preserve meaning, jokes, register, and who is speaking; surrounding lines are context only.\n\
         Return JSON only, an array of objects {{\"id\": number, \"text\": string}} for the lines under TRANSLATE.\n\
         CONTEXT BEFORE:\n{before}\n\
         TRANSLATE:\n{body}\n\
         CONTEXT AFTER:\n{after}\n",
        before = dump(before),
        body = dump(body),
        after = dump(after),
    )
}

fn apply_text(segment: &mut Segment, text: String) {
    let text = text.trim().to_owned();
    segment.text = text.clone();
    if segment.words.is_empty() {
        return;
    }
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() {
        segment.words.clear();
        return;
    }
    let start = segment.start;
    let end = segment.end.max(start);
    let span = (end - start).max(0.05);
    let step = span / words.len() as f64;
    let speaker = segment.speaker;
    segment.words = words
        .into_iter()
        .enumerate()
        .map(|(index, word)| crate::words::Word {
            start: start + step * index as f64,
            end: start + step * (index + 1) as f64,
            text: word.to_owned(),
            confidence: 1.0,
            keyword: false,
            speaker,
        })
        .collect();
}

fn ask(request: &Request, prompt: &str) -> Result<String, Halt> {
    match request.provider {
        Provider::Gemini => ask_gemini(request, prompt),
        Provider::Anthropic => ask_anthropic(request, prompt),
        Provider::Groq | Provider::OpenAi | Provider::Custom => ask_openai(request, prompt),
    }
}

fn ask_gemini(request: &Request, prompt: &str) -> Result<String, Halt> {
    let model = model_of(request);
    let url =
        format!("https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent");
    let body = serde_json::json!({
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.4,
            "responseMimeType": "application/json"
        }
    });
    let key = request.api_key.clone();
    let response = net::post_json(
        &url,
        CONNECT,
        READ,
        Trust::System,
        &|request| request.set("x-goog-api-key", &key),
        &body.to_string(),
    )
    .map_err(|failure| Halt::from(explain(&failure)))?;
    let text = response
        .into_string()
        .map_err(|error| format!("the translator's answer could not be read: {error}"))?;
    gemini_text(&text)
}

fn ask_anthropic(request: &Request, prompt: &str) -> Result<String, Halt> {
    let body = serde_json::json!({
        "model": model_of(request),
        "max_tokens": 4096,
        "temperature": 0.4,
        "messages": [{"role": "user", "content": prompt}]
    });
    let key = request.api_key.clone();
    let response = net::post_json(
        "https://api.anthropic.com/v1/messages",
        CONNECT,
        READ,
        Trust::System,
        &|request| {
            request
                .set("x-api-key", &key)
                .set("anthropic-version", "2023-06-01")
        },
        &body.to_string(),
    )
    .map_err(|failure| Halt::from(explain(&failure)))?;
    let text = response
        .into_string()
        .map_err(|error| format!("the translator's answer could not be read: {error}"))?;
    anthropic_text(&text)
}

fn ask_openai(request: &Request, prompt: &str) -> Result<String, Halt> {
    let base = if request.base_url.trim().is_empty() {
        request.provider.default_base().to_owned()
    } else {
        request.base_url.trim().trim_end_matches('/').to_owned()
    };
    let url = format!("{base}/chat/completions");
    let body = serde_json::json!({
        "model": model_of(request),
        "temperature": 0.4,
        "messages": [
            {"role": "system", "content": "You translate subtitles. Reply with JSON only."},
            {"role": "user", "content": prompt}
        ]
    });
    let key = request.api_key.clone();
    let response = net::post_json(
        &url,
        CONNECT,
        READ,
        Trust::System,
        &|request| {
            if key.trim().is_empty() {
                request
            } else {
                request.set("Authorization", &format!("Bearer {key}"))
            }
        },
        &body.to_string(),
    )
    .map_err(|failure| Halt::from(explain(&failure)))?;
    let text = response
        .into_string()
        .map_err(|error| format!("the translator's answer could not be read: {error}"))?;
    openai_text(&text)
}

fn model_of(request: &Request) -> String {
    let model = request.model.trim();
    if model.is_empty() {
        request.provider.default_model().to_owned()
    } else {
        model.to_owned()
    }
}

fn explain(failure: &net::Failure) -> String {
    match failure.cause {
        net::Cause::Status(401) | net::Cause::Status(403) => {
            "the translation API key was refused. Check it in Settings > Translation.".to_owned()
        }
        net::Cause::Status(429) => {
            "the translation service asked to slow down. Wait a moment and try again.".to_owned()
        }
        net::Cause::Status(code) => {
            format!("the translation service answered with HTTP {code}.")
        }
        _ => format!("the translation service could not be reached: {failure}"),
    }
}

fn gemini_text(body: &str) -> Result<String, Halt> {
    let value: serde_json::Value = serde_json::from_str(body)
        .map_err(|error| format!("Gemini's answer was not JSON: {error}"))?;
    value
        .pointer("/candidates/0/content/parts/0/text")
        .and_then(|text| text.as_str())
        .map(str::to_owned)
        .ok_or_else(|| "Gemini returned no translation.".into())
}

fn anthropic_text(body: &str) -> Result<String, Halt> {
    let value: serde_json::Value = serde_json::from_str(body)
        .map_err(|error| format!("Claude's answer was not JSON: {error}"))?;
    value
        .pointer("/content/0/text")
        .and_then(|text| text.as_str())
        .map(str::to_owned)
        .ok_or_else(|| "Claude returned no translation.".into())
}

fn openai_text(body: &str) -> Result<String, Halt> {
    let value: serde_json::Value = serde_json::from_str(body)
        .map_err(|error| format!("the translator's answer was not JSON: {error}"))?;
    value
        .pointer("/choices/0/message/content")
        .and_then(|text| text.as_str())
        .map(str::to_owned)
        .ok_or_else(|| "the translator returned no text.".into())
}

/// Pulls `count` translated lines out of a model's answer.
pub fn parse_lines(answer: &str, count: usize) -> Result<Vec<String>, Halt> {
    let trimmed = strip_fence(answer);
    let value: serde_json::Value = serde_json::from_str(trimmed).map_err(|error| {
        format!("the translator did not return the caption lines as JSON: {error}")
    })?;
    let array = if let Some(array) = value.as_array() {
        array.clone()
    } else if let Some(array) = value.get("lines").and_then(|lines| lines.as_array()) {
        array.clone()
    } else {
        return Err("the translator did not return a list of caption lines.".into());
    };
    if array.len() != count {
        return Err(format!(
            "the translator returned {} lines for {count} captions.",
            array.len()
        )
        .into());
    }
    let mut out = Vec::with_capacity(count);
    for (index, item) in array.iter().enumerate() {
        let text = if let Some(text) = item.as_str() {
            text.to_owned()
        } else if let Some(text) = item.get("text").and_then(|text| text.as_str()) {
            text.to_owned()
        } else {
            return Err(format!("caption {index} came back with no words.").into());
        };
        if text.trim().is_empty() {
            return Err(format!("caption {index} came back empty.").into());
        }
        out.push(text);
    }
    Ok(out)
}

fn strip_fence(answer: &str) -> &str {
    let trimmed = answer.trim();
    let trimmed = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .unwrap_or(trimmed);
    trimmed.strip_suffix("```").unwrap_or(trimmed).trim()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemini_is_the_default_provider() {
        assert_eq!(Provider::parse(None), Provider::Gemini);
        assert_eq!(Provider::Gemini.default_model(), "gemini-2.5-flash");
        assert_eq!(
            Provider::Groq.default_base(),
            "https://api.groq.com/openai/v1"
        );
    }

    #[test]
    fn chunks_cover_every_line_once() {
        assert_eq!(chunks_of(0), Vec::<(usize, usize)>::new());
        assert_eq!(chunks_of(3), vec![(0, 3)]);
        let chunks = chunks_of(50);
        assert_eq!(chunks.first().copied(), Some((0, 24)));
        assert_eq!(chunks.last().copied(), Some((48, 50)));
        let covered: usize = chunks.iter().map(|(a, b)| b - a).sum();
        assert_eq!(covered, 50);
    }

    #[test]
    fn a_fenced_json_answer_is_read() {
        let answer =
            "```json\n[{\"id\":0,\"text\":\"Ciao\"},{\"id\":1,\"text\":\"Come stai?\"}]\n```";
        let lines = parse_lines(answer, 2).unwrap();
        assert_eq!(lines, vec!["Ciao", "Come stai?"]);
    }

    #[test]
    fn a_wrong_line_count_is_refused() {
        let answer = "[{\"id\":0,\"text\":\"Ciao\"}]";
        assert!(parse_lines(answer, 2).is_err());
    }

    #[test]
    fn gemini_payload_text_is_taken_from_the_first_part() {
        let body =
            r#"{"candidates":[{"content":{"parts":[{"text":"[{\"id\":0,\"text\":\"Ciao\"}]"}]}}]}"#;
        assert_eq!(gemini_text(body).unwrap(), "[{\"id\":0,\"text\":\"Ciao\"}]");
    }
}
