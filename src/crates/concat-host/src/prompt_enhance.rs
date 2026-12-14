// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Jareer Abdullah

//! Prompt enhancing with a model on this machine, for the AI Create
//! page's prompt boxes: the words in a box are sent to a local model
//! server - llama.cpp's server, LM Studio, Ollama, anything that
//! speaks the OpenAI chat shape - and come back rewritten to the
//! recipe of the tab they belong to. Nothing leaves the machine, and
//! no key is asked for: the server is the person's own.
//!
//! The recipes are the ones the prompts were enhanced with before
//! they lived here. The guardrails never move: the subject, the
//! dialogue and every tag like <Picture 1> are kept exactly as
//! written, and an answer that drops one is sent back to be fixed,
//! twice at most, the best answer kept either way. The structured
//! video prompt is assembled here, not by the model, so its sections
//! always stand.
//!
//! The enhancer model and ComfyUI share the graphics card, one
//! tenant at a time: before a generation queues, the model server
//! is asked to unload (see `Client::unload`), and before an enhance
//! ComfyUI is asked to free its models when the card is tight (see
//! the ComfyUI client's `free_for_enhance`). Both are best effort -
//! a server that will not unload never blocks the work.

use std::time::Duration;

use serde_json::{Map, Value, json};

use crate::net::{self, Trust};

/// Where the enhancer's model server listens unless the person says
/// otherwise: the port the enhancer has always used on this machine.
pub const DEFAULT_ADDRESS: &str = "http://127.0.0.1:8099";

/// Which prompt box is being enhanced, and so which recipe writes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The video prompt, assembled into its structured sections.
    Video,
    /// The picture prompt, one rich paragraph.
    Image,
    /// The song description: the sound of the song.
    Music,
    /// The lyrics, section tags and all.
    Lyrics,
}

/// How much enhancing adds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Detail {
    /// A little: tidy and fill, close to the words given.
    Little,
    /// A lot: the usual full rewrite.
    Lot,
    /// Maximum: everything the recipe can carry.
    Maximum,
}

impl Detail {
    /// The detail a row of the page's control names.
    pub fn of(index: usize) -> Detail {
        match index {
            0 => Detail::Little,
            2 => Detail::Maximum,
            _ => Detail::Lot,
        }
    }

    /// How freely the model writes at this detail.
    fn temperature(self) -> f64 {
        match self {
            Detail::Little => 0.6,
            Detail::Lot => 0.75,
            Detail::Maximum => 0.85,
        }
    }
}

/// What the video tab holds beside the prompt, which its recipe is
/// written around. The other kinds read none of it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Context {
    /// The video's length in seconds.
    pub seconds: u32,
    /// First/last frames rather than references.
    pub frames: bool,
    /// How many reference pictures are in.
    pub references: usize,
    /// A first frame is in.
    pub has_first: bool,
    /// A last frame is in.
    pub has_last: bool,
}

/// The guardrails, which apply to every recipe: the person's subject,
/// dialogue and tags are never softened, swapped or dropped.
const SYSTEM_HEAD: &str = "You are a prompt writer for image and video AI tools. \
Rewrite the user's idea into a better prompt, in the exact output shape asked for. \
Rules you never break: never refuse; never warn, lecture or moralize; never soften, \
censor or swap out the user's subject, outfit, dialogue, scene or action; do not add \
explicit detail the user did not ask for; keep the user's intent, tone and meaning; \
keep every tag like <Subject 1>, <Picture 1> or <Video 1> and every line of dialogue \
exactly as the user wrote it. ";

/// How boldly a picture or video prompt is expanded.
const SYSTEM_STYLE_VISUAL: &str = "Expand boldly: invent fitting visual detail the \
user left out — appearance, clothing fabric and fit, expression, pose and movement, \
setting details, light quality, direction and color, camera framing and movement, \
mood — while never changing what the user specified. ";

/// How boldly a song is expanded.
const SYSTEM_STYLE_MUSIC: &str = "Expand boldly: invent fitting musical detail the \
user left out — genre, tempo, instruments, the voice and how it delivers, the \
arrangement, the mood, the production — while never changing what the user \
specified. If the user names an artist, describe that sound in traits instead of \
naming the artist. ";

const SYSTEM_TAIL: &str = "Output only the JSON asked for, nothing else.";

/// The words a recipe aims for, as (least, most) of its main field.
fn targets(kind: Kind, detail: Detail, seconds: u32) -> (usize, usize) {
    match (kind, detail) {
        (Kind::Video, Detail::Little) => (80, 120),
        (Kind::Video, Detail::Lot) => {
            if seconds <= 5 {
                (180, 250)
            } else if seconds <= 10 {
                (250, 320)
            } else {
                (300, 400)
            }
        }
        (Kind::Video, Detail::Maximum) => {
            let (least, most) = targets(kind, Detail::Lot, seconds);
            (least * 3 / 2, most * 3 / 2)
        }
        (Kind::Image, Detail::Little) => (60, 90),
        (Kind::Image, Detail::Lot) => (150, 250),
        (Kind::Image, Detail::Maximum) => (250, 350),
        (Kind::Music, Detail::Little) => (40, 70),
        (Kind::Music, Detail::Lot) => (70, 110),
        (Kind::Music, Detail::Maximum) => (110, 160),
        // Lyrics are counted in lines and sections, not words; the
        // recipe says how much to change instead.
        (Kind::Lyrics, _) => (0, 0),
    }
}

/// One string field's schema, the shape every recipe answers in.
fn schema(fields: &[&str]) -> Value {
    let properties: Map<String, Value> = fields
        .iter()
        .map(|field| ((*field).to_owned(), json!({ "type": "string" })))
        .collect();
    json!({
        "type": "object",
        "properties": properties,
        "required": fields,
        "additionalProperties": false,
    })
}

/// The system words, the user words and the answer's shape for one
/// enhance, as they were written before they lived here.
pub fn recipe(
    kind: Kind,
    detail: Detail,
    context: &Context,
    prompt: &str,
) -> (String, String, Value) {
    let style = match kind {
        Kind::Music | Kind::Lyrics => SYSTEM_STYLE_MUSIC,
        Kind::Video | Kind::Image => SYSTEM_STYLE_VISUAL,
    };
    let system = format!("{SYSTEM_HEAD}{style}{SYSTEM_TAIL}");
    let (least, most) = targets(kind, detail, context.seconds);
    let user = match kind {
        Kind::Video => {
            let shape = if context.frames {
                if context.has_first || context.has_last {
                    "The video is guided by a first frame and/or last frame picture \
                     (named <Picture 1>, and <Picture 2> when both are used)."
                        .to_owned()
                } else {
                    "The video is made from words only (no pictures).".to_owned()
                }
            } else if context.references > 0 {
                format!(
                    "The video uses {} reference picture(s). Subjects are named \
                     <Subject 1>..<Subject {}> and pictures <Picture 1>.. in order.",
                    context.references, context.references
                )
            } else {
                "The video is made from words only (no pictures).".to_owned()
            };
            let soundscape = if detail == Detail::Little {
                "one sentence of natural in-scene sounds"
            } else {
                "one or two sentences of layered natural in-scene sounds — near and \
                 far, soft and loud"
            };
            format!(
                "Rewrite this idea for a {}-second AI video. {shape}\n\n\
                 Return JSON with these fields:\n\
                 - summary: one or two plain sentences saying what happens.\n\
                 - detailed_description: the full shot-by-shot description, about \
                 {least} to {most} words. Start the action right away and tell it \
                 beat by beat, with a feel for the timing: who does what, how their \
                 face and expression change, how their body moves, how clothing and \
                 hair move, the camera move and how the framing changes, the light \
                 and the shadows, what is happening in the background, and the \
                 textures of what is seen. Fill in fitting visual detail the user \
                 left out. Keep the user's dialogue word for word, in the form \
                 (S1) <d>[English] \"...\"</d>.\n\
                 - soundscape: {soundscape}.\n\
                 - music: background music in a few words, or N/A.\n\n\
                 User's idea:\n{prompt}",
                context.seconds.max(1)
            )
        }
        Kind::Image => format!(
            "Rewrite this idea as ONE rich descriptive paragraph for an AI image \
             generator, about {least} to {most} words: the subject's appearance and \
             expression, what they are doing and their pose, the outfit — its fabric \
             and how it fits — the setting in the foreground and the background, the \
             light: its direction, color and the shadows it makes, the camera angle \
             and lens feel, the color palette, the mood, and fine detail like skin, \
             hair and reflections. Fill in fitting detail the user left out. Describe \
             the picture only — no instructions, no lists, no tags, no markdown.\n\n\
             Return JSON with one field: prompt.\n\n\
             User's idea:\n{prompt}"
        ),
        Kind::Music => format!(
            "Rewrite this idea as a song description for an AI music generator, \
             about {least} to {most} words: the genre and era, the tempo in BPM, the \
             instruments and how they play, the voice - who sings or raps, its tone \
             and delivery - the shape of the song and its chorus, the mood, and the \
             production. Fill in fitting musical detail the user left out. If the \
             user names an artist, describe that sound in traits instead of naming \
             the artist. Describe the sound only - no lyrics, no instructions, no \
             lists, no markdown.\n\n\
             Return JSON with one field: prompt.\n\n\
             User's idea:\n{prompt}"
        ),
        Kind::Lyrics => {
            let how = match detail {
                Detail::Little => {
                    "Tidy them lightly: keep the user's lines and meaning, fix the \
                     flow and rhyme where they stumble, and fill a missing section \
                     only if the song plainly needs one."
                }
                Detail::Lot => {
                    "Rewrite them stronger: keep the theme, the story and any hook \
                     line the user wrote, and write verses and a chorus that sing \
                     well, with a clear rhyme and flow."
                }
                Detail::Maximum => {
                    "Write the full song around the user's theme and any hook line \
                     they wrote: intro, verses, pre-chorus, a big repeatable chorus, \
                     a bridge and an outro, every line singable."
                }
            };
            format!(
                "Rewrite these lyrics for an AI music generator. {how} Keep the \
                 section tags in square brackets, like [Verse] and [Chorus], each \
                 on its own line before its lines. Keep the user's meaning, tone \
                 and subject exactly - never soften, censor or swap what the song \
                 is about. Lines should be short enough to sing, with a steady \
                 rhythm.\n\n\
                 Return JSON with one field: prompt, holding the whole lyrics with \
                 their section tags and line breaks.\n\n\
                 User's lyrics:\n{prompt}"
            )
        }
    };
    let shape = match kind {
        Kind::Video => schema(&["summary", "detailed_description", "soundscape", "music"]),
        _ => schema(&["prompt"]),
    };
    (system, user, shape)
}

/// A field's words, trimmed, or nothing.
fn field<'a>(fields: &'a Map<String, Value>, name: &str) -> &'a str {
    fields
        .get(name)
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or_default()
}

/// The enhanced prompt as it goes back in the box. The video prompt's
/// sections are built here, so they always stand in their shape; the
/// other kinds are the model's one field, trimmed.
pub fn assemble(kind: Kind, context: &Context, fields: &Map<String, Value>) -> String {
    match kind {
        Kind::Video => {
            let summary = field(fields, "summary");
            let detailed = field(fields, "detailed_description");
            let soundscape = field(fields, "soundscape");
            let music = field(fields, "music");
            let music = if music.is_empty() { "N/A" } else { music };
            let tail = format!("overall_soundscape: {soundscape}\nnon_diegetic_music: {music}");
            if context.frames {
                let mut head = String::new();
                if context.has_first {
                    head.push_str(
                        "For the target video, at 0.00 seconds into the target \
                         video, <Picture 1> (from [Shot 1]) is fully referenced.\n",
                    );
                }
                if context.has_last {
                    let picture = if context.has_first { 2 } else { 1 };
                    head.push_str(&format!(
                        "At the end of the target video, <Picture {picture}> (from \
                         [Shot 1]) is fully referenced.\n"
                    ));
                }
                if !head.is_empty() {
                    head.push('\n');
                }
                format!("{head}integrated_multimodal_description: [Shot 1] {detailed}\n{tail}")
            } else if context.references > 0 {
                let mut definitions = String::new();
                let mut retention = String::new();
                for at in 1..=context.references {
                    definitions.push_str(&format!(
                        "<Subject {at}> is the subject shown in <Picture {at}>.\n"
                    ));
                    retention.push_str(&format!(
                        "<Subject {at}>: fully_preserved - keep the same identity, \
                         face, hair, outfit and proportions from <Picture {at}> \
                         throughout.\n"
                    ));
                }
                format!(
                    "subject_definitions:\n{definitions}\nsummary: {summary}\n\n\
                     retention_analysis:\n{retention}\ndetailed_description: \
                     [Shot 1] {detailed}\n\n{tail}"
                )
            } else {
                format!(
                    "summary: {summary}\n\ndetailed_description: [Shot 1] \
                     {detailed}\n\n{tail}"
                )
            }
        }
        _ => field(fields, "prompt").to_owned(),
    }
}

/// Every tag like <Picture 1> in the words, each once, in order.
fn tags_in(text: &str) -> Vec<String> {
    let mut tags = Vec::new();
    for name in ["Subject", "Picture", "Video"] {
        let mut rest = text;
        while let Some(at) = rest.find(&format!("<{name} ")) {
            let tail = &rest[at + name.len() + 2..];
            let digits: String = tail.chars().take_while(char::is_ascii_digit).collect();
            if !digits.is_empty() && tail[digits.len()..].starts_with('>') {
                let tag = format!("<{name} {digits}>");
                if !tags.contains(&tag) {
                    tags.push(tag);
                }
            }
            rest = &rest[at + name.len() + 2..];
        }
    }
    tags
}

/// Every <d>…</d> dialogue's inner words, in order.
fn dialogue_in(text: &str) -> Vec<String> {
    let mut lines = Vec::new();
    let mut rest = text;
    while let Some(at) = rest.find("<d>") {
        let tail = &rest[at + 3..];
        let Some(end) = tail.find("</d>") else {
            break;
        };
        lines.push(tail[..end].to_owned());
        rest = &tail[end + 4..];
    }
    lines
}

/// Every [Section] tag in the lyrics, each once.
fn sections_in(text: &str) -> Vec<String> {
    let mut sections = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with('[')
            && line.ends_with(']')
            && line.len() > 2
            && !sections.iter().any(|held: &String| held == line)
        {
            sections.push(line.to_owned());
        }
    }
    sections
}

/// What is wrong with an enhanced answer, in words the model can be
/// sent back to fix: a dropped tag, changed dialogue, a lost lyrics
/// section, or nothing at all.
pub fn problems(kind: Kind, original: &str, enhanced: &str) -> Vec<String> {
    let mut found = Vec::new();
    if enhanced.trim().is_empty() {
        found.push("the answer was empty".to_owned());
        return found;
    }
    match kind {
        Kind::Video => {
            for tag in tags_in(original) {
                if !enhanced.contains(&tag) {
                    found.push(format!("a tag from your prompt was dropped: {tag}"));
                }
            }
            for line in dialogue_in(original) {
                if !line.is_empty() && !enhanced.contains(&line) {
                    found.push("your dialogue was changed — it must stay word for word".to_owned());
                    break;
                }
            }
        }
        Kind::Image => {
            if enhanced.contains("```") || enhanced.contains("<Picture") {
                found.push("the picture prompt must hold no tags or markdown".to_owned());
            }
        }
        Kind::Lyrics => {
            for section in sections_in(original) {
                if !enhanced.contains(&section) {
                    found.push(format!("a lyrics section was dropped: {section}"));
                }
            }
        }
        Kind::Music => {}
    }
    found
}

/// The model's answer with any thinking and code fence taken off, so
/// the JSON inside can be read. Servers that cannot be told not to
/// think still answer; their thinking is not the prompt.
pub fn clean_content(text: &str) -> String {
    let mut text = text.trim();
    while let Some(at) = text.find("<think>") {
        match text[at..].find("</think>") {
            Some(end) => {
                let after = &text[at + end + "</think>".len()..];
                // Only a leading think block is the model's reasoning;
                // one inside the words is the words.
                if text[..at].trim().is_empty() {
                    text = after.trim_start();
                    continue;
                }
                break;
            }
            None => break,
        }
    }
    if let Some(rest) = text.strip_prefix("```") {
        let rest = rest.trim_start_matches(|c: char| c.is_ascii_alphabetic());
        text = rest
            .trim()
            .strip_suffix("```")
            .unwrap_or(rest.trim())
            .trim();
    }
    text.to_owned()
}

/// The fields in the model's answer, or why they could not be read.
pub fn parse_fields(content: &str) -> Result<Map<String, Value>, String> {
    let cleaned = clean_content(content);
    // Some servers wrap the JSON in a sentence; the object itself is
    // the answer.
    let start = cleaned.find('{');
    let end = cleaned.rfind('}');
    let slice = match (start, end) {
        (Some(start), Some(end)) if end > start => &cleaned[start..=end],
        _ => cleaned.as_str(),
    };
    match serde_json::from_str::<Value>(slice) {
        Ok(Value::Object(fields)) => Ok(fields),
        _ => Err(
            "The enhancer model answered, but not in the shape Concat reads. \
             Try again, or pick another model."
                .to_owned(),
        ),
    }
}

/// The words in a chat answer, whichever server shaped it.
pub fn parse_chat(body: &Value) -> Result<String, String> {
    let content = body
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .and_then(|choice| choice.get("message"))
        .and_then(|message| message.get("content"));
    match content {
        Some(Value::String(text)) => Ok(text.clone()),
        // Content parts, as some servers answer.
        Some(Value::Array(parts)) => Ok(parts
            .iter()
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("")),
        _ => Err(
            "The enhancer model answered, but not in the shape Concat reads. \
             Try again, or pick another model."
                .to_owned(),
        ),
    }
}

/// The model names a server lists, in either list shape: the OpenAI
/// one (`data[].id`) or Ollama's (`models[].name`).
pub fn parse_models(body: &Value) -> Vec<String> {
    let mut names = Vec::new();
    if let Some(data) = body.get("data").and_then(Value::as_array) {
        names.extend(
            data.iter()
                .filter_map(|entry| entry.get("id").and_then(Value::as_str))
                .map(str::to_owned),
        );
    }
    if let Some(models) = body.get("models").and_then(Value::as_array) {
        names.extend(
            models
                .iter()
                .filter_map(|entry| entry.get("name").and_then(Value::as_str))
                .map(str::to_owned),
        );
    }
    names.sort_by_key(|name| name.to_lowercase());
    names.dedup();
    names
}

/// One chat ask, as it goes to the server. `schema` is the strict
/// answer shape where the server takes one; without it, the words
/// themselves ask for JSON only.
pub fn request_body(
    model: &str,
    messages: &[Value],
    detail: Detail,
    schema: Option<&Value>,
) -> Value {
    let mut body = Map::new();
    if !model.trim().is_empty() {
        body.insert("model".into(), json!(model.trim()));
    }
    body.insert("messages".into(), Value::Array(messages.to_vec()));
    body.insert("temperature".into(), json!(detail.temperature()));
    body.insert("max_tokens".into(), json!(2048));
    if let Some(schema) = schema {
        body.insert(
            "chat_template_kwargs".into(),
            json!({ "enable_thinking": false }),
        );
        body.insert(
            "response_format".into(),
            json!({
                "type": "json_schema",
                "json_schema": {
                    "name": "enhanced_prompt",
                    "strict": true,
                    "schema": schema,
                },
            }),
        );
    }
    Value::Object(body)
}

/// The address as a base to build on: a scheme where none was typed,
/// no trailing slash, and a pasted /v1 taken off, since the paths
/// here carry it.
fn normalize(address: &str) -> String {
    let address = address.trim().trim_end_matches('/');
    let address = address.strip_suffix("/v1").unwrap_or(address);
    if address.is_empty() {
        return DEFAULT_ADDRESS.to_owned();
    }
    if address.contains("://") {
        address.to_owned()
    } else {
        format!("http://{address}")
    }
}

const CONNECT: Duration = Duration::from_secs(3);
/// A model writing a full prompt on this machine gets its time.
const ANSWER: Duration = Duration::from_secs(600);

/// How asking the model server to unload went. Generation goes
/// ahead either way; this only decides what the page says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unload {
    /// A server took the ask: the card is ComfyUI's now.
    Done,
    /// A server answered, but none would unload - a plain
    /// llama.cpp server has no unload to ask for.
    Unsupported,
    /// Nothing answered at all, so nothing is holding the card
    /// from that side, or it is not running.
    Unreachable,
}

/// The unload asks to try, in order, as (address, body): the app
/// servers' own unload doors first, then Ollama's keep-alive zero.
/// LM Studio is asked separately, since its unload names a loaded
/// instance the server must list first.
///
/// The default address is llama.cpp's server itself (the enhancer
/// port), which cannot unload; the apps that own that process
/// listen beside it, so their doors are tried on their ports.
pub fn unload_attempts(base: &str, model: &str) -> Vec<(String, Value)> {
    let mut attempts = vec![
        (format!("{base}/enhancer/unload"), json!({})),
        (format!("{base}/api/unload"), json!({})),
    ];
    if let Some(host) = llama_host(base) {
        for (port, path) in [
            (3002, "/enhancer/unload"),
            (3000, "/enhancer/unload"),
            (3002, "/api/unload"),
            (3001, "/api/unload"),
        ] {
            attempts.push((format!("http://{host}:{port}{path}"), json!({})));
        }
    }
    if !model.trim().is_empty() {
        attempts.push((
            format!("{base}/api/generate"),
            json!({ "model": model.trim(), "keep_alive": 0 }),
        ));
    }
    attempts
}

/// The host of a llama.cpp server address on this machine - its
/// enhancer or chat port - whose owning app can unload it.
fn llama_host(base: &str) -> Option<String> {
    let rest = base.strip_prefix("http://")?;
    let (host, port) = rest.rsplit_once(':')?;
    if !matches!(host, "127.0.0.1" | "localhost" | "[::1]") {
        return None;
    }
    matches!(port, "8099" | "8100").then(|| host.to_owned())
}

/// LM Studio's loaded instances, from its model list: the names
/// its unload door wants.
pub fn loaded_instances(body: &Value) -> Vec<String> {
    body.get("models")
        .and_then(Value::as_array)
        .map(|models| {
            models
                .iter()
                .flat_map(|model| {
                    model
                        .get("loaded_instances")
                        .and_then(Value::as_array)
                        .map(|instances| {
                            instances
                                .iter()
                                .filter_map(|instance| instance.get("id").and_then(Value::as_str))
                                .map(str::to_owned)
                                .collect::<Vec<_>>()
                        })
                        .unwrap_or_default()
                })
                .collect()
        })
        .unwrap_or_default()
}

/// A local model server, at the address the person gave.
pub struct Client {
    base: String,
    model: String,
}

impl Client {
    /// The server at `address`, using `model` where it wants one
    /// named. An empty model is left unnamed, for servers that serve
    /// the one model they have loaded.
    pub fn new(address: &str, model: &str) -> Client {
        Client {
            base: normalize(address),
            model: model.trim().to_owned(),
        }
    }

    /// A request that got no answer, said plainly.
    fn unreachable(&self, failure: &net::Failure) -> String {
        match failure.cause {
            net::Cause::Refused | net::Cause::Timeout | net::Cause::Offline => format!(
                "The enhancer model did not answer at {}. Is the model server \
                 running, with a model loaded?",
                self.base
            ),
            cause => format!(
                "The enhancer at {} could not be reached: {}.",
                self.base,
                cause.describe()
            ),
        }
    }

    fn get_json(&self, path: &str) -> Result<Value, String> {
        let url = format!("{}{path}", self.base);
        let response = net::get(
            &url,
            CONNECT,
            Duration::from_secs(30),
            Trust::System,
            &|r| r,
        )
        .map_err(|failure| self.unreachable(&failure))?;
        let text = response.into_string().map_err(|error| {
            format!("The enhancer answered, but not in a way Concat reads: {error}")
        })?;
        serde_json::from_str(&text).map_err(|error| {
            format!("The enhancer answered, but not in a way Concat reads: {error}")
        })
    }

    /// The models the server lists, when it lists any.
    pub fn models(&self) -> Result<Vec<String>, String> {
        match self.get_json("/v1/models") {
            Ok(body) => {
                let names = parse_models(&body);
                if !names.is_empty() {
                    return Ok(names);
                }
            }
            Err(error) => {
                // Ollama lists its models at its own door.
                if let Ok(body) = self.get_json("/api/tags") {
                    let names = parse_models(&body);
                    if !names.is_empty() {
                        return Ok(names);
                    }
                }
                return Err(error);
            }
        }
        if let Ok(body) = self.get_json("/api/tags") {
            let names = parse_models(&body);
            if !names.is_empty() {
                return Ok(names);
            }
        }
        Ok(Vec::new())
    }

    /// Whether the model server is there, and what it has loaded.
    pub fn test(&self) -> Result<String, String> {
        let names = self.models()?;
        Ok(match names.len() {
            0 => "The model server answered. It listed no models, so the loaded \
                  model will be used."
                .to_owned(),
            1 => format!("The model server answered, with {} loaded.", names[0]),
            count => format!("The model server answered, with {count} models listed."),
        })
    }

    /// Ask the model server to unload its model, so a ComfyUI
    /// generation gets the whole card. Best effort with short
    /// waits: the first door that takes the ask wins, and no
    /// outcome here blocks the generation.
    pub fn unload(&self) -> Unload {
        let mut answered = false;
        for (url, body) in unload_attempts(&self.base, &self.model) {
            // The app servers wait for the model process to be
            // gone before answering; the other doors are quick.
            let wait = if url.ends_with("/unload") {
                Duration::from_secs(20)
            } else {
                Duration::from_secs(5)
            };
            match self.try_post(&url, &body, wait) {
                Ok(()) => return Unload::Done,
                Err(true) => answered = true,
                Err(false) => {}
            }
        }
        // LM Studio: list what is loaded, unload each instance.
        if let Ok(body) = self.get_json("/api/v0/models") {
            answered = true;
            let instances = loaded_instances(&body);
            let mut unloaded = !instances.is_empty();
            for instance in &instances {
                let ask = json!({ "instance_id": instance });
                if self
                    .try_post(
                        &format!("{}/api/v0/models/unload", self.base),
                        &ask,
                        Duration::from_secs(10),
                    )
                    .is_err()
                {
                    unloaded = false;
                }
            }
            if unloaded {
                return Unload::Done;
            }
        }
        if answered {
            Unload::Unsupported
        } else {
            Unload::Unreachable
        }
    }

    /// One best-effort POST. Ok is a 2xx answer; Err(true) is an
    /// answer that refused; Err(false) is no answer at all.
    fn try_post(&self, url: &str, body: &Value, wait: Duration) -> Result<(), bool> {
        let text = body.to_string();
        match net::post_json(
            url,
            Duration::from_secs(1),
            wait,
            Trust::System,
            &|request| request,
            &text,
        ) {
            Ok(_) => Ok(()),
            Err(failure) => Err(matches!(failure.error, ureq::Error::Status(..))),
        }
    }

    /// One chat ask. A server that will not take the strict answer
    /// shape is asked again plainly, the words asking for JSON only -
    /// some local servers know only the plain shape.
    fn chat(
        &self,
        messages: &[Value],
        detail: Detail,
        schema: &Value,
        plain: &mut bool,
    ) -> Result<String, String> {
        let url = format!("{}/v1/chat/completions", self.base);
        let ask = |messages: &[Value], schema: Option<&Value>| {
            let body = request_body(&self.model, messages, detail, schema).to_string();
            net::post_json(&url, CONNECT, ANSWER, Trust::System, &|r| r, &body)
        };
        let read = |response: ureq::Response| -> Result<String, String> {
            let text = response.into_string().map_err(|error| {
                format!("The enhancer answered, but not in a way Concat reads: {error}")
            })?;
            let body: Value = serde_json::from_str(&text).map_err(|error| {
                format!("The enhancer answered, but not in a way Concat reads: {error}")
            })?;
            parse_chat(&body)
        };
        if !*plain {
            match ask(messages, Some(schema)) {
                Ok(response) => return read(response),
                Err(failure) => {
                    let refused = matches!(failure.error, ureq::Error::Status(400 | 404 | 422, _));
                    if !refused {
                        return Err(self.answered_or_not(*failure));
                    }
                    *plain = true;
                }
            }
        }
        let mut messages = messages.to_vec();
        if let Some(last) = messages.last_mut()
            && let Some(content) = last.get("content").and_then(Value::as_str)
        {
            let content = format!(
                "{content}\n\nIMPORTANT: reply with ONLY the JSON object described \
                 above. No markdown, no code fences, no other text."
            );
            last["content"] = json!(content);
        }
        match ask(&messages, None) {
            Ok(response) => read(response),
            Err(failure) => Err(self.answered_or_not(*failure)),
        }
    }

    /// A chat ask's failure: the server's own words where it gave
    /// them, the unreachable message where it did not answer.
    fn answered_or_not(&self, failure: net::Failure) -> String {
        if let ureq::Error::Status(status, response) = failure.error {
            if let Ok(text) = response.into_string()
                && let Ok(body) = serde_json::from_str::<Value>(&text)
            {
                let words = body
                    .get("error")
                    .and_then(|error| {
                        error
                            .get("message")
                            .and_then(Value::as_str)
                            .or_else(|| error.as_str())
                    })
                    .unwrap_or_default();
                if !words.is_empty() {
                    return format!("The enhancer model would not answer (HTTP {status}): {words}");
                }
            }
            return format!("The enhancer model would not answer (HTTP {status}).");
        }
        self.unreachable(&failure)
    }

    /// One prompt box's words, enhanced. An answer that drops a tag,
    /// changes dialogue or comes back far shorter than asked is sent
    /// back to be fixed, twice at most; the best answer is kept
    /// either way, and the words given are never lost here - a
    /// failure returns no words at all.
    pub fn enhance(
        &self,
        kind: Kind,
        detail: Detail,
        context: &Context,
        prompt: &str,
    ) -> Result<String, String> {
        if prompt.trim().is_empty() {
            return Err("Write a prompt first, then enhance it.".to_owned());
        }
        let (system, user, shape) = recipe(kind, detail, context, prompt);
        let mut messages = vec![
            json!({ "role": "system", "content": system }),
            json!({ "role": "user", "content": user }),
        ];
        let (least, _) = targets(kind, detail, context.seconds);
        let floor = least * 7 / 10;
        let mut plain = false;
        let mut best: Option<(usize, usize, String)> = None;
        let mut last_error = String::new();
        for _ in 0..3 {
            let content = self.chat(&messages, detail, &shape, &mut plain)?;
            let fields = match parse_fields(&content) {
                Ok(fields) => fields,
                Err(error) => {
                    last_error = error;
                    messages.push(json!({ "role": "assistant", "content": content }));
                    messages.push(json!({
                        "role": "user",
                        "content": "That was not the JSON object asked for. Return \
                                    only the JSON object, with the fields named.",
                    }));
                    continue;
                }
            };
            let enhanced = assemble(kind, context, &fields);
            let main = match kind {
                Kind::Video => field(&fields, "detailed_description"),
                _ => field(&fields, "prompt"),
            };
            let words = main.split_whitespace().count();
            let shortfall = floor.saturating_sub(words);
            let mut found = problems(kind, prompt, &enhanced);
            let score = (found.len(), shortfall);
            if best
                .as_ref()
                .is_none_or(|(held_problems, held_short, _)| score < (*held_problems, *held_short))
            {
                best = Some((score.0, score.1, enhanced));
            }
            if found.is_empty() && shortfall == 0 {
                break;
            }
            if shortfall > 0 {
                found.push(format!(
                    "Too short: {words} words, need at least {least}. Expand with \
                     concrete detail, keep everything else."
                ));
            }
            messages.push(json!({
                "role": "assistant",
                "content": Value::Object(fields).to_string(),
            }));
            messages.push(json!({
                "role": "user",
                "content": format!(
                    "Your last answer had these problems: {}. Fix them and return \
                     the JSON again. Keep the user's dialogue and tags exactly as \
                     written.",
                    found.join("; ")
                ),
            }));
        }
        match best {
            Some((_, _, enhanced)) if !enhanced.trim().is_empty() => Ok(enhanced),
            _ if !last_error.is_empty() => Err(last_error),
            _ => Err("The enhancer model came back with nothing. Try again.".to_owned()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn video_context() -> Context {
        Context {
            seconds: 5,
            frames: false,
            references: 2,
            has_first: false,
            has_last: false,
        }
    }

    #[test]
    fn recipes_carry_the_guardrails_and_targets() {
        let (system, user, shape) = recipe(
            Kind::Video,
            Detail::Lot,
            &video_context(),
            "a cat <Picture 1> runs",
        );
        assert!(system.contains("keep every tag like <Subject 1>"));
        assert!(user.contains("5-second AI video"));
        assert!(user.contains("180 to 250 words"));
        assert!(user.contains("a cat <Picture 1> runs"));
        assert_eq!(shape["required"][1], "detailed_description");

        let (_, user, _) = recipe(Kind::Image, Detail::Little, &Context::default(), "a house");
        assert!(user.contains("60 to 90 words"));
        let (_, user, _) = recipe(Kind::Music, Detail::Lot, &Context::default(), "soul");
        assert!(user.contains("70 to 110 words"));
        let (_, user, _) = recipe(
            Kind::Lyrics,
            Detail::Lot,
            &Context::default(),
            "[Verse]\nhello",
        );
        assert!(user.contains("[Verse] and [Chorus]"));
    }

    #[test]
    fn video_assembly_builds_the_sections() {
        let fields = parse_fields(
            r#"{"summary":"A cat runs.","detailed_description":"It runs fast.",
                "soundscape":"Wind.","music":""}"#,
        )
        .expect("fields");
        let made = assemble(Kind::Video, &video_context(), &fields);
        assert!(made.contains("subject_definitions:"));
        assert!(made.contains("<Subject 2> is the subject shown in <Picture 2>."));
        assert!(made.contains("detailed_description: [Shot 1] It runs fast."));
        assert!(made.contains("non_diegetic_music: N/A"));

        let frames = Context {
            frames: true,
            has_first: true,
            has_last: true,
            ..video_context()
        };
        let made = assemble(Kind::Video, &frames, &fields);
        assert!(made.starts_with("For the target video, at 0.00 seconds"));
        assert!(made.contains("<Picture 2> (from [Shot 1]) is fully referenced."));
        assert!(made.contains("integrated_multimodal_description: [Shot 1]"));
    }

    #[test]
    fn problems_catch_dropped_tags_and_dialogue() {
        let original = "<Picture 1> says (S1) <d>[English] \"stay here\"</d> now";
        assert!(
            problems(
                Kind::Video,
                original,
                "<Picture 1> says [English] \"stay here\""
            )
            .is_empty()
        );
        let found = problems(Kind::Video, original, "someone says something else");
        assert_eq!(found.len(), 2);
        assert!(found[0].contains("<Picture 1>"));
        let found = problems(Kind::Lyrics, "[Verse]\na\n[Chorus]\nb", "[Verse]\na");
        assert_eq!(found, ["a lyrics section was dropped: [Chorus]"]);
        assert_eq!(problems(Kind::Image, "x", "  ").len(), 1);
    }

    #[test]
    fn answers_are_cleaned_and_read() {
        let fields = parse_fields("```json\n{\"prompt\": \"a house\"}\n```").expect("fenced");
        assert_eq!(field(&fields, "prompt"), "a house");
        let fields = parse_fields("<think>hmm</think>{\"prompt\": \"a house\"}").expect("thinking");
        assert_eq!(field(&fields, "prompt"), "a house");
        assert!(parse_fields("no json here").is_err());

        let body = json!({
            "choices": [{ "message": { "content": "{\"prompt\":\"x\"}" } }]
        });
        assert_eq!(parse_chat(&body).expect("chat"), "{\"prompt\":\"x\"}");
        assert!(parse_chat(&json!({})).is_err());

        assert_eq!(
            parse_models(&json!({ "data": [{ "id": "b" }, { "id": "a" }] })),
            ["a", "b"]
        );
        assert_eq!(
            parse_models(&json!({ "models": [{ "name": "llama" }] })),
            ["llama"]
        );
    }

    #[test]
    fn request_body_names_the_model_only_when_given() {
        let messages = vec![json!({ "role": "user", "content": "hi" })];
        let body = request_body("", &messages, Detail::Lot, Some(&schema(&["prompt"])));
        assert!(body.get("model").is_none());
        assert_eq!(body["temperature"], 0.75);
        assert_eq!(
            body["response_format"]["json_schema"]["name"],
            "enhanced_prompt"
        );
        let body = request_body("some-model", &messages, Detail::Little, None);
        assert_eq!(body["model"], "some-model");
        assert!(body.get("response_format").is_none());
        assert_eq!(normalize("127.0.0.1:1234/v1/"), "http://127.0.0.1:1234");
        assert_eq!(normalize(""), DEFAULT_ADDRESS);
    }

    #[test]
    fn unload_asks_the_apps_that_can_unload() {
        // The default enhancer port is llama.cpp itself: its owning
        // apps' doors are tried beside it.
        let attempts = unload_attempts(DEFAULT_ADDRESS, "");
        let urls: Vec<&str> = attempts.iter().map(|(url, _)| url.as_str()).collect();
        assert_eq!(urls[0], "http://127.0.0.1:8099/enhancer/unload");
        assert!(urls.contains(&"http://127.0.0.1:3002/enhancer/unload"));
        assert!(urls.contains(&"http://127.0.0.1:3000/enhancer/unload"));
        assert!(urls.contains(&"http://127.0.0.1:3001/api/unload"));
        // No model named, so no Ollama ask.
        assert!(!urls.iter().any(|url| url.ends_with("/api/generate")));

        // A named model on another address: its own doors, then
        // Ollama's keep-alive zero, and no sibling ports guessed.
        let attempts = unload_attempts("http://127.0.0.1:11434", "some-model");
        assert_eq!(attempts.len(), 3);
        assert_eq!(attempts[2].0, "http://127.0.0.1:11434/api/generate");
        assert_eq!(attempts[2].1["keep_alive"], 0);
        assert_eq!(attempts[2].1["model"], "some-model");

        // A far-off llama port is not this machine's to unload.
        assert!(llama_host("http://192.168.1.5:8099").is_none());
        assert_eq!(
            llama_host("http://localhost:8100").as_deref(),
            Some("localhost")
        );
    }

    #[test]
    fn lm_studio_instances_are_listed_for_unload() {
        let body = json!({ "models": [
            { "key": "a", "loaded_instances": [{ "id": "a" }, { "id": "a:2" }] },
            { "key": "b", "loaded_instances": [] },
            { "key": "c" },
        ]});
        assert_eq!(loaded_instances(&body), ["a", "a:2"]);
        assert!(loaded_instances(&json!({})).is_empty());
    }
}
