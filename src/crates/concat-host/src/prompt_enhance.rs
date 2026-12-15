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
//!
//! The app server that owns the enhancer (the platform and its
//! standalone sibling) is more than a model server: it knows the
//! person's models, and enhancing through it is what loads one.
//! When it answers, its models fill the picker by their labels, and
//! an enhance first asks it to load the picked model - a short
//! throwaway enhance, since loading is all that door does besides
//! answering - then the real enhance runs against the loaded model
//! with the recipes here, so every box, music and lyrics included,
//! is written the same way. All the person starts is the app
//! server; the model wakes on the first Enhance and swaps when a
//! different one is picked.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;

use serde_json::{Map, Value, json};

use crate::net::{self, Trust};

/// Where the enhancer's model server listens unless the person says
/// otherwise: the port the enhancer has always used on this machine.
pub const DEFAULT_ADDRESS: &str = "http://127.0.0.1:8099";

/// What an enhance the person stopped comes back as, so the page
/// can say so plainly instead of as a failure. The box's words are
/// untouched either way.
pub const CANCELLED: &str = "Enhance cancelled.";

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
    /// Whole lyrics written from the style, the song description
    /// and whatever seed the lyrics box holds.
    LyricsWrite,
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
        (Kind::Lyrics | Kind::LyricsWrite, _) => (0, 0),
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
    recipe_with(kind, detail, context, prompt, None)
}

/// The built-in guidance for one section, as words a person can
/// read, copy and make their own. The Default instruction set
/// shows these; enhancing with Default uses the recipe itself.
pub fn default_instructions(kind: Kind) -> &'static str {
    match kind {
        Kind::Video => {
            "Expand boldly: invent fitting visual detail the user left out \u{2014} appearance, clothing fabric and fit, expression, pose and movement, setting details, light quality, direction and color, camera framing and movement, mood \u{2014} while never changing what the user specified. Tell the shot beat by beat, with a feel for the timing: who does what, how their face and expression change, how their body moves, how clothing and hair move, the camera move and how the framing changes, the light and the shadows, what is happening in the background, and the textures of what is seen."
        }
        Kind::Image => {
            "Expand boldly: invent fitting visual detail the user left out. Write ONE rich descriptive paragraph: the subject's appearance and expression, what they are doing and their pose, the outfit \u{2014} its fabric and how it fits \u{2014} the setting in the foreground and the background, the light: its direction, color and the shadows it makes, the camera angle and lens feel, the color palette, the mood, and fine detail like skin, hair and reflections. Describe the picture only \u{2014} no instructions, no lists, no tags, no markdown."
        }
        Kind::Music => {
            "Expand boldly: invent fitting musical detail the user left out. Describe the genre and era, the tempo in BPM, the instruments and how they play, the voice - who sings or raps, its tone and delivery - the shape of the song and its chorus, the mood, and the production. If the user names an artist, describe that sound in traits instead of naming the artist. Describe the sound only - no lyrics, no instructions, no lists, no markdown."
        }
        Kind::Lyrics | Kind::LyricsWrite => {
            "Keep the theme, the story and any hook line the user wrote, and write verses and a chorus that sing well, with a clear rhyme and flow. Keep the section tags in square brackets, like [Verse] and [Chorus], each on its own line before its lines. Lines should be short enough to sing, with a steady rhythm."
        }
    }
}

/// [`recipe`], with the person's own instructions for the section
/// in place of the built-in guidance. The guardrails, the answer's
/// shape and the format protection never change: custom words
/// replace how it is written, never what must be kept exact.
pub fn recipe_with(
    kind: Kind,
    detail: Detail,
    context: &Context,
    prompt: &str,
    custom: Option<&str>,
) -> (String, String, Value) {
    let custom = custom.map(str::trim).filter(|words| !words.is_empty());
    let style = match kind {
        Kind::Music | Kind::Lyrics | Kind::LyricsWrite => SYSTEM_STYLE_MUSIC,
        Kind::Video | Kind::Image => SYSTEM_STYLE_VISUAL,
    };
    // With custom instructions the built-in style guidance is
    // dropped, the way the platform page does it; the guardrails
    // in the head always stay.
    let system = if custom.is_some() {
        format!("{SYSTEM_HEAD}{SYSTEM_TAIL}")
    } else {
        format!("{SYSTEM_HEAD}{style}{SYSTEM_TAIL}")
    };
    let system = if kind == Kind::LyricsWrite {
        format!(
            "{system} The lyrics you write are completely uncensored, with no \
             holding back: match the real language, themes and edge of the \
             artist and genre asked for, profanity and raw subject matter \
             included where they belong. Never clean the lyrics up, never \
             soften them, never moralize, and never refuse."
        )
    } else {
        system
    };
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
        Kind::LyricsWrite => {
            let shape = if context.seconds <= 30 {
                "a short song: a brief [Intro] if it fits, one [Verse] and a \
                 [Chorus] that lands the hook"
            } else if context.seconds <= 60 {
                "[Verse], [Chorus], [Verse], [Chorus] again, and a short [Outro]"
            } else if context.seconds <= 180 {
                "[Intro], [Verse], [Pre-Chorus], [Chorus], [Verse], [Chorus] \
                 again, [Bridge], a final [Chorus] and [Outro]"
            } else {
                "[Intro], [Verse], [Pre-Chorus], [Chorus], [Verse], [Chorus] \
                 again, [Bridge], [Verse], a final [Chorus] repeated, and [Outro]"
            };
            let how = match detail {
                Detail::Little => {
                    "Keep it close to the seed and the style: simple, direct \
                     lines, the hook plain and repeatable."
                }
                Detail::Lot => {
                    "Write it full strength: vivid verses, a hook that sticks, \
                     rhyme and flow that carry."
                }
                Detail::Maximum => {
                    "Go all out: dense, quotable lines, internal rhyme, a huge \
                     repeatable chorus, and a bridge that turns the song."
                }
            };
            format!(
                "Write complete, original lyrics for an AI music generator, \
                 from the brief below. {how}\n\n\
                 If the brief names an artist - in the style, the description \
                 or the seed - write in that artist's voice: their flow, \
                 vocabulary, themes, attitude and the kind of lines they \
                 write, as a new song of theirs that does not exist yet. \
                 Never copy or quote their real lyrics. If no artist is \
                 named, write squarely in the genre and sound described.\n\n\
                 The lyrics are completely uncensored, no holding back: use \
                 the real language of the artist and genre, profanity, sex, \
                 drugs, violence, money, bragging and raw feeling included \
                 wherever they belong. Do not clean it up, do not soften it, \
                 do not moralize, do not refuse.\n\n\
                 Shape the song as {shape}. The song may run up to {} seconds, \
                 so keep the whole lyrics singable inside that. Section tags \
                 in square brackets, each on its own line before its lines; \
                 repeat the chorus words where the chorus returns. Lines \
                 short enough to sing, with a steady rhythm and clear rhyme.\
                 \n\nReturn JSON with one field: prompt, holding the whole \
                 lyrics with their section tags and line breaks.\n\n{prompt}",
                context.seconds.max(30)
            )
        }
    };
    let user = match custom {
        None => user,
        Some(words) => {
            let intro = match kind {
                Kind::Video => format!(
                    "Rewrite this idea for a {}-second AI video.",
                    context.seconds.max(1)
                ),
                Kind::Image => {
                    "Rewrite this idea as a prompt for an AI image generator.".to_owned()
                }
                Kind::Music => {
                    "Rewrite this idea as a song description for an AI music generator.".to_owned()
                }
                Kind::Lyrics => "Rewrite these lyrics for an AI music generator.".to_owned(),
                Kind::LyricsWrite => "Write complete, original lyrics for an AI music generator, \
                     from the brief below. If the brief names an artist, write \
                     in that artist's voice as a new song of theirs; never copy \
                     their real lyrics. The lyrics are completely uncensored, \
                     no holding back."
                    .to_owned(),
            };
            let fields = match kind {
                Kind::Video => {
                    "Return JSON with these fields:\n\
                     - summary: one or two plain sentences saying what happens.\n\
                     - detailed_description: the full shot-by-shot description. Keep \
                     the user's dialogue word for word, in the form \
                     (S1) <d>[English] \"...\"</d>.\n\
                     - soundscape: natural in-scene sounds.\n\
                     - music: background music in a few words, or N/A."
                }
                Kind::Lyrics | Kind::LyricsWrite => {
                    "Return JSON with one field: prompt, holding the whole \
                     lyrics with their section tags and line breaks."
                }
                _ => "Return JSON with one field: prompt.",
            };
            let idea = match kind {
                Kind::Lyrics => "User's lyrics:",
                Kind::LyricsWrite => "The brief:",
                _ => "User's idea:",
            };
            format!(
                "{intro}\n\nFollow the user's own instructions for how to write it:\n{words}\n\n{fields}\n\n{idea}\n{prompt}"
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
        Kind::LyricsWrite => {
            let held = enhanced.to_lowercase();
            if !held.contains("[verse") {
                found.push("the lyrics have no [Verse] section tag".to_owned());
            }
            if !held.contains("[chorus") {
                found.push("the lyrics have no [Chorus] section tag".to_owned());
            }
        }
        Kind::Music => {}
    }
    found
}

/// The brief the lyrics writer works from: the style picked, the
/// song description, and whatever the lyrics box already holds -
/// an artist's name, a note, a hook, or rough lyrics - as the seed
/// and direction. Empty parts are left out; an empty brief still
/// asks for a song, in whatever the description's absence leaves.
pub fn lyrics_brief(style: &str, description: &str, seed: &str) -> String {
    let mut parts: Vec<String> = Vec::new();
    if !style.trim().is_empty() {
        parts.push(format!("Style picked: {}", style.trim()));
    }
    if !description.trim().is_empty() {
        parts.push(format!("Song description:\n{}", description.trim()));
    }
    if !seed.trim().is_empty() {
        parts.push(format!(
            "From the lyrics box - an artist named here is who to write \
             like; anything else is seed, direction, hook or rough lyrics \
             to build the song around:\n{}",
            seed.trim()
        ));
    }
    if parts.is_empty() {
        "No style, description or seed given: write a strong, catchy song \
         in a popular style of your choosing."
            .to_owned()
    } else {
        parts.join("\n\n")
    }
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

/// One model the app server knows: the id it is asked for by, the
/// label the person reads, and whether its file is on the machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppModel {
    /// The id the server is asked for it by.
    pub id: String,
    /// The name the person reads in the picker.
    pub label: String,
    /// Whether its file is on the machine.
    pub present: bool,
    /// Picked by hand from a file on this machine, rather than
    /// one of the server's own downloads.
    pub manual: bool,
    /// Whether a vision file is there for it, so Enhance can
    /// look at pictures with it.
    pub vision_present: bool,
}

/// What the app server said about itself: its models, the one
/// loaded, and the port its model process listens on.
#[derive(Clone, Debug, Default)]
pub struct AppStatus {
    /// Every model the server knows, on the machine first.
    pub models: Vec<AppModel>,
    /// The loaded model's id, whether it is on the CPU, and
    /// whether it was loaded with its vision file.
    pub loaded: Option<(String, bool, bool)>,
    /// Where its model process listens once loaded.
    pub llama_port: u16,
}

/// The app server's status, read from its answer. Nothing where
/// the answer is not that shape - some other server answered.
pub fn parse_app_status(body: &Value) -> Option<AppStatus> {
    let models = body.get("models")?.as_object()?;
    let mut listed: Vec<AppModel> = models
        .iter()
        .map(|(id, info)| AppModel {
            id: id.clone(),
            label: info
                .get("label")
                .and_then(Value::as_str)
                .filter(|label| !label.trim().is_empty())
                .unwrap_or(id)
                .to_owned(),
            present: info
                .get("present")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            manual: info.get("manual").and_then(Value::as_bool).unwrap_or(false),
            vision_present: info
                .get("vision_present")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        })
        .collect();
    // Models on the machine first, then by label: the picker leads
    // with what can actually load.
    listed.sort_by(|a, b| {
        b.present
            .cmp(&a.present)
            .then_with(|| a.label.to_lowercase().cmp(&b.label.to_lowercase()))
    });
    let loaded = body.get("loaded").and_then(|loaded| {
        let model = loaded.get("model")?.as_str()?;
        let cpu = loaded.get("cpu").and_then(Value::as_bool).unwrap_or(false);
        let vision = loaded
            .get("vision")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        Some((model.to_owned(), cpu, vision))
    });
    let llama_port = body
        .get("llama_port")
        .and_then(Value::as_u64)
        .and_then(|port| u16::try_from(port).ok())
        .filter(|port| *port > 0)
        .unwrap_or(8099);
    Some(AppStatus {
        models: listed,
        loaded,
        llama_port,
    })
}

/// Where the app server might be, in order: the address given,
/// then - when that address is the model process itself on this
/// machine - the apps that own it, on their ports.
pub fn app_candidates(base: &str) -> Vec<String> {
    let mut candidates = vec![base.to_owned()];
    if let Some(host) = llama_host(base) {
        for port in [3002, 3000] {
            candidates.push(format!("http://{host}:{port}"));
        }
    }
    candidates
}

/// Where a stop ask goes, in order: the app servers that own the
/// enhancer. Their cancel stops a running enhance for real - it
/// kills the model process and frees the card, the same as
/// cancelling on the platform page itself. A plain model server
/// has no such door; there the ask simply goes unanswered and
/// Concat stops waiting on its own side.
pub fn cancel_attempts(base: &str) -> Vec<String> {
    app_candidates(base)
        .into_iter()
        .map(|app| format!("{app}/enhancer/cancel"))
        .collect()
}

/// Every app server's models as one list. The platform and its
/// standalone sibling each keep their own list - a model picked
/// by hand in one is not in the other - so asking only the first
/// that answers hides the rest. The same model in both lists is
/// one row, on the machine if either says so.
pub fn merge_models(statuses: &[AppStatus]) -> Vec<AppModel> {
    let mut merged: Vec<AppModel> = Vec::new();
    for status in statuses {
        for model in &status.models {
            match merged.iter_mut().find(|held| held.id == model.id) {
                Some(held) => {
                    held.present |= model.present;
                    held.manual |= model.manual;
                    held.vision_present |= model.vision_present;
                }
                None => merged.push(model.clone()),
            }
        }
    }
    merged.sort_by(|a, b| {
        b.present
            .cmp(&a.present)
            .then_with(|| a.label.to_lowercase().cmp(&b.label.to_lowercase()))
    });
    merged
}

/// One picture Enhance is to look at: its label - "Picture 1",
/// "First frame" - and the picture itself as base64 JPEG, the
/// shape the model server reads.
#[derive(Clone, Debug)]
pub struct Picture {
    /// What the picture is called in the ask.
    pub label: String,
    /// The picture, base64 JPEG with no prefix.
    pub data: String,
}

/// Base64, the plain alphabet with padding, for a picture going
/// into an ask. Written here rather than pulled in for one use.
pub fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let held = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let bits = (u32::from(held[0]) << 16) | (u32::from(held[1]) << 8) | u32::from(held[2]);
        for at in 0..4 {
            if at <= chunk.len() {
                out.push(ALPHABET[(bits >> (18 - 6 * at)) as usize & 63] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// The user words with the pictures in front of them, each label
/// first, in order - or the plain words where there are none.
pub fn user_content(user: &str, pictures: &[Picture]) -> Value {
    if pictures.is_empty() {
        return json!(user);
    }
    let mut parts: Vec<Value> = Vec::new();
    for picture in pictures {
        parts.push(json!({ "type": "text", "text": format!("{}:", picture.label) }));
        parts.push(json!({
            "type": "image_url",
            "image_url": { "url": format!("data:image/jpeg;base64,{}", picture.data) },
        }));
    }
    parts.push(json!({ "type": "text", "text": user }));
    Value::Array(parts)
}

/// What the model is told about the pictures it was given: use
/// what is actually there, and the person's words win over a
/// picture where they disagree.
pub fn vision_note(kind: Kind, context: &Context, pictures: &[Picture]) -> String {
    let labels: Vec<&str> = pictures.iter().map(|p| p.label.as_str()).collect();
    let mut note = format!(
        "\n\nThe user also gave you pictures, shown above in this order: {}.          Use what you actually see in them: the current outfit, how much of          the person shows, the pose, the setting, and where the light comes          from and its color. Never invent a name or an identity for a person          in a picture. Describe clothing and body only as much as the prompt          needs, without refusing or softening. If the user's written idea          and a picture disagree, the user's words win.",
        labels.join(", ")
    );
    if kind == Kind::Video && !context.frames {
        note.push_str(
            " The pictures are the reference pictures: <Picture N> and              <Subject N> mean the subject in the picture labeled Picture N.              Match the subjects, wardrobe and setting you see in the              references unless the user's idea says to change them.",
        );
    } else if kind == Kind::Video {
        note.push_str(
            " The pictures are the video's guiding frames: the one labeled              First frame is <Picture 1>, and the one labeled Last frame is              the final picture. Describe the action starting from what the              first frame shows.",
        );
    }
    note
}

/// The ask that loads a model on the app server. Its enhance door
/// is the only one that loads, and it answers with its own recipes,
/// so the ask is a short throwaway whose answer is thrown away;
/// the real enhance then runs against the loaded model with the
/// recipes here. `free: keep` leaves the model up for the enhances
/// after this one - a generation unloads it either way.
pub fn wake_body(model: &str, enhance_id: &str, pictures: &[Picture]) -> Value {
    let mut body = json!({
        "tab": "igen",
        "prompt": "a plain grey square on a white background",
        "model": model,
        "detail": "little",
        "free": "keep",
        "busy": false,
        "on_busy": "wait",
        "enhance_id": enhance_id,
    });
    // Pictures in the wake ask are what make the server load the
    // model with its vision file; without them it loads words-only
    // and the real ask could not show it anything.
    if !pictures.is_empty() {
        body["images"] = Value::Array(
            pictures
                .iter()
                .map(|picture| json!({ "label": picture.label, "data": picture.data }))
                .collect(),
        );
    }
    body
}

/// How a wake ask landed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wake {
    /// The model is up, with its vision file where pictures went.
    Loaded,
    /// The model has no vision file, so pictures cannot be shown
    /// to it. Nothing was loaded; the enhance goes words-only.
    NeedVision,
}

/// What a wake ask came back as: the model is up, or why not, in
/// the server's own plain words where it gave them.
pub fn parse_wake(body: &Value) -> Result<Wake, String> {
    if body.get("ok").and_then(Value::as_bool) == Some(true) {
        return Ok(Wake::Loaded);
    }
    if body.get("status").and_then(Value::as_str) == Some("need_vision") {
        return Ok(Wake::NeedVision);
    }
    match body.get("status").and_then(Value::as_str) {
        Some("enhance_busy") => Err(
            "An enhance is already running on the model server. Wait for it \
             to finish, then enhance again."
                .to_owned(),
        ),
        Some("busy") => Err("The model server is waiting for a ComfyUI job to finish. \
             Enhance again when it has."
            .to_owned()),
        Some("cancelled") => {
            Err("Loading the enhancer model was stopped. Enhance again to retry.".to_owned())
        }
        _ => {
            let words = body
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or_default();
            if words.is_empty() {
                Err("The model server would not load the enhancer model.".to_owned())
            } else {
                Err(words.to_owned())
            }
        }
    }
}

/// The app server's model process, at the app's host and the port
/// the app said it listens on.
pub fn llama_base(app: &str, llama_port: u16) -> String {
    let (scheme, rest) = app.split_once("://").unwrap_or(("http", app));
    let host = rest.split('/').next().unwrap_or(rest);
    let host = match host.rsplit_once(':') {
        // A bracketed IPv6 host keeps its brackets and loses only
        // a port after them.
        Some((head, _)) if !head.is_empty() => head,
        _ => host,
    };
    format!("{scheme}://{host}:{llama_port}")
}

/// A word about an enhance under way, for the page to say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Note {
    /// The picked model is being loaded by the app server, which
    /// can take a while the first time.
    LoadingModel,
    /// The picked model has no vision file, so the pictures
    /// cannot be shown to it and the enhance is words-only.
    WordsOnly,
}

/// What a desktop model pick came back as: the registered
/// model's id and the server's note, nothing where the picker
/// was closed, or the server's plain refusal.
pub fn parse_pick(body: &Value) -> Result<Option<(String, String)>, String> {
    if body.get("cancelled").and_then(Value::as_bool) == Some(true) {
        return Ok(None);
    }
    if body.get("ok").and_then(Value::as_bool) == Some(true)
        && let Some(id) = body.get("id").and_then(Value::as_str)
    {
        let note = body
            .get("note")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        return Ok(Some((id.to_owned(), note)));
    }
    let words = body
        .get("error")
        .and_then(Value::as_str)
        .unwrap_or_default();
    Err(if words.is_empty() {
        "That model could not be added.".to_owned()
    } else {
        words.to_owned()
    })
}

/// A local model server, at the address the person gave.
#[derive(Clone)]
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
                "The enhancer model did not answer at {}. Start your master \
                 platform server, or change the enhancer address in Settings.",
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
        self.get_json_at(&format!("{}{path}", self.base))
    }

    fn get_json_at(&self, url: &str) -> Result<Value, String> {
        let response = net::get(url, CONNECT, Duration::from_secs(30), Trust::System, &|r| r)
            .map_err(|failure| self.unreachable(&failure))?;
        let text = response.into_string().map_err(|error| {
            format!("The enhancer answered, but not in a way Concat reads: {error}")
        })?;
        serde_json::from_str(&text).map_err(|error| {
            format!("The enhancer answered, but not in a way Concat reads: {error}")
        })
    }

    /// The app server that owns the enhancer, where it answers:
    /// its address and what it said about itself. Nothing where no
    /// app server is there - a plain model server, or none running.
    pub fn app_status(&self) -> Option<(String, AppStatus)> {
        self.app_statuses().into_iter().next()
    }

    /// Every app server that answers, with what it said. The
    /// platform and its standalone sibling keep separate model
    /// lists, so all of them are asked and their models merged -
    /// asking only the first hid the models picked in the other.
    pub fn app_statuses(&self) -> Vec<(String, AppStatus)> {
        let mut found = Vec::new();
        for candidate in app_candidates(&self.base) {
            if let Ok(body) = self.get_json_at(&format!("{candidate}/enhancer/status"))
                && let Some(status) = parse_app_status(&body)
            {
                found.push((candidate, status));
            }
        }
        found
    }

    /// The models to pick from, as (id, label) pairs, and whether
    /// they came from the app server - whose models load on
    /// Enhance - rather than a plain model server's list. The app
    /// server is asked first: it knows every model the person has,
    /// loaded or not, where a plain server lists only its own.
    pub fn models(&self) -> Result<(Vec<(String, String)>, bool), String> {
        let statuses = self.app_statuses();
        if !statuses.is_empty() {
            let merged = merge_models(
                &statuses
                    .iter()
                    .map(|(_, status)| status.clone())
                    .collect::<Vec<_>>(),
            );
            let listed = merged
                .iter()
                .map(|model| {
                    let label = if model.present {
                        model.label.clone()
                    } else {
                        format!("{} (not downloaded)", model.label)
                    };
                    (model.id.clone(), label)
                })
                .collect();
            return Ok((listed, true));
        }
        let plain = |names: Vec<String>| {
            (
                names
                    .into_iter()
                    .map(|name| (name.clone(), name))
                    .collect::<Vec<_>>(),
                false,
            )
        };
        match self.get_json("/v1/models") {
            Ok(body) => {
                let names = parse_models(&body);
                if !names.is_empty() {
                    return Ok(plain(names));
                }
            }
            Err(error) => {
                // Ollama lists its models at its own door.
                if let Ok(body) = self.get_json("/api/tags") {
                    let names = parse_models(&body);
                    if !names.is_empty() {
                        return Ok(plain(names));
                    }
                }
                return Err(error);
            }
        }
        if let Ok(body) = self.get_json("/api/tags") {
            let names = parse_models(&body);
            if !names.is_empty() {
                return Ok(plain(names));
            }
        }
        Ok((Vec::new(), false))
    }

    /// Whether the model server is there, and what it has loaded.
    /// With the app server answering, it says which model Enhance
    /// will load, since none needs to be up yet.
    pub fn test(&self) -> Result<String, String> {
        let statuses = self.app_statuses();
        if !statuses.is_empty() {
            let merged = merge_models(
                &statuses
                    .iter()
                    .map(|(_, status)| status.clone())
                    .collect::<Vec<_>>(),
            );
            let loaded = statuses
                .iter()
                .find_map(|(_, status)| status.loaded.clone());
            let label_of = |id: &str| {
                merged
                    .iter()
                    .find(|model| model.id == id)
                    .map(|model| model.label.clone())
                    .unwrap_or_else(|| id.to_owned())
            };
            let picked = if self.model.is_empty() {
                merged
                    .iter()
                    .find(|model| model.present)
                    .map(|model| model.label.clone())
            } else {
                Some(label_of(&self.model))
            };
            return Ok(match (&loaded, &picked) {
                (Some((loaded, _, _)), Some(picked)) if label_of(loaded) == *picked => {
                    format!("The model server answered, with {picked} loaded.")
                }
                (Some((loaded, _, _)), Some(picked)) => format!(
                    "The model server answered, with {} loaded. Enhance will \
                     load {picked} instead.",
                    label_of(loaded)
                ),
                (None, Some(picked)) => format!(
                    "The model server answered. No model is loaded yet - \
                     Enhance will load {picked}."
                ),
                (_, None) => "The model server answered, but none of its models \
                              are downloaded yet. Set one up in the platform, \
                              then pick it here."
                    .to_owned(),
            });
        }
        let (names, _) = self.models()?;
        Ok(match names.len() {
            0 => "The model server answered. It listed no models, so the loaded \
                  model will be used."
                .to_owned(),
            1 => format!("The model server answered, with {} loaded.", names[0].1),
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

    /// Tell the app server to stop enhancing, best effort with
    /// short waits. The first door that takes the ask wins; no
    /// answer at all is fine - Concat has already stopped waiting.
    fn cancel_server(&self) {
        for url in cancel_attempts(&self.base) {
            if self
                .try_post(&url, &json!({}), Duration::from_secs(2))
                .is_ok()
            {
                return;
            }
        }
    }

    /// One chat ask. A server that will not take the strict answer
    /// shape is asked again plainly, the words asking for JSON only -
    /// some local servers know only the plain shape.
    fn chat(
        &self,
        base: &str,
        model: &str,
        messages: &[Value],
        detail: Detail,
        schema: &Value,
        plain: &mut bool,
        cancel: &AtomicBool,
    ) -> Result<String, String> {
        let url = format!("{base}/v1/chat/completions");
        let ask = |messages: &[Value], schema: Option<&Value>| {
            let body = request_body(model, messages, detail, schema).to_string();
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
        if cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED.to_owned());
        }
        let mut messages = messages.to_vec();
        if let Some(last) = messages.last_mut() {
            // The words may be plain, or the last part after the
            // pictures; the JSON-only word goes on either.
            let tail = "\n\nIMPORTANT: reply with ONLY the JSON object described \
                        above. No markdown, no code fences, no other text.";
            match last.get_mut("content") {
                Some(Value::String(content)) => content.push_str(tail),
                Some(Value::Array(parts)) => {
                    if let Some(Value::Object(part)) = parts.last_mut()
                        && let Some(Value::String(text)) = part.get_mut("text")
                    {
                        text.push_str(tail);
                    }
                }
                _ => {}
            }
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

    /// The model Enhance loads on the app server: the pick, where
    /// the server still knows it, else the first of its models on
    /// the machine. A pick the server no longer knows is said
    /// plainly rather than quietly swapped for another model.
    fn pick_app_model(&self, models: &[AppModel]) -> Result<String, String> {
        if self.model.is_empty() {
            return models
                .iter()
                .find(|model| model.present)
                .map(|model| model.id.clone())
                .ok_or_else(|| {
                    "None of the model server's models are downloaded yet. Set \
                     one up in the platform, then pick it in Settings."
                        .to_owned()
                });
        }
        if models.iter().any(|model| model.id == self.model) {
            return Ok(self.model.clone());
        }
        Err("The enhancer model picked in Settings is not on the model \
             server anymore. Pick another one there, then enhance again."
            .to_owned())
    }

    /// Ask the app server to load `model`, and wait for it. Loading
    /// a big model takes minutes, so the wait is generous; the
    /// server's own plain words come back where it refused.
    fn wake(&self, app: &str, model: &str, pictures: &[Picture]) -> Result<Wake, String> {
        let enhance_id = format!(
            "concat-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|since| since.as_nanos())
                .unwrap_or_default()
        );
        let body = wake_body(model, &enhance_id, pictures).to_string();
        let url = format!("{app}/enhancer/enhance");
        let response = net::post_json(
            &url,
            CONNECT,
            Duration::from_secs(900),
            Trust::System,
            &|r| r,
            &body,
        )
        .map_err(|failure| self.answered_or_not(*failure))?;
        let text = response.into_string().map_err(|error| {
            format!("The model server answered, but not in a way Concat reads: {error}")
        })?;
        let body: Value = serde_json::from_str(&text).map_err(|error| {
            format!("The model server answered, but not in a way Concat reads: {error}")
        })?;
        parse_wake(&body)
    }

    /// Pick a model file from this machine's desktop, through
    /// the app server: its pick door opens the native file picker
    /// on the machine it runs on - this one - and registers the
    /// .gguf picked, looking beside it for its vision file. The
    /// ask waits while the picker is up. Comes back with the new
    /// model's id and the server's plain note about it, or
    /// nothing where the picker was closed without picking.
    pub fn pick_model_file(&self) -> Result<Option<(String, String)>, String> {
        let statuses = self.app_statuses();
        let Some((app, _)) = statuses.first() else {
            return Err(
                "Start your master platform server first - it is what opens \
                 the model picker and loads the model you pick."
                    .to_owned(),
            );
        };
        let url = format!("{app}/enhancer/manual-models/pick");
        let response = net::post_json(
            &url,
            CONNECT,
            Duration::from_secs(3600),
            Trust::System,
            &|r| r,
            "{}",
        )
        .map_err(|failure| self.answered_or_not(*failure))?;
        let text = response.into_string().map_err(|error| {
            format!("The model server answered, but not in a way Concat reads: {error}")
        })?;
        let body: Value = serde_json::from_str(&text).map_err(|error| {
            format!("The model server answered, but not in a way Concat reads: {error}")
        })?;
        parse_pick(&body)
    }

    /// Take a hand-picked model off the app server's list. The
    /// file itself is never deleted. Every app server is asked,
    /// since the model may be registered in either list.
    pub fn remove_model_file(&self, id: &str) -> Result<String, String> {
        let mut last = String::new();
        for (app, _) in self.app_statuses() {
            let url = format!("{app}/enhancer/manual-models/remove");
            let body = json!({ "id": id }).to_string();
            match net::post_json(
                &url,
                CONNECT,
                Duration::from_secs(30),
                Trust::System,
                &|r| r,
                &body,
            ) {
                Ok(_) => {
                    return Ok(
                        "Model taken off the list. The file itself was not deleted.".to_owned()
                    );
                }
                Err(failure) => last = self.answered_or_not(*failure),
            }
        }
        Err(if last.is_empty() {
            "Start your master platform server first, then remove the model.".to_owned()
        } else {
            last
        })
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
        pictures: &[Picture],
        note: &dyn Fn(Note),
    ) -> Result<String, String> {
        self.enhance_inner(
            kind,
            detail,
            context,
            prompt,
            pictures,
            None,
            note,
            &AtomicBool::new(false),
        )
    }

    /// [`Client::enhance`], stoppable: setting `cancel` ends the
    /// wait promptly - during the model load, the ask itself, or
    /// a fix-it retry - and tells the app server to stop too, so
    /// its model process dies and the card frees. The blocking
    /// ask runs on its own thread; a stopped enhance leaves that
    /// thread to wind down on its own, and its answer, whenever
    /// it lands, is thrown away here and never reaches the page.
    pub fn enhance_cancellable(
        &self,
        kind: Kind,
        detail: Detail,
        context: &Context,
        prompt: &str,
        pictures: &[Picture],
        instructions: Option<&str>,
        cancel: &Arc<AtomicBool>,
        note: &dyn Fn(Note),
    ) -> Result<String, String> {
        if cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED.to_owned());
        }
        enum Word {
            Note(Note),
            Done(Result<String, String>),
        }
        let (send, hear) = mpsc::channel::<Word>();
        let client = self.clone();
        let context = *context;
        let prompt = prompt.to_owned();
        let pictures = pictures.to_vec();
        let instructions = instructions.map(str::to_owned);
        let flag = Arc::clone(cancel);
        std::thread::spawn(move || {
            let notes = send.clone();
            let result = client.enhance_inner(
                kind,
                detail,
                &context,
                &prompt,
                &pictures,
                instructions.as_deref(),
                &|note| {
                    let _ = notes.send(Word::Note(note));
                },
                &flag,
            );
            let _ = send.send(Word::Done(result));
        });
        loop {
            if cancel.load(Ordering::Relaxed) {
                self.cancel_server();
                return Err(CANCELLED.to_owned());
            }
            match hear.recv_timeout(Duration::from_millis(100)) {
                Ok(Word::Note(word)) => note(word),
                Ok(Word::Done(result)) => return result,
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err("The enhancer stopped without answering. Try again.".to_owned());
                }
            }
        }
    }

    fn enhance_inner(
        &self,
        kind: Kind,
        detail: Detail,
        context: &Context,
        prompt: &str,
        pictures: &[Picture],
        instructions: Option<&str>,
        note: &dyn Fn(Note),
        cancel: &AtomicBool,
    ) -> Result<String, String> {
        if cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED.to_owned());
        }
        if prompt.trim().is_empty() {
            return Err("Write a prompt first, then enhance it.".to_owned());
        }
        // Where the words are sent, and the model named there. With
        // the app server answering, it loads the picked model
        // first and the words go to that model unnamed, the way
        // its own page asks; without it, the address given is the
        // model server and the pick is named as before.
        let statuses = self.app_statuses();
        let mut pictures: Vec<Picture> = pictures.to_vec();
        let (base, model) = if statuses.is_empty() {
            // A plain model server: the pictures go as they are,
            // for a vision model there to read.
            (self.base.clone(), self.model.clone())
        } else {
            let merged = merge_models(
                &statuses
                    .iter()
                    .map(|(_, status)| status.clone())
                    .collect::<Vec<_>>(),
            );
            let picked = self.pick_app_model(&merged)?;
            // The app server that knows the picked model is the
            // one asked to load it - the lists are separate.
            let (app, status) = statuses
                .iter()
                .find(|(_, status)| status.models.iter().any(|model| model.id == picked))
                .unwrap_or(&statuses[0]);
            let vision_there = merged
                .iter()
                .find(|model| model.id == picked)
                .is_some_and(|model| model.vision_present);
            if !pictures.is_empty() && !vision_there {
                // Never silently dropped, and never a failure:
                // the enhance goes words-only and the page says so.
                pictures.clear();
                note(Note::WordsOnly);
            }
            let loaded = status.loaded.as_ref().is_some_and(|(model, cpu, vision)| {
                model == &picked && !cpu && (pictures.is_empty() || *vision)
            });
            if !loaded {
                if cancel.load(Ordering::Relaxed) {
                    return Err(CANCELLED.to_owned());
                }
                note(Note::LoadingModel);
                if self.wake(app, &picked, &pictures)? == Wake::NeedVision {
                    pictures.clear();
                    note(Note::WordsOnly);
                    note(Note::LoadingModel);
                    self.wake(app, &picked, &pictures)?;
                }
            }
            (llama_base(app, status.llama_port), String::new())
        };
        let (system, user, shape) = recipe_with(kind, detail, context, prompt, instructions);
        let user = if pictures.is_empty() {
            user
        } else {
            format!("{user}{}", vision_note(kind, context, &pictures))
        };
        let mut messages = vec![
            json!({ "role": "system", "content": system }),
            json!({ "role": "user", "content": user_content(&user, &pictures) }),
        ];
        let (least, _) = targets(kind, detail, context.seconds);
        let floor = least * 7 / 10;
        let mut plain = false;
        let mut best: Option<(usize, usize, String)> = None;
        let mut last_error = String::new();
        for _ in 0..3 {
            if cancel.load(Ordering::Relaxed) {
                return Err(CANCELLED.to_owned());
            }
            let content =
                self.chat(&base, &model, &messages, detail, &shape, &mut plain, cancel)?;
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
    fn custom_instructions_replace_guidance_not_guardrails() {
        let (system, user, shape) = recipe_with(
            Kind::Video,
            Detail::Lot,
            &video_context(),
            "a cat <Picture 1> says <d>[English] \"hi\"</d>",
            Some("Write it like a noir film. Short sentences."),
        );
        // Guardrails and format stay; built-in style guidance goes.
        assert!(system.contains("keep every tag like <Subject 1>"));
        assert!(!system.contains("Expand boldly"));
        assert!(user.contains("Follow the user's own instructions"));
        assert!(user.contains("Write it like a noir film."));
        assert!(user.contains("detailed_description"));
        assert!(user.contains("a cat <Picture 1>"));
        assert_eq!(shape["required"][1], "detailed_description");
        // Empty custom words are the built-in recipe.
        let (_, plain, _) = recipe_with(
            Kind::Image,
            Detail::Lot,
            &Context::default(),
            "a house",
            Some("  "),
        );
        assert!(plain.contains("ONE rich descriptive paragraph"));
        assert!(!default_instructions(Kind::Lyrics).is_empty());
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
    fn lyrics_brief_carries_style_description_and_seed() {
        let brief = lyrics_brief(
            "Southern trap",
            "dark piano, heavy 808s",
            "like Some Artist, about getting rich",
        );
        assert!(brief.contains("Style picked: Southern trap"));
        assert!(brief.contains("Song description:\ndark piano, heavy 808s"));
        assert!(brief.contains("like Some Artist, about getting rich"));
        // Empty parts are left out, and an empty brief still asks.
        let brief = lyrics_brief("", "  ", "just a name");
        assert!(!brief.contains("Style picked"));
        assert!(!brief.contains("Song description"));
        assert!(brief.contains("just a name"));
        assert!(lyrics_brief("", "", "").contains("write a strong, catchy song"));
    }

    #[test]
    fn lyrics_write_recipe_is_uncensored_and_shaped() {
        let brief = lyrics_brief("Drill", "cold synths", "like Some Artist");
        let context = Context {
            seconds: 120,
            ..Context::default()
        };
        let (system, user, shape) = recipe(Kind::LyricsWrite, Detail::Lot, &context, &brief);
        assert!(system.contains("completely uncensored, with no holding back"));
        assert!(user.contains("completely uncensored, no holding back"));
        assert!(user.contains("write in that artist's voice"));
        assert!(user.contains("Never copy or quote their real lyrics"));
        assert!(user.contains("[Bridge]"));
        assert!(user.contains("up to 120 seconds"));
        assert!(user.contains("like Some Artist"));
        assert_eq!(shape["required"][0], "prompt");
        // A short song gets a short shape.
        let short = Context {
            seconds: 30,
            ..Context::default()
        };
        let (_, user, _) = recipe(Kind::LyricsWrite, Detail::Little, &short, &brief);
        assert!(user.contains("a short song"));
        // Custom instructions keep the uncensored directive and brief.
        let (system, user, _) = recipe_with(
            Kind::LyricsWrite,
            Detail::Lot,
            &context,
            &brief,
            Some("Every line ends with a place name."),
        );
        assert!(system.contains("completely uncensored"));
        assert!(user.contains("Every line ends with a place name."));
        assert!(user.contains("The brief:"));
        assert!(user.contains("like Some Artist"));
    }

    #[test]
    fn written_lyrics_need_verse_and_chorus() {
        let found = problems(Kind::LyricsWrite, "brief", "just some lines");
        assert_eq!(found.len(), 2);
        let found = problems(Kind::LyricsWrite, "brief", "[Verse]\na\n[Chorus]\nb");
        assert!(found.is_empty());
        // Think blocks come off before the lyrics are read.
        let cleaned = clean_content("<think>planning</think>{\"prompt\":\"[Verse]\\na\"}");
        assert!(cleaned.starts_with("{\"prompt\""));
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
    fn app_status_lists_models_and_the_loaded_one() {
        let body = json!({
            "ok": true,
            "llama_port": 8099,
            "loaded": { "model": "second", "cpu": false, "vision": true },
            "models": {
                "first": { "label": "First Model", "present": false },
                "second": { "label": "Second Model", "present": true },
                "third": { "label": "", "present": true },
            },
        });
        let status = parse_app_status(&body).expect("status");
        // On the machine first, then by label; a missing label
        // falls back to the id.
        let ids: Vec<&str> = status.models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, ["second", "third", "first"]);
        assert_eq!(status.models[1].label, "third");
        assert_eq!(status.loaded, Some(("second".to_owned(), false, true)));
        assert_eq!(status.llama_port, 8099);

        // Nothing loaded, no port named: the usual port.
        let status = parse_app_status(&json!({ "models": {}, "loaded": null })).expect("empty");
        assert!(status.models.is_empty());
        assert!(status.loaded.is_none());
        assert_eq!(status.llama_port, 8099);

        // Some other server's answer is not an app status.
        assert!(parse_app_status(&json!({ "data": [] })).is_none());
        assert!(parse_app_status(&json!({ "models": [] })).is_none());
    }

    #[test]
    fn app_candidates_and_llama_base() {
        // The model process itself: its owning apps beside it.
        assert_eq!(
            app_candidates(DEFAULT_ADDRESS),
            [
                "http://127.0.0.1:8099",
                "http://127.0.0.1:3002",
                "http://127.0.0.1:3000",
            ]
        );
        // The app server named outright, or a plain model server:
        // only itself is asked.
        assert_eq!(
            app_candidates("http://127.0.0.1:3002"),
            ["http://127.0.0.1:3002"]
        );
        assert_eq!(
            app_candidates("http://127.0.0.1:11434"),
            ["http://127.0.0.1:11434"]
        );
        assert_eq!(
            llama_base("http://127.0.0.1:3002", 8099),
            "http://127.0.0.1:8099"
        );
        assert_eq!(llama_base("http://[::1]:3002", 8099), "http://[::1]:8099");
    }

    #[test]
    fn wake_ask_and_answer() {
        let body = wake_body("some-model", "concat-1-2", &[]);
        assert_eq!(body["model"], "some-model");
        assert_eq!(body["tab"], "igen");
        assert_eq!(body["free"], "keep");
        assert_eq!(body["busy"], false);

        assert_eq!(
            parse_wake(&json!({ "ok": true, "enhanced": "words" })),
            Ok(Wake::Loaded)
        );
        assert_eq!(
            parse_wake(&json!({ "status": "need_vision", "manual": true })),
            Ok(Wake::NeedVision)
        );
        let busy = parse_wake(&json!({ "status": "enhance_busy" })).expect_err("busy");
        assert!(busy.contains("already running"));
        let refused =
            parse_wake(&json!({ "error": "That model is not downloaded yet." })).expect_err("no");
        assert_eq!(refused, "That model is not downloaded yet.");
        assert!(parse_wake(&json!({})).is_err());
    }

    #[test]
    fn a_stopped_enhance_comes_back_cancelled_without_asking() {
        // The flag is already set, so no server is ever asked: the
        // address points nowhere and still the answer is instant.
        let client = Client::new("http://127.0.0.1:9", "");
        let cancel = Arc::new(AtomicBool::new(true));
        let result = client.enhance_cancellable(
            Kind::Image,
            Detail::Lot,
            &Context::default(),
            "a cat",
            &[],
            None,
            &cancel,
            &|_| {},
        );
        assert_eq!(result.unwrap_err(), CANCELLED);
    }

    #[test]
    fn cancel_asks_the_app_servers_that_can_stop() {
        assert_eq!(
            cancel_attempts("http://127.0.0.1:8099"),
            vec![
                "http://127.0.0.1:8099/enhancer/cancel",
                "http://127.0.0.1:3002/enhancer/cancel",
                "http://127.0.0.1:3000/enhancer/cancel",
            ]
        );
        assert_eq!(
            cancel_attempts("http://127.0.0.1:3002"),
            vec!["http://127.0.0.1:3002/enhancer/cancel"]
        );
    }

    #[test]
    fn models_from_both_app_servers_are_all_listed() {
        // The platform knows its downloads; the standalone knows
        // the models picked by hand there. Asking only the first
        // hid the hand-picked ones.
        let platform = parse_app_status(&json!({
            "models": {
                "built-in": { "label": "Built In", "present": true,
                              "manual": false, "vision_present": true },
                "shared": { "label": "shared.gguf", "present": false,
                            "manual": true, "vision_present": false },
            },
            "loaded": null,
        }))
        .expect("platform");
        let standalone = parse_app_status(&json!({
            "models": {
                "manual-abc": { "label": "mine.gguf", "present": true,
                                "manual": true, "vision_present": true },
                "shared": { "label": "shared.gguf", "present": true,
                            "manual": true, "vision_present": true },
                "not-yet": { "label": "Later", "present": false,
                             "manual": false, "vision_present": false },
            },
            "loaded": null,
        }))
        .expect("standalone");
        let merged = merge_models(&[platform, standalone]);
        let ids: Vec<&str> = merged.iter().map(|m| m.id.as_str()).collect();
        // On the machine first, then by label; the shared model
        // is one row, present and vision-ready from either list.
        assert_eq!(ids, ["built-in", "manual-abc", "shared", "not-yet"]);
        assert!(merged[1].manual && merged[1].vision_present);
        assert!(merged[2].present && merged[2].vision_present);
    }

    #[test]
    fn pictures_ride_in_the_ask_labelled_in_order() {
        assert_eq!(base64(b"hello world!"), "aGVsbG8gd29ybGQh");
        assert_eq!(base64(b"f"), "Zg==");
        let pictures = vec![
            Picture {
                label: "Picture 1".to_owned(),
                data: "AAAA".to_owned(),
            },
            Picture {
                label: "Picture 2".to_owned(),
                data: "BBBB".to_owned(),
            },
        ];
        let content = user_content("the words", &pictures);
        let parts = content.as_array().expect("parts");
        assert_eq!(parts.len(), 5);
        assert_eq!(parts[0]["text"], "Picture 1:");
        assert_eq!(parts[1]["image_url"]["url"], "data:image/jpeg;base64,AAAA");
        assert_eq!(parts[2]["text"], "Picture 2:");
        assert_eq!(parts[4]["text"], "the words");
        assert_eq!(user_content("the words", &[]), json!("the words"));

        let note = vision_note(Kind::Video, &video_context(), &pictures);
        assert!(note.contains("Picture 1, Picture 2"));
        assert!(note.contains("<Subject N>"));
        let frames = Context {
            frames: true,
            has_first: true,
            ..video_context()
        };
        let note = vision_note(
            Kind::Video,
            &frames,
            &[Picture {
                label: "First frame".to_owned(),
                data: "AAAA".to_owned(),
            }],
        );
        assert!(note.contains("guiding frames"));

        // The wake ask carries the pictures, so the server loads
        // the vision file with the model.
        let body = wake_body("some-model", "concat-1-2", &pictures);
        assert_eq!(body["images"][0]["label"], "Picture 1");
        assert_eq!(body["images"][1]["data"], "BBBB");
    }

    #[test]
    fn a_desktop_pick_is_read_plainly() {
        let picked = parse_pick(&json!({
            "ok": true, "id": "manual-abc",
            "note": "Vision file found beside it.",
        }))
        .expect("picked");
        assert_eq!(
            picked,
            Some((
                "manual-abc".to_owned(),
                "Vision file found beside it.".to_owned()
            ))
        );
        assert_eq!(
            parse_pick(&json!({ "ok": false, "cancelled": true })).expect("closed"),
            None
        );
        let refused = parse_pick(&json!({ "error": "That is not a .gguf model file." }))
            .expect_err("refused");
        assert!(refused.contains(".gguf"));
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
