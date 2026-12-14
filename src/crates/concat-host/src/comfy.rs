// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Jareer Abdullah

//! ComfyUI on this machine, for the AI Create page: the MiniMax H3 video,
//! Krea image, ACE Music and RelayVSR upscale workflows, queued on the
//! ComfyUI the
//! person already runs and collected back as files.
//!
//! The workflows are templates, kept whole in `workflows/` and filled the
//! way they were filled before they lived here: clone the template, write
//! the prompt, the model, the size and the seed into their nodes, rebuild
//! the LoRA chain from the rows that are on, wire the pictures that were
//! given and delete the ones that were not. Nothing is constructed from
//! scratch, so a node the template carries is a node the run carries.
//!
//! A run is one job at a time, on the caller's thread: upload the
//! pictures, queue the workflow, then listen - the progress socket for
//! how far the sampling is, the history for the files, either one able
//! to say the run is done. Cancel asks ComfyUI to stop and is believed
//! either way: a run the person stopped is stopped here even if the
//! server takes a moment to agree.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use concat_core::Halt;
use serde_json::{Map, Value, json};

use crate::net::{self, Trust};

/// The three workflow templates, as they were exported from ComfyUI.
const VIDEO_TEMPLATE: &str = include_str!("../workflows/minimax-h3.json");
const IMAGE_TEMPLATE: &str = include_str!("../workflows/krea-image.json");
const UPSCALE_TEMPLATE: &str = include_str!("../workflows/relayvsr-upscale.json");
const MUSIC_TEMPLATE: &str = include_str!("../workflows/ace-music.json");

/// Where ComfyUI listens unless the person says otherwise.
pub const DEFAULT_ADDRESS: &str = "http://127.0.0.1:8188";

/// The aspect ratios both generators offer, as (across, down).
pub const RATIOS: [(u32, u32); 8] = [
    (1, 1),
    (2, 3),
    (3, 2),
    (3, 4),
    (4, 3),
    (9, 16),
    (16, 9),
    (21, 9),
];

/// The row of [`RATIOS`] nearest a size's shape, for showing which
/// shape button a project's own ratio stands closest to. The size a
/// run is made at follows the project exactly; this is only the
/// button that lights.
pub fn nearest_ratio(width: u32, height: u32) -> usize {
    let shape = f64::from(width.max(1)) / f64::from(height.max(1));
    RATIOS
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            let err = |ratio: &(u32, u32)| {
                (shape / (f64::from(ratio.0) / f64::from(ratio.1)))
                    .ln()
                    .abs()
            };
            err(a).total_cmp(&err(b))
        })
        .map(|(at, _)| at)
        .unwrap_or(0)
}

/// The lengths a video may be, in seconds.
pub const DURATIONS: [u32; 6] = [3, 5, 8, 10, 12, 15];

/// The longest a song may be, in seconds. It is a maximum: the model
/// may finish sooner when the song ends naturally.
pub const MUSIC_DURATIONS: [u32; 7] = [30, 60, 120, 180, 240, 300, 600];

/// Description and lyrics together may be at most this many
/// characters; the music model reads no more.
pub const MUSIC_CHAR_LIMIT: usize = 4096;

/// The music styles a song can start from: (category, name, the words
/// picking it puts in the description box). The words describe a
/// sound - tempo, instruments, the voice, the production - and stay
/// editable after picking, like any description typed by hand.
#[rustfmt::skip]
pub const MUSIC_STYLES: &[(&str, &str, &str)] = &[
    ("Hip-Hop & Rap", "Notorious B.I.G. style", "90s East Coast boom bap hip-hop, 92 BPM, dusty jazz piano loop, heavy kick and snare, deep rolling bassline. Male rapper with a deep smooth baritone, laid-back confident flow, vivid street storytelling, effortless rhymes. Soulful female vocal hook. Clean lyrics, warm vinyl crackle, classic New York production."),
    ("Hip-Hop & Rap", "Tupac style", "90s West Coast hip-hop, 90 BPM, funky bassline, soulful piano and strings, G-funk synths. Male rapper with a passionate raspy voice, emotional urgent delivery, poetic verses about struggle and hope. Big melodic sung chorus. Clean lyrics, heartfelt and raw, classic California production."),
    ("Hip-Hop & Rap", "Ludacris style", "High-energy Southern hip-hop, Atlanta bounce, 98 BPM, booming 808 bass, crisp snare, funky synth stabs and brass hits. Male rapper with a deep playful voice, fast triplet flows, exaggerated delivery, witty punchlines, ad-libs between lines. Huge call-and-response chorus with crowd chants. Clean lyrics, fun and cocky, club-ready mix."),
    ("Hip-Hop & Rap", "Eminem style", "Aggressive hip-hop, 140 BPM, dark minor-key piano, hard-hitting drums, tense strings. Male rapper with an intense nasal voice, rapid-fire multisyllabic rhymes, shifting speeds, angry and confessional delivery. Dramatic shouted chorus. Clean lyrics, raw emotion, dramatic cinematic production."),
    ("Hip-Hop & Rap", "Jay-Z style", "Polished East Coast hip-hop, 95 BPM, soul sample loop with chopped vocals, crisp drums, luxurious strings. Male rapper with a cool confident voice, relaxed behind-the-beat flow, clever wordplay about success and hustle. Smooth sung hook. Clean lyrics, expensive-sounding mix, timeless New York production."),
    ("Hip-Hop & Rap", "Kanye West style", "Soulful hip-hop, 90 BPM, sped-up soul sample with pitched vocals, gospel choir touches, booming drums, orchestral strings. Male rapper with an earnest voice, thoughtful verses about faith, fame and ambition. Grand anthemic chorus. Clean lyrics, lush maximalist production."),
    ("Hip-Hop & Rap", "50 Cent style", "Hard street hip-hop, 95 BPM, dark piano riff, heavy bass, menacing strings, sparse hard drums. Male rapper with a low gritty voice, slow deliberate flow, cocky taunting delivery. Catchy repetitive chant hook. Clean lyrics, dark club energy, punchy mix."),
    ("Hip-Hop & Rap", "Bone Thugs-N-Harmony style", "Melodic Midwest hip-hop, 140 BPM, smooth R&B chords, deep bass, shimmering synths. Multiple male rappers harmonizing, rapid melodic double-time flows that sing and rap at once, layered harmonies on every line. Soaring sung chorus. Clean lyrics, spiritual and emotional, silky production."),
    ("Hip-Hop & Rap", "Nicki Minaj style", "Bold pop-rap, 130 BPM, bright synths, punchy pop drums, playful sound effects. Female rapper with an animated voice switching between sweet singing and fierce rapid verses, character voices, witty punchlines. Huge pop chorus with sung hook. Clean lyrics, colorful and confident, glossy production."),
    ("Hip-Hop & Rap", "Megan Thee Stallion style", "Hard Southern hip-hop, 100 BPM, booming 808s, aggressive brass and synth stabs. Female rapper with a deep powerful voice, commanding confident flow, boastful punchlines, strong ad-libs. Chant-style chorus made for dancing. Clean lyrics, fierce and fun, chest-rattling mix."),
    ("Hip-Hop & Rap", "Drake style", "Moody melodic hip-hop, 85 BPM, atmospheric synths, soft piano, deep sub bass, sparse trap drums. Male artist half-singing half-rapping with a smooth emotional voice, introspective verses about success and relationships. Melodic sung hook. Clean lyrics, spacious late-night production."),
    ("Hip-Hop & Rap", "Kendrick Lamar style", "Jazz-infused West Coast hip-hop, 95 BPM, live jazz band, funky bass, soulful samples, shifting beat switches. Male rapper with a dynamic voice changing characters and cadences, dense poetic storytelling. Thoughtful sung chorus. Clean lyrics, artistic and layered production."),
    ("Hip-Hop & Rap", "Lil Wayne style", "Southern hip-hop, 100 BPM, heavy synth lead, booming 808s, hard snare. Male rapper with a raspy voice, stream-of-consciousness flow, endless punchlines and metaphors, playful ad-libs. Catchy repetitive hook. Clean lyrics, energetic mixtape feel."),
    ("Hip-Hop & Rap", "Snoop Dogg style", "Laid-back G-funk, 95 BPM, funky bassline, whiny synth lead, smooth West Coast groove. Male rapper with a smooth relaxed drawl, effortless flowing delivery, cool and playful. Funky sung chorus. Clean lyrics, sunny California production."),
    ("Hip-Hop & Rap", "Outkast style", "Eclectic Southern hip-hop, 100 BPM, funky live bass, gospel organ, quirky synths, soulful horns. Two male rappers trading verses, one smooth and poetic, one wild and animated. Big funky sung chorus. Clean lyrics, creative and joyful production."),
    ("Hip-Hop & Rap", "Missy Elliott style", "Futuristic hip-hop, 105 BPM, bouncy electronic beat, weird synth sounds, heavy bass, playful effects. Female rapper with a bold confident voice, rhythmic stop-start flow, fun call-and-response lines. Catchy chant chorus. Clean lyrics, inventive dance production."),
    ("Hip-Hop & Rap", "Cardi B style", "Hard trap hip-hop, 140 BPM, dark piano, rattling hi-hats, booming 808s. Female rapper with a loud Bronx-accented voice, aggressive confident flow, funny boastful punchlines. Simple chant hook. Clean lyrics, raw club energy."),
    ("R&B & Soul", "Beyoncé style", "Powerful modern R&B pop, 100 BPM, lush harmonies, punchy drums, strings and horns. Female singer with a huge soulful voice, runs and belts, confident empowering delivery. Massive anthemic chorus. Clean lyrics, glossy stadium production."),
    ("R&B & Soul", "Usher style", "Smooth 2000s R&B, 95 BPM, silky synths, finger snaps, deep bass, romantic piano. Male singer with a smooth tenor, falsetto runs, heartfelt verses about love. Big melodic chorus. Clean lyrics, polished romantic production."),
    ("R&B & Soul", "Alicia Keys style", "Soulful piano R&B, 85 BPM, grand piano lead, warm strings, gentle drums. Female singer with a rich powerful voice, gospel-tinged delivery, emotional storytelling. Soaring chorus. Clean lyrics, timeless soul production."),
    ("R&B & Soul", "Bruno Mars style", "Retro funk pop, 110 BPM, funky bass, disco strings, horns, tight drums. Male singer with a bright soulful voice, playful energy, falsetto hooks. Huge singalong chorus. Clean lyrics, joyful vintage-meets-modern production."),
    ("R&B & Soul", "Whitney Houston style", "Classic power ballad, 75 BPM, piano and strings building to full band. Female singer with a towering crystal-clear voice, huge sustained notes, emotional verses exploding into a giant chorus. Clean lyrics, grand 80s production."),
    ("R&B & Soul", "Marvin Gaye style", "Classic Motown soul, 95 BPM, smooth bassline, strings, tambourine, warm horns. Male singer with a silky voice, layered harmonies, romantic pleading delivery. Smooth chorus. Clean lyrics, warm vintage production."),
    ("Pop", "Taylor Swift style", "Modern pop storytelling, 115 BPM, acoustic guitar and bright synths, punchy drums. Female singer with a clear conversational voice, detailed personal verses, huge catchy chorus. Clean lyrics, polished radio production."),
    ("Pop", "Ed Sheeran style", "Acoustic pop, 100 BPM, looped acoustic guitar, handclaps, warm bass. Male singer with a gentle soulful voice, rhythmic verses, romantic singalong chorus. Clean lyrics, intimate production that builds big."),
    ("Pop", "Adele style", "Emotional soul pop ballad, 80 BPM, piano, strings, gospel backing vocals. Female singer with a deep powerful voice, heartbroken verses, massive belted chorus. Clean lyrics, grand timeless production."),
    ("Pop", "Michael Jackson style", "80s dance pop, 115 BPM, funky bassline, punchy drums, bright synths, guitar riffs. Male singer with a rhythmic breathy voice, hiccups and ad-libs, explosive dance chorus. Clean lyrics, precision pop production."),
    ("Pop", "Dua Lipa style", "Disco pop, 120 BPM, funky bass, disco strings, four-on-the-floor drums. Female singer with a cool smoky voice, confident verses, euphoric dance chorus. Clean lyrics, glossy club production."),
    ("Country", "Johnny Cash style", "Classic outlaw country, 100 BPM, boom-chicka-boom guitar, upright bass, simple drums. Male singer with a deep weathered baritone, plainspoken storytelling verses. Simple memorable chorus. Clean lyrics, raw vintage production."),
    ("Country", "Dolly Parton style", "Classic country, 110 BPM, acoustic guitar, fiddle, steel guitar, piano. Female singer with a bright sweet voice and vibrato, heartfelt storytelling, soaring chorus. Clean lyrics, warm Nashville production."),
    ("Country", "Luke Combs style", "Modern country rock, 100 BPM, electric guitars, big drums, fiddle touches. Male singer with a gritty powerful voice, working-man verses, arena-sized chorus. Clean lyrics, punchy modern production."),
    ("Country", "Chris Stapleton style", "Southern soul country, 85 BPM, bluesy electric guitar, organ, steady groove. Male singer with a raspy soulful voice, emotional verses, huge belted chorus. Clean lyrics, raw live-band production."),
    ("Rock", "AC/DC style", "Hard rock, 125 BPM, crunchy power-chord guitars, pounding drums, driving bass. Male singer with a high raspy screech, simple shout-along chorus, guitar solo. Clean lyrics, raw loud production."),
    ("Rock", "Metallica style", "Thrash metal, 180 BPM, fast palm-muted guitars, double-kick drums, heavy bass. Male singer with a gritty bark, aggressive verses, anthemic chorus, shredding solo. Clean lyrics, massive heavy production."),
    ("Rock", "Queen style", "Theatrical rock, 120 BPM, layered guitars, piano, operatic harmonies, stomping drums. Male singer with a huge operatic voice, dramatic verses, stadium chant chorus. Clean lyrics, grand layered production."),
    ("Rock", "Nirvana style", "Grunge rock, 115 BPM, quiet-loud dynamics, distorted guitars, raw drums. Male singer with a raspy voice, mumbled verses exploding into screamed chorus. Clean lyrics, raw underground production."),
    ("Rock", "Elvis Presley style", "50s rock and roll, 160 BPM, twangy guitar, slap bass, piano, simple drums. Male singer with a deep smooth voice, playful hiccups, catchy chorus. Clean lyrics, vintage Sun Studio production."),
    ("Gospel & Worship", "Gospel choir", "Uplifting gospel, 100 BPM, piano, Hammond organ, handclaps, full choir harmonies. Powerful lead singer trading lines with the choir, call-and-response, joyful build to a big finish. Clean lyrics of praise and hope, warm live production."),
    ("Gospel & Worship", "Modern worship", "Contemporary worship, 75 BPM, atmospheric guitars, piano, soft drums building to an anthem. Gentle lead vocal, singable repetitive chorus, big final section with harmonies. Clean lyrics of praise, spacious production."),
    ("Gospel & Worship", "Classic hymn", "Traditional hymn, 80 BPM, piano and organ, four-part harmonies. Congregation-style singing, reverent verses, strong final verse. Clean sacred lyrics, simple timeless production."),
    ("Jazz, Blues & Chill", "Louis Armstrong style", "Classic New Orleans jazz, 120 BPM, trumpet lead, clarinet, banjo, upright bass, swinging drums. Male singer with a gravelly joyful voice, scat singing, cheerful chorus. Clean lyrics, vintage warm production."),
    ("Jazz, Blues & Chill", "B.B. King style", "Electric blues, 90 BPM, expressive lead guitar with vibrato, Hammond organ, horns, shuffle drums. Male singer with a soulful gritty voice, call-and-response with the guitar. Clean lyrics, smoky club production."),
    ("Jazz, Blues & Chill", "Lo-fi chill", "Lo-fi hip-hop instrumental, 80 BPM, dusty piano chords, vinyl crackle, soft boom bap drums, warm bass. No vocals, relaxing study mood, gentle tape wobble. Cozy production."),
    ("Jazz, Blues & Chill", "Smooth jazz", "Smooth jazz instrumental, 95 BPM, silky saxophone lead, electric piano, gentle groove, soft bass. No vocals, romantic evening mood, polished production."),
    ("Dance & Electronic", "House anthem", "Uplifting house, 124 BPM, four-on-the-floor kick, piano chords, diva vocal chops, big build and drop. Female singer with a powerful voice, euphoric chorus. Clean lyrics, festival production."),
    ("Dance & Electronic", "Dubstep drop", "Heavy dubstep, 150 BPM, half-time drums, growling bass wobbles, dramatic build, massive drop. Minimal chopped vocal samples, no full lyrics. Clean, huge sound-design production."),
    ("Dance & Electronic", "Synthwave", "Retro synthwave instrumental, 110 BPM, analog synths, gated drums, driving bass arpeggio. No vocals, neon 80s night-drive mood, glossy retro production."),
    ("Cinematic & Other", "Epic trailer", "Epic cinematic orchestral, 90 BPM, taiko drums, soaring strings, brass fanfares, choir. No lyrics, heroic building intensity, massive final hit. Hollywood trailer production."),
    ("Cinematic & Other", "Emotional piano", "Emotional piano ballad instrumental, 70 BPM, solo grand piano with soft strings. No vocals, tender and hopeful, gentle build. Intimate film-score production."),
    ("Cinematic & Other", "Reggae", "Classic reggae, 75 BPM, offbeat guitar skank, deep bass, organ, relaxed drums. Male singer with a warm voice, uplifting verses, singalong chorus. Clean lyrics, sunny production."),
    ("Cinematic & Other", "Latin pop", "Latin pop reggaeton, 95 BPM, dembow rhythm, bright synths, acoustic guitar touches. Male and female singers trading lines, catchy bilingual chorus. Clean lyrics, glossy summer production."),
    ("Cinematic & Other", "Kids fun song", "Cheerful kids song, 120 BPM, ukulele, handclaps, xylophone, simple drums. Friendly group singing, easy repetitive chorus, counting or ABC theme. Clean simple lyrics, bright production."),
];

/// One LoRA row: a file, how hard it pulls, and whether it is in the run.
/// A row that is off, or names nothing, is left out and the chain closes
/// over it, so the rows after it move up a node.
#[derive(Clone, Debug, PartialEq)]
pub struct LoraChoice {
    /// The LoRA file, as ComfyUI lists it.
    pub name: String,
    /// 0 to 3.
    pub strength: f64,
    /// In the run or not. A row on at strength 0 is still sent.
    pub on: bool,
}

/// How a video's pictures are given: references it should look like, or
/// the frame it starts (and maybe ends) on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoMode {
    /// Up to four reference pictures.
    Reference,
    /// A first frame, a last frame, either, or neither.
    Frames,
}

/// A video to make. The picture paths are files on this disk; they are
/// uploaded as part of the run.
#[derive(Clone, Debug)]
pub struct VideoRequest {
    /// What happens in it.
    pub prompt: String,
    /// The diffusion model file.
    pub model: String,
    /// The LoRA rows, at most four.
    pub loras: Vec<LoraChoice>,
    /// References or frames.
    pub mode: VideoMode,
    /// The reference pictures that are filled, in order; gaps have
    /// already closed, so the first is reference 1.
    pub references: Vec<PathBuf>,
    /// The frame it starts on, in Frames mode.
    pub first_frame: Option<PathBuf>,
    /// The frame it ends on, in Frames mode.
    pub last_frame: Option<PathBuf>,
    /// The governing frame's own size, when there is one: the aspect
    /// follows it rather than the ratio picked.
    pub frame_size: Option<(u32, u32)>,
    /// The governing frame was taken off a video, so its exact shape is
    /// kept - scaled to the megapixels, even numbers only - rather than
    /// snapped to a multiple of 32.
    pub frame_from_video: bool,
    /// A row of [`RATIOS`].
    pub ratio: usize,
    /// The picture's area, in decimal megapixels: 0.5 to 1.
    pub megapixels: f64,
    /// One of [`DURATIONS`].
    pub seconds: u32,
    /// 2 or 4; the workflow's switch picks the adapter to match.
    pub steps: u32,
    /// The noise seed.
    pub seed: u64,
}

/// A picture to make.
#[derive(Clone, Debug)]
pub struct ImageRequest {
    /// What is in it.
    pub prompt: String,
    /// The diffusion model file.
    pub model: String,
    /// The LoRA rows, at most four.
    pub loras: Vec<LoraChoice>,
    /// A row of [`RATIOS`].
    pub ratio: usize,
    /// The picture's area, in decimal megapixels: 0.5 to 1.5.
    pub megapixels: f64,
    /// The noise seed.
    pub seed: u64,
}

/// A video to upscale, whole: its sound and frame rate pass through the
/// workflow untouched.
#[derive(Clone, Debug)]
pub struct UpscaleRequest {
    /// The file, on this disk.
    pub source: PathBuf,
    /// The source's size, when the window knows it; probed here
    /// when it does not, so the cap below can be kept.
    pub source_size: Option<(u32, u32)>,
    /// The most the result may be, in decimal megapixels: the
    /// workflow doubles the source, and the frames are scaled down
    /// first when that would pass this, so the card is not asked
    /// for more than the person allowed.
    pub megapixels: f64,
}

/// The size an upscale comes out at: twice the source, unless that
/// passes the megapixel cap, when it is scaled down to the cap
/// keeping the shape. Even sides, and never over the cap.
pub fn upscale_output_size(source: (u32, u32), megapixels: f64) -> (u32, u32) {
    let natural = (
        source.0.saturating_mul(2).max(2),
        source.1.saturating_mul(2).max(2),
    );
    let cap = megapixels.max(0.01) * 1_000_000.0;
    if f64::from(natural.0) * f64::from(natural.1) <= cap {
        return natural;
    }
    let scale = (cap / (f64::from(natural.0) * f64::from(natural.1))).sqrt();
    let even_down = |side: u32| ((f64::from(side) * scale / 2.0).floor() * 2.0).max(2.0) as u32;
    let (mut width, mut height) = (even_down(natural.0), even_down(natural.1));
    while f64::from(width) * f64::from(height) > cap {
        if width >= height && width > 2 {
            width -= 2;
        } else if height > 2 {
            height -= 2;
        } else {
            break;
        }
    }
    (width, height)
}

/// A song to make. The description is the sound of it - genre, tempo,
/// instruments, the voice - and the lyrics, when there are any, carry
/// their section tags ([Verse], [Chorus]) in the text. Empty lyrics
/// make an instrumental.
#[derive(Clone, Debug)]
pub struct MusicRequest {
    /// What the song sounds like.
    pub description: String,
    /// The words sung, or empty for an instrumental.
    pub lyrics: String,
    /// The checkpoint file, as ComfyUI lists it.
    pub model: String,
    /// The longest the song may be, in seconds: a row of
    /// [`MUSIC_DURATIONS`].
    pub seconds: u32,
    /// The noise seed.
    pub seed: u64,
}

/// What a run is doing, in the order it does it. The window says it in
/// the reader's language; the fraction beside it is how far through the
/// whole run that is, as far as anyone can tell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// The enhancer's model is being unloaded, so the generation
    /// gets the whole graphics card.
    FreeingModel,
    /// The model server would not unload; the run goes ahead
    /// anyway, and may be slow or short of room.
    ModelKept,
    /// The pictures are going to ComfyUI.
    Uploading,
    /// Queued, or the model is loading.
    Loading,
    /// The prompt and pictures are being read.
    Encoding,
    /// The sampling itself, the long part.
    Sampling,
    /// The frames are being decoded.
    Decoding,
    /// The file is being written and brought back.
    Saving,
}

/// How far a run has got.
#[derive(Clone, Copy, Debug)]
pub struct Progress {
    /// The step under way.
    pub stage: Stage,
    /// 0 to 1, and never backwards.
    pub fraction: f32,
}

/// How asking ComfyUI to make room for the enhancer went. The
/// enhance goes ahead either way; this only decides what the page
/// says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FreeOutcome {
    /// ComfyUI unloaded its models; the card is the enhancer's.
    Freed,
    /// Free VRAM already looks like room for both.
    RoomEnough,
    /// A job is running or queued, so nothing was touched.
    Busy,
    /// ComfyUI would not free; the enhance may be slow.
    Kept,
    /// ComfyUI did not answer, so it holds nothing to free.
    Unreachable,
}

/// Free and total VRAM of the first device ComfyUI reports.
pub fn vram(stats: &Value) -> Option<(u64, u64)> {
    let device = stats.get("devices")?.as_array()?.first()?;
    let free = device.get("vram_free")?.as_u64()?;
    let total = device.get("vram_total")?.as_u64()?;
    Some((free, total))
}

/// Whether free VRAM is too tight to load a local model beside
/// what ComfyUI holds. The model's size is not known here, so the
/// line is a plain one: under about 9 GiB free - a mid-size model,
/// its context and working room - or under three fifths of a
/// smaller card.
pub fn needs_free(free: u64, total: u64) -> bool {
    const ROOM: u64 = 9 * 1024 * 1024 * 1024;
    free < ROOM.min(total * 3 / 5)
}

/// Whether ComfyUI has a job running or waiting.
pub fn queue_busy(queue: &Value) -> bool {
    ["queue_running", "queue_pending"].iter().any(|key| {
        queue
            .get(key)
            .and_then(Value::as_array)
            .is_some_and(|jobs| !jobs.is_empty())
    })
}

/// A file a run made, brought back to this disk.
#[derive(Clone, Debug)]
pub struct Made {
    /// Where it was put.
    pub path: PathBuf,
    /// What ComfyUI called it.
    pub filename: String,
    /// A moving picture or a still.
    pub video: bool,
}

/// The size a ratio and an area make, searched the way it was searched
/// before: the multiples of `step` near the ideal, scored on shape first
/// and area second. `floor` is the shortest side allowed.
fn size_for(ratio: f64, megapixels: f64, step: u32, reach: i32, floor: u32) -> (u32, u32) {
    let target = megapixels * 1_000_000.0;
    let ideal_w = (target * ratio).sqrt();
    let ideal_h = (target / ratio).sqrt();
    let step = f64::from(step);
    let mut best: Option<(u32, u32)> = None;
    let mut best_err = f64::INFINITY;
    for dw in -reach..=reach {
        for dh in -reach..=reach {
            let w = (ideal_w / step).round() * step + f64::from(dw) * step;
            let h = (ideal_h / step).round() * step + f64::from(dh) * step;
            if w < f64::from(floor) || h < f64::from(floor) {
                continue;
            }
            let err = ((w / h) / ratio).ln().abs() * 2.0 + ((w * h) / target).ln().abs();
            if err < best_err {
                best_err = err;
                best = Some((w as u32, h as u32));
            }
        }
    }
    best.unwrap_or_else(|| {
        // A shape so extreme nothing in reach clears the floor: the short
        // side pinned at it, the long side following the ratio.
        if ratio >= 1.0 {
            (
                ((f64::from(floor) * ratio / step).round() * step).max(f64::from(floor)) as u32,
                floor,
            )
        } else {
            (
                floor,
                ((f64::from(floor) / ratio / step).round() * step).max(f64::from(floor)) as u32,
            )
        }
    })
}

/// The size a video is made at: multiples of 32, or the governing
/// frame's exact shape when it came off a video.
pub fn video_size(request: &VideoRequest) -> (u32, u32) {
    if let (Some((w, h)), true) = (request.frame_size, request.frame_from_video) {
        let target = request.megapixels * 1_000_000.0;
        let scale = (target / (f64::from(w) * f64::from(h))).sqrt();
        let even = |side: u32| ((f64::from(side) * scale / 2.0).round() * 2.0).max(2.0) as u32;
        return (even(w), even(h));
    }
    let ratio = match request.frame_size {
        Some((w, h)) => f64::from(w) / f64::from(h.max(1)),
        None => {
            let (rw, rh) = RATIOS[request.ratio.min(RATIOS.len() - 1)];
            f64::from(rw) / f64::from(rh)
        }
    };
    size_for(ratio, request.megapixels, 32, 6, 256)
}

/// The size a picture is made at: multiples of 8.
pub fn image_size(request: &ImageRequest) -> (u32, u32) {
    let (rw, rh) = RATIOS[request.ratio.min(RATIOS.len() - 1)];
    size_for(f64::from(rw) / f64::from(rh), request.megapixels, 8, 8, 64)
}

/// A template, parsed. The templates are this build's own, so a parse
/// failure is a bug here and says so.
fn template(text: &str) -> Map<String, Value> {
    match serde_json::from_str::<Value>(text) {
        Ok(Value::Object(nodes)) => nodes,
        _ => Map::new(),
    }
}

/// One node's inputs, for writing into.
fn inputs<'a>(
    workflow: &'a mut Map<String, Value>,
    node: &str,
) -> Option<&'a mut Map<String, Value>> {
    workflow
        .get_mut(node)?
        .as_object_mut()?
        .get_mut("inputs")?
        .as_object_mut()
}

/// The LoRA chain rebuilt from the rows that are on: the old nodes go,
/// the active rows take the node ids in order, and `sink` - the node
/// that took the model from the last LoRA - is pointed at whatever the
/// chain now ends with, the model loader itself when no row is on.
fn rebuild_loras(
    workflow: &mut Map<String, Value>,
    node_ids: [&str; 4],
    loader: &str,
    sink: &str,
    loras: &[LoraChoice],
) {
    for id in node_ids {
        workflow.remove(id);
    }
    let mut prev = loader.to_owned();
    for (row, id) in loras
        .iter()
        .filter(|row| row.on && !row.name.trim().is_empty())
        .take(4)
        .zip(node_ids)
    {
        workflow.insert(
            id.to_owned(),
            json!({
                "inputs": {
                    "lora_name": row.name.trim(),
                    "strength_model": (row.strength * 100.0).round() / 100.0,
                    "model": [prev, 0],
                },
                "class_type": "LoraLoaderModelOnly",
                "_meta": { "title": "Load LoRA" },
            }),
        );
        prev = id.to_owned();
    }
    if let Some(sink_inputs) = inputs(workflow, sink) {
        sink_inputs.insert("model".into(), json!([prev, 0]));
    }
}

/// A picture node, as the templates hold them.
fn load_image(uploaded: &str) -> Value {
    json!({
        "inputs": { "image": uploaded },
        "class_type": "LoadImage",
        "_meta": { "title": "Load Image" },
    })
}

/// The video workflow, filled. `uploaded` names what the pictures were
/// uploaded as, in the order the request gave them: the references, or
/// the first frame then the last, each present only when it was given.
pub fn video_workflow(request: &VideoRequest, uploaded: &[String]) -> Value {
    let mut workflow = template(VIDEO_TEMPLATE);
    // Two nodes the export left unconnected; they were never submitted.
    workflow.remove("105_15");
    workflow.remove("105_17");
    let (width, height) = video_size(request);
    if let Some(node) = inputs(&mut workflow, "162") {
        node.insert("value".into(), json!(request.prompt));
    }
    if let Some(node) = inputs(&mut workflow, "400") {
        node.insert("int".into(), json!(width));
    }
    if let Some(node) = inputs(&mut workflow, "399") {
        node.insert("int".into(), json!(height));
    }
    if let Some(node) = inputs(&mut workflow, "105_111") {
        node.insert("value".into(), json!(request.seconds));
    }
    if let Some(node) = inputs(&mut workflow, "396:392") {
        node.insert("value".into(), json!(request.steps));
    }
    if let Some(node) = inputs(&mut workflow, "340") {
        node.insert("noise_seed".into(), json!(request.seed));
    }
    if let Some(node) = inputs(&mut workflow, "105_6") {
        node.insert("unet_name".into(), json!(request.model));
    }
    rebuild_loras(
        &mut workflow,
        ["105_144", "105_145", "ui_lora_3", "ui_lora_4"],
        "105_6",
        "344",
        &request.loras,
    );
    // Every picture node goes, and the ones this run has are put back:
    // a mode's pictures never ride along into the other mode.
    for id in ["360", "349", "402", "403", "346", "347", "404"] {
        workflow.remove(id);
    }
    if let Some(node) = inputs(&mut workflow, "345") {
        for key in [
            "ref_images.ref_image_1",
            "ref_images.ref_image_2",
            "ref_images.ref_image_3",
            "ref_images.ref_image_4",
            "first_frame",
            "last_frame",
        ] {
            node.remove(key);
        }
    }
    match request.mode {
        VideoMode::Reference => {
            for (at, (id, name)) in ["360", "349", "402", "403"]
                .into_iter()
                .zip(uploaded.iter())
                .enumerate()
            {
                workflow.insert(id.into(), load_image(name));
                if let Some(node) = inputs(&mut workflow, "345") {
                    node.insert(format!("ref_images.ref_image_{}", at + 1), json!([id, 0]));
                }
            }
        }
        VideoMode::Frames => {
            let mut names = uploaded.iter();
            if request.first_frame.is_some()
                && let Some(name) = names.next()
            {
                workflow.insert("346".into(), load_image(name));
                workflow.insert(
                    "347".into(),
                    json!({
                        "inputs": {
                            "upscale_method": "nearest-exact",
                            "megapixels": request.megapixels,
                            "resolution_steps": 1,
                            "image": ["346", 0],
                        },
                        "class_type": "ImageScaleToTotalPixels",
                        "_meta": { "title": "Scale Image to Total Pixels" },
                    }),
                );
                if let Some(node) = inputs(&mut workflow, "345") {
                    node.insert("first_frame".into(), json!(["347", 0]));
                }
            }
            if request.last_frame.is_some()
                && let Some(name) = names.next()
            {
                // No scale node on the last frame: the workflow's own
                // asymmetry, kept.
                workflow.insert("404".into(), load_image(name));
                if let Some(node) = inputs(&mut workflow, "345") {
                    node.insert("last_frame".into(), json!(["404", 0]));
                }
            }
        }
    }
    Value::Object(workflow)
}

/// The picture workflow, filled.
pub fn image_workflow(request: &ImageRequest) -> Value {
    let mut workflow = template(IMAGE_TEMPLATE);
    let (width, height) = image_size(request);
    if let Some(node) = inputs(&mut workflow, "62") {
        node.insert("value".into(), json!(request.prompt));
    }
    if let Some(node) = inputs(&mut workflow, "52") {
        node.insert("int".into(), json!(width));
    }
    if let Some(node) = inputs(&mut workflow, "51") {
        node.insert("int".into(), json!(height));
    }
    if let Some(node) = inputs(&mut workflow, "57") {
        node.insert("unet_name".into(), json!(request.model));
    }
    if let Some(node) = inputs(&mut workflow, "55") {
        node.insert("seed".into(), json!(request.seed));
    }
    rebuild_loras(
        &mut workflow,
        ["61", "64", "65", "ui_img_lora_4"],
        "57",
        "55",
        &request.loras,
    );
    Value::Object(workflow)
}

/// The upscale workflow, filled with the uploaded video's name.
/// The template doubles the source; when that would pass the
/// megapixel cap, the frames are scaled down first - one
/// ImageScale between the video's frames and everything that reads
/// them - so the result lands at or under the cap and the card is
/// never asked for the full doubling. Sound and frame rate pass
/// through untouched either way.
pub fn upscale_workflow(uploaded: &str, source_size: Option<(u32, u32)>, megapixels: f64) -> Value {
    let mut workflow = template(UPSCALE_TEMPLATE);
    if let Some(node) = inputs(&mut workflow, "1") {
        node.insert("file".into(), json!(uploaded));
        // The export's own preview field, not an input the API takes.
        node.remove("video-preview");
    }
    if let Some(source) = source_size {
        let (width, height) = upscale_output_size(source, megapixels);
        if (width, height) != (source.0.saturating_mul(2), source.1.saturating_mul(2)) {
            // Half the capped result: the workflow doubles what it
            // is handed.
            workflow.insert(
                "ai-upscale-size".into(),
                json!({
                    "class_type": "ImageScale",
                    "inputs": {
                        "image": ["108:2", 0],
                        "upscale_method": "lanczos",
                        "width": (width / 2).max(2),
                        "height": (height / 2).max(2),
                        "crop": "disabled",
                    },
                }),
            );
            for node in ["108:5", "108:104"] {
                if let Some(inputs) = inputs(&mut workflow, node) {
                    inputs.insert("images".into(), json!(["ai-upscale-size", 0]));
                }
            }
        }
    }
    Value::Object(workflow)
}

/// The song workflow, filled. The description is trimmed, as it was
/// before; the lyrics go as written, empty for an instrumental. The
/// sampler's settings are the template's, fixed.
pub fn music_workflow(request: &MusicRequest) -> Value {
    let mut workflow = template(MUSIC_TEMPLATE);
    if let Some(node) = inputs(&mut workflow, "m1") {
        node.insert("ckpt_name".into(), json!(request.model));
    }
    if let Some(node) = inputs(&mut workflow, "m2") {
        node.insert("value".into(), json!(request.description.trim()));
    }
    if let Some(node) = inputs(&mut workflow, "m3") {
        node.insert("value".into(), json!(request.lyrics));
    }
    if let Some(node) = inputs(&mut workflow, "m4") {
        node.insert("value".into(), json!(request.seconds));
    }
    if let Some(node) = inputs(&mut workflow, "m5") {
        node.insert("seed".into(), json!(request.seed));
    }
    Value::Object(workflow)
}

/// The options an `object_info` input spec lists, in either shape
/// ComfyUI has used: the classic list of lists, or the COMBO object.
fn extract_options(spec: Option<&Value>) -> Vec<String> {
    let strings = |list: &[Value]| {
        list.iter()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect()
    };
    match spec {
        Some(Value::Array(list)) => {
            if let Some(Value::Array(options)) = list.first() {
                strings(options)
            } else if let Some(options) = list
                .get(1)
                .and_then(|second| second.get("options"))
                .and_then(Value::as_array)
            {
                strings(options)
            } else {
                Vec::new()
            }
        }
        Some(Value::Object(object)) => object
            .get("options")
            .and_then(Value::as_array)
            .map(|options| strings(options))
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}

/// Two lists of names as one: deduplicated exactly, sorted the way a
/// person scans them.
fn merge_names(a: Vec<String>, b: Vec<String>) -> Vec<String> {
    let mut names: Vec<String> = a
        .into_iter()
        .chain(b)
        .filter(|name| !name.is_empty())
        .collect();
    names.sort_by_key(|name| name.to_lowercase());
    names.dedup();
    names
}

/// Whether a made file is a moving picture, by its name first, then by
/// what ComfyUI said about it, then by the list it was found in.
fn is_video(filename: &str, entry: &Value, listed_as_video: bool) -> bool {
    let extension = filename
        .rsplit('.')
        .next()
        .unwrap_or_default()
        .to_lowercase();
    if ["mp4", "webm", "mov", "mkv", "m4v", "avi"].contains(&extension.as_str()) {
        return true;
    }
    if [
        "png", "jpg", "jpeg", "webp", "gif", "bmp", "mp3", "wav", "flac", "ogg", "m4a", "aac",
    ]
    .contains(&extension.as_str())
    {
        return false;
    }
    if entry.get("animated").and_then(Value::as_bool) == Some(true) {
        return true;
    }
    if entry
        .get("format")
        .and_then(Value::as_str)
        .is_some_and(|format| format.to_lowercase().contains("video"))
    {
        return true;
    }
    listed_as_video
}

/// One file a run made, as ComfyUI names it.
#[derive(Clone, Debug, PartialEq)]
struct Output {
    filename: String,
    subfolder: String,
    kind: String,
    video: bool,
}

/// The files in a history entry's outputs, or a socket `executed`
/// message's: the videos, images, gifs and audio lists of every node
/// that made something.
fn collect_outputs(outputs: &Value) -> Vec<Output> {
    let mut made = Vec::new();
    let Some(nodes) = outputs.as_object() else {
        return made;
    };
    for node in nodes.values() {
        for (list, listed_as_video) in [
            ("videos", true),
            ("images", false),
            ("gifs", true),
            ("audio", false),
        ] {
            let Some(files) = node.get(list).and_then(Value::as_array) else {
                continue;
            };
            for entry in files {
                let Some(filename) = entry.get("filename").and_then(Value::as_str) else {
                    continue;
                };
                let output = Output {
                    filename: filename.to_owned(),
                    subfolder: entry
                        .get("subfolder")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                    kind: entry
                        .get("type")
                        .and_then(Value::as_str)
                        .unwrap_or("output")
                        .to_owned(),
                    video: is_video(filename, entry, listed_as_video),
                };
                if !made.iter().any(|held: &Output| {
                    held.filename == output.filename && held.subfolder == output.subfolder
                }) {
                    made.push(output);
                }
            }
        }
    }
    made
}

/// Why ComfyUI would not start a run, in its own words: the error, and
/// each node's complaint under it.
fn refusal(body: &Value, status: u16) -> String {
    let mut detail = String::new();
    if let Some(error) = body.get("error") {
        for key in ["message", "details"] {
            if let Some(text) = error.get(key).and_then(Value::as_str)
                && !text.is_empty()
            {
                if !detail.is_empty() {
                    detail.push(' ');
                }
                detail.push_str(text);
            }
        }
    }
    if let Some(nodes) = body.get("node_errors").and_then(Value::as_object) {
        for (id, node) in nodes {
            let class = node
                .get("class_type")
                .and_then(Value::as_str)
                .unwrap_or("node");
            detail.push_str(&format!("\nNode {id} ({class}):"));
            if let Some(errors) = node.get("errors").and_then(Value::as_array) {
                for error in errors {
                    let message = error
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    let extra = error
                        .get("details")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    detail.push_str(&format!("\n• {message} {extra}"));
                }
            }
        }
    }
    if detail.is_empty() {
        format!("ComfyUI would not start the run (HTTP {status}).")
    } else {
        format!("ComfyUI would not start the run (HTTP {status}).\n{detail}")
    }
}

/// A ComfyUI server, at the address the person gave.
pub struct Client {
    base: String,
    client_id: String,
}

/// A seed nobody picked: the clock and the process, under 2^53 so the
/// number stays exact wherever it is written down.
pub fn fresh_seed() -> u64 {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|since| since.as_nanos() as u64)
        .unwrap_or(0);
    (now ^ (u64::from(std::process::id()) << 32)) & ((1 << 53) - 1)
}

/// The address as a base to build on: a scheme where none was typed, no
/// trailing slash.
fn normalize(address: &str) -> String {
    let address = address.trim().trim_end_matches('/');
    if address.is_empty() {
        return DEFAULT_ADDRESS.to_owned();
    }
    if address.contains("://") {
        address.to_owned()
    } else {
        format!("http://{address}")
    }
}

/// A value for a query string, percent-encoded.
fn query_value(text: &str) -> String {
    let mut out = String::new();
    for byte in text.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char)
            }
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

const CONNECT: Duration = Duration::from_secs(3);
const ANSWER: Duration = Duration::from_secs(30);
/// An upload or a download of a whole video gets longer.
const TRANSFER: Duration = Duration::from_secs(600);

/// An answer's body as JSON. ureq here carries no json feature, so the
/// words are read and parsed the way the rest of the host reads them.
fn json_of(response: ureq::Response) -> Result<Value, String> {
    let text = response
        .into_string()
        .map_err(|error| format!("ComfyUI answered, but not in a way Concat reads: {error}"))?;
    serde_json::from_str(&text)
        .map_err(|error| format!("ComfyUI answered, but not in a way Concat reads: {error}"))
}

impl Client {
    /// The server at `address` - "127.0.0.1:8188" is address enough.
    pub fn new(address: &str) -> Client {
        Client {
            base: normalize(address),
            client_id: format!("concat-{}-{}", std::process::id(), fresh_seed()),
        }
    }

    /// The address as it will be used, for showing back.
    pub fn address(&self) -> &str {
        &self.base
    }

    fn get_json(&self, path: &str) -> Result<Value, String> {
        let url = format!("{}{path}", self.base);
        let response = net::get(&url, CONNECT, ANSWER, Trust::System, &|request| request)
            .map_err(|failure| self.unreachable(&failure))?;
        json_of(response)
    }

    fn post_json(&self, path: &str, body: &Value) -> Result<Value, String> {
        let url = format!("{}{path}", self.base);
        let text = body.to_string();
        match net::post_json(
            &url,
            CONNECT,
            ANSWER,
            Trust::System,
            &|request| request,
            &text,
        ) {
            Ok(response) => json_of(response),
            Err(failure) => Err(self.answered_or_not(*failure)),
        }
    }

    /// A request that got no answer, said plainly. A refusal at the
    /// address the person gave almost always means ComfyUI is not
    /// running, and the message says that first.
    fn unreachable(&self, failure: &net::Failure) -> String {
        match failure.cause {
            net::Cause::Refused | net::Cause::Timeout | net::Cause::Offline => {
                format!("ComfyUI did not answer at {}. Is it running?", self.base)
            }
            cause => format!(
                "ComfyUI at {} could not be reached: {}.",
                self.base,
                cause.describe()
            ),
        }
    }

    /// A POST's failure: ComfyUI's own refusal where it gave one, the
    /// unreachable message where it did not answer at all.
    fn answered_or_not(&self, failure: net::Failure) -> String {
        if let ureq::Error::Status(status, response) = failure.error {
            if let Ok(body) = json_of(response) {
                return refusal(&body, status);
            }
            return format!("ComfyUI would not start the run (HTTP {status}).");
        }
        self.unreachable(&failure)
    }

    /// Whether ComfyUI is there, and what it calls itself.
    pub fn test(&self) -> Result<String, String> {
        let stats = self.get_json("/system_stats")?;
        let version = stats
            .get("system")
            .and_then(|system| system.get("comfyui_version"))
            .and_then(Value::as_str)
            .unwrap_or_default();
        Ok(if version.is_empty() {
            "ComfyUI answered.".to_owned()
        } else {
            format!("ComfyUI {version} answered.")
        })
    }

    /// Make room on the graphics card for the enhancer's model:
    /// when ComfyUI is idle and free VRAM looks too tight for a
    /// local model beside whatever ComfyUI holds, ask it to unload
    /// and wait a little for the memory to come back. A running or
    /// queued job is never interrupted, room enough is left alone
    /// (the next generation stays fast), and an unreachable ComfyUI
    /// holds nothing to free. Best effort throughout.
    pub fn free_for_enhance(&self, freeing: &dyn Fn()) -> FreeOutcome {
        let Ok(stats) = self.get_json("/system_stats") else {
            return FreeOutcome::Unreachable;
        };
        let Some((free, total)) = vram(&stats) else {
            return FreeOutcome::RoomEnough;
        };
        if !needs_free(free, total) {
            return FreeOutcome::RoomEnough;
        }
        match self.get_json("/queue") {
            Ok(queue) if queue_busy(&queue) => return FreeOutcome::Busy,
            Ok(_) => {}
            Err(_) => return FreeOutcome::Unreachable,
        }
        freeing();
        let body = json!({ "unload_models": true, "free_memory": true }).to_string();
        let freed = net::post_json(
            &format!("{}/free", self.base),
            CONNECT,
            Duration::from_secs(10),
            Trust::System,
            &|request| request,
            &body,
        )
        .is_ok();
        if !freed {
            return FreeOutcome::Kept;
        }
        // The memory comes back over a moment, not at once.
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(400));
            match self.get_json("/system_stats").ok().and_then(|s| vram(&s)) {
                Some((free, total)) if needs_free(free, total) => {}
                _ => break,
            }
        }
        FreeOutcome::Freed
    }

    /// The diffusion models, LoRAs and checkpoints ComfyUI has, each
    /// list merged from the node that loads them and the folder that
    /// holds them. A list that cannot be read is empty rather than an
    /// error: the others may still answer, and a name can always be
    /// typed.
    pub fn lists(&self) -> (Vec<String>, Vec<String>, Vec<String>) {
        let from_node = |path: &str, node: &str, input: &str| {
            self.get_json(path)
                .ok()
                .and_then(|body| {
                    body.get(node)?
                        .get("input")?
                        .get("required")?
                        .get(input)
                        .cloned()
                })
                .map(|spec| extract_options(Some(&spec)))
                .unwrap_or_default()
        };
        let from_folder = |path: &str| {
            self.get_json(path)
                .ok()
                .and_then(|body| body.as_array().cloned())
                .map(|list| {
                    list.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default()
        };
        let models = merge_names(
            from_node("/object_info/UNETLoader", "UNETLoader", "unet_name"),
            from_folder("/models/diffusion_models"),
        );
        let loras = merge_names(
            from_node(
                "/object_info/LoraLoaderModelOnly",
                "LoraLoaderModelOnly",
                "lora_name",
            ),
            from_folder("/models/loras"),
        );
        let checkpoints = merge_names(
            from_node(
                "/object_info/CheckpointLoaderSimple",
                "CheckpointLoaderSimple",
                "ckpt_name",
            ),
            from_folder("/models/checkpoints"),
        );
        (models, loras, checkpoints)
    }

    /// One file handed to ComfyUI - a picture, or a whole video, which
    /// goes through the same door - answering with the name the
    /// workflow should call it.
    fn upload(&self, path: &Path, tag: &str) -> Result<String, Halt> {
        let bytes = std::fs::read(path).map_err(|error| {
            Halt::Failed(format!("{} could not be read: {error}", path.display()))
        })?;
        let extension: String = path
            .extension()
            .and_then(|ext| ext.to_str())
            .unwrap_or("png")
            .to_lowercase()
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .collect();
        let extension = if extension.is_empty() {
            "png"
        } else {
            &extension
        };
        let millis = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|since| since.as_millis())
            .unwrap_or(0);
        let filename = format!(
            "concat_{tag}_{millis}_{}.{extension}",
            fresh_seed() % 1_000_000
        );
        let boundary = format!("concat-{}", fresh_seed());
        let mut body = Vec::new();
        let mut field = |name: &str, value: &str| {
            body.extend_from_slice(
                format!(
                    "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
                )
                .as_bytes(),
            );
        };
        field("type", "input");
        field("overwrite", "true");
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; \
                 filename=\"{filename}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(&bytes);
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        let url = format!("{}/upload/image", self.base);
        let response = net::post(
            &url,
            CONNECT,
            TRANSFER,
            Trust::System,
            &format!("multipart/form-data; boundary={boundary}"),
            &body,
        )
        .map_err(|failure| Halt::Failed(self.unreachable(&failure)))?;
        let answer: Value = json_of(response)
            .map_err(|error| Halt::Failed(format!("The upload was not answered: {error}")))?;
        let name = answer
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| Halt::Failed("ComfyUI took the file but named nothing.".into()))?;
        let subfolder = answer
            .get("subfolder")
            .and_then(Value::as_str)
            .unwrap_or_default();
        Ok(if subfolder.is_empty() {
            name.to_owned()
        } else {
            format!("{subfolder}/{name}")
        })
    }

    /// A made file brought back and written into `folder`, under a name
    /// nothing there already has.
    fn download(&self, output: &Output, folder: &Path) -> Result<Made, Halt> {
        let url = format!(
            "{}/view?filename={}&subfolder={}&type={}",
            self.base,
            query_value(&output.filename),
            query_value(&output.subfolder),
            query_value(&output.kind)
        );
        let response = net::get(&url, CONNECT, TRANSFER, Trust::System, &|request| request)
            .map_err(|failure| Halt::Failed(self.unreachable(&failure)))?;
        let mut bytes = Vec::new();
        response
            .into_reader()
            .read_to_end(&mut bytes)
            .map_err(|error| {
                Halt::Failed(format!("The made file could not be read back: {error}"))
            })?;
        std::fs::create_dir_all(folder).map_err(|error| {
            Halt::Failed(format!("{} could not be made: {error}", folder.display()))
        })?;
        let path = free_path(folder, &output.filename);
        std::fs::write(&path, &bytes).map_err(|error| {
            Halt::Failed(format!("{} could not be written: {error}", path.display()))
        })?;
        Ok(Made {
            path,
            filename: output.filename.clone(),
            video: output.video,
        })
    }

    /// Stops the run `prompt_id`: taken out of the queue where it still
    /// waits, interrupted where it is already running.
    fn stop(&self, prompt_id: &str) {
        // Where the run sits decides how it stops. A bare interrupt
        // would stop whatever ComfyUI is running - maybe a job from
        // its own window - so it is sent only when this run is the
        // one running, and it names the run for ComfyUI builds that
        // take a prompt_id. A run in neither list is already over.
        let queue = self.get_json("/queue").ok();
        let listed = |key: &str| {
            queue
                .as_ref()
                .and_then(|queue| queue.get(key))
                .and_then(Value::as_array)
                .is_some_and(|entries| {
                    entries.iter().any(|entry| {
                        entry
                            .as_array()
                            .and_then(|entry| entry.get(1))
                            .and_then(Value::as_str)
                            == Some(prompt_id)
                    })
                })
        };
        if listed("queue_pending") {
            let _ = self.post_json("/queue", &json!({ "delete": [prompt_id] }));
        } else if queue.is_none() || listed("queue_running") {
            // No answer from /queue leaves the blind interrupt as the
            // only lever; it still names the run.
            let url = format!("{}/interrupt", self.base);
            let body = json!({ "prompt_id": prompt_id }).to_string();
            let _ = net::post(
                &url,
                CONNECT,
                ANSWER,
                Trust::System,
                "application/json",
                body.as_bytes(),
            );
        }
    }

    /// One workflow run whole: queued, listened to, and its files
    /// written into `folder`. `progress` is told as it goes; `cancel`
    /// set stops it.
    fn run(
        &self,
        workflow: Value,
        folder: &Path,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<Vec<Made>, Halt> {
        if cancel.load(Ordering::Relaxed) {
            return Err(Halt::Cancelled);
        }
        // The socket first, so no early word of the run is missed; a
        // socket that will not open is not a failure, the history
        // polling below still knows how the run ended.
        let socket = Socket::open(&self.base, &self.client_id);
        let queued = self
            .post_json(
                "/prompt",
                &json!({ "prompt": workflow, "client_id": self.client_id }),
            )
            .map_err(Halt::Failed)?;
        let prompt_id = queued
            .get("prompt_id")
            .and_then(Value::as_str)
            .ok_or_else(|| Halt::Failed("ComfyUI took the run but named nothing.".into()))?
            .to_owned();
        log::info!("comfy: run {prompt_id} queued at {}", self.base);
        let mut fraction = 0.02f32;
        let mut tell = |stage: Stage, at: f32, progress: &mut dyn FnMut(Progress)| {
            fraction = fraction.max(at.min(1.0));
            progress(Progress { stage, fraction });
        };
        tell(Stage::Loading, 0.02, progress);
        let mut outputs: Vec<Output> = Vec::new();
        let mut polled = Instant::now() - Duration::from_secs(2);
        // History polls that got no answer in a row. ComfyUI dying or
        // restarting mid-run must end the wait with words, not spin.
        let mut unanswered = 0u32;
        loop {
            if cancel.load(Ordering::Relaxed) {
                self.stop(&prompt_id);
                return Err(Halt::Cancelled);
            }
            if let Some(socket) = &socket {
                for message in socket.drain() {
                    match message.kind.as_str() {
                        "progress" => {
                            let node = message
                                .data
                                .get("node")
                                .map(|node| match node {
                                    Value::String(text) => text.clone(),
                                    other => other.to_string(),
                                })
                                .unwrap_or_default();
                            let value = message.data.get("value").and_then(Value::as_f64);
                            let max = message.data.get("max").and_then(Value::as_f64);
                            if let (Some(value), Some(max)) = (value, max)
                                && max > 0.0
                                && SAMPLING_NODES.contains(&node.as_str())
                            {
                                tell(
                                    Stage::Sampling,
                                    (0.20 + 0.65 * (value / max)) as f32,
                                    progress,
                                );
                            }
                        }
                        "executing" => {
                            if message
                                .data
                                .get("prompt_id")
                                .and_then(Value::as_str)
                                .is_some_and(|id| id != prompt_id)
                            {
                                continue;
                            }
                            match message.data.get("node") {
                                Some(Value::Null) | None => {
                                    return self.collect(&prompt_id, outputs, folder, progress);
                                }
                                Some(node) => {
                                    let node = match node {
                                        Value::String(text) => text.clone(),
                                        other => other.to_string(),
                                    };
                                    let (stage, floor) = stage_of(&node);
                                    tell(stage, floor, progress);
                                }
                            }
                        }
                        "executed" => {
                            if message
                                .data
                                .get("prompt_id")
                                .and_then(Value::as_str)
                                .is_some_and(|id| id != prompt_id)
                            {
                                continue;
                            }
                            if let Some(output) = message.data.get("output") {
                                for made in collect_outputs(&json!({ "node": output })) {
                                    if !outputs.contains(&made) {
                                        outputs.push(made);
                                    }
                                }
                            }
                        }
                        "execution_error" => {
                            if message
                                .data
                                .get("prompt_id")
                                .and_then(Value::as_str)
                                .is_some_and(|id| id != prompt_id)
                            {
                                continue;
                            }
                            let node = message
                                .data
                                .get("node_id")
                                .map(|node| match node {
                                    Value::String(text) => text.clone(),
                                    other => other.to_string(),
                                })
                                .unwrap_or_default();
                            let kind = message
                                .data
                                .get("exception_type")
                                .and_then(Value::as_str)
                                .unwrap_or("error");
                            let words = message
                                .data
                                .get("exception_message")
                                .and_then(Value::as_str)
                                .unwrap_or_default();
                            return Err(Halt::Failed(format!(
                                "ComfyUI hit an error in node {node} ({kind}): {words}"
                            )));
                        }
                        "execution_interrupted" => {
                            if cancel.load(Ordering::Relaxed) {
                                return Err(Halt::Cancelled);
                            }
                            return Err(Halt::Failed("The run was stopped.".into()));
                        }
                        _ => {}
                    }
                }
            }
            if polled.elapsed() >= Duration::from_secs(2) {
                polled = Instant::now();
                match self.get_json(&format!("/history/{prompt_id}")) {
                    Ok(history) => {
                        unanswered = 0;
                        if let Some(entry) = history.get(&prompt_id) {
                            if let Some(found) = entry.get("outputs") {
                                for made in collect_outputs(found) {
                                    if !outputs.contains(&made) {
                                        outputs.push(made);
                                    }
                                }
                            }
                            let status = entry.get("status");
                            let completed = status
                                .and_then(|status| status.get("completed"))
                                .and_then(Value::as_bool);
                            let failed = status
                                .and_then(|status| status.get("status_str"))
                                .and_then(Value::as_str)
                                == Some("error");
                            if failed {
                                return Err(Halt::Failed(
                                    "ComfyUI reported an error for this run. Open ComfyUI to see the node error."
                                        .into(),
                                ));
                            }
                            if completed == Some(true) {
                                if outputs.is_empty() {
                                    return Err(Halt::Failed(
                                        "The run finished but ComfyUI named no file it made."
                                            .into(),
                                    ));
                                }
                                return self.bring_back(outputs, folder, progress);
                            }
                        }
                    }
                    Err(_) => {
                        unanswered += 1;
                        if unanswered >= 45 {
                            return Err(Halt::Failed(format!(
                                "Lost touch with ComfyUI at {} while the run was going. Is it still running?",
                                self.base
                            )));
                        }
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(120));
        }
    }

    /// The socket said the run is done: the history is asked for the
    /// files, in case the socket's own word of them was missed.
    fn collect(
        &self,
        prompt_id: &str,
        mut outputs: Vec<Output>,
        folder: &Path,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<Vec<Made>, Halt> {
        // The history can lag the socket's word by a beat; asking
        // once and finding nothing would call a good run empty.
        for _ in 0..5 {
            if !outputs.is_empty() {
                break;
            }
            if let Ok(history) = self.get_json(&format!("/history/{prompt_id}"))
                && let Some(entry) = history.get(prompt_id)
            {
                let failed = entry
                    .get("status")
                    .and_then(|status| status.get("status_str"))
                    .and_then(Value::as_str)
                    == Some("error");
                if failed {
                    return Err(Halt::Failed(
                        "ComfyUI reported an error for this run. Open ComfyUI to see the node error."
                            .into(),
                    ));
                }
                if let Some(found) = entry.get("outputs") {
                    outputs = collect_outputs(found);
                }
            }
            if outputs.is_empty() {
                std::thread::sleep(Duration::from_millis(400));
            }
        }
        self.bring_back(outputs, folder, progress)
    }

    fn bring_back(
        &self,
        outputs: Vec<Output>,
        folder: &Path,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<Vec<Made>, Halt> {
        if outputs.is_empty() {
            return Err(Halt::Failed(
                "The run finished but ComfyUI named no file it made.".into(),
            ));
        }
        progress(Progress {
            stage: Stage::Saving,
            fraction: 0.97,
        });
        let mut made = Vec::new();
        for output in &outputs {
            made.push(self.download(output, folder)?);
        }
        progress(Progress {
            stage: Stage::Saving,
            fraction: 1.0,
        });
        Ok(made)
    }

    /// A video made whole: its pictures uploaded in order, the workflow
    /// queued, the file brought back into `folder`.
    pub fn make_video(
        &self,
        request: &VideoRequest,
        folder: &Path,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<Vec<Made>, Halt> {
        let mut uploaded = Vec::new();
        let pictures: Vec<(&PathBuf, String)> = match request.mode {
            VideoMode::Reference => request
                .references
                .iter()
                .enumerate()
                .map(|(at, path)| (path, format!("ref{}", at + 1)))
                .collect(),
            VideoMode::Frames => {
                let mut pictures = Vec::new();
                if let Some(first) = &request.first_frame {
                    pictures.push((first, "first".to_owned()));
                }
                if let Some(last) = &request.last_frame {
                    pictures.push((last, "last".to_owned()));
                }
                pictures
            }
        };
        for (path, tag) in pictures {
            if cancel.load(Ordering::Relaxed) {
                return Err(Halt::Cancelled);
            }
            progress(Progress {
                stage: Stage::Uploading,
                fraction: 0.01,
            });
            uploaded.push(self.upload(path, &tag)?);
        }
        self.run(video_workflow(request, &uploaded), folder, cancel, progress)
    }

    /// A picture made whole.
    pub fn make_image(
        &self,
        request: &ImageRequest,
        folder: &Path,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<Vec<Made>, Halt> {
        self.run(image_workflow(request), folder, cancel, progress)
    }

    /// A song made whole.
    pub fn make_music(
        &self,
        request: &MusicRequest,
        folder: &Path,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<Vec<Made>, Halt> {
        self.run(music_workflow(request), folder, cancel, progress)
    }

    /// A video upscaled whole.
    pub fn upscale_video(
        &self,
        request: &UpscaleRequest,
        folder: &Path,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<Vec<Made>, Halt> {
        progress(Progress {
            stage: Stage::Uploading,
            fraction: 0.01,
        });
        let uploaded = self.upload(&request.source, "vup")?;
        // The cap needs the source's size; the window usually
        // knows it, and the file itself is asked when it does not.
        let source_size = request.source_size.or_else(|| {
            crate::media::probe(&request.source.to_string_lossy())
                .ok()
                .and_then(|summary| summary.video)
                .map(|video| (video.width, video.height))
                .filter(|(width, height)| *width > 0 && *height > 0)
        });
        self.run(
            upscale_workflow(&uploaded, source_size, request.megapixels),
            folder,
            cancel,
            progress,
        )
    }
}

/// Where a made file lands in `folder`: its own name, or the next free
/// numbering of it. A run never writes over a file already there.
fn free_path(folder: &Path, filename: &str) -> PathBuf {
    let name = Path::new(filename)
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "made".to_owned());
    let first = folder.join(&name);
    if !first.exists() {
        return first;
    }
    let stem = Path::new(&name)
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_else(|| name.clone());
    let extension = Path::new(&name)
        .extension()
        .map(|ext| format!(".{}", ext.to_string_lossy()))
        .unwrap_or_default();
    for at in 2.. {
        let path = folder.join(format!("{stem} {at}{extension}"));
        if !path.exists() {
            return path;
        }
    }
    unreachable!("a numbering with no end")
}

/// The nodes whose progress is the sampling itself, across the four
/// workflows.
const SAMPLING_NODES: [&str; 6] = ["342", "341", "391", "55", "108:6", "m10"];

/// What a node starting says the run is doing, and how far through the
/// whole run that step at least is.
fn stage_of(node: &str) -> (Stage, f32) {
    match node {
        "105_6" | "57" | "108:4" | "346" | "404" | "360" | "349" | "402" | "403" | "1" | "m1" => {
            (Stage::Loading, 0.02)
        }
        "105_144" | "105_145" | "ui_lora_3" | "ui_lora_4" | "61" | "64" | "65"
        | "ui_img_lora_4" => (Stage::Loading, 0.05),
        "344" | "105_128" | "105_127" | "396:2" | "396:394" | "396:395" | "108:5" => {
            (Stage::Loading, 0.08)
        }
        "345" | "53" | "60" | "347" | "m6" | "m7" => (Stage::Encoding, 0.12),
        "342" | "341" | "391" | "55" | "108:6" | "m10" => (Stage::Sampling, 0.20),
        "343" | "56" | "108:104" | "m11" => (Stage::Decoding, 0.86),
        "105_23" => (Stage::Decoding, 0.92),
        "92" | "29" | "106" | "105_91" | "108:105" | "m13" => (Stage::Saving, 0.96),
        _ => (Stage::Loading, 0.02),
    }
}

/// One word from the progress socket.
struct Message {
    kind: String,
    data: Value,
}

/// The progress socket, read on a thread of its own into a queue the
/// run drains. Plain `ws://` only - ComfyUI on this machine - and a
/// socket that will not open is simply absent: the history polling
/// still knows how the run ended.
struct Socket {
    messages: std::sync::mpsc::Receiver<Message>,
    /// Set when the run is over, so the reading thread ends instead
    /// of holding the connection open for the life of the app.
    done: std::sync::Arc<AtomicBool>,
}

impl Drop for Socket {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Relaxed);
    }
}

impl Socket {
    fn open(base: &str, client_id: &str) -> Option<Socket> {
        let rest = base.strip_prefix("http://")?;
        let (host, path) = match rest.split_once('/') {
            Some((host, path)) => (host, format!("/{path}")),
            None => (rest, String::new()),
        };
        let mut stream = TcpStream::connect(host).ok()?;
        stream.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
        let key = base64(&fresh_seed().to_be_bytes().repeat(2));
        let request = format!(
            "GET {path}/ws?clientId={client_id} HTTP/1.1\r\nHost: {host}\r\n\
             Upgrade: websocket\r\nConnection: Upgrade\r\n\
             Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        );
        stream.write_all(request.as_bytes()).ok()?;
        // The answer's head, up to the blank line; what follows it in
        // the same read is the first frame and is kept.
        let mut head = Vec::new();
        let mut byte = [0u8; 1];
        while !head.ends_with(b"\r\n\r\n") && head.len() < 8192 {
            if stream.read(&mut byte).ok()? == 0 {
                return None;
            }
            head.push(byte[0]);
        }
        if !String::from_utf8_lossy(&head).contains("101") {
            return None;
        }
        let (sender, messages) = std::sync::mpsc::channel();
        let done = std::sync::Arc::new(AtomicBool::new(false));
        let reader_done = std::sync::Arc::clone(&done);
        std::thread::spawn(move || read_frames(stream, sender, &reader_done));
        Some(Socket { messages, done })
    }

    fn drain(&self) -> Vec<Message> {
        self.messages.try_iter().collect()
    }
}

/// Frames off the socket until it closes: text frames are the words,
/// a ping is answered, the rest is let pass.
fn read_frames(mut stream: TcpStream, sender: std::sync::mpsc::Sender<Message>, done: &AtomicBool) {
    let mut held: Vec<u8> = Vec::new();
    // A text message split over frames, gathered until its last part.
    let mut gathering: Option<Vec<u8>> = None;
    let mut chunk = [0u8; 8192];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => return,
            Ok(read) => held.extend_from_slice(&chunk[..read]),
            // A quiet socket is not a closed one: sampling can say
            // nothing for longer than the read timeout.
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                if done.load(Ordering::Relaxed) {
                    return;
                }
                continue;
            }
            Err(_) => return,
        }
        while let Some((fin, opcode, payload, used)) = frame(&held) {
            held.drain(..used);
            // Continuations join the message they belong to; a text
            // frame that is not final starts one.
            let (opcode, payload) = match opcode {
                0 => match gathering.take() {
                    Some(mut whole) => {
                        whole.extend_from_slice(&payload);
                        if fin {
                            (1, whole)
                        } else {
                            gathering = Some(whole);
                            continue;
                        }
                    }
                    None => continue,
                },
                1 if !fin => {
                    gathering = Some(payload);
                    continue;
                }
                other => (other, payload),
            };
            match opcode {
                1 => {
                    if let Ok(Value::Object(mut word)) = serde_json::from_slice::<Value>(&payload)
                        && let Some(kind) = word.remove("type")
                        && let Some(kind) = kind.as_str()
                    {
                        let data = word.remove("data").unwrap_or(Value::Null);
                        if sender
                            .send(Message {
                                kind: kind.to_owned(),
                                data,
                            })
                            .is_err()
                        {
                            return;
                        }
                    }
                }
                8 => return,
                9 => {
                    // A pong, masked as a client's frames must be.
                    let mask = [0x2a, 0x11, 0x7f, 0x03];
                    let mut pong = vec![0x8a, 0x80 | (payload.len().min(125) as u8)];
                    pong.extend_from_slice(&mask);
                    pong.extend(
                        payload
                            .iter()
                            .take(125)
                            .enumerate()
                            .map(|(at, byte)| byte ^ mask[at % 4]),
                    );
                    if stream.write_all(&pong).is_err() {
                        return;
                    }
                }
                _ => {}
            }
        }
    }
}

/// One whole frame from the front of `held`: its opcode, its payload
/// unmasked, and how many bytes it took. None while it is still
/// arriving.
fn frame(held: &[u8]) -> Option<(bool, u8, Vec<u8>, usize)> {
    if held.len() < 2 {
        return None;
    }
    let fin = held[0] & 0x80 != 0;
    let opcode = held[0] & 0x0f;
    let masked = held[1] & 0x80 != 0;
    let mut at = 2usize;
    let mut len = u64::from(held[1] & 0x7f);
    if len == 126 {
        if held.len() < at + 2 {
            return None;
        }
        len = u64::from(u16::from_be_bytes([held[at], held[at + 1]]));
        at += 2;
    } else if len == 127 {
        if held.len() < at + 8 {
            return None;
        }
        len = u64::from_be_bytes(held[at..at + 8].try_into().ok()?);
        at += 8;
    }
    let mask = if masked {
        if held.len() < at + 4 {
            return None;
        }
        let mask = [held[at], held[at + 1], held[at + 2], held[at + 3]];
        at += 4;
        Some(mask)
    } else {
        None
    };
    let len = usize::try_from(len).ok()?;
    if held.len() < at + len {
        return None;
    }
    let mut payload = held[at..at + len].to_vec();
    if let Some(mask) = mask {
        for (index, byte) in payload.iter_mut().enumerate() {
            *byte ^= mask[index % 4];
        }
    }
    Some((fin, opcode, payload, at + len))
}

/// Base64, for the socket handshake's key.
fn base64(bytes: &[u8]) -> String {
    const LETTERS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let mut value = 0u32;
        for (at, byte) in chunk.iter().enumerate() {
            value |= u32::from(*byte) << (16 - 8 * at);
        }
        for at in 0..4 {
            if at <= chunk.len() {
                out.push(LETTERS[((value >> (18 - 6 * at)) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn video() -> VideoRequest {
        VideoRequest {
            prompt: "a cat runs".into(),
            model: "model.safetensors".into(),
            loras: vec![
                LoraChoice {
                    name: "a.safetensors".into(),
                    strength: 0.5,
                    on: true,
                },
                LoraChoice {
                    name: "b.safetensors".into(),
                    strength: 0.21,
                    on: false,
                },
                LoraChoice {
                    name: "c.safetensors".into(),
                    strength: 1.0,
                    on: true,
                },
            ],
            mode: VideoMode::Reference,
            references: vec![PathBuf::from("one.png"), PathBuf::from("two.png")],
            first_frame: None,
            last_frame: None,
            frame_size: None,
            frame_from_video: false,
            ratio: 0,
            megapixels: 0.8,
            seconds: 5,
            steps: 4,
            seed: 42,
        }
    }

    #[test]
    fn sizes_match_the_old_ui() {
        assert_eq!(video_size(&video()), (896, 896));
        let image = ImageRequest {
            prompt: String::new(),
            model: String::new(),
            loras: Vec::new(),
            ratio: 0,
            megapixels: 1.0,
            seed: 1,
        };
        assert_eq!(image_size(&image), (1000, 1000));
        // A frame off a video keeps its exact shape, even numbers only.
        let mut framed = video();
        framed.frame_size = Some((1920, 1080));
        framed.frame_from_video = true;
        let (w, h) = video_size(&framed);
        assert_eq!((w % 2, h % 2), (0, 0));
        assert!((f64::from(w) / f64::from(h) - 16.0 / 9.0).abs() < 0.01);
    }

    #[test]
    fn video_workflow_is_filled_and_renumbered() {
        let workflow = video_workflow(&video(), &["one.png".into(), "two.png".into()]);
        assert_eq!(workflow["162"]["inputs"]["value"], "a cat runs");
        assert_eq!(workflow["400"]["inputs"]["int"], 896);
        assert_eq!(workflow["105_111"]["inputs"]["value"], 5);
        assert_eq!(workflow["396:392"]["inputs"]["value"], 4);
        assert_eq!(workflow["340"]["inputs"]["noise_seed"], 42);
        assert_eq!(
            workflow["105_6"]["inputs"]["unet_name"],
            "model.safetensors"
        );
        // The off row is gone and the third row took the second node.
        assert_eq!(workflow["105_144"]["inputs"]["lora_name"], "a.safetensors");
        assert_eq!(workflow["105_145"]["inputs"]["lora_name"], "c.safetensors");
        assert_eq!(
            workflow["105_145"]["inputs"]["model"],
            json!(["105_144", 0])
        );
        assert_eq!(workflow["344"]["inputs"]["model"], json!(["105_145", 0]));
        assert!(workflow.get("ui_lora_3").is_none());
        // References in order, no frame nodes, no orphans.
        assert_eq!(workflow["360"]["inputs"]["image"], "one.png");
        assert_eq!(workflow["349"]["inputs"]["image"], "two.png");
        assert_eq!(
            workflow["345"]["inputs"]["ref_images.ref_image_2"],
            json!(["349", 0])
        );
        assert!(workflow.get("346").is_none());
        assert!(workflow.get("105_15").is_none());
        assert!(workflow["345"]["inputs"].get("first_frame").is_none());
    }

    #[test]
    fn frame_mode_scales_the_first_frame_only() {
        let mut request = video();
        request.mode = VideoMode::Frames;
        request.first_frame = Some(PathBuf::from("first.png"));
        request.last_frame = Some(PathBuf::from("last.png"));
        let workflow = video_workflow(&request, &["first.png".into(), "last.png".into()]);
        assert_eq!(workflow["345"]["inputs"]["first_frame"], json!(["347", 0]));
        assert_eq!(workflow["347"]["inputs"]["megapixels"], 0.8);
        assert_eq!(workflow["345"]["inputs"]["last_frame"], json!(["404", 0]));
        assert!(workflow.get("360").is_none());
    }

    #[test]
    fn image_and_upscale_workflows_are_filled() {
        let image = ImageRequest {
            prompt: "a house".into(),
            model: "krea.safetensors".into(),
            loras: vec![LoraChoice {
                name: "dark.safetensors".into(),
                strength: 0.0,
                on: true,
            }],
            ratio: 6,
            megapixels: 1.0,
            seed: 7,
        };
        let workflow = image_workflow(&image);
        assert_eq!(workflow["62"]["inputs"]["value"], "a house");
        assert_eq!(workflow["55"]["inputs"]["seed"], 7);
        // On at strength 0 is still sent, as it was.
        assert_eq!(workflow["61"]["inputs"]["strength_model"], 0.0);
        assert_eq!(workflow["55"]["inputs"]["model"], json!(["61", 0]));

        let workflow = upscale_workflow("clip.mp4", Some((640, 360)), 1.0);
        assert_eq!(workflow["1"]["inputs"]["file"], "clip.mp4");
        assert!(workflow["1"]["inputs"].get("video-preview").is_none());
        // 1280x720 is under the cap: no scaling node is added.
        assert!(workflow.get("ai-upscale-size").is_none());

        // 1920x1080 doubled is over 1 MP: the frames are scaled so
        // the doubling lands at or under it.
        let workflow = upscale_workflow("clip.mp4", Some((1920, 1080)), 1.0);
        let scale = &workflow["ai-upscale-size"]["inputs"];
        let (width, height) = (
            scale["width"].as_u64().unwrap() as u32,
            scale["height"].as_u64().unwrap() as u32,
        );
        assert!((width * 2) as u64 * (height * 2) as u64 <= 1_000_000);
        assert_eq!(
            workflow["108:5"]["inputs"]["images"],
            json!(["ai-upscale-size", 0])
        );
        assert_eq!(
            workflow["108:104"]["inputs"]["images"],
            json!(["ai-upscale-size", 0])
        );
    }

    #[test]
    fn upscale_output_stays_under_the_cap() {
        // Under the cap doubled, the doubling stands.
        assert_eq!(upscale_output_size((640, 360), 1.0), (1280, 720));
        assert_eq!(upscale_output_size((1280, 720), 4.0), (2560, 1440));
        // Over it, scaled down keeping the shape, even, under.
        for (source, cap) in [
            ((1920, 1080), 1.0),
            ((1920, 1080), 0.5),
            ((1080, 1920), 1.0),
            ((3840, 2160), 2.0),
            ((719, 1281), 1.0),
        ] {
            let (width, height) = upscale_output_size(source, cap);
            assert_eq!(width % 2, 0, "{source:?} at {cap}");
            assert_eq!(height % 2, 0, "{source:?} at {cap}");
            assert!(
                f64::from(width) * f64::from(height) <= cap * 1_000_000.0,
                "{source:?} at {cap} gave {width}x{height}"
            );
            let shape = f64::from(source.0) / f64::from(source.1);
            assert!((f64::from(width) / f64::from(height) - shape).abs() < 0.02);
        }
    }

    #[test]
    fn music_workflow_is_filled() {
        let request = MusicRequest {
            description: "  warm soul, 95 BPM  ".into(),
            lyrics: "[Verse]\nhello".into(),
            model: "ace.safetensors".into(),
            seconds: 120,
            seed: 9,
        };
        let workflow = music_workflow(&request);
        assert_eq!(workflow["m1"]["inputs"]["ckpt_name"], "ace.safetensors");
        // The description is trimmed; the lyrics go as written.
        assert_eq!(workflow["m2"]["inputs"]["value"], "warm soul, 95 BPM");
        assert_eq!(workflow["m3"]["inputs"]["value"], "[Verse]\nhello");
        assert_eq!(workflow["m4"]["inputs"]["value"], 120);
        assert_eq!(workflow["m5"]["inputs"]["seed"], 9);
        // The sampler's fixed settings stand.
        assert_eq!(workflow["m10"]["inputs"]["steps"], 15);
        assert_eq!(workflow["m10"]["inputs"]["sampler_name"], "ab3");
        assert_eq!(workflow["m13"]["inputs"]["format"], "mp3");
        assert_eq!(MUSIC_STYLES.len(), 52);
    }

    #[test]
    fn option_lists_read_both_shapes() {
        let classic = json!([["a.safetensors", "b.safetensors"], {}]);
        assert_eq!(extract_options(Some(&classic)).len(), 2);
        let combo = json!(["COMBO", { "options": ["a.safetensors"] }]);
        assert_eq!(extract_options(Some(&combo)), ["a.safetensors"]);
        assert!(extract_options(None).is_empty());
        assert_eq!(
            merge_names(vec!["B".into(), "a".into()], vec!["a".into(), "".into()]),
            ["a", "B"]
        );
    }

    #[test]
    fn outputs_are_collected_and_classed() {
        let outputs = json!({
            "92": { "images": [{ "filename": "MiniMax_H3_00001.mp4", "subfolder": "video", "type": "output" }] },
            "29": { "images": [{ "filename": "Krea2_00001.png" }] },
            "m13": { "audio": [{ "filename": "ace_music_flash_00001.mp3", "subfolder": "audio", "type": "output" }] },
        });
        let made = collect_outputs(&outputs);
        assert_eq!(made.len(), 3);
        assert!(made.iter().any(|out| out.video && out.subfolder == "video"));
        assert!(
            made.iter()
                .any(|out| !out.video && out.filename.ends_with(".mp3"))
        );
    }

    #[test]
    fn refusals_keep_comfys_words() {
        let body = json!({
            "error": { "message": "Prompt outputs failed validation", "details": "" },
            "node_errors": {
                "105_6": {
                    "class_type": "UNETLoader",
                    "errors": [{ "message": "Value not in list", "details": "unet_name" }]
                }
            }
        });
        let words = refusal(&body, 400);
        assert!(words.contains("Prompt outputs failed validation"));
        assert!(words.contains("Node 105_6 (UNETLoader)"));
        assert!(words.contains("Value not in list"));
    }

    #[test]
    fn socket_frames_parse() {
        // A text frame, then a masked one, then half of another.
        let mut held = vec![0x81, 0x02, b'h', b'i'];
        held.extend_from_slice(&[0x81, 0x82, 1, 2, 3, 4, b'a' ^ 1, b'b' ^ 2]);
        held.extend_from_slice(&[0x81, 0x05, b'x']);
        let (_, opcode, payload, used) = frame(&held).expect("first frame");
        assert_eq!((opcode, payload.as_slice()), (1, b"hi".as_slice()));
        held.drain(..used);
        let (_, _, payload, used) = frame(&held).expect("masked frame");
        assert_eq!(payload, b"ab");
        held.drain(..used);
        assert!(frame(&held).is_none());
        assert_eq!(base64(b"hello world!"), "aGVsbG8gd29ybGQh");
    }

    #[test]
    fn nearest_ratio_lights_the_closest_button() {
        assert_eq!(nearest_ratio(1920, 1080), 6);
        assert_eq!(nearest_ratio(1080, 1920), 5);
        assert_eq!(nearest_ratio(1000, 1000), 0);
        assert_eq!(nearest_ratio(2560, 1080), 7);
        assert_eq!(nearest_ratio(0, 0), 0);
    }

    #[test]
    fn freeing_for_enhance_reads_vram_and_queue() {
        let gib = 1024 * 1024 * 1024;
        let stats = json!({ "devices": [{ "vram_free": 2 * gib, "vram_total": 24 * gib }] });
        assert_eq!(vram(&stats), Some((2 * gib, 24 * gib)));
        assert!(vram(&json!({})).is_none());
        // A big card with a generation model resident: free.
        assert!(needs_free(2 * gib, 24 * gib));
        // Room for a model beside ComfyUI: leave it loaded.
        assert!(!needs_free(12 * gib, 24 * gib));
        // A smaller card is judged by its own size.
        assert!(needs_free(4 * gib, 8 * gib));
        assert!(!needs_free(6 * gib, 8 * gib));

        assert!(queue_busy(
            &json!({ "queue_running": [[1]], "queue_pending": [] })
        ));
        assert!(queue_busy(
            &json!({ "queue_running": [], "queue_pending": [[1]] })
        ));
        assert!(!queue_busy(
            &json!({ "queue_running": [], "queue_pending": [] })
        ));
        assert!(!queue_busy(&json!({})));
    }

    #[test]
    fn addresses_are_normalized() {
        assert_eq!(normalize("127.0.0.1:8188"), "http://127.0.0.1:8188");
        assert_eq!(normalize("http://127.0.0.1:8188/"), "http://127.0.0.1:8188");
        assert_eq!(normalize(""), DEFAULT_ADDRESS);
        assert_eq!(query_value("a b/c"), "a%20b%2Fc");
    }
}
