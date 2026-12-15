// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Jareer Abdullah

//! The AI Create page: a video, a picture or an upscaled video made by
//! the ComfyUI on this machine, landing in the bin like anything else
//! the editor makes.
//!
//! The page is a Library page, beside Media and Captions, and its state
//! lives here the way the speech sheet's lives in its pane: the choices
//! are remembered in the preferences, the pictures in the slots are a
//! project's and are not, and a run goes on whether the page is open or
//! not - the progress pill over the workspace is this same state, read
//! from the global. One run at a time: the card is one card.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use concat_core::Halt;
use concat_doc::model::{LaneId, MediaKind};
use concat_host::comfy::{self, LoraChoice, Made, Progress, Stage};
use concat_host::media::MediaSummary;

use crate::doc_view;
use crate::i18n::t;
use crate::prefs::{AiInstructionSetPrefs, AiLoraPrefs};
use crate::studio::Studio;
use crate::ui::{AiCreateData, AiLoraData, AiSlotData};

/// A picture in a slot, or the video an upscale was asked for.
#[derive(Clone, Debug)]
pub struct AiSource {
    /// The file on this disk.
    pub path: PathBuf,
    /// What the slot calls it.
    pub name: String,
    /// Its size, when known: the video's shape follows its frame.
    pub size: Option<(u32, u32)>,
    /// Taken off the timeline, so its exact shape is kept.
    pub from_video: bool,
}

/// Where a run's file is to land, settled when the run starts so moving
/// the playhead while it works does not move the landing.
#[derive(Clone, Debug)]
pub struct AiPending {
    /// 0 video, 1 picture, 2 music, 3 upscale.
    pub tab: usize,
    /// 0 the bin, 1 inserted at the playhead, 2 a new track there,
    /// 3 swapped into `clip`.
    pub placement: usize,
    /// The playhead when the run started, in seconds.
    pub playhead: f64,
    /// The lane an insert goes on, when one was settled.
    pub lane: Option<LaneId>,
    /// The clip an upscale swaps into.
    pub clip: Option<String>,
    /// The prompt, for the sidecar kept beside the file.
    pub prompt: String,
    /// The whole ask, as JSON for the sidecar.
    pub sidecar: String,
    /// The source's name, for naming an upscale after it.
    pub source_name: Option<String>,
}

/// Everything that can happen to the AI Create page.
#[derive(Clone, Debug)]
pub enum AiMsg {
    TabChanged(i32),
    /// The page came up: the model lists are asked for once.
    Shown,
    PageShown(bool),
    AddressEdited(String),
    TestConnection,
    Tested(Box<Result<String, String>>),
    RefreshLists,
    /// Diffusion models, LoRAs, checkpoints.
    Lists(Vec<String>, Vec<String>, Vec<String>),
    /// kind 0 models, 1 LoRAs, 2 checkpoints, 3 music styles,
    /// 4 enhancer models.
    Search(i32, String),
    PromptEdited(i32, String),
    ModelPicked(i32, String),
    LoraPicked(i32, i32, String),
    LoraStrength(i32, i32, f32),
    LoraOn(i32, i32, bool),
    LoraAdd(i32),
    LoraRemove(i32, i32),
    VideoFramesChanged(bool),
    RatioChanged(i32, i32),
    MpChanged(i32, f32),
    SecondsChanged(i32),
    /// The style picked by name; its words fill the description box.
    MusicStylePicked(String),
    /// The longest the song may be: a row of the music lengths.
    MusicSecondsChanged(i32),
    /// Enhance one prompt box with the local model: 0 video,
    /// 1 image, 2 music description, 3 lyrics.
    Enhance(i32),
    /// Whole lyrics written from the style, description and seed.
    WriteLyrics,
    /// A word about the enhance under way, like ComfyUI freeing
    /// the graphics card for it.
    /// The enhance under way is stopped; its box keeps its words.
    EnhanceCancel,
    /// Notes and answers carry the enhance's number, so one that
    /// was stopped can never overwrite a newer enhance's words.
    EnhanceNote(u64, String),
    EnhanceDone(u64, i32, Box<Result<String, String>>),
    /// The words a box held before enhancing, put back.
    EnhanceUndo(i32),
    EnhanceDetailChanged(i32),
    /// Whether Enhance looks at the pictures in the slots.
    EnhanceLookChanged(bool),
    /// Pick a model file from this machine's desktop, through
    /// the app server's own picker.
    EnhancePickFile,
    EnhancePicked(Box<Result<Option<(String, String)>, String>>),
    /// Take the hand-picked model off the server's list; the
    /// file itself is never deleted.
    EnhanceRemoveModel,
    /// The instruction set a section enhances with, by name;
    /// empty is the built-in Default.
    InstructionPicked(i32, String),
    /// Open the instruction editor for a section, on its pick.
    InstructionEdit(i32),
    /// A fresh set, started from the Default words.
    InstructionNew(i32),
    /// A copy of the section's pick, to make one's own.
    InstructionCopy(i32),
    InstructionDraftName(String),
    InstructionDraftText(String),
    InstructionSave,
    InstructionDelete,
    InstructionClose,
    EnhanceRemoved(Box<Result<String, String>>),
    EnhanceAddressEdited(String),
    EnhanceModelPicked(String),
    EnhanceTest,
    EnhanceTested(Box<Result<String, String>>),
    /// The enhancer models to pick from, as (id, label) pairs, and
    /// whether the app server listed them - its models load on
    /// Enhance, so a first pick is made for the person.
    EnhanceModels(Vec<(String, String)>, bool),
    StepsChanged(i32),
    PlacementChanged(i32),
    SeedRandomChanged(bool),
    SeedEdited(String),
    /// Slots 0 to 3 are the references, 4 the first frame, 5 the last.
    /// The file itself is picked in lib.rs, which owns the dialogs.
    SlotFilePicked(i32, PathBuf),
    SlotBin(i32, i32),
    /// A bin card dropped on the slot, by the payload it carries.
    SlotDropMedia(i32, String),
    /// Where a slot sits in the window, as Slint lays it out, so an
    /// outside drag can be aimed at it.
    SlotRect(i32, f32, f32, f32, f32),
    SlotFrame(i32),
    SlotFrameGrabbed(i32, Box<Result<AiSource, String>>),
    SlotClear(i32),
    UpscaleFilePicked(PathBuf),
    UpscaleBin(i32),
    Create,
    Cancel,
    Progress(Progress),
    Finished(Box<Result<Vec<(Made, Result<MediaSummary, String>)>, Halt>>),
}

/// The instruction editor while it is up: which section, the
/// draft name and words, and the set it came from (`None` is a
/// new set, or the Default being saved as one's own).
#[derive(Clone, Debug)]
pub struct InstructionEditor {
    pub section: usize,
    pub name: String,
    pub text: String,
    pub original: Option<String>,
    /// The draft came from Default, which itself never changes.
    pub from_default: bool,
}

/// The AI Create page's state.
pub struct AiCreatePane {
    pub tab: usize,
    pub address: String,
    pub connection: String,
    pub connected: bool,
    pub testing: bool,
    pub video_prompt: String,
    pub video_model: String,
    pub video_loras: Vec<LoraChoice>,
    pub video_frames: bool,
    pub video_ratio: usize,
    pub video_mp: f64,
    /// A row of [`comfy::DURATIONS`].
    pub video_seconds: usize,
    /// 0 is 2 steps, 1 is 4.
    pub video_steps: usize,
    /// The project's own size, while a video is being made from a
    /// timeline frame: the shape follows the project, overriding the
    /// ratio picked by hand, until a shape button is actually pressed.
    /// The hand-picked ratio is kept untouched underneath, so opening
    /// the page by hand still finds it as it was left.
    pub frame_ratio: Option<(u32, u32)>,
    pub references: [Option<AiSource>; 4],
    pub first_frame: Option<AiSource>,
    pub last_frame: Option<AiSource>,
    /// Where each slot sits in the window, reported by Slint as it
    /// lays the page out: what an outside drag is aimed with.
    pub slot_rects: [Option<(f32, f32, f32, f32)>; 6],
    /// The slot an outside drag is over, lit while it is.
    pub drop_slot: i32,
    pub image_prompt: String,
    pub image_model: String,
    pub image_loras: Vec<LoraChoice>,
    pub image_ratio: usize,
    pub image_mp: f64,
    pub music_description: String,
    pub music_lyrics: String,
    pub music_model: String,
    /// The longest the song may be: a row of
    /// [`comfy::MUSIC_DURATIONS`].
    pub music_seconds: usize,
    pub music_style: String,
    /// Where the enhancer's model server listens, and the model it
    /// should use when it wants one named.
    pub enhance_address: String,
    pub enhance_model: String,
    /// 0 a little, 1 a lot, 2 maximum.
    pub enhance_detail: usize,
    /// The enhancer's word on itself, and whether it answered.
    pub enhance_connection: String,
    pub enhance_connected: bool,
    pub enhance_testing: bool,
    /// Whether Enhance looks at the pictures in the slots.
    pub enhance_look: bool,
    /// The desktop model picker is up on the app server.
    pub enhance_picking: bool,
    /// The models the enhancer server listed, as (id, label)
    /// pairs: the picker shows labels, the pick kept is the id.
    pub enhance_models: Vec<(String, String)>,
    /// The prompt box being enhanced, while one is.
    pub enhancing: Option<i32>,
    /// Set to stop the enhance under way; the worker sees it and
    /// the box keeps its words.
    pub enhance_cancel: Arc<AtomicBool>,
    /// A stop was asked and the worker has not landed yet.
    pub enhance_stopping: bool,
    /// Which enhance is current, counted up at each start.
    pub enhance_seq: u64,
    /// What each prompt box held before its last enhance, so the
    /// words can be put back: 0 video, 1 image, 2 description,
    /// 3 lyrics.
    pub prompt_before: [Option<String>; 4],
    /// The person's own instruction sets, and each section's pick
    /// by name (empty is Default).
    pub instruction_sets: Vec<AiInstructionSetPrefs>,
    pub instruction_picks: [String; 4],
    pub instruction_editor: Option<InstructionEditor>,
    /// Slot thumbnails by file, kept so the page does not decode
    /// a picture again on every draw. The stamp is the file's
    /// length and modified time; a changed file misses.
    pub slot_thumbs:
        std::cell::RefCell<std::collections::HashMap<PathBuf, (u64, i64, Option<slint::Image>)>>,
    pub placement: usize,
    pub seed_random: bool,
    pub seed_text: String,
    pub upscale_source: Option<AiSource>,
    /// The most an upscale may come out at, in megapixels.
    pub upscale_mp: f64,
    /// The clip an upscale was asked from, which it may swap into.
    pub upscale_clip: Option<String>,
    /// What ComfyUI said it has.
    pub models: Vec<String>,
    pub loras: Vec<String>,
    /// The checkpoints ComfyUI has, for the music model picker.
    pub checkpoints: Vec<String>,
    /// The picker's matches for the query last typed.
    pub matches: Vec<String>,
    pub lists_asked: bool,
    pub running: bool,
    pub progress: f32,
    pub stage: String,
    pub message: String,
    pub message_error: bool,
    pub page_open: bool,
    pub cancel: Arc<AtomicBool>,
    pub started: Option<Instant>,
    pub pending: Option<AiPending>,
}

impl Default for AiCreatePane {
    fn default() -> Self {
        Self::from_prefs(&crate::prefs::AiPrefs::default())
    }
}

fn loras_of(rows: &[AiLoraPrefs]) -> Vec<LoraChoice> {
    rows.iter()
        .take(4)
        .map(|row| LoraChoice {
            name: row.name.clone(),
            strength: row.strength,
            on: row.on,
        })
        .collect()
}

fn prefs_of(rows: &[LoraChoice]) -> Vec<AiLoraPrefs> {
    rows.iter()
        .map(|row| AiLoraPrefs {
            name: row.name.clone(),
            strength: row.strength,
            on: row.on,
        })
        .collect()
}

impl AiCreatePane {
    /// The page as it was last left.
    pub fn from_prefs(prefs: &crate::prefs::AiPrefs) -> Self {
        AiCreatePane {
            tab: prefs.tab.min(3),
            address: prefs.address.clone(),
            connection: String::new(),
            connected: false,
            testing: false,
            video_prompt: prefs.video_prompt.clone(),
            video_model: prefs.video_model.clone(),
            video_loras: loras_of(&prefs.video_loras),
            video_frames: prefs.video_frames,
            video_ratio: prefs.video_ratio.min(7),
            video_mp: prefs.video_megapixels.clamp(0.5, 1.0),
            video_seconds: comfy::DURATIONS
                .iter()
                .position(|seconds| *seconds == prefs.video_seconds)
                .unwrap_or(1),
            video_steps: usize::from(prefs.video_steps > 2),
            frame_ratio: None,
            references: [None, None, None, None],
            first_frame: None,
            last_frame: None,
            slot_rects: [None; 6],
            drop_slot: -1,
            image_prompt: prefs.image_prompt.clone(),
            image_model: prefs.image_model.clone(),
            image_loras: loras_of(&prefs.image_loras),
            image_ratio: prefs.image_ratio.min(7),
            image_mp: prefs.image_megapixels.clamp(0.5, 1.5),
            // Placement 3 (replace the clip) needs a clip, which is not
            // restored; restoring it lit nothing and silently became
            // a new track at Create.
            music_description: prefs.music_description.clone(),
            music_lyrics: prefs.music_lyrics.clone(),
            music_model: prefs.music_model.clone(),
            music_seconds: comfy::MUSIC_DURATIONS
                .iter()
                .position(|seconds| *seconds == prefs.music_seconds)
                .unwrap_or(1),
            music_style: prefs.music_style.clone(),
            enhance_address: prefs.enhance_address.clone(),
            enhance_model: prefs.enhance_model.clone(),
            enhance_detail: prefs.enhance_detail.min(2),
            enhance_connection: String::new(),
            enhance_connected: false,
            enhance_testing: false,
            enhance_look: prefs.enhance_look,
            enhance_picking: false,
            enhance_models: Vec::new(),
            enhancing: None,
            enhance_cancel: Arc::new(AtomicBool::new(false)),
            enhance_stopping: false,
            enhance_seq: 0,
            prompt_before: [None, None, None, None],
            instruction_sets: prefs.enhance_instruction_sets.clone(),
            instruction_picks: prefs.enhance_instruction_picks.clone(),
            instruction_editor: None,
            slot_thumbs: std::cell::RefCell::new(std::collections::HashMap::new()),
            placement: if prefs.placement >= 3 {
                0
            } else {
                prefs.placement
            },
            seed_random: true,
            seed_text: String::new(),
            upscale_source: None,
            upscale_mp: if prefs.upscale_megapixels > 0.0 {
                prefs.upscale_megapixels.clamp(0.5, 2.0)
            } else {
                1.0
            },
            upscale_clip: None,
            models: Vec::new(),
            loras: Vec::new(),
            checkpoints: Vec::new(),
            matches: Vec::new(),
            lists_asked: false,
            running: false,
            progress: 0.0,
            stage: String::new(),
            message: String::new(),
            message_error: false,
            page_open: false,
            cancel: Arc::new(AtomicBool::new(false)),
            started: None,
            pending: None,
        }
    }

    /// The project is closing: a run still going is stopped and
    /// forgotten, and nothing that names this project's clips or
    /// files is carried into the next one. Without this the page
    /// stayed "running" forever in the next project.
    pub fn release_project(&mut self) {
        self.cancel
            .store(true, std::sync::atomic::Ordering::Relaxed);
        self.enhance_cancel
            .store(true, std::sync::atomic::Ordering::Relaxed);
        self.enhance_seq += 1;
        self.enhancing = None;
        self.enhance_stopping = false;
        self.running = false;
        self.pending = None;
        self.started = None;
        self.progress = 0.0;
        self.stage.clear();
        self.frame_ratio = None;
        self.references = [None, None, None, None];
        self.first_frame = None;
        self.last_frame = None;
        self.upscale_source = None;
        self.upscale_clip = None;
        if self.placement == 3 {
            self.placement = 0;
        }
    }

    /// The choices, remembered for next time.
    pub fn save_prefs(&self, studio: &mut Studio) {
        studio.prefs.ai = crate::prefs::AiPrefs {
            address: self.address.clone(),
            tab: self.tab,
            video_prompt: self.video_prompt.clone(),
            video_model: self.video_model.clone(),
            video_loras: prefs_of(&self.video_loras),
            video_frames: self.video_frames,
            video_ratio: self.video_ratio,
            video_megapixels: self.video_mp,
            video_seconds: comfy::DURATIONS[self.video_seconds.min(5)],
            video_steps: if self.video_steps == 0 { 2 } else { 4 },
            image_prompt: self.image_prompt.clone(),
            image_model: self.image_model.clone(),
            image_loras: prefs_of(&self.image_loras),
            image_ratio: self.image_ratio,
            image_megapixels: self.image_mp,
            music_description: self.music_description.clone(),
            music_lyrics: self.music_lyrics.clone(),
            music_model: self.music_model.clone(),
            music_seconds: comfy::MUSIC_DURATIONS[self.music_seconds.min(6)],
            music_style: self.music_style.clone(),
            enhance_address: self.enhance_address.clone(),
            enhance_model: self.enhance_model.clone(),
            enhance_detail: self.enhance_detail,
            enhance_look: self.enhance_look,
            upscale_megapixels: self.upscale_mp,
            placement: self.placement,
            enhance_instruction_sets: self.instruction_sets.clone(),
            enhance_instruction_picks: self.instruction_picks.clone(),
        };
        studio.prefs.save(&studio.host.dirs);
    }

    fn loras_mut(&mut self, tab: i32) -> &mut Vec<LoraChoice> {
        if tab == 1 {
            &mut self.image_loras
        } else {
            &mut self.video_loras
        }
    }

    /// The slot a number names.
    pub fn slot_mut(&mut self, slot: i32) -> Option<&mut Option<AiSource>> {
        match slot {
            0..=3 => self.references.get_mut(slot as usize),
            4 => Some(&mut self.first_frame),
            5 => Some(&mut self.last_frame),
            _ => None,
        }
    }

    /// The slot a window point is over, while the video page is up:
    /// references in reference mode, the frames in frames mode. The
    /// rectangles are Slint's, reported as the page lays out; a stale
    /// one from a hidden mode is never asked about.
    pub fn slot_at(&self, at: (f32, f32)) -> Option<i32> {
        if !self.page_open || self.tab != 0 {
            return None;
        }
        let slots: &[i32] = if self.video_frames {
            &[4, 5]
        } else {
            &[0, 1, 2, 3]
        };
        slots.iter().copied().find(|slot| {
            self.slot_rects[*slot as usize].is_some_and(|(x, y, width, height)| {
                at.0 >= x && at.0 < x + width && at.1 >= y && at.1 < y + height
            })
        })
    }

    /// An outside drag moved: light the slot under it, if any.
    /// Whether the lit slot changed, so the window redraws once.
    pub fn set_drop_hover(&mut self, at: Option<(f32, f32)>) -> bool {
        let slot = at.and_then(|at| self.slot_at(at)).unwrap_or(-1);
        let changed = slot != self.drop_slot;
        self.drop_slot = slot;
        changed
    }

    /// The bin's pictures, in bin order: what the slot pickers list.
    pub fn bin_images(studio: &Studio) -> Vec<(String, AiSource)> {
        doc_view::bin(studio.doc())
            .filter(|(_, item)| item.kind == MediaKind::Image)
            .map(|(_, item)| {
                (
                    item.name.clone(),
                    AiSource {
                        path: PathBuf::from(&item.path),
                        name: item.name.clone(),
                        size: item.size.map(|size| (size.width.get(), size.height.get())),
                        from_video: false,
                    },
                )
            })
            .collect()
    }

    /// The bin's videos, in bin order: what the upscale picker lists.
    pub fn bin_videos(studio: &Studio) -> Vec<(String, AiSource)> {
        doc_view::bin(studio.doc())
            .filter(|(_, item)| item.kind == MediaKind::Video)
            .map(|(_, item)| {
                (
                    item.name.clone(),
                    AiSource {
                        path: PathBuf::from(&item.path),
                        name: item.name.clone(),
                        size: item.size.map(|size| (size.width.get(), size.height.get())),
                        from_video: true,
                    },
                )
            })
            .collect()
    }

    /// The seed a run uses: the typed one, or a fresh one. A typed seed
    /// that is not a number is a fresh one, as it was before.
    pub fn seed(&self) -> u64 {
        if self.seed_random {
            comfy::fresh_seed()
        } else {
            self.seed_text
                .trim()
                .parse::<u64>()
                .unwrap_or_else(|_| comfy::fresh_seed())
        }
    }

    /// The video ask as it stands, for its size and for the run.
    pub fn video_request(&self) -> comfy::VideoRequest {
        let governing = if self.video_frames {
            self.first_frame.as_ref().or(self.last_frame.as_ref())
        } else {
            None
        };
        comfy::VideoRequest {
            prompt: self.video_prompt.clone(),
            model: self.video_model.clone(),
            loras: self.video_loras.clone(),
            mode: if self.video_frames {
                comfy::VideoMode::Frames
            } else {
                comfy::VideoMode::Reference
            },
            references: self
                .references
                .iter()
                .flatten()
                .map(|slot| slot.path.clone())
                .collect(),
            first_frame: self.first_frame.as_ref().map(|slot| slot.path.clone()),
            last_frame: self.last_frame.as_ref().map(|slot| slot.path.clone()),
            // From a timeline frame, the clip's shape governs -
            // in reference mode too, where no slot would otherwise -
            // until a shape button is pressed and this is cleared.
            frame_size: self
                .frame_ratio
                .or_else(|| governing.and_then(|slot| slot.size)),
            frame_from_video: self.frame_ratio.is_some()
                || governing.is_some_and(|slot| slot.from_video),
            ratio: self.video_ratio,
            megapixels: self.video_mp,
            seconds: comfy::DURATIONS[self.video_seconds.min(5)],
            steps: if self.video_steps == 0 { 2 } else { 4 },
            seed: self.seed(),
        }
    }

    /// The picture ask as it stands.
    pub fn image_request(&self) -> comfy::ImageRequest {
        comfy::ImageRequest {
            prompt: self.image_prompt.clone(),
            model: self.image_model.clone(),
            loras: self.image_loras.clone(),
            ratio: self.image_ratio,
            megapixels: self.image_mp,
            seed: self.seed(),
        }
    }

    /// The song ask as it stands.
    pub fn music_request(&self) -> comfy::MusicRequest {
        comfy::MusicRequest {
            description: self.music_description.clone(),
            lyrics: self.music_lyrics.clone(),
            model: self.music_model.clone(),
            seconds: comfy::MUSIC_DURATIONS[self.music_seconds.min(6)],
            seed: self.seed(),
        }
    }

    /// One prompt box's words: 0 video, 1 image, 2 the song
    /// description, 3 the lyrics.
    pub fn prompt_of(&self, box_: i32) -> &str {
        match box_ {
            1 => &self.image_prompt,
            2 => &self.music_description,
            3 => &self.music_lyrics,
            _ => &self.video_prompt,
        }
    }

    /// One prompt box's words, replaced.
    pub fn set_prompt(&mut self, box_: i32, text: String) {
        match box_ {
            1 => self.image_prompt = text,
            2 => self.music_description = text,
            3 => self.music_lyrics = text,
            _ => self.video_prompt = text,
        }
    }

    /// The page as Slint shows it.
    pub fn data(&self) -> AiCreateData {
        let (vw, vh) = comfy::video_size(&self.video_request());
        let (iw, ih) = comfy::image_size(&self.image_request());
        AiCreateData {
            tab: self.tab as i32,
            address: self.address.as_str().into(),
            connection: self.connection.as_str().into(),
            connected: self.connected,
            testing: self.testing,
            video_prompt: self.video_prompt.as_str().into(),
            video_model: self.video_model.as_str().into(),
            video_frames: self.video_frames,
            video_ratio: self
                .frame_ratio
                .map(|(w, h)| comfy::nearest_ratio(w, h))
                .unwrap_or(self.video_ratio) as i32,
            video_ratio_project: self.frame_ratio.is_some(),
            video_mp: self.video_mp as f32,
            video_seconds: self.video_seconds as i32,
            video_steps: self.video_steps as i32,
            video_size: format!("{vw} × {vh}").into(),
            image_prompt: self.image_prompt.as_str().into(),
            image_model: self.image_model.as_str().into(),
            image_ratio: self.image_ratio as i32,
            image_mp: self.image_mp as f32,
            image_size: format!("{iw} × {ih}").into(),
            music_description: self.music_description.as_str().into(),
            music_lyrics: self.music_lyrics.as_str().into(),
            music_model: self.music_model.as_str().into(),
            music_seconds: self.music_seconds as i32,
            music_style: self.music_style.as_str().into(),
            music_count: crate::i18n::tf(
                "ai.musicCount",
                &[&(self.music_description.chars().count() + self.music_lyrics.chars().count())],
            )
            .into(),
            music_too_long: self.music_description.chars().count()
                + self.music_lyrics.chars().count()
                > comfy::MUSIC_CHAR_LIMIT,
            enhance_address: self.enhance_address.as_str().into(),
            // The picker reads labels; the id is what is kept.
            enhance_model: self
                .enhance_models
                .iter()
                .find(|(id, _)| id == &self.enhance_model)
                .map(|(_, label)| label.as_str())
                .unwrap_or(&self.enhance_model)
                .into(),
            enhance_detail: self.enhance_detail as i32,
            enhance_connection: self.enhance_connection.as_str().into(),
            enhance_connected: self.enhance_connected,
            enhance_testing: self.enhance_testing,
            enhance_look: self.enhance_look,
            enhance_picking: self.enhance_picking,
            enhance_model_manual: self.enhance_model.starts_with("manual-"),
            enhancing: self.enhancing.unwrap_or(-1),
            enhance_stopping: self.enhance_stopping,
            enhance_undo_video: self.prompt_before[0].is_some(),
            enhance_undo_image: self.prompt_before[1].is_some(),
            enhance_undo_music: self.prompt_before[2].is_some(),
            enhance_undo_lyrics: self.prompt_before[3].is_some(),
            instruction_pick_video: self.instruction_picks[0].as_str().into(),
            instruction_pick_image: self.instruction_picks[1].as_str().into(),
            instruction_pick_music: self.instruction_picks[2].as_str().into(),
            instruction_pick_lyrics: self.instruction_picks[3].as_str().into(),
            instruction_editing: self.instruction_editor.is_some(),
            instruction_edit_section: self
                .instruction_editor
                .as_ref()
                .map(|editor| editor.section as i32)
                .unwrap_or(-1),
            instruction_edit_name: self
                .instruction_editor
                .as_ref()
                .map(|editor| editor.name.as_str())
                .unwrap_or_default()
                .into(),
            instruction_edit_text: self
                .instruction_editor
                .as_ref()
                .map(|editor| editor.text.as_str())
                .unwrap_or_default()
                .into(),
            instruction_edit_default: self
                .instruction_editor
                .as_ref()
                .is_some_and(|editor| editor.from_default),
            placement: self.placement as i32,
            seed_random: self.seed_random,
            seed: self.seed_text.as_str().into(),
            upscale_source: self
                .upscale_source
                .as_ref()
                .map(|source| source.name.as_str())
                .unwrap_or_default()
                .into(),
            upscale_can_swap: self.upscale_clip.is_some(),
            upscale_mp: self.upscale_mp as f32,
            upscale_size: match self.upscale_source.as_ref().and_then(|source| source.size) {
                Some(size) => {
                    let (width, height) = comfy::upscale_output_size(size, self.upscale_mp);
                    format!(
                        "{} \u{d7} {} \u{2192} {width} \u{d7} {height}",
                        size.0, size.1
                    )
                }
                None => String::new(),
            }
            .into(),
            running: self.running,
            drop_slot: self.drop_slot,
            page_open: self.page_open,
            progress: self.progress,
            stage: self.stage.as_str().into(),
            message: self.message.as_str().into(),
            message_error: self.message_error,
        }
    }

    pub fn lora_rows(rows: &[LoraChoice]) -> Vec<AiLoraData> {
        rows.iter()
            .map(|row| AiLoraData {
                name: row.name.as_str().into(),
                strength: row.strength as f32,
                on: row.on,
            })
            .collect()
    }

    pub fn slot_data(&self, slot: &Option<AiSource>) -> AiSlotData {
        AiSlotData {
            name: slot
                .as_ref()
                .map(|source| source.name.as_str())
                .unwrap_or_default()
                .into(),
            filled: slot.is_some(),
            thumbnail: slot
                .as_ref()
                .and_then(|source| self.slot_thumbnail(&source.path))
                .unwrap_or_default(),
        }
    }

    /// A slot picture small, for the slot to show what is in it.
    /// Decoded once per file as it stands and kept; a file that
    /// is gone or will not read is no picture, and the slot shows
    /// its name on a plain ground instead.
    fn slot_thumbnail(&self, path: &std::path::Path) -> Option<slint::Image> {
        let meta = std::fs::metadata(path).ok()?;
        let stamp = (
            meta.len(),
            meta.modified()
                .ok()
                .and_then(|when| when.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|since| since.as_secs() as i64)
                .unwrap_or_default(),
        );
        if let Some((len, when, held)) = self.slot_thumbs.borrow().get(path) {
            if (*len, *when) == stamp {
                return held.clone();
            }
        }
        let made = image::open(path).ok().map(|picture| {
            let small = picture.thumbnail(192, 192).to_rgba8();
            let (width, height) = (small.width(), small.height());
            let buffer = slint::SharedPixelBuffer::<slint::Rgba8Pixel>::clone_from_slice(
                small.as_raw(),
                width,
                height,
            );
            slint::Image::from_rgba8(buffer)
        });
        self.slot_thumbs
            .borrow_mut()
            .insert(path.to_path_buf(), (stamp.0, stamp.1, made.clone()));
        made
    }

    /// The instruction words a section enhances with, when its
    /// pick is a set of the person's own with words for it.
    pub fn instruction_words(&self, section: usize) -> Option<String> {
        let pick = self.instruction_picks.get(section)?;
        if pick.is_empty() {
            return None;
        }
        let words = self
            .instruction_sets
            .iter()
            .find(|set| &set.name == pick)?
            .text(section)
            .trim()
            .to_owned();
        if words.is_empty() { None } else { Some(words) }
    }

    /// A set name nothing else is using, from the one asked for.
    fn free_instruction_name(&self, wanted: &str) -> String {
        let taken = |name: &str| {
            name.eq_ignore_ascii_case("default")
                || self
                    .instruction_sets
                    .iter()
                    .any(|set| set.name.eq_ignore_ascii_case(name))
        };
        if !taken(wanted) {
            return wanted.to_owned();
        }
        for count in 2..100 {
            let name = format!("{wanted} {count}");
            if !taken(&name) {
                return name;
            }
        }
        wanted.to_owned()
    }

    /// The editor opened on a section's pick, or on fresh words.
    fn open_instruction_editor(&mut self, section: usize, fresh: Option<&str>) {
        let section = section.min(3);
        let kind = match section {
            1 => concat_host::prompt_enhance::Kind::Image,
            2 => concat_host::prompt_enhance::Kind::Music,
            3 => concat_host::prompt_enhance::Kind::Lyrics,
            _ => concat_host::prompt_enhance::Kind::Video,
        };
        let pick = self.instruction_picks[section].clone();
        let held = self
            .instruction_sets
            .iter()
            .find(|set| set.name == pick)
            .cloned();
        self.instruction_editor = Some(match (fresh, held) {
            (Some(name), _) => InstructionEditor {
                section,
                name: self.free_instruction_name(name),
                text: concat_host::prompt_enhance::default_instructions(kind).to_owned(),
                original: None,
                from_default: true,
            },
            (None, Some(set)) => InstructionEditor {
                section,
                name: set.name.clone(),
                text: set.text(section).to_owned(),
                original: Some(set.name.clone()),
                from_default: false,
            },
            (None, None) => InstructionEditor {
                section,
                name: "Default".to_owned(),
                text: concat_host::prompt_enhance::default_instructions(kind).to_owned(),
                original: None,
                from_default: true,
            },
        });
    }

    /// Applies one message. The studio is the rest of the window; while
    /// this runs the studio's copy of the pane is a blank it must not
    /// read.
    pub fn update(&mut self, msg: AiMsg, studio: &mut Studio) {
        match msg {
            AiMsg::TabChanged(tab) => {
                self.tab = (tab.max(0) as usize).min(3);
                if self.tab != 3 && self.placement == 3 {
                    self.placement = 0;
                }
                self.save_prefs(studio);
            }
            AiMsg::Shown => {
                self.page_open = true;
                if !self.lists_asked {
                    self.lists_asked = true;
                    self.ask_lists();
                    self.ask_enhance_models();
                }
            }
            AiMsg::PageShown(shown) => {
                self.page_open = shown;
                if shown && !self.lists_asked {
                    self.lists_asked = true;
                    self.ask_lists();
                    self.ask_enhance_models();
                }
            }
            AiMsg::AddressEdited(text) => {
                self.address = text;
                self.connected = false;
                self.connection.clear();
                self.save_prefs(studio);
            }
            AiMsg::TestConnection => self.test_connection(),
            AiMsg::Tested(result) => {
                self.testing = false;
                match *result {
                    Ok(words) => {
                        self.connected = true;
                        self.connection = words;
                        self.ask_lists();
                    }
                    Err(error) => {
                        self.connected = false;
                        self.connection = error;
                    }
                }
            }
            AiMsg::RefreshLists => {
                self.lists_asked = true;
                self.ask_lists();
                self.message = t("ai.refreshingLists");
                self.message_error = false;
            }
            AiMsg::Lists(models, loras, checkpoints) => {
                let (found_m, found_l) = (models.len(), loras.len());
                if !models.is_empty() {
                    self.models = models;
                }
                if !loras.is_empty() {
                    self.loras = loras;
                }
                if !checkpoints.is_empty() {
                    self.checkpoints = checkpoints;
                }
                if found_m > 0 || found_l > 0 {
                    self.connected = true;
                    if self.connection.is_empty() {
                        self.connection = t("ai.connected");
                    }
                    self.message =
                        crate::i18n::tf("ai.listsReady", &[&self.models.len(), &self.loras.len()]);
                    self.message_error = false;
                }
            }
            AiMsg::Search(kind, query) => {
                let query = query.trim().to_lowercase();
                if kind == 3 {
                    // A style is found by its name or its category.
                    self.matches = comfy::MUSIC_STYLES
                        .iter()
                        .filter(|(category, name, _)| {
                            query.is_empty()
                                || name.to_lowercase().contains(&query)
                                || category.to_lowercase().contains(&query)
                        })
                        .map(|(_, name, _)| (*name).to_owned())
                        .collect();
                    return;
                }
                if kind == 4 {
                    // Enhancer models are found by their labels.
                    self.matches = self
                        .enhance_models
                        .iter()
                        .filter(|(_, label)| {
                            query.is_empty() || label.to_lowercase().contains(&query)
                        })
                        .take(300)
                        .map(|(_, label)| label.clone())
                        .collect();
                    return;
                }
                let list = match kind {
                    1 => &self.loras,
                    2 => &self.checkpoints,
                    _ => &self.models,
                };
                self.matches = list
                    .iter()
                    .filter(|name| query.is_empty() || name.to_lowercase().contains(&query))
                    .take(300)
                    .cloned()
                    .collect();
            }
            AiMsg::PromptEdited(tab, text) => {
                // 0 video, 1 image, 2 the song description, 3 lyrics.
                self.set_prompt(tab, text);
                self.save_prefs(studio);
            }
            AiMsg::ModelPicked(tab, name) => {
                match tab {
                    1 => self.image_model = name,
                    2 => self.music_model = name,
                    _ => self.video_model = name,
                }
                self.save_prefs(studio);
            }
            AiMsg::LoraPicked(tab, row, name) => {
                if let Some(lora) = self.loras_mut(tab).get_mut(row.max(0) as usize) {
                    lora.name = name;
                    lora.on = true;
                }
                self.save_prefs(studio);
            }
            AiMsg::LoraStrength(tab, row, value) => {
                if let Some(lora) = self.loras_mut(tab).get_mut(row.max(0) as usize)
                    && value.is_finite()
                {
                    lora.strength = f64::from(value).clamp(0.0, 3.0);
                }
                self.save_prefs(studio);
            }
            AiMsg::LoraOn(tab, row, on) => {
                if let Some(lora) = self.loras_mut(tab).get_mut(row.max(0) as usize) {
                    lora.on = on;
                }
                self.save_prefs(studio);
            }
            AiMsg::LoraAdd(tab) => {
                let rows = self.loras_mut(tab);
                if rows.len() < 4 {
                    rows.push(LoraChoice {
                        name: String::new(),
                        strength: 1.0,
                        on: true,
                    });
                }
                self.save_prefs(studio);
            }
            AiMsg::LoraRemove(tab, row) => {
                let rows = self.loras_mut(tab);
                let row = row.max(0) as usize;
                if row < rows.len() {
                    rows.remove(row);
                }
                self.save_prefs(studio);
            }
            AiMsg::VideoFramesChanged(frames) => {
                self.video_frames = frames;
                self.save_prefs(studio);
            }
            AiMsg::RatioChanged(tab, index) => {
                let index = (index.max(0) as usize).min(7);
                if tab == 1 {
                    self.image_ratio = index;
                } else {
                    // A shape button actually pressed: the hand pick
                    // takes over from the clip's shape.
                    self.frame_ratio = None;
                    self.video_ratio = index;
                }
                self.save_prefs(studio);
            }
            AiMsg::MpChanged(tab, value) => {
                if value.is_finite() {
                    if tab == 1 {
                        self.image_mp = f64::from(value).clamp(0.5, 1.5);
                    } else if tab == 3 {
                        self.upscale_mp = f64::from(value).clamp(0.5, 2.0);
                    } else {
                        self.video_mp = f64::from(value).clamp(0.5, 1.0);
                    }
                }
                self.save_prefs(studio);
            }
            AiMsg::SecondsChanged(index) => {
                self.video_seconds = (index.max(0) as usize).min(5);
                self.save_prefs(studio);
            }
            AiMsg::MusicStylePicked(name) => {
                // The style's words fill the description box, which
                // stays editable; picking one never touches lyrics.
                if let Some((_, _, words)) = comfy::MUSIC_STYLES
                    .iter()
                    .find(|(_, held, _)| *held == name)
                {
                    self.music_description = (*words).to_owned();
                    self.music_style = name;
                    self.save_prefs(studio);
                }
            }
            AiMsg::MusicSecondsChanged(index) => {
                self.music_seconds = (index.max(0) as usize).min(6);
                self.save_prefs(studio);
            }
            AiMsg::Enhance(box_) => self.enhance(box_),
            AiMsg::WriteLyrics => self.write_lyrics(),
            AiMsg::EnhanceCancel => {
                if self.enhancing.is_some() && !self.enhance_stopping {
                    self.enhance_cancel
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                    self.enhance_stopping = true;
                    self.message = t("ai.stopping");
                    self.message_error = false;
                }
            }
            AiMsg::EnhanceNote(seq, words) => {
                if seq == self.enhance_seq && self.enhancing.is_some() && !self.enhance_stopping {
                    self.message = words;
                    self.message_error = false;
                }
            }
            AiMsg::EnhanceDone(seq, box_, result) => {
                if seq != self.enhance_seq {
                    // A stopped enhance landing late; a newer one
                    // owns the page now.
                    return;
                }
                self.enhancing = None;
                self.enhance_stopping = false;
                match *result {
                    Ok(words) if !words.trim().is_empty() => {
                        // The old words are kept, so Undo puts them
                        // back; a failure below changes nothing.
                        let at = box_.clamp(0, 3) as usize;
                        self.prompt_before[at] = Some(self.prompt_of(box_).to_owned());
                        self.set_prompt(box_, words);
                        self.message = t("ai.enhanced");
                        self.message_error = false;
                        self.save_prefs(studio);
                    }
                    Ok(_) => {
                        self.message = t("ai.enhanceEmpty");
                        self.message_error = true;
                    }
                    Err(error) if error == concat_host::prompt_enhance::CANCELLED => {
                        // Stopped on purpose: the words are as
                        // they were, and that is not a failure.
                        self.message = t("ai.enhanceCancelled");
                        self.message_error = false;
                    }
                    Err(error) => {
                        self.message = error;
                        self.message_error = true;
                    }
                }
            }
            AiMsg::EnhanceUndo(box_) => {
                let at = box_.clamp(0, 3) as usize;
                if let Some(words) = self.prompt_before[at].take() {
                    self.set_prompt(box_, words);
                    self.save_prefs(studio);
                }
            }
            AiMsg::EnhanceDetailChanged(index) => {
                self.enhance_detail = (index.max(0) as usize).min(2);
                self.save_prefs(studio);
            }
            AiMsg::EnhanceAddressEdited(text) => {
                self.enhance_address = text;
                self.enhance_connected = false;
                self.enhance_connection.clear();
                self.save_prefs(studio);
            }
            AiMsg::EnhanceModelPicked(label) => {
                // The picker hands back the label it showed; the
                // id behind it is the pick kept. A name typed by
                // hand, matching no label, is kept as typed.
                self.enhance_model = self
                    .enhance_models
                    .iter()
                    .find(|(_, held)| held == &label)
                    .map(|(id, _)| id.clone())
                    .unwrap_or(label);
                self.save_prefs(studio);
            }
            AiMsg::EnhanceLookChanged(look) => {
                self.enhance_look = look;
                self.save_prefs(studio);
            }
            AiMsg::InstructionPicked(box_, name) => {
                let at = box_.clamp(0, 3) as usize;
                // A name no set has is Default again, never a
                // pick pointing at nothing.
                self.instruction_picks[at] =
                    if self.instruction_sets.iter().any(|set| set.name == name) {
                        name
                    } else {
                        String::new()
                    };
                self.save_prefs(studio);
            }
            AiMsg::InstructionEdit(box_) => {
                self.open_instruction_editor(box_.clamp(0, 3) as usize, None)
            }
            AiMsg::InstructionNew(box_) => {
                self.open_instruction_editor(box_.clamp(0, 3) as usize, Some("My instructions"))
            }
            AiMsg::InstructionCopy(box_) => {
                let at = box_.clamp(0, 3) as usize;
                let base = if self.instruction_picks[at].is_empty() {
                    "Default copy".to_owned()
                } else {
                    format!("{} copy", self.instruction_picks[at])
                };
                self.open_instruction_editor(at, Some(&base));
                // A copy carries the pick's words, not Default's.
                if let Some(words) = self.instruction_words(at) {
                    if let Some(editor) = &mut self.instruction_editor {
                        editor.text = words;
                    }
                }
            }
            AiMsg::InstructionDraftName(name) => {
                if let Some(editor) = &mut self.instruction_editor {
                    editor.name = name;
                }
            }
            AiMsg::InstructionDraftText(text) => {
                if let Some(editor) = &mut self.instruction_editor {
                    editor.text = text;
                }
            }
            AiMsg::InstructionSave => {
                if let Some(editor) = self.instruction_editor.clone() {
                    // Saving Default as one's own without renaming
                    // it still lands somewhere sensible.
                    let name = if editor.from_default
                        && editor.name.trim().eq_ignore_ascii_case("default")
                    {
                        self.free_instruction_name("My instructions")
                    } else {
                        editor.name.trim().to_owned()
                    };
                    let clash = name.eq_ignore_ascii_case("default")
                        || self.instruction_sets.iter().any(|set| {
                            set.name.eq_ignore_ascii_case(&name)
                                && Some(&set.name) != editor.original.as_ref()
                        });
                    if name.is_empty() || clash {
                        self.message = t("ai.instructionNameTaken");
                        self.message_error = true;
                    } else {
                        let mut set = editor
                            .original
                            .as_ref()
                            .and_then(|held| {
                                self.instruction_sets
                                    .iter()
                                    .find(|set| &set.name == held)
                                    .cloned()
                            })
                            .unwrap_or_else(|| AiInstructionSetPrefs {
                                name: name.clone(),
                                video: concat_host::prompt_enhance::default_instructions(
                                    concat_host::prompt_enhance::Kind::Video,
                                )
                                .to_owned(),
                                image: concat_host::prompt_enhance::default_instructions(
                                    concat_host::prompt_enhance::Kind::Image,
                                )
                                .to_owned(),
                                music: concat_host::prompt_enhance::default_instructions(
                                    concat_host::prompt_enhance::Kind::Music,
                                )
                                .to_owned(),
                                lyrics: concat_host::prompt_enhance::default_instructions(
                                    concat_host::prompt_enhance::Kind::Lyrics,
                                )
                                .to_owned(),
                            });
                        let old_name = set.name.clone();
                        set.name = name.clone();
                        set.set_text(editor.section, editor.text.clone());
                        match self
                            .instruction_sets
                            .iter_mut()
                            .find(|held| held.name == old_name)
                        {
                            Some(held) => *held = set,
                            None => self.instruction_sets.push(set),
                        }
                        // A rename carries every section's pick.
                        for pick in &mut self.instruction_picks {
                            if *pick == old_name {
                                *pick = name.clone();
                            }
                        }
                        self.instruction_picks[editor.section] = name;
                        self.instruction_editor = None;
                        self.message = t("ai.instructionSaved");
                        self.message_error = false;
                        self.save_prefs(studio);
                    }
                }
            }
            AiMsg::InstructionDelete => {
                if let Some(editor) = self.instruction_editor.take() {
                    if let Some(name) = editor.original {
                        self.instruction_sets.retain(|set| set.name != name);
                        for pick in &mut self.instruction_picks {
                            if *pick == name {
                                *pick = String::new();
                            }
                        }
                        self.message = t("ai.instructionDeleted");
                        self.message_error = false;
                        self.save_prefs(studio);
                    }
                }
            }
            AiMsg::InstructionClose => self.instruction_editor = None,
            AiMsg::EnhancePickFile => self.pick_enhance_model(),
            AiMsg::EnhancePicked(result) => {
                self.enhance_picking = false;
                match *result {
                    Ok(Some((id, note))) => {
                        // The picked model is the pick now, and
                        // the list is asked again so it shows.
                        self.enhance_model = id;
                        self.enhance_connected = true;
                        self.enhance_connection = if note.is_empty() {
                            t("ai.modelAdded")
                        } else {
                            note
                        };
                        self.save_prefs(studio);
                        self.ask_enhance_models();
                    }
                    Ok(None) => {
                        self.enhance_connection = t("ai.pickCancelled");
                    }
                    Err(error) => {
                        self.enhance_connected = false;
                        self.enhance_connection = error;
                    }
                }
            }
            AiMsg::EnhanceRemoveModel => self.remove_enhance_model(),
            AiMsg::EnhanceRemoved(result) => match *result {
                Ok(words) => {
                    self.enhance_model.clear();
                    self.enhance_connected = true;
                    self.enhance_connection = words;
                    self.save_prefs(studio);
                    self.ask_enhance_models();
                }
                Err(error) => {
                    self.enhance_connected = false;
                    self.enhance_connection = error;
                }
            },
            AiMsg::EnhanceTest => self.test_enhancer(),
            AiMsg::EnhanceTested(result) => {
                self.enhance_testing = false;
                match *result {
                    Ok(words) => {
                        self.enhance_connected = true;
                        self.enhance_connection = words;
                        self.ask_enhance_models();
                    }
                    Err(error) => {
                        self.enhance_connected = false;
                        self.enhance_connection = error;
                    }
                }
            }
            AiMsg::EnhanceModels(models, from_app) => {
                if !models.is_empty() {
                    self.enhance_models = models;
                    // The app server's models load on Enhance, so
                    // with none picked yet the first one on the
                    // machine is picked and remembered - all the
                    // person starts is the server.
                    if from_app
                        && self.enhance_model.is_empty()
                        && let Some((id, _)) = self
                            .enhance_models
                            .iter()
                            .find(|(_, label)| !label.ends_with("(not downloaded)"))
                    {
                        self.enhance_model = id.clone();
                        self.save_prefs(studio);
                    }
                }
            }
            AiMsg::StepsChanged(index) => {
                self.video_steps = (index.max(0) as usize).min(1);
                self.save_prefs(studio);
            }
            AiMsg::PlacementChanged(index) => {
                self.placement = (index.max(0) as usize).min(3);
                self.save_prefs(studio);
            }
            AiMsg::SeedRandomChanged(random) => self.seed_random = random,
            AiMsg::SeedEdited(text) => self.seed_text = text,
            AiMsg::SlotFilePicked(slot, path) => {
                // A picture chosen by hand is not a timeline frame;
                // the hand-picked shape stands again.
                self.frame_ratio = None;
                let source = AiSource {
                    name: path
                        .file_name()
                        .map(|name| name.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                    size: image::image_dimensions(&path).ok(),
                    from_video: false,
                    path,
                };
                if let Some(held) = self.slot_mut(slot) {
                    *held = Some(source);
                }
                self.message.clear();
            }
            AiMsg::SlotBin(slot, index) => {
                self.frame_ratio = None;
                let images = Self::bin_images(studio);
                if let Some((_, source)) = images.into_iter().nth(index.max(0) as usize)
                    && let Some(held) = self.slot_mut(slot)
                {
                    *held = Some(source);
                }
                self.message.clear();
            }
            AiMsg::SlotRect(slot, x, y, width, height) => {
                if let Some(rect) = self.slot_rects.get_mut(slot.max(0) as usize) {
                    *rect = Some((x, y, width, height));
                }
            }
            AiMsg::SlotDropMedia(slot, payload) => {
                // A bin card, by the id its payload names. Only a
                // picture fills a slot; anything else is said plainly.
                let id = payload.strip_prefix("media:").unwrap_or_default();
                let found = doc_view::bin(studio.doc())
                    .find(|(held, _)| held.to_string() == id)
                    .map(|(_, item)| {
                        (
                            item.kind.clone(),
                            item.name.clone(),
                            item.path.clone(),
                            item.size,
                        )
                    });
                match found {
                    Some((MediaKind::Image, name, path, size)) => {
                        self.frame_ratio = None;
                        if let Some(held) = self.slot_mut(slot) {
                            *held = Some(AiSource {
                                path: PathBuf::from(path),
                                name,
                                size: size.map(|size| (size.width.get(), size.height.get())),
                                from_video: false,
                            });
                        }
                        self.message.clear();
                    }
                    Some(_) => {
                        self.message = t("ai.slotNeedsPicture");
                        self.message_error = true;
                    }
                    None => {
                        self.message = t("ai.clipGone");
                        self.message_error = true;
                    }
                }
            }
            AiMsg::SlotFrame(slot) => self.grab_frame(slot, studio),
            AiMsg::SlotFrameGrabbed(slot, result) => match *result {
                Ok(source) => {
                    // The mode the slot belongs to, so the picture
                    // is not hidden in the other mode's slots.
                    self.video_frames = slot >= 4;
                    // Made from a timeline frame: the clip's shape,
                    // set when the grab was asked for, governs until
                    // a shape button is pressed. Not re-set from the
                    // picture's size here - a shape pressed while the
                    // grab was in flight is his, and stays.
                    if let Some(held) = self.slot_mut(slot) {
                        *held = Some(source);
                    }
                    self.tab = 0;
                    self.message = t("ai.frameReady");
                    self.message_error = false;
                    self.save_prefs(studio);
                }
                Err(error) => {
                    self.message = error;
                    self.message_error = true;
                }
            },
            AiMsg::SlotClear(slot) => {
                self.frame_ratio = None;
                if let Some(held) = self.slot_mut(slot) {
                    *held = None;
                }
            }
            AiMsg::UpscaleFilePicked(path) => {
                self.upscale_source = Some(AiSource {
                    name: path
                        .file_name()
                        .map(|name| name.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                    size: None,
                    from_video: true,
                    path,
                });
                self.upscale_clip = None;
                if self.placement == 3 {
                    self.placement = 0;
                }
                self.message.clear();
            }
            AiMsg::UpscaleBin(index) => {
                let videos = Self::bin_videos(studio);
                if let Some((_, source)) = videos.into_iter().nth(index.max(0) as usize) {
                    self.upscale_source = Some(source);
                    self.upscale_clip = None;
                    if self.placement == 3 {
                        self.placement = 0;
                    }
                }
                self.message.clear();
            }
            AiMsg::Create => self.begin(studio),
            AiMsg::Cancel => {
                self.cancel
                    .store(true, std::sync::atomic::Ordering::Relaxed);
                self.stage = t("ai.stopping");
            }
            AiMsg::Progress(progress) => {
                if self.running {
                    self.progress = self.progress.max(progress.fraction);
                    let words = match progress.stage {
                        Stage::FreeingModel => t("ai.stageFreeingModel"),
                        Stage::ModelKept => t("ai.stageModelKept"),
                        Stage::Uploading => t("ai.stageUploading"),
                        Stage::Loading => t("ai.stageLoading"),
                        Stage::Encoding => t("ai.stageEncoding"),
                        Stage::Sampling => t("ai.stageSampling"),
                        Stage::Decoding => t("ai.stageDecoding"),
                        Stage::Saving => t("ai.stageSaving"),
                    };
                    let elapsed = self
                        .started
                        .map(|at| at.elapsed().as_secs())
                        .unwrap_or_default();
                    self.stage = if elapsed > 0 {
                        format!("{words} · {elapsed}s")
                    } else {
                        words
                    };
                }
            }
            AiMsg::Finished(result) => self.finish(*result, studio),
        }
    }
}
