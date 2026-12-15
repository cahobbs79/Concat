// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Jareer Abdullah

//! AI Create's runs: asking ComfyUI, grabbing the frame the playhead is
//! parked on, and landing what came back - in the bin, inserted at the
//! playhead, on a new track, or swapped into the clip an upscale was
//! asked from. The page's state is the pane's; this is the work.

use std::sync::atomic::Ordering;
use std::time::Instant;

use concat_core::Halt;
use concat_doc::model::{MediaKind, MediaOrigin};
use concat_host::comfy::{self, Client};

use super::*;
use crate::panes::Msg;
use crate::panes::ai_create::{AiCreatePane, AiMsg, AiPending, AiSource};

/// The shape a timeline frame lends the video, and the part of the
/// composite that is that clip's picture: the clip's own ratio, not
/// the project's - a 9:16 clip in a 16:9 project makes a 9:16 video.
/// The selected clip wins when it is under the playhead; else the
/// topmost footage there, else the topmost still. `None` when no
/// picture clip with a known size is under the playhead, and the
/// project's shape governs as before. The crop is the clip's drawn
/// rectangle - contain-fitted, scaled, offset - so the grabbed
/// picture is the clip's frame, not the pillarboxed composite; a
/// turned or animated clip keeps the whole composite and lends its
/// ratio alone.
fn frame_shape(
    clips: &[concat_export::ExportClip],
    at: f64,
    frame: (u32, u32),
    preferred: Option<(&str, f64)>,
) -> Option<((u32, u32), Option<(u32, u32, u32, u32)>)> {
    let picture = |clip: &concat_export::ExportClip| {
        matches!(
            clip.kind,
            concat_export::ClipKind::Video | concat_export::ClipKind::Image
        ) && !clip.hidden
            && clip.duration > 0.0
            && clip.start <= at
            && at < clip.start + clip.duration
            && clip.media_width.is_some_and(|w| w > 0)
            && clip.media_height.is_some_and(|h| h > 0)
    };
    let clip = preferred
        .and_then(|(path, start)| {
            clips.iter().find(|clip| {
                picture(clip) && clip.path == path && (clip.start - start).abs() < 1e-6
            })
        })
        .or_else(|| {
            clips
                .iter()
                .filter(|clip| picture(clip))
                .max_by_key(|clip| {
                    (
                        matches!(clip.kind, concat_export::ClipKind::Video),
                        clip.track,
                    )
                })
        })?;
    let (media_w, media_h) = (f64::from(clip.media_width?), f64::from(clip.media_height?));
    // What is left after the clip's own crop is what gets fitted,
    // the same reading the frame plan makes.
    let (kept_w, kept_h) = match clip.crop {
        Some([left, top, right, bottom]) => (
            (media_w * (1.0 - left - right).max(0.1)).max(2.0),
            (media_h * (1.0 - top - bottom).max(0.1)).max(2.0),
        ),
        None => (media_w, media_h),
    };
    let stretch = |value: f64| {
        if value.is_finite() && value > 0.0 {
            value
        } else {
            1.0
        }
    };
    let ratio = (
        (kept_w * stretch(clip.stretch_x)).round().max(1.0) as u32,
        (kept_h * stretch(clip.stretch_y)).round().max(1.0) as u32,
    );
    let plain = clip.rotation.abs() < 0.01
        && clip.animation.is_empty()
        && clip.scale.is_finite()
        && clip.scale > 0.0
        && (clip.overscan - 1.0).abs() < 0.001;
    if !plain {
        return Some((ratio, None));
    }
    let (frame_w, frame_h) = (f64::from(frame.0), f64::from(frame.1));
    let fit = (frame_w / kept_w).min(frame_h / kept_h);
    let drawn_w = kept_w * fit * clip.scale * stretch(clip.stretch_x);
    let drawn_h = kept_h * fit * clip.scale * stretch(clip.stretch_y);
    let left = frame_w / 2.0 + clip.offset_x * frame_w - drawn_w / 2.0;
    let top = frame_h / 2.0 + clip.offset_y * frame_h - drawn_h / 2.0;
    // Only a rectangle the frame holds whole is cropped to; a clip
    // spilling past the edges already fills the composite.
    if left < -2.0
        || top < -2.0
        || left + drawn_w > frame_w + 2.0
        || top + drawn_h > frame_h + 2.0
        || drawn_w < 16.0
        || drawn_h < 16.0
    {
        return Some((ratio, None));
    }
    let x = left.round().clamp(0.0, frame_w - 1.0) as u32;
    let y = top.round().clamp(0.0, frame_h - 1.0) as u32;
    let w = (drawn_w.round() as u32).min(frame.0 - x);
    let h = (drawn_h.round() as u32).min(frame.1 - y);
    if w >= frame.0 - 2 && h >= frame.1 - 2 {
        // The clip already is the frame; nothing to cut away.
        return Some((ratio, None));
    }
    Some((ratio, Some((x, y, w, h))))
}

impl AiCreatePane {
    /// The model, LoRA and checkpoint lists, asked of ComfyUI on a
    /// worker.
    pub fn ask_lists(&mut self) {
        let address = self.address.clone();
        spawn(
            move || Client::new(&address).lists(),
            |studio, _, _, (models, loras, checkpoints)| {
                studio.handle(Msg::AiCreate(AiMsg::Lists(models, loras, checkpoints)));
            },
        );
    }

    /// One prompt box's words, enhanced by the local model server on
    /// a worker. The box keeps its words until the answer lands; a
    /// failure changes nothing.
    pub fn enhance(&mut self, box_: i32) {
        if self.enhancing.is_some() {
            self.message = t("ai.enhanceBusy");
            self.message_error = true;
            return;
        }
        let prompt = self.prompt_of(box_).to_owned();
        if prompt.trim().is_empty() {
            self.message = t("ai.writePromptFirst");
            self.message_error = true;
            return;
        }
        let kind = match box_ {
            1 => concat_host::prompt_enhance::Kind::Image,
            2 => concat_host::prompt_enhance::Kind::Music,
            3 => concat_host::prompt_enhance::Kind::Lyrics,
            _ => concat_host::prompt_enhance::Kind::Video,
        };
        let seconds = comfy::DURATIONS[self.video_seconds.min(5)];
        self.start_enhance(box_, kind, prompt, seconds, t("ai.enhancing"));
    }

    /// Whole lyrics written by the enhancer from the style picked,
    /// the song description, and whatever the lyrics box holds -
    /// an artist named there is who to write like. Lands in the
    /// lyrics box like an enhance, Undo and Cancel the same.
    pub fn write_lyrics(&mut self) {
        if self.enhancing.is_some() {
            self.message = t("ai.enhanceBusy");
            self.message_error = true;
            return;
        }
        let brief = concat_host::prompt_enhance::lyrics_brief(
            &self.music_style,
            &self.music_description,
            &self.music_lyrics,
        );
        let seconds = comfy::MUSIC_DURATIONS[self.music_seconds.min(6)];
        self.start_enhance(
            3,
            concat_host::prompt_enhance::Kind::LyricsWrite,
            brief,
            seconds,
            t("ai.writingLyrics"),
        );
    }

    /// One enhance - or the lyrics writing, which rides the same
    /// road - on a worker: ComfyUI frees the card if it is tight,
    /// the model wakes, the answer lands in the box.
    fn start_enhance(
        &mut self,
        box_: i32,
        kind: concat_host::prompt_enhance::Kind,
        prompt: String,
        seconds: u32,
        message: String,
    ) {
        let context = concat_host::prompt_enhance::Context {
            seconds,
            frames: self.video_frames,
            references: self.references.iter().flatten().count(),
            has_first: self.first_frame.is_some(),
            has_last: self.last_frame.is_some(),
        };
        let detail = concat_host::prompt_enhance::Detail::of(self.enhance_detail);
        // The pictures Enhance is to look at, in slot order, where
        // the switch is on: the references as Picture 1.. in the
        // order they are used, or the guiding frames by name.
        let mut slot_pictures: Vec<(String, std::path::PathBuf)> = Vec::new();
        if self.enhance_look && box_ == 0 {
            if self.video_frames {
                if let Some(slot) = &self.first_frame {
                    slot_pictures.push(("First frame".to_owned(), slot.path.clone()));
                }
                if let Some(slot) = &self.last_frame {
                    slot_pictures.push(("Last frame".to_owned(), slot.path.clone()));
                }
            } else {
                for slot in self.references.iter().flatten() {
                    slot_pictures.push((
                        format!("Picture {}", slot_pictures.len() + 1),
                        slot.path.clone(),
                    ));
                }
            }
        }
        let address = self.enhance_address.clone();
        let model = self.enhance_model.clone();
        // The section's own instruction set, when one is picked;
        // Default is the built-in recipe, passed as nothing.
        let instructions = self.instruction_words(box_.clamp(0, 3) as usize);
        let comfy_address = self.address.clone();
        self.enhancing = Some(box_);
        self.enhance_stopping = false;
        self.enhance_seq += 1;
        let seq = self.enhance_seq;
        self.enhance_cancel.store(false, Ordering::Relaxed);
        let cancel = std::sync::Arc::clone(&self.enhance_cancel);
        self.message = message;
        self.message_error = false;
        spawn(
            move || {
                // One tenant on the card: if ComfyUI is idle and
                // holding most of it, it unloads before the model
                // loads. A running job is never interrupted.
                Client::new(&comfy_address).free_for_enhance(&|| {
                    on_ui(move |studio, _, _| {
                        studio.handle(Msg::AiCreate(AiMsg::EnhanceNote(seq, t("ai.freeingComfy"))));
                    });
                });
                if cancel.load(Ordering::Relaxed) {
                    return Err(concat_host::prompt_enhance::CANCELLED.to_owned());
                }
                // Downscaled the way the platform page does -
                // 1024 on the long side, JPEG - so a frame grab
                // does not ride at full size. A picture that will
                // not read is left out rather than failing the
                // enhance.
                let pictures: Vec<concat_host::prompt_enhance::Picture> = slot_pictures
                    .iter()
                    .filter_map(|(label, path)| {
                        let image = image::open(path).ok()?;
                        let image = image.thumbnail(1024, 1024).to_rgb8();
                        let mut jpeg = std::io::Cursor::new(Vec::new());
                        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 85)
                            .encode_image(&image)
                            .ok()?;
                        Some(concat_host::prompt_enhance::Picture {
                            label: label.clone(),
                            data: concat_host::prompt_enhance::base64(jpeg.get_ref()),
                        })
                    })
                    .collect();
                concat_host::prompt_enhance::Client::new(&address, &model).enhance_cancellable(
                    kind,
                    detail,
                    &context,
                    &prompt,
                    &pictures,
                    instructions.as_deref(),
                    &cancel,
                    &|note| {
                        let words = match note {
                            concat_host::prompt_enhance::Note::LoadingModel => {
                                t("ai.loadingEnhancerModel")
                            }
                            concat_host::prompt_enhance::Note::WordsOnly => {
                                t("ai.enhanceWordsOnly")
                            }
                        };
                        on_ui(move |studio, _, _| {
                            studio.handle(Msg::AiCreate(AiMsg::EnhanceNote(seq, words)));
                        });
                    },
                )
            },
            move |studio, _, _, result| {
                studio.handle(Msg::AiCreate(AiMsg::EnhanceDone(
                    seq,
                    box_,
                    Box::new(result),
                )));
            },
        );
    }

    /// Whether the enhancer's model server answers at the address
    /// typed.
    pub fn test_enhancer(&mut self) {
        if self.enhance_testing {
            return;
        }
        self.enhance_testing = true;
        self.enhance_connection = t("ai.testingWords");
        let address = self.enhance_address.clone();
        let model = self.enhance_model.clone();
        spawn(
            move || concat_host::prompt_enhance::Client::new(&address, &model).test(),
            |studio, _, _, result| {
                studio.handle(Msg::AiCreate(AiMsg::EnhanceTested(Box::new(result))));
            },
        );
    }

    /// Pick a model file from this machine's desktop: the app
    /// server opens its native picker here and registers the
    /// .gguf picked, vision file looked for beside it.
    pub fn pick_enhance_model(&mut self) {
        if self.enhance_picking {
            return;
        }
        self.enhance_picking = true;
        self.enhance_connection = t("ai.pickingModel");
        let address = self.enhance_address.clone();
        let model = self.enhance_model.clone();
        spawn(
            move || concat_host::prompt_enhance::Client::new(&address, &model).pick_model_file(),
            |studio, _, _, result| {
                studio.handle(Msg::AiCreate(AiMsg::EnhancePicked(Box::new(result))));
            },
        );
    }

    /// Take the hand-picked model off the server's list.
    pub fn remove_enhance_model(&mut self) {
        let address = self.enhance_address.clone();
        let model = self.enhance_model.clone();
        spawn(
            move || {
                concat_host::prompt_enhance::Client::new(&address, &model).remove_model_file(&model)
            },
            |studio, _, _, result| {
                studio.handle(Msg::AiCreate(AiMsg::EnhanceRemoved(Box::new(result))));
            },
        );
    }

    /// The models the enhancer server lists, for its picker.
    pub fn ask_enhance_models(&mut self) {
        let address = self.enhance_address.clone();
        let model = self.enhance_model.clone();
        spawn(
            move || {
                concat_host::prompt_enhance::Client::new(&address, &model)
                    .models()
                    .unwrap_or_default()
            },
            |studio, _, _, (models, from_app)| {
                studio.handle(Msg::AiCreate(AiMsg::EnhanceModels(models, from_app)));
            },
        );
    }

    /// Whether ComfyUI answers at the address typed.
    pub fn test_connection(&mut self) {
        if self.testing {
            return;
        }
        self.testing = true;
        self.connection = t("ai.testingWords");
        let address = self.address.clone();
        spawn(
            move || Client::new(&address).test(),
            |studio, _, _, result| {
                studio.handle(Msg::AiCreate(AiMsg::Tested(Box::new(result))));
            },
        );
    }

    /// The frame the playhead is parked on, whole - every track, as the
    /// monitor shows it - written into the project's ai/frames folder
    /// and put in `slot`. The same composite Save Frame As writes.
    pub fn grab_frame(&mut self, slot: i32, studio: &mut Studio) {
        if studio.playing {
            studio.pause();
        }
        let Some((clips, settings)) = studio.preview_clips() else {
            self.message = t("ai.openProjectFirst");
            self.message_error = true;
            return;
        };
        let Some(project_dir) = studio
            .session
            .as_ref()
            .map(|session| std::path::PathBuf::from(session.path()))
        else {
            self.message = t("ai.openProjectFirst");
            self.message_error = true;
            return;
        };
        let (width, height) = studio.output_size();
        // From this frame, the clip's own shape governs the video -
        // a 9:16 clip in a 16:9 project makes a 9:16 video - until a
        // shape button is actually pressed. The project's shape is
        // the fallback when no clip's size is known. The composite
        // is cropped to the clip's drawn rectangle, so the picture
        // in the slot is the clip's frame, not the pillarbox.
        let preferred = studio
            .sole_selection()
            .and_then(|id| studio.clip(&id).cloned())
            .and_then(|item| {
                let start = doc_view::start_s(&item);
                doc_view::media_of(studio.doc(), &item).map(|media| (media.path.clone(), start))
            });
        let shape = frame_shape(
            &clips,
            f64::from(studio.playhead),
            (width, height),
            preferred
                .as_ref()
                .map(|(path, start)| (path.as_str(), *start)),
        );
        self.frame_ratio = Some(shape.map_or((width, height), |(ratio, _)| ratio));
        let crop = shape.and_then(|(_, crop)| crop);
        let frame = doc_view::sequence(studio.doc()).map(|sequence| sequence.frame.clone());
        let (color_space, canvas) =
            frame.map_or((concat_export::ColorSpace::Sdr, [0, 0, 0, 255]), |f| {
                (
                    concat_export::ColorSpace::of(&f.color),
                    [f.canvas.r, f.canvas.g, f.canvas.b, f.canvas.a],
                )
            });
        let spec = concat_host::preview::FrameSpec {
            time: f64::from(studio.playhead),
            width,
            height,
            moving: false,
            proxy: false,
            color_space,
            canvas,
            nearest: false,
        };
        let monitor = studio.host.monitor.clone();
        let at = studio.playhead;
        self.message = t("ai.grabbingFrame");
        self.message_error = false;
        spawn_in_project(
            move || -> Result<AiSource, String> {
                let pixels = monitor
                    .frame(clips, &settings, spec)
                    .map_err(|error| format!("{}: {error}", t("ai.frameFailed")))?;
                let mut image = image::RgbaImage::from_raw(width, height, pixels)
                    .ok_or_else(|| t("ai.frameFailed"))?;
                let image = match crop {
                    Some((x, y, w, h)) => {
                        image::imageops::crop(&mut image, x, y, w, h).to_image()
                    }
                    None => image,
                };
                let (width, height) = (image.width(), image.height());
                let folder = project_dir.join("ai").join("frames");
                std::fs::create_dir_all(&folder)
                    .map_err(|error| format!("{}: {error}", t("ai.frameFailed")))?;
                // A fresh name each grab, so an earlier frame a slot
                // still holds is never written over.
                let stamp = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|since| since.as_millis())
                    .unwrap_or(0);
                let name = format!("frame-{at:.2}s-{stamp}.png");
                let path = folder.join(&name);
                image
                    .save(&path)
                    .map_err(|error| format!("{}: {error}", t("ai.frameFailed")))?;
                Ok(AiSource {
                    path,
                    name,
                    size: Some((width, height)),
                    from_video: true,
                })
            },
            move |studio, _, _, result| {
                studio.handle(Msg::AiCreate(AiMsg::SlotFrameGrabbed(
                    slot,
                    Box::new(result),
                )));
            },
        );
    }

    /// One run, whole: validated, remembered, and handed to a worker.
    /// Where the file lands is settled now, not when it comes back.
    pub fn begin(&mut self, studio: &mut Studio) {
        if self.running {
            self.message = t("ai.alreadyWorking");
            self.message_error = true;
            return;
        }
        let Some(project_dir) = studio
            .session
            .as_ref()
            .map(|session| std::path::PathBuf::from(session.path()))
        else {
            self.message = t("ai.openProjectFirst");
            self.message_error = true;
            return;
        };
        let tab = self.tab;
        let placement = if tab == 3 && self.placement == 3 && self.upscale_clip.is_some() {
            3
        } else {
            self.placement.min(2)
        };
        // The lane an insert goes on: the selected clip's, else the
        // topmost lane with a picture under the playhead, else the top
        // lane there is.
        let playhead = f64::from(studio.playhead);
        let lane = studio
            .sole_selection()
            .and_then(|id| studio.clip(&id).map(|clip| clip.lane))
            .or_else(|| {
                doc_view::items(studio.doc())
                    .into_iter()
                    .filter(|(_, item)| {
                        doc_view::start_s(item) <= playhead
                            && playhead < doc_view::end_s(item)
                            && studio.kind(item).is_visual()
                    })
                    .last()
                    .map(|(_, item)| item.lane)
            })
            .or_else(|| doc_view::lanes(studio.doc()).last().copied());
        if placement == 1 {
            let Some(lane) = lane else {
                self.message = t("ai.noTrack");
                self.message_error = true;
                return;
            };
            if studio.lane_locked(lane) {
                self.message = t("ai.trackLocked");
                self.message_error = true;
                return;
            }
        }
        if placement == 3
            && self
                .upscale_clip
                .as_deref()
                .and_then(|id| studio.clip(id))
                .is_none()
        {
            self.message = t("ai.clipGone");
            self.message_error = true;
            return;
        }

        let folder = project_dir.join("ai");
        let address = self.address.clone();
        let (prompt, source_name, sidecar, video, image, music) = match tab {
            0 => {
                if self.video_prompt.trim().is_empty() {
                    self.message = t("ai.writePromptFirst");
                    self.message_error = true;
                    return;
                }
                if self.video_model.trim().is_empty() {
                    self.message = t("ai.pickModelFirst");
                    self.message_error = true;
                    return;
                }
                let request = self.video_request();
                let sidecar = serde_json::json!({
                    "kind": "video",
                    "prompt": request.prompt,
                    "model": request.model,
                    "loras": request.loras.iter().map(|lora| serde_json::json!({
                        "name": lora.name, "strength": lora.strength, "on": lora.on,
                    })).collect::<Vec<_>>(),
                    "frames": self.video_frames,
                    "ratio": self.video_ratio,
                    "megapixels": request.megapixels,
                    "seconds": request.seconds,
                    "steps": request.steps,
                    "seed": request.seed,
                })
                .to_string();
                (
                    request.prompt.clone(),
                    None,
                    sidecar,
                    Some(request),
                    None,
                    None,
                )
            }
            1 => {
                if self.image_prompt.trim().is_empty() {
                    self.message = t("ai.writePromptFirst");
                    self.message_error = true;
                    return;
                }
                if self.image_model.trim().is_empty() {
                    self.message = t("ai.pickModelFirst");
                    self.message_error = true;
                    return;
                }
                let request = self.image_request();
                let sidecar = serde_json::json!({
                    "kind": "image",
                    "prompt": request.prompt,
                    "model": request.model,
                    "loras": request.loras.iter().map(|lora| serde_json::json!({
                        "name": lora.name, "strength": lora.strength, "on": lora.on,
                    })).collect::<Vec<_>>(),
                    "ratio": self.image_ratio,
                    "megapixels": request.megapixels,
                    "seed": request.seed,
                })
                .to_string();
                (
                    request.prompt.clone(),
                    None,
                    sidecar,
                    None,
                    Some(request),
                    None,
                )
            }
            2 => {
                if self.music_description.trim().is_empty() {
                    self.message = t("ai.describeSongFirst");
                    self.message_error = true;
                    return;
                }
                if self.music_model.trim().is_empty() {
                    self.message = t("ai.pickModelFirst");
                    self.message_error = true;
                    return;
                }
                if self.music_description.chars().count() + self.music_lyrics.chars().count()
                    > comfy::MUSIC_CHAR_LIMIT
                {
                    self.message = t("ai.musicTooLong");
                    self.message_error = true;
                    return;
                }
                let request = self.music_request();
                let sidecar = serde_json::json!({
                    "kind": "music",
                    "prompt": request.description,
                    "lyrics": request.lyrics,
                    "model": request.model,
                    "seconds": request.seconds,
                    "style": self.music_style,
                    "seed": request.seed,
                })
                .to_string();
                (
                    request.description.clone(),
                    None,
                    sidecar,
                    None,
                    None,
                    Some(request),
                )
            }
            _ => {
                let Some(source) = self.upscale_source.clone() else {
                    self.message = t("ai.pickVideoFirst");
                    self.message_error = true;
                    return;
                };
                let sidecar = serde_json::json!({
                    "kind": "upscale",
                    "source": source.name,
                    "megapixels": self.upscale_mp,
                })
                .to_string();
                (
                    String::new(),
                    Some(source.name.clone()),
                    sidecar,
                    None,
                    None,
                    None,
                )
            }
        };

        self.save_prefs(studio);
        self.pending = Some(AiPending {
            tab,
            placement,
            playhead,
            lane,
            clip: self.upscale_clip.clone(),
            prompt,
            sidecar,
            source_name,
        });
        self.cancel.store(false, Ordering::Relaxed);
        let cancel = std::sync::Arc::clone(&self.cancel);
        self.running = true;
        self.progress = 0.0;
        self.stage = t("ai.stageLoading");
        self.message.clear();
        self.message_error = false;
        self.started = Some(Instant::now());

        let upscale = (tab == 3).then(|| comfy::UpscaleRequest {
            source: self
                .upscale_source
                .as_ref()
                .map(|source| source.path.clone())
                .unwrap_or_default(),
            source_size: self.upscale_source.as_ref().and_then(|source| source.size),
            megapixels: self.upscale_mp,
        });
        let enhance_address = self.enhance_address.clone();
        let enhance_model = self.enhance_model.clone();
        let epoch = crate::host::project_epoch();
        spawn_long_in_project(
            move || {
                let client = Client::new(&address);
                let mut report = |progress: comfy::Progress| {
                    on_ui_in_project(epoch, move |studio, _, _| {
                        studio.handle(Msg::AiCreate(AiMsg::Progress(progress)));
                    });
                };
                // One tenant on the card: the enhancer's model
                // unloads before the generation queues. Best
                // effort - a server that will not unload is said
                // plainly and the run goes ahead anyway.
                if !enhance_address.trim().is_empty() {
                    report(comfy::Progress {
                        stage: comfy::Stage::FreeingModel,
                        fraction: 0.0,
                    });
                    let outcome =
                        concat_host::prompt_enhance::Client::new(&enhance_address, &enhance_model)
                            .unload();
                    if outcome == concat_host::prompt_enhance::Unload::Unsupported {
                        report(comfy::Progress {
                            stage: comfy::Stage::ModelKept,
                            fraction: 0.0,
                        });
                    }
                }
                let made = if let Some(request) = &video {
                    client.make_video(request, &folder, &cancel, &mut report)
                } else if let Some(request) = &image {
                    client.make_image(request, &folder, &cancel, &mut report)
                } else if let Some(request) = &music {
                    client.make_music(request, &folder, &cancel, &mut report)
                } else if let Some(request) = &upscale {
                    client.upscale_video(request, &folder, &cancel, &mut report)
                } else {
                    Err(Halt::Failed("nothing was asked for".into()))
                };
                made.map(|files| {
                    files
                        .into_iter()
                        .map(|file| {
                            let summary = concat_host::media::probe(&file.path.to_string_lossy());
                            (file, summary)
                        })
                        .collect::<Vec<_>>()
                })
            },
            |studio, _, _, result| {
                studio.handle(Msg::AiCreate(AiMsg::Finished(Box::new(result))));
            },
        );
    }

    /// A run is done: the files land in the bin under Generated › AI,
    /// with the ask kept beside each, and where the run said they
    /// should go on the timeline.
    pub fn finish(
        &mut self,
        result: Result<
            Vec<(
                comfy::Made,
                Result<concat_host::media::MediaSummary, String>,
            )>,
            Halt,
        >,
        studio: &mut Studio,
    ) {
        self.running = false;
        self.started = None;
        let pending = self.pending.take();
        let files = match result {
            Ok(files) => files,
            Err(Halt::Cancelled) => {
                self.message = t("ai.stopped");
                self.message_error = false;
                self.stage.clear();
                self.progress = 0.0;
                return;
            }
            Err(Halt::Failed(error)) => {
                self.message = error.clone();
                self.message_error = true;
                self.stage.clear();
                self.progress = 0.0;
                if !self.page_open {
                    studio.notify(&error, true);
                }
                return;
            }
        };
        let Some(pending) = pending else {
            return;
        };
        self.progress = 1.0;
        self.stage.clear();

        let mut landed: Vec<MediaId> = Vec::new();
        for (made, summary) in &files {
            // The ask, beside the file, so its prompt can be used again
            // from the bin card's menu.
            let sidecar = made.path.with_extension(format!(
                "{}.json",
                made.path
                    .extension()
                    .map(|ext| ext.to_string_lossy().into_owned())
                    .unwrap_or_default()
            ));
            if let Err(error) = std::fs::write(&sidecar, &pending.sidecar) {
                log::warn!(
                    "ai: the sidecar {} was not written: {error}",
                    sidecar.display()
                );
            }
            let summary = match summary {
                Ok(summary) => summary,
                Err(error) => {
                    self.message = tf("ai.madeButUnread", &[&made.filename, error]);
                    self.message_error = true;
                    continue;
                }
            };
            let mut media = summary.to_new_media();
            media.origin = Some(MediaOrigin::Ai);
            if pending.tab == 3
                && let Some(source) = &pending.source_name
            {
                media.name = format!("{source} (upscaled)");
            }
            let path = media.path.clone();
            if pending.placement == 3 {
                // Swapped into the clip it was asked from, whole-file
                // for whole-file, so its trims and effects stand.
                let Some(item) = pending
                    .clip
                    .as_deref()
                    .and_then(|id| doc_view::parse::<ItemId>(id))
                else {
                    self.message = t("ai.clipGone");
                    self.message_error = true;
                    continue;
                };
                studio.apply(Command::ReplaceClipMedia {
                    item,
                    file: media,
                    enhanced: false,
                    copy_start: doc_view::dur(0.0),
                    source_start: None,
                });
                if let Some(id) = studio.media_at_path(&path) {
                    landed.push(id);
                }
            } else {
                let created = studio
                    .apply(Command::AddMedia { media })
                    .and_then(|id| id.typed::<MediaId>())
                    .or_else(|| studio.media_at_path(&path));
                if let Some(id) = created {
                    landed.push(id);
                }
            }
        }
        if landed.is_empty() {
            if self.message.is_empty() {
                self.message = t("ai.nothingLanded");
                self.message_error = true;
            }
            return;
        }

        // Onto the timeline where the run said, first file only: a run
        // makes one file, and a second would be a surprise.
        let first = landed[0];
        match pending.placement {
            1 => {
                if let Some(lane) = pending.lane {
                    // Split whatever the playhead cuts on that lane, so
                    // the insert pushes the tail right whole.
                    let at = doc_view::tick(pending.playhead);
                    let straddling: Vec<ItemId> = doc_view::on_lane(studio.doc(), lane)
                        .filter(|(_, item)| {
                            doc_view::start_s(item) < pending.playhead
                                && pending.playhead < doc_view::end_s(item)
                        })
                        .map(|(id, _)| id)
                        .collect();
                    if !straddling.is_empty() {
                        studio.apply(Command::SplitClips {
                            items: straddling,
                            at,
                        });
                    }
                    let created = studio.apply(Command::AddClip {
                        media: first,
                        lane,
                        start: at,
                        ripple: true,
                    });
                    if let Some(id) = created.and_then(|id| id.typed::<ItemId>()) {
                        studio.selection = vec![id.to_string()];
                    }
                }
            }
            2 => {
                let lane = studio
                    .apply(Command::AddTrack { bottom: false })
                    .and_then(|id| id.typed::<LaneId>())
                    .or_else(|| doc_view::lanes(studio.doc()).last().copied());
                if let Some(lane) = lane {
                    let created = studio.apply(Command::AddClip {
                        media: first,
                        lane,
                        start: doc_view::tick(pending.playhead),
                        ripple: false,
                    });
                    if let Some(id) = created.and_then(|id| id.typed::<ItemId>()) {
                        studio.selection = vec![id.to_string()];
                    }
                }
            }
            _ => {}
        }

        studio.media.filter = MediaFilter::Ai;
        studio.media.selected.clear();
        for id in &landed {
            studio.media.selected.insert(id.to_string());
        }
        if pending.placement == 0 {
            studio.media_jump += 1;
        }
        studio.request_preview();
        let words = match pending.placement {
            1 => t("ai.doneInserted"),
            2 => t("ai.doneNewTrack"),
            3 => t("ai.doneSwapped"),
            _ => t("ai.doneInBin"),
        };
        self.message = words.clone();
        self.message_error = false;
        studio.notify(&words, false);
    }
}

impl Studio {
    /// The AI Create page, turned to in the Library, on `tab`.
    pub fn open_ai(&mut self, tab: usize) {
        self.ai.tab = tab.min(3);
        self.ai_jump += 1;
        if !self.ai.lists_asked {
            self.ai.lists_asked = true;
            let mut pane = std::mem::take(&mut self.ai);
            pane.ask_lists();
            self.ai = pane;
        }
    }

    /// A clip's frame into a slot, and the Video tab ready for words.
    /// Slot 4 is the first frame - "create a video from this frame" -
    /// 0 a reference, 5 the last frame.
    pub fn ai_frame_from_clip(&mut self, slot: i32) {
        self.open_ai(0);
        self.handle(Msg::AiCreate(AiMsg::SlotFrame(slot)));
    }

    /// A timeline clip's file as the upscale source, keeping the clip
    /// so the result may swap into it.
    pub fn ai_upscale_clip(&mut self, id: &str) {
        let Some(clip) = self.clip(id).cloned() else {
            return;
        };
        let Some(media) = doc_view::media_of(self.doc(), &clip).cloned() else {
            self.notify(&t("ai.clipHasNoFile"), true);
            return;
        };
        if media.kind != MediaKind::Video {
            self.notify(&t("ai.onlyVideoUpscales"), true);
            return;
        }
        self.ai.upscale_source = Some(AiSource {
            path: std::path::PathBuf::from(&media.path),
            name: media.name.clone(),
            size: media.size.map(|size| (size.width.get(), size.height.get())),
            from_video: true,
        });
        self.ai.upscale_clip = Some(id.to_owned());
        self.ai.placement = 3;
        self.open_ai(3);
    }

    /// A bin video as the upscale source.
    pub fn ai_upscale_media(&mut self, id: &str) {
        let Some(media) = doc_view::parse::<MediaId>(id)
            .and_then(|id| doc_view::media(self.doc(), id))
            .cloned()
        else {
            return;
        };
        if media.kind != MediaKind::Video {
            self.notify(&t("ai.onlyVideoUpscales"), true);
            return;
        }
        self.ai.upscale_source = Some(AiSource {
            path: std::path::PathBuf::from(&media.path),
            name: media.name.clone(),
            size: media.size.map(|size| (size.width.get(), size.height.get())),
            from_video: true,
        });
        self.ai.upscale_clip = None;
        if self.ai.placement == 3 {
            self.ai.placement = 0;
        }
        self.open_ai(3);
    }

    /// A bin picture into a slot.
    pub fn ai_use_media(&mut self, slot: i32, id: &str) {
        let Some(media) = doc_view::parse::<MediaId>(id)
            .and_then(|id| doc_view::media(self.doc(), id))
            .cloned()
        else {
            return;
        };
        if media.kind != MediaKind::Image {
            self.notify(&t("ai.onlyPictureSlots"), true);
            return;
        }
        self.ai.frame_ratio = None;
        if slot >= 4 {
            self.ai.video_frames = true;
        } else {
            self.ai.video_frames = false;
        }
        if let Some(held) = self.ai.slot_mut(slot) {
            *held = Some(AiSource {
                path: std::path::PathBuf::from(&media.path),
                name: media.name.clone(),
                size: media.size.map(|size| (size.width.get(), size.height.get())),
                from_video: false,
            });
        }
        self.open_ai(0);
    }

    /// A made file's prompt and choices back on the page, from the
    /// sidecar kept beside it.
    pub fn ai_reuse_prompt(&mut self, id: &str) {
        let Some(media) = doc_view::parse::<MediaId>(id)
            .and_then(|id| doc_view::media(self.doc(), id))
            .cloned()
        else {
            return;
        };
        let path = std::path::PathBuf::from(&media.path);
        let sidecar = path.with_extension(format!(
            "{}.json",
            path.extension()
                .map(|ext| ext.to_string_lossy().into_owned())
                .unwrap_or_default()
        ));
        let Ok(text) = std::fs::read_to_string(&sidecar) else {
            self.notify(&t("ai.noPromptKept"), true);
            return;
        };
        let Ok(ask) = serde_json::from_str::<serde_json::Value>(&text) else {
            self.notify(&t("ai.noPromptKept"), true);
            return;
        };
        let loras = |ask: &serde_json::Value| -> Vec<comfy::LoraChoice> {
            ask.get("loras")
                .and_then(|rows| rows.as_array())
                .map(|rows| {
                    rows.iter()
                        .take(4)
                        .map(|row| comfy::LoraChoice {
                            name: row
                                .get("name")
                                .and_then(|name| name.as_str())
                                .unwrap_or_default()
                                .to_owned(),
                            strength: row
                                .get("strength")
                                .and_then(|strength| strength.as_f64())
                                .unwrap_or(1.0),
                            on: row.get("on").and_then(|on| on.as_bool()).unwrap_or(true),
                        })
                        .collect()
                })
                .unwrap_or_default()
        };
        match ask.get("kind").and_then(|kind| kind.as_str()) {
            Some("image") => {
                self.ai.image_prompt = ask
                    .get("prompt")
                    .and_then(|prompt| prompt.as_str())
                    .unwrap_or_default()
                    .to_owned();
                if let Some(model) = ask.get("model").and_then(|model| model.as_str()) {
                    self.ai.image_model = model.to_owned();
                }
                self.ai.image_loras = loras(&ask);
                if let Some(ratio) = ask.get("ratio").and_then(|ratio| ratio.as_u64()) {
                    self.ai.image_ratio = (ratio as usize).min(7);
                }
                if let Some(mp) = ask.get("megapixels").and_then(|mp| mp.as_f64()) {
                    self.ai.image_mp = mp.clamp(0.5, 1.5);
                }
                self.open_ai(1);
            }
            Some("video") => {
                self.ai.video_prompt = ask
                    .get("prompt")
                    .and_then(|prompt| prompt.as_str())
                    .unwrap_or_default()
                    .to_owned();
                if let Some(model) = ask.get("model").and_then(|model| model.as_str()) {
                    self.ai.video_model = model.to_owned();
                }
                self.ai.video_loras = loras(&ask);
                self.ai.frame_ratio = None;
                self.ai.video_frames = ask
                    .get("frames")
                    .and_then(|frames| frames.as_bool())
                    .unwrap_or(false);
                if let Some(ratio) = ask.get("ratio").and_then(|ratio| ratio.as_u64()) {
                    self.ai.video_ratio = (ratio as usize).min(7);
                }
                if let Some(mp) = ask.get("megapixels").and_then(|mp| mp.as_f64()) {
                    self.ai.video_mp = mp.clamp(0.5, 1.0);
                }
                if let Some(seconds) = ask.get("seconds").and_then(|seconds| seconds.as_u64()) {
                    self.ai.video_seconds = comfy::DURATIONS
                        .iter()
                        .position(|held| u64::from(*held) == seconds)
                        .unwrap_or(1);
                }
                if let Some(steps) = ask.get("steps").and_then(|steps| steps.as_u64()) {
                    self.ai.video_steps = usize::from(steps > 2);
                }
                self.open_ai(0);
            }
            Some("music") => {
                self.ai.music_description = ask
                    .get("prompt")
                    .and_then(|prompt| prompt.as_str())
                    .unwrap_or_default()
                    .to_owned();
                self.ai.music_lyrics = ask
                    .get("lyrics")
                    .and_then(|lyrics| lyrics.as_str())
                    .unwrap_or_default()
                    .to_owned();
                if let Some(model) = ask.get("model").and_then(|model| model.as_str()) {
                    self.ai.music_model = model.to_owned();
                }
                if let Some(seconds) = ask.get("seconds").and_then(|seconds| seconds.as_u64()) {
                    self.ai.music_seconds = comfy::MUSIC_DURATIONS
                        .iter()
                        .position(|held| u64::from(*held) == seconds)
                        .unwrap_or(1);
                }
                if let Some(style) = ask.get("style").and_then(|style| style.as_str()) {
                    self.ai.music_style = style.to_owned();
                }
                self.open_ai(2);
            }
            _ => {
                self.notify(&t("ai.noPromptKept"), true);
                return;
            }
        }
        let pane = std::mem::take(&mut self.ai);
        pane.save_prefs(self);
        self.ai = pane;
        self.notify(&t("ai.promptBack"), false);
    }
}

/// A dropped picture as a slot holds it.
fn dropped_source(path: std::path::PathBuf) -> AiSource {
    AiSource {
        name: path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default(),
        size: image::image_dimensions(&path).ok(),
        from_video: false,
        path,
    }
}

impl Studio {
    /// A drag from outside the window: over a picture slot it lights
    /// the slot, dropped on one it fills it, and dropped anywhere
    /// else it is the import it always was - with a picture out of a
    /// browser downloaded first, since that arrives as a link or as
    /// bytes, never as a file. Whether the window needs a redraw.
    pub fn external_drop(&mut self, event: crate::platform::ExternalDrop) -> bool {
        use crate::platform::ExternalDrop;
        match event {
            ExternalDrop::Hover(at) => self.ai.set_drop_hover(Some(at)),
            ExternalDrop::Leave => self.ai.set_drop_hover(None),
            ExternalDrop::Drop {
                at,
                files,
                text,
                html,
                virtual_files,
            } => {
                self.ai.drop_slot = -1;
                let urls = concat_host::web_image::urls_from_drop(text.as_deref(), html.as_deref());
                if let Some(slot) = at.and_then(|at| self.ai.slot_at(at)) {
                    self.fill_slot_from_drop(slot, files, urls, virtual_files);
                } else if !files.is_empty() {
                    // The import a folder drop always was.
                    let to_library = self.sounds.shown
                        && files.iter().all(|path| concat_host::sounds::is_sound(path));
                    if self.on_start {
                        self.handle(Msg::Start(crate::panes::start::StartMsg::Dropped(files)));
                    } else if to_library {
                        self.handle(Msg::Sounds(crate::panes::sounds::SoundsMsg::Import(files)));
                    } else {
                        self.handle(Msg::Media(crate::panes::media_bin::MediaMsg::Import(files)));
                    }
                } else if !urls.is_empty() || !virtual_files.is_empty() {
                    self.web_pictures_to_bin(urls, virtual_files);
                } else if text.is_some() || html.is_some() {
                    self.notify(&t("ai.webDropNoPicture"), true);
                }
                true
            }
        }
    }

    /// Where a downloaded picture is kept: with the project, so the
    /// bin's file is still there when the project reopens, or with
    /// the app's own data on the launch screen, where the drop is
    /// about to start a project around it.
    fn web_picture_folder(&self) -> std::path::PathBuf {
        match &self.session {
            Some(session) => std::path::PathBuf::from(session.path()).join("web-images"),
            None => self.host.dirs.data.join("web-images"),
        }
    }

    /// A drop on a picture slot: folder pictures fill it at once,
    /// several fill the slots after it in order, and a web picture
    /// is downloaded into the slots left over.
    fn fill_slot_from_drop(
        &mut self,
        slot: i32,
        files: Vec<std::path::PathBuf>,
        urls: Vec<String>,
        virtual_files: Vec<(String, Vec<u8>)>,
    ) {
        // The slots this drop may fill, from the one aimed at on.
        let targets: Vec<i32> = if slot >= 4 {
            (slot..=5).collect()
        } else {
            (slot..=3).collect()
        };
        let mut targets = targets.into_iter();
        let pictures: Vec<_> = files
            .iter()
            .filter(|path| concat_host::web_image::is_image_path(path))
            .cloned()
            .collect();
        if !files.is_empty() && pictures.is_empty() && urls.is_empty() && virtual_files.is_empty() {
            self.ai.message = t("ai.slotNeedsPicture");
            self.ai.message_error = true;
            return;
        }
        let mut filled = 0;
        for path in pictures {
            let Some(target) = targets.next() else { break };
            if let Some(held) = self.ai.slot_mut(target) {
                *held = Some(dropped_source(path));
                filled += 1;
            }
        }
        let left: Vec<i32> = targets.collect();
        if filled > 0 {
            self.ai.frame_ratio = None;
            self.ai.message.clear();
            self.ai.message_error = false;
        }
        if left.is_empty() || (urls.is_empty() && virtual_files.is_empty()) {
            if filled == 0 {
                self.ai.message = t("ai.webDropNoPicture");
                self.ai.message_error = true;
            }
            return;
        }
        // The rest comes off the web, on a worker: the slot says so
        // while it downloads, and a failure is said plainly.
        self.ai.message = t("ai.downloadingPicture");
        self.ai.message_error = false;
        let folder = self.web_picture_folder();
        let wanted = left.len();
        spawn_long_in_project(
            move || {
                let mut paths = Vec::new();
                let mut failure = None;
                for (name, bytes) in &virtual_files {
                    if paths.len() >= wanted {
                        break;
                    }
                    match concat_host::web_image::save_virtual(name, bytes, &folder) {
                        Ok(path) => paths.push(path),
                        Err(error) => failure = failure.or(Some(error)),
                    }
                }
                for url in &urls {
                    if paths.len() >= wanted {
                        break;
                    }
                    match concat_host::web_image::download(url, &folder) {
                        Ok(path) => paths.push(path),
                        Err(error) => failure = failure.or(Some(error)),
                    }
                }
                (paths, failure)
            },
            move |studio, _, _, (paths, failure)| {
                let mut filled = 0;
                for (target, path) in left.into_iter().zip(paths) {
                    if let Some(held) = studio.ai.slot_mut(target) {
                        *held = Some(dropped_source(path));
                        filled += 1;
                    }
                }
                if filled > 0 {
                    studio.ai.frame_ratio = None;
                    studio.ai.message.clear();
                    studio.ai.message_error = false;
                } else if let Some(error) = failure {
                    studio.ai.message = error;
                    studio.ai.message_error = true;
                }
            },
        );
    }

    /// A web picture dropped anywhere but a slot: downloaded, then
    /// imported into the bin like a folder drop - or, on the launch
    /// screen, starting the project a media drop starts.
    fn web_pictures_to_bin(&mut self, urls: Vec<String>, virtual_files: Vec<(String, Vec<u8>)>) {
        self.notify(&t("ai.downloadingPicture"), false);
        let folder = self.web_picture_folder();
        spawn_long(
            move || {
                let mut paths = Vec::new();
                let mut failure = None;
                for (name, bytes) in &virtual_files {
                    match concat_host::web_image::save_virtual(name, bytes, &folder) {
                        Ok(path) => paths.push(path),
                        Err(error) => failure = failure.or(Some(error)),
                    }
                }
                // Virtual bytes and a link are usually the same
                // picture twice; the bytes are already here.
                if paths.is_empty() {
                    for url in &urls {
                        match concat_host::web_image::download(url, &folder) {
                            Ok(path) => paths.push(path),
                            Err(error) => failure = failure.or(Some(error)),
                        }
                    }
                }
                (paths, failure)
            },
            |studio, _, _, (paths, failure)| {
                if !paths.is_empty() {
                    if studio.on_start {
                        studio.handle(Msg::Start(crate::panes::start::StartMsg::Dropped(paths)));
                    } else {
                        studio.handle(Msg::Media(crate::panes::media_bin::MediaMsg::Import(paths)));
                    }
                } else if let Some(error) = failure {
                    studio.notify(&error, true);
                } else {
                    studio.notify(&t("ai.webDropNoPicture"), true);
                }
            },
        );
    }
}
