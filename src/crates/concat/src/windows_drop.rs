// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Jareer Abdullah and Concat contributors

//! The window's own OLE drop target on Windows, in place of winit's.
//!
//! winit reports a drop as file paths and nothing else: no position, so
//! a picture could not be aimed at a slot, and no other format, so a
//! picture dragged out of a browser - which arrives as a URL, as HTML,
//! or as a virtual file, never as a path - simply never landed. This
//! target takes winit's place on the window and reports all of it:
//! where the drag is, and on the drop the files, the text, the HTML
//! and any virtual files, for `platform::ExternalDrop`'s reader to
//! route. Folder drops arrive as the same paths winit handed over.

use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::rc::Rc;

use windows::Win32::Foundation::{HGLOBAL, HWND, POINT, POINTL};
use windows::Win32::Graphics::Gdi::ScreenToClient;
use windows::Win32::System::Com::{
    DVASPECT_CONTENT, FORMATETC, IDataObject, STGMEDIUM, TYMED_HGLOBAL, TYMED_ISTREAM,
};
use windows::Win32::System::DataExchange::RegisterClipboardFormatW;
use windows::Win32::System::Memory::{GlobalLock, GlobalSize, GlobalUnlock};
use windows::Win32::System::Ole::{
    CF_HDROP, CF_TEXT, CF_UNICODETEXT, DROPEFFECT, DROPEFFECT_COPY, DROPEFFECT_NONE, IDropTarget,
    IDropTarget_Impl, OleInitialize, RegisterDragDrop, ReleaseStgMedium, RevokeDragDrop,
};
use windows::Win32::System::SystemServices::MODIFIERKEYS_FLAGS;
use windows::Win32::UI::Shell::{DragQueryFileW, FILEDESCRIPTORW, HDROP};
use windows::core::{PCWSTR, Ref, Result as WinResult, implement};

use crate::platform::ExternalDrop;

/// The registered formats a browser drag carries, asked for by name.
struct Formats {
    html: u16,
    descriptor: u16,
    contents: u16,
    url: u16,
    url_wide: u16,
}

fn registered(name: &str) -> u16 {
    let wide: Vec<u16> = name.encode_utf16().chain([0]).collect();
    // SAFETY: the name is NUL-terminated and lives for the call.
    unsafe { RegisterClipboardFormatW(PCWSTR(wide.as_ptr())) as u16 }
}

impl Formats {
    fn ask() -> Formats {
        Formats {
            html: registered("HTML Format"),
            descriptor: registered("FileGroupDescriptorW"),
            contents: registered("FileContents"),
            url: registered("UniformResourceLocator"),
            url_wide: registered("UniformResourceLocatorW"),
        }
    }

    /// Every format worth accepting a drop for.
    fn all(&self) -> [u16; 8] {
        [
            CF_HDROP.0,
            CF_UNICODETEXT.0,
            CF_TEXT.0,
            self.html,
            self.descriptor,
            self.contents,
            self.url,
            self.url_wide,
        ]
    }
}

fn format_etc(format: u16, index: i32) -> FORMATETC {
    FORMATETC {
        cfFormat: format,
        ptd: std::ptr::null_mut(),
        dwAspect: DVASPECT_CONTENT.0,
        lindex: index,
        tymed: (TYMED_HGLOBAL.0 | TYMED_ISTREAM.0) as u32,
    }
}

/// Whether `data` offers `format`.
fn offers(data: &IDataObject, format: u16) -> bool {
    if format == 0 {
        return false;
    }
    // SAFETY: the FORMATETC is whole and lives for the call.
    unsafe { data.QueryGetData(&format_etc(format, -1)).is_ok() }
}

/// The bytes behind an HGLOBAL, copied out before it is unlocked.
fn hglobal_bytes(handle: HGLOBAL) -> Vec<u8> {
    // SAFETY: the handle came from the drop's STGMEDIUM, which the
    // caller keeps alive across this call.
    unsafe {
        let size = GlobalSize(handle);
        let locked = GlobalLock(handle);
        if locked.is_null() || size == 0 {
            return Vec::new();
        }
        let bytes = std::slice::from_raw_parts(locked.cast::<u8>(), size).to_vec();
        let _ = GlobalUnlock(handle);
        bytes
    }
}

/// One format's bytes, however the source chose to hand them over:
/// an HGLOBAL copied, or a stream read to its end (capped, so a
/// runaway source cannot fill memory through a drop).
fn medium_bytes(data: &IDataObject, format: u16, index: i32) -> Option<Vec<u8>> {
    if format == 0 {
        return None;
    }
    // SAFETY: the FORMATETC is whole; the medium returned is released
    // on every road out.
    unsafe {
        let mut medium: STGMEDIUM = data.GetData(&format_etc(format, index)).ok()?;
        let bytes = if medium.tymed == TYMED_HGLOBAL.0 as u32 {
            hglobal_bytes(medium.u.hGlobal)
        } else if medium.tymed == TYMED_ISTREAM.0 as u32 {
            let mut bytes = Vec::new();
            if let Some(stream) = medium.u.pstm.as_ref() {
                let mut chunk = [0u8; 64 * 1024];
                loop {
                    let mut read = 0u32;
                    let hr = stream.Read(
                        chunk.as_mut_ptr().cast(),
                        chunk.len() as u32,
                        Some(&mut read),
                    );
                    if hr.is_err() || read == 0 {
                        break;
                    }
                    bytes.extend_from_slice(&chunk[..read as usize]);
                    if bytes.len() > 64 * 1024 * 1024 {
                        break;
                    }
                }
            }
            bytes
        } else {
            Vec::new()
        };
        ReleaseStgMedium(&mut medium);
        (!bytes.is_empty()).then_some(bytes)
    }
}

/// Wide text out of its bytes, to the first NUL.
fn wide_text(bytes: &[u8]) -> String {
    let units: Vec<u16> = bytes
        .chunks_exact(2)
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .take_while(|unit| *unit != 0)
        .collect();
    String::from_utf16_lossy(&units)
}

/// The file paths an HDROP names.
fn dropped_paths(data: &IDataObject) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    // SAFETY: as `medium_bytes`; the HDROP is read before release.
    unsafe {
        let Ok(mut medium) = data.GetData(&format_etc(CF_HDROP.0, -1)) else {
            return paths;
        };
        if medium.tymed == TYMED_HGLOBAL.0 as u32 {
            let hdrop = HDROP(medium.u.hGlobal.0);
            let count = DragQueryFileW(hdrop, 0xFFFF_FFFF, None);
            for index in 0..count {
                let len = DragQueryFileW(hdrop, index, None);
                if len == 0 {
                    continue;
                }
                let mut buffer = vec![0u16; len as usize + 1];
                let got = DragQueryFileW(hdrop, index, Some(&mut buffer));
                if got > 0 {
                    paths.push(PathBuf::from(String::from_utf16_lossy(
                        &buffer[..got as usize],
                    )));
                }
            }
        }
        ReleaseStgMedium(&mut medium);
    }
    paths
}

/// The virtual files a browser drag carries: names from the group
/// descriptor, bytes from FileContents, one index apiece.
fn virtual_files_of(data: &IDataObject, formats: &Formats) -> Vec<(String, Vec<u8>)> {
    let Some(descriptor) = medium_bytes(data, formats.descriptor, -1) else {
        return Vec::new();
    };
    if descriptor.len() < 4 {
        return Vec::new();
    }
    let count = u32::from_le_bytes(descriptor[..4].try_into().unwrap_or([0; 4])) as usize;
    let stride = std::mem::size_of::<FILEDESCRIPTORW>();
    let mut files = Vec::new();
    for index in 0..count.min(64) {
        let at = 4 + index * stride;
        let Some(record) = descriptor.get(at..at + stride) else {
            break;
        };
        // The name is the record's last field; read it where it lies
        // rather than casting the bytes to the struct.
        let name_at = stride - 260 * 2;
        let name = wide_text(&record[name_at..]);
        if name.is_empty() {
            continue;
        }
        if let Some(bytes) = medium_bytes(data, formats.contents, index as i32) {
            files.push((name, bytes));
        }
    }
    files
}

#[implement(IDropTarget)]
struct Target {
    hwnd: isize,
    /// The window's scale, kept current by the platform handler, so
    /// a screen point becomes the logical point Slint lays out in.
    scale: Rc<Cell<f32>>,
    on_event: Rc<dyn Fn(ExternalDrop)>,
    /// Whether the drag in hand carries anything worth taking.
    usable: Cell<bool>,
    formats: RefCell<Option<Formats>>,
}

impl Target {
    fn formats(&self) -> std::cell::Ref<'_, Formats> {
        if self.formats.borrow().is_none() {
            *self.formats.borrow_mut() = Some(Formats::ask());
        }
        std::cell::Ref::map(self.formats.borrow(), |held| held.as_ref().unwrap())
    }

    /// A screen point as a logical point of the window.
    fn logical(&self, point: &POINTL) -> (f32, f32) {
        let mut client = POINT {
            x: point.x,
            y: point.y,
        };
        // SAFETY: the window is the one this target is registered on.
        unsafe {
            let _ = ScreenToClient(HWND(self.hwnd as *mut core::ffi::c_void), &mut client);
        }
        let scale = self.scale.get().max(0.1);
        (client.x as f32 / scale, client.y as f32 / scale)
    }

    fn effect(&self, allowed: DROPEFFECT) -> DROPEFFECT {
        if self.usable.get() && allowed.0 & DROPEFFECT_COPY.0 != 0 {
            DROPEFFECT_COPY
        } else {
            DROPEFFECT_NONE
        }
    }
}

impl IDropTarget_Impl for Target_Impl {
    fn DragEnter(
        &self,
        data: Ref<IDataObject>,
        _keys: MODIFIERKEYS_FLAGS,
        point: &POINTL,
        effect: *mut DROPEFFECT,
    ) -> WinResult<()> {
        let usable = data.as_ref().is_some_and(|data| {
            self.formats()
                .all()
                .iter()
                .any(|format| offers(data, *format))
        });
        self.usable.set(usable);
        if usable {
            (self.on_event)(ExternalDrop::Hover(self.logical(point)));
        }
        // SAFETY: the caller hands a whole effect word.
        unsafe { *effect = self.effect(*effect) };
        Ok(())
    }

    fn DragOver(
        &self,
        _keys: MODIFIERKEYS_FLAGS,
        point: &POINTL,
        effect: *mut DROPEFFECT,
    ) -> WinResult<()> {
        if self.usable.get() {
            (self.on_event)(ExternalDrop::Hover(self.logical(point)));
        }
        // SAFETY: as DragEnter.
        unsafe { *effect = self.effect(*effect) };
        Ok(())
    }

    fn DragLeave(&self) -> WinResult<()> {
        self.usable.set(false);
        (self.on_event)(ExternalDrop::Leave);
        Ok(())
    }

    fn Drop(
        &self,
        data: Ref<IDataObject>,
        _keys: MODIFIERKEYS_FLAGS,
        point: &POINTL,
        effect: *mut DROPEFFECT,
    ) -> WinResult<()> {
        let mut files = Vec::new();
        let mut text = None;
        let mut html = None;
        let mut virtual_files = Vec::new();
        if let Some(data) = data.as_ref() {
            let formats = self.formats();
            files = dropped_paths(data);
            // A browser's picture is a URL in the text, an <img> in
            // the HTML, or a virtual file - often all three. All
            // are handed over; the reader picks.
            text = medium_bytes(data, formats.url_wide, -1)
                .map(|bytes| wide_text(&bytes))
                .filter(|held| !held.trim().is_empty())
                .or_else(|| {
                    medium_bytes(data, CF_UNICODETEXT.0, -1)
                        .map(|bytes| wide_text(&bytes))
                        .filter(|held| !held.trim().is_empty())
                })
                .or_else(|| {
                    medium_bytes(data, formats.url, -1)
                        .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
                        .filter(|held| !held.trim().is_empty())
                })
                .or_else(|| {
                    medium_bytes(data, CF_TEXT.0, -1)
                        .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
                        .filter(|held| !held.trim().is_empty())
                });
            html = medium_bytes(data, formats.html, -1)
                .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
                .filter(|held| !held.trim().is_empty());
            if files.is_empty() {
                virtual_files = virtual_files_of(data, &formats);
            }
        }
        let took =
            !files.is_empty() || text.is_some() || html.is_some() || !virtual_files.is_empty();
        self.usable.set(false);
        (self.on_event)(ExternalDrop::Drop {
            at: Some(self.logical(point)),
            files,
            text,
            html,
            virtual_files,
        });
        // SAFETY: as DragEnter.
        unsafe {
            *effect = if took {
                DROPEFFECT_COPY
            } else {
                DROPEFFECT_NONE
            }
        };
        Ok(())
    }
}

/// Puts this target on `hwnd` in winit's place. The returned target
/// is kept alive by the caller; dropping it (after [`uninstall`])
/// ends the registration. None when Windows would not take it, in
/// which case winit's own target has already been revoked and drops
/// stop - so a failure is logged loudly rather than passed over.
pub fn install(
    hwnd: isize,
    scale: Rc<Cell<f32>>,
    on_event: Rc<dyn Fn(ExternalDrop)>,
) -> Option<IDropTarget> {
    let target: IDropTarget = Target {
        hwnd,
        scale,
        on_event,
        usable: Cell::new(false),
        formats: RefCell::new(None),
    }
    .into();
    // SAFETY: the window is winit's, on this thread, and OLE is
    // already initialised by winit for its own target; asking again
    // is a counted no-op. Revoking winit's target before registering
    // this one is the only road - a window holds one target.
    unsafe {
        let _ = OleInitialize(None);
        let window = HWND(hwnd as *mut core::ffi::c_void);
        let _ = RevokeDragDrop(window);
        match RegisterDragDrop(window, &target) {
            Ok(()) => Some(target),
            Err(error) => {
                log::error!(
                    "drop: Windows would not take the window's drop target ({error}); \
                     files dragged in will not land"
                );
                None
            }
        }
    }
}

/// Takes the target off `hwnd`, before the window goes.
pub fn uninstall(hwnd: isize) {
    // SAFETY: the window this module registered on.
    unsafe {
        let _ = RevokeDragDrop(HWND(hwnd as *mut core::ffi::c_void));
    }
}
