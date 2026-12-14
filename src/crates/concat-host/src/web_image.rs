// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Jareer Abdullah

//! Pictures dragged in from a web browser.
//!
//! A browser drop hands the window some mix of plain text (a `text/uri-list`,
//! a bare link, or a sentence with a link in it), HTML (the dragged `<img>`,
//! on Windows wrapped in the "HTML Format" clipboard headers), and now and
//! then the picture's bytes themselves as a virtual file. This module is
//! the part that needs no window: [`urls_from_drop`] finds the picture
//! links in the text and HTML, [`download`] fetches one into a folder, and
//! [`save_virtual`] writes dropped bytes into the same folder.
//!
//! Only public pictures come in. There is no sign-in here, so a picture
//! behind one answers 401 or 403 and the error says so in plain words.
//! What arrives is checked by its first bytes before it is believed: a
//! page that merely claims to be a picture (an HTML error page served
//! with a 200, a login form where the picture should be) is refused
//! rather than saved under a picture's name.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::net::{Cause, Trust};

/// The biggest picture a drop may bring in. A still for a timeline has no
/// business being larger, and the cap is what keeps a link to something
/// enormous from filling the disk on its way to being refused.
const MAX_BYTES: u64 = 32 * 1024 * 1024;

/// Said to the server as who is asking. Some picture hosts answer a bare
/// library agent with a 403 and a browser's name with the picture; the
/// drop came from a browser, so asking in a browser's voice is honest
/// enough about where the link was found.
const USER_AGENT: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 \
                          (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

/// The kinds of picture Concat takes, as `Accept` says them.
const ACCEPT: &str = "image/avif,image/webp,image/png,image/jpeg,image/gif,\
                      image/bmp,image/tiff,image/*;q=0.8,*/*;q=0.5";

/// The picture links a drop carries, best first: the `<img>` sources from
/// the HTML (the picture itself, when a browser drags one), then any
/// links in the text, which may be a `text/uri-list` (one link a line,
/// `#` lines are comments), a bare link, or prose with links in it.
/// Only `http` and `https` links are kept, each once, in the order found.
///
/// A protocol-relative `//host/picture.png` in the HTML is read as
/// `https`. A relative source is dropped: the drop carries no page to
/// resolve it against, and guessing one would fetch the wrong picture.
pub fn urls_from_drop(text: Option<&str>, html: Option<&str>) -> Vec<String> {
    let mut urls: Vec<String> = Vec::new();
    let mut keep = |url: String| {
        if is_http_url(&url) && !urls.contains(&url) {
            urls.push(url);
        }
    };
    if let Some(html) = html {
        for url in img_urls(html) {
            keep(url);
        }
    }
    if let Some(text) = text {
        for url in text_urls(text) {
            keep(url);
        }
    }
    urls
}

/// Fetches the picture at `url` into `folder`, creating the folder, and
/// answers where it landed. Redirects are followed, the picture may be at
/// most 32 MB, and what arrives must look like a picture Concat can use
/// (see the module note) before anything is written. The file takes its
/// name from the link's last segment, cleaned up, with the extension the
/// bytes say it is; a name already taken gets `-2`, `-3` and so on
/// rather than overwriting what is there. Blocks: a worker's.
pub fn download(url: &str, folder: &Path) -> Result<PathBuf, String> {
    let url = url.trim();
    if !is_http_url(url) {
        return Err("That is not a web link Concat can fetch a picture from. \
             Drop a picture from a web page, or the picture file itself."
            .to_owned());
    }
    let response = crate::net::get(
        url,
        Duration::from_secs(15),
        Duration::from_secs(30),
        Trust::System,
        &|request| request.set("User-Agent", USER_AGENT).set("Accept", ACCEPT),
    )
    .map_err(|failure| download_error(&failure))?;

    if let Some(length) = response
        .header("Content-Length")
        .and_then(|value| value.trim().parse::<u64>().ok())
        && length > MAX_BYTES
    {
        return Err(too_big());
    }
    let content_type = response.header("Content-Type").map(str::to_owned);
    // The name the person saw is in the link they dropped; the address a
    // redirect lands on is a fallback for a link with no name of its own.
    let name = url_file_name(url).or_else(|| url_file_name(response.get_url()));

    let mut bytes = Vec::new();
    response
        .into_reader()
        .take(MAX_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("That picture stopped partway and was not brought in: {error}"))?;
    if bytes.len() as u64 > MAX_BYTES {
        return Err(too_big());
    }
    save_bytes(
        "That link",
        name.as_deref(),
        content_type.as_deref(),
        &bytes,
        folder,
    )
}

/// Writes a picture a browser handed over as bytes - a virtual file,
/// whose `name` is the browser's suggestion - into `folder`, under the
/// same checks and naming as [`download`]: at most 32 MB, the bytes must
/// look like a picture Concat can use, the extension is the one the bytes
/// say, and nothing already in the folder is overwritten.
pub fn save_virtual(name: &str, bytes: &[u8], folder: &Path) -> Result<PathBuf, String> {
    if bytes.len() as u64 > MAX_BYTES {
        return Err(too_big());
    }
    // Only the last segment is a name; anything before it is a path the
    // browser made up and no part of where the picture should land.
    let name = name.rsplit(['/', '\\']).next().unwrap_or(name);
    save_bytes("That dropped file", Some(name), None, bytes, folder)
}

/// Whether `path` names a picture of a kind Concat takes, by its
/// extension alone. For sorting a drop of files before opening any.
pub fn is_image_path(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| known_extension(&extension.to_ascii_lowercase()))
}

/// The extensions a picture may carry here, lower case. SVG is not among
/// them: it is a drawing, not a still, and nothing downstream draws it.
fn known_extension(extension: &str) -> bool {
    matches!(
        extension,
        "png" | "jpg" | "jpeg" | "gif" | "webp" | "bmp" | "avif" | "tif" | "tiff"
    )
}

/// Checks `bytes` are a picture and writes them into `folder` under a
/// cleaned-up `name` (or a plain fallback) and the extension the bytes
/// say. `what` starts the error sentences: "That link", "That dropped
/// file".
fn save_bytes(
    what: &str,
    name: Option<&str>,
    content_type: Option<&str>,
    bytes: &[u8],
    folder: &Path,
) -> Result<PathBuf, String> {
    if bytes.is_empty() {
        return Err(format!(
            "{what} came back empty, so there is no picture to bring in."
        ));
    }
    let hint = name.and_then(known_extension_of);
    let extension = picture_extension(what, bytes, content_type, hint.as_deref())?;
    let extension = preferred_extension(extension, hint.as_deref());
    write_unique(folder, &clean_stem(name), &extension, bytes)
}

/// Why a download got no picture, in words a person can act on.
fn download_error(failure: &crate::net::Failure) -> String {
    match failure.cause {
        Cause::Status(code @ (401 | 403)) => format!(
            "That picture could not be downloaded (HTTP {code}). Concat can only fetch \
             public pictures that do not need a sign-in. Save the picture first, \
             then drop the file in."
        ),
        Cause::Status(code @ (404 | 410)) => format!(
            "That picture could not be found (HTTP {code}). It may have moved, and \
             Concat can only fetch public pictures that do not need a sign-in. \
             Save the picture first, then drop the file in."
        ),
        Cause::Status(code) if code >= 500 => format!(
            "That picture could not be downloaded (HTTP {code}): the site it lives \
             on is having trouble. Try again in a little while."
        ),
        Cause::Status(code) => format!(
            "That picture could not be downloaded (HTTP {code}). Concat can only \
             fetch public pictures that do not need a sign-in."
        ),
        cause => format!(
            "That picture could not be downloaded: {} ({failure}).",
            cause.describe()
        ),
    }
}

/// The over-the-cap refusal, the same however the size was learned.
fn too_big() -> String {
    "That picture is bigger than 32 MB, so Concat did not bring it in. \
     Try a smaller copy of it."
        .to_owned()
}

/// The extension `bytes` earn, or why they are refused. The first bytes
/// speak first - they are the picture, whatever the server called it -
/// then the content type, then the name's own extension when the server
/// said nothing useful. A page dressed as a picture (markup, a JSON
/// error) is refused however it is labelled.
fn picture_extension(
    what: &str,
    bytes: &[u8],
    content_type: Option<&str>,
    hint: Option<&str>,
) -> Result<&'static str, String> {
    if let Some(extension) = magic_extension(bytes) {
        return Ok(extension);
    }
    if let Some(kind) = unsupported_kind(bytes) {
        return Err(unsupported(what, kind));
    }
    if looks_like_text(bytes) {
        return Err(not_a_picture(what));
    }
    let content_type = content_type.map(|value| {
        value
            .split(';')
            .next()
            .unwrap_or(value)
            .trim()
            .to_ascii_lowercase()
    });
    match content_type.as_deref() {
        Some("image/png") => Ok("png"),
        Some("image/jpeg" | "image/jpg" | "image/pjpeg") => Ok("jpg"),
        Some("image/gif") => Ok("gif"),
        Some("image/webp") => Ok("webp"),
        Some("image/bmp" | "image/x-ms-bmp") => Ok("bmp"),
        Some("image/avif") => Ok("avif"),
        Some("image/tiff" | "image/x-tiff") => Ok("tiff"),
        // A picture, but not a kind taken here: SVG, an icon, HEIC.
        Some(kind) if kind.starts_with("image/") => Err(unsupported(what, kind)),
        // The server said nothing that settles it, so the name may.
        None | Some("application/octet-stream" | "binary/octet-stream") => match hint {
            Some("png") => Ok("png"),
            Some("jpg" | "jpeg") => Ok("jpg"),
            Some("gif") => Ok("gif"),
            Some("webp") => Ok("webp"),
            Some("bmp") => Ok("bmp"),
            Some("avif") => Ok("avif"),
            Some("tif" | "tiff") => Ok("tiff"),
            _ => Err(not_a_picture(what)),
        },
        Some(_) => Err(not_a_picture(what)),
    }
}

/// The refusal for bytes that are not a picture at all.
fn not_a_picture(what: &str) -> String {
    format!(
        "{what} is not a picture Concat can use. Drop a picture itself, \
         not the page it sits on."
    )
}

/// The refusal for a picture of a kind not taken here.
fn unsupported(what: &str, kind: &str) -> String {
    format!(
        "{what} is a picture, but not a kind Concat can use yet ({kind}). \
         Try a PNG, JPG, GIF, WebP, BMP, AVIF or TIFF copy."
    )
}

/// The extension the first bytes declare, when they declare one of the
/// kinds taken here.
fn magic_extension(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("png")
    } else if bytes.starts_with(b"\xff\xd8\xff") {
        Some("jpg")
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some("gif")
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("webp")
    } else if bytes.starts_with(b"II*\0") || bytes.starts_with(b"MM\0*") {
        Some("tiff")
    } else if is_bmp(bytes) {
        Some("bmp")
    } else if ftyp_brands(bytes).is_some_and(|brands| {
        brands
            .iter()
            .any(|brand| *brand == b"avif" || *brand == b"avis")
    }) {
        Some("avif")
    } else {
        None
    }
}

/// A BMP header: `BM`, the reserved words zero, and a DIB header of a
/// size that exists. `BM` alone is two letters any text may start with.
fn is_bmp(bytes: &[u8]) -> bool {
    bytes.len() >= 26
        && &bytes[..2] == b"BM"
        && bytes[6..10] == [0, 0, 0, 0]
        && u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]) >= 12
}

/// The brands an ISO-BMFF `ftyp` box names - the major brand and the
/// compatible ones - or nothing when `bytes` do not start with one.
fn ftyp_brands(bytes: &[u8]) -> Option<Vec<&[u8]>> {
    if bytes.len() < 16 || &bytes[4..8] != b"ftyp" {
        return None;
    }
    let box_size = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    // A size of 0 or 1 means the box runs on or carries a 64-bit size;
    // either way the brands worth reading are at the front.
    let end = if box_size >= 16 {
        box_size.min(bytes.len())
    } else {
        bytes.len().min(64)
    };
    let mut brands = vec![&bytes[8..12]];
    let mut at = 16;
    while at + 4 <= end {
        brands.push(&bytes[at..at + 4]);
        at += 4;
    }
    Some(brands)
}

/// A picture kind recognized only to be refused by name, so the error can
/// say what it was: an SVG drawing, an icon, a HEIC photo.
fn unsupported_kind(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(&[0, 0, 1, 0]) {
        return Some("an icon");
    }
    if ftyp_brands(bytes).is_some_and(|brands| {
        brands.iter().any(|brand| {
            matches!(
                *brand,
                b"heic" | b"heix" | b"hevc" | b"mif1" | b"mif2" | b"msf1"
            )
        })
    }) {
        return Some("HEIC");
    }
    let head = &bytes[..bytes.len().min(2048)];
    let head = String::from_utf8_lossy(head).to_ascii_lowercase();
    if head.contains("<svg") {
        return Some("SVG");
    }
    None
}

/// Whether `bytes` read as text - markup, JSON, a plain-words error -
/// rather than as a picture whose header was not recognized. A picture
/// format unknown here still carries bytes no text does.
fn looks_like_text(bytes: &[u8]) -> bool {
    let bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
    let bytes = match bytes.iter().position(|byte| !byte.is_ascii_whitespace()) {
        Some(at) => &bytes[at..],
        None => return true,
    };
    if matches!(bytes[0], b'<' | b'{' | b'[') {
        return true;
    }
    let head = &bytes[..bytes.len().min(512)];
    !head.contains(&0)
        && head
            .iter()
            .all(|byte| byte.is_ascii_graphic() || byte.is_ascii_whitespace())
}

/// The name's extension when it is a known picture one, lower case.
fn known_extension_of(name: &str) -> Option<String> {
    let (_, extension) = name.rsplit_once('.')?;
    let extension = extension.to_ascii_lowercase();
    known_extension(&extension).then_some(extension)
}

/// The extension to write: the one the bytes say, spelled the way the
/// name spelled it when the two are the same kind (`jpeg` stays `jpeg`,
/// `tif` stays `tif`).
fn preferred_extension(extension: &'static str, hint: Option<&str>) -> String {
    match (extension, hint) {
        ("jpg", Some(hint @ ("jpg" | "jpeg"))) => hint.to_owned(),
        ("tiff", Some(hint @ ("tif" | "tiff"))) => hint.to_owned(),
        _ => extension.to_owned(),
    }
}

/// The last segment of `url`'s path, percent-decoded, or nothing when the
/// link names no file. The query and fragment are not part of a name.
fn url_file_name(url: &str) -> Option<String> {
    let url = url.split('#').next().unwrap_or(url);
    let url = url.split('?').next().unwrap_or(url);
    let after_scheme = url.split_once("://").map_or(url, |(_, rest)| rest);
    let path = after_scheme.split_once('/').map(|(_, path)| path)?;
    let segment = path.rsplit('/').next().unwrap_or(path);
    let segment = percent_decode(segment);
    let segment = segment.trim().to_owned();
    (!segment.is_empty()).then_some(segment)
}

/// `%XX` escapes undone, byte by byte, and the result read as UTF-8 with
/// anything unreadable replaced. A `+` in a path is a plus, not a space.
fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut at = 0;
    while at < bytes.len() {
        let hex = |byte: u8| (byte as char).to_digit(16).map(|digit| digit as u8);
        if bytes[at] == b'%'
            && at + 2 < bytes.len()
            && let (Some(high), Some(low)) = (hex(bytes[at + 1]), hex(bytes[at + 2]))
        {
            decoded.push(high * 16 + low);
            at += 3;
            continue;
        }
        decoded.push(bytes[at]);
        at += 1;
    }
    String::from_utf8_lossy(&decoded).into_owned()
}

/// A file stem a person would recognize and every filesystem accepts:
/// the name without its extension, anything that is not a letter, a
/// digit, a space, `-` or `_` turned to `-`, runs of `-` folded, the
/// ends trimmed, and a plain fallback when nothing is left. A stem
/// Windows keeps for itself (`CON`, `COM1` and kin) gets `-image` after
/// it, so the picture can be written there too.
fn clean_stem(name: Option<&str>) -> String {
    let raw = name.unwrap_or_default();
    let raw = match raw.rsplit_once('.') {
        Some((stem, _)) => stem,
        None => raw,
    };
    let mut stem = String::new();
    for character in raw.chars() {
        let character = if character.is_alphanumeric() || matches!(character, ' ' | '-' | '_') {
            character
        } else {
            '-'
        };
        if character == '-' && stem.ends_with('-') {
            continue;
        }
        stem.push(character);
    }
    let stem: String = stem.chars().take(80).collect();
    let stem = stem.trim_matches([' ', '-', '_', '.']).to_owned();
    if stem.is_empty() {
        return "web-image".to_owned();
    }
    let upper = stem.to_ascii_uppercase();
    let reserved = matches!(upper.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || ((upper.starts_with("COM") || upper.starts_with("LPT"))
            && upper.len() == 4
            && upper[3..].chars().all(|digit| ('1'..='9').contains(&digit)));
    if reserved {
        format!("{stem}-image")
    } else {
        stem
    }
}

/// Writes `bytes` as `stem.extension` in `folder`, or `stem-2.extension`
/// and on when the name is taken - what is already there is never
/// overwritten. The bytes land in a scratch file first and are linked to
/// their name whole, so a name never holds half a picture.
fn write_unique(
    folder: &Path,
    stem: &str,
    extension: &str,
    bytes: &[u8],
) -> Result<PathBuf, String> {
    std::fs::create_dir_all(folder).map_err(|error| {
        format!(
            "Concat could not make the folder for that picture ({}): {error}",
            folder.display()
        )
    })?;
    let scratch = write_scratch(folder, bytes)?;
    for attempt in 1..=9999 {
        let candidate = if attempt == 1 {
            folder.join(format!("{stem}.{extension}"))
        } else {
            folder.join(format!("{stem}-{attempt}.{extension}"))
        };
        match std::fs::hard_link(&scratch, &candidate) {
            Ok(()) => {
                let _ = std::fs::remove_file(&scratch);
                return Ok(candidate);
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            // A filesystem with no hard links (exFAT, some network
            // shares): a rename is the same move, checked by hand.
            Err(_) if !candidate.exists() => {
                return match std::fs::rename(&scratch, &candidate) {
                    Ok(()) => Ok(candidate),
                    Err(error) => {
                        let _ = std::fs::remove_file(&scratch);
                        Err(format!(
                            "Concat could not save that picture as {}: {error}",
                            candidate.display()
                        ))
                    }
                };
            }
            Err(_) => continue,
        }
    }
    let _ = std::fs::remove_file(&scratch);
    Err(format!(
        "There are already too many pictures called {stem}.{extension} in {}, \
         so this one was not brought in.",
        folder.display()
    ))
}

/// The scratch file [`write_unique`] fills before the picture takes its
/// name, beside where it will land so the last step stays on one disk.
fn write_scratch(folder: &Path, bytes: &[u8]) -> Result<PathBuf, String> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);
    for _ in 0..100 {
        let scratch = folder.join(format!(
            ".concat-web-image-{}-{}.part",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&scratch)
        {
            Ok(mut file) => {
                let written = file.write_all(bytes).and_then(|()| file.flush());
                return match written {
                    Ok(()) => Ok(scratch),
                    Err(error) => {
                        drop(file);
                        let _ = std::fs::remove_file(&scratch);
                        Err(format!(
                            "Concat could not save that picture in {}: {error}",
                            folder.display()
                        ))
                    }
                };
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(format!(
                    "Concat could not save that picture in {}: {error}",
                    folder.display()
                ));
            }
        }
    }
    Err(format!(
        "Concat could not save that picture in {}: no scratch name was free.",
        folder.display()
    ))
}

/// Whether `url` is an `http` or `https` link with a host in it - the
/// only links a drop may fetch. Anything else (`file:`, `data:`, a
/// script) is not fetched, however it arrived.
fn is_http_url(url: &str) -> bool {
    if url
        .chars()
        .any(|c| c.is_whitespace() || c.is_control() || matches!(c, '<' | '>' | '"'))
    {
        return false;
    }
    let Some((scheme, rest)) = url.split_once("://") else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return false;
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or(rest);
    let host = authority.rsplit('@').next().unwrap_or(authority);
    let host = if let Some(rest) = host.strip_prefix('[') {
        // An IPv6 literal: the host is inside the brackets.
        match rest.split_once(']') {
            Some((host, _)) => host,
            None => return false,
        }
    } else {
        host.split(':').next().unwrap_or(host)
    };
    !host.is_empty() && host.chars().any(|c| c.is_alphanumeric())
}

/// The links in dropped text: a `text/uri-list` line by line (`#` lines
/// are comments), and links sitting in prose. A link runs to the next
/// space or quote, and sentence punctuation stuck to its end is not part
/// of it.
fn text_urls(text: &str) -> Vec<String> {
    let mut urls = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = decode_entities(line);
        let lower = line.to_ascii_lowercase();
        let mut at = 0;
        while at < line.len() {
            let found = ["http://", "https://"]
                .iter()
                .filter_map(|scheme| lower[at..].find(scheme).map(|pos| at + pos))
                .min();
            let Some(start) = found else { break };
            let mut end = start;
            for (offset, character) in line[start..].char_indices() {
                if character.is_whitespace() || matches!(character, '<' | '>' | '"' | '\'' | '`') {
                    break;
                }
                end = start + offset + character.len_utf8();
            }
            let candidate = trim_sentence_punctuation(&line[start..end]);
            if is_http_url(candidate) {
                urls.push(candidate.to_owned());
            }
            at = end.max(start + 1);
        }
    }
    urls
}

/// Punctuation a sentence leaves on a link's end, taken back off: full
/// stops and commas, and a closing bracket the link never opened.
fn trim_sentence_punctuation(url: &str) -> &str {
    let mut url = url;
    loop {
        let Some(last) = url.chars().last() else {
            return url;
        };
        let stuck = match last {
            '.' | ',' | ';' | ':' | '!' | '?' => true,
            ')' => url.matches(')').count() > url.matches('(').count(),
            ']' => url.matches(']').count() > url.matches('[').count(),
            '}' => url.matches('}').count() > url.matches('{').count(),
            _ => false,
        };
        if !stuck {
            return url;
        }
        url = &url[..url.len() - last.len_utf8()];
    }
}

/// The `<img>` sources in dropped HTML, in order. The Windows "HTML
/// Format" headers (`Version:`, `StartHTML:` and kin) hold no `<img>`,
/// so the whole string is scanned as it stands. Each picture's `src` is
/// the link; `srcset` is read only when there is no usable `src` (a
/// placeholder, a `data:` URI), and then its largest candidate wins.
fn img_urls(html: &str) -> Vec<String> {
    let lower = html.to_ascii_lowercase();
    let mut urls = Vec::new();
    let mut at = 0;
    while let Some(pos) = lower[at..].find("<img") {
        let start = at + pos;
        let after = start + "<img".len();
        // `<image>` and `<imgx>` are other elements, not this one.
        if html[after..]
            .chars()
            .next()
            .is_some_and(|c| c.is_alphanumeric())
        {
            at = after;
            continue;
        }
        let end = tag_end(html, after);
        let (src, srcset) = img_attributes(&html[after..end]);
        let candidate = src
            .as_deref()
            .and_then(normalize_candidate)
            .or_else(|| srcset.as_deref().and_then(largest_srcset));
        if let Some(url) = candidate {
            urls.push(url);
        }
        at = end + 1;
    }
    urls
}

/// Where the tag starting before `from` ends: its `>`, with quoted
/// attribute values allowed to hold one. An unclosed tag runs to the
/// end of the string, and its attributes are read anyway.
fn tag_end(html: &str, from: usize) -> usize {
    let mut quote = None;
    for (offset, character) in html[from..].char_indices() {
        match quote {
            Some(open) if character == open => quote = None,
            Some(_) => {}
            None if matches!(character, '"' | '\'') => quote = Some(character),
            None if character == '>' => return from + offset,
            None => {}
        }
    }
    html.len()
}

/// An `<img>` tag's `src` and `srcset`, first of each, entities undone.
/// Attribute names are read without case, values quoted either way or
/// bare, as browsers write them.
fn img_attributes(tag: &str) -> (Option<String>, Option<String>) {
    let chars: Vec<char> = tag.chars().collect();
    let mut src = None;
    let mut srcset = None;
    let mut at = 0;
    while at < chars.len() {
        while at < chars.len() && (chars[at].is_whitespace() || chars[at] == '/') {
            at += 1;
        }
        if at >= chars.len() {
            break;
        }
        let name_start = at;
        while at < chars.len()
            && !chars[at].is_whitespace()
            && !matches!(chars[at], '=' | '/' | '>')
        {
            at += 1;
        }
        let name: String = chars[name_start..at]
            .iter()
            .collect::<String>()
            .to_ascii_lowercase();
        while at < chars.len() && chars[at].is_whitespace() {
            at += 1;
        }
        let mut value = String::new();
        if at < chars.len() && chars[at] == '=' {
            at += 1;
            while at < chars.len() && chars[at].is_whitespace() {
                at += 1;
            }
            if at < chars.len() && matches!(chars[at], '"' | '\'') {
                let quote = chars[at];
                at += 1;
                while at < chars.len() && chars[at] != quote {
                    value.push(chars[at]);
                    at += 1;
                }
                at += 1; // the closing quote, or past the end
            } else {
                while at < chars.len() && !chars[at].is_whitespace() && chars[at] != '>' {
                    value.push(chars[at]);
                    at += 1;
                }
            }
        }
        let slot = match name.as_str() {
            "src" => &mut src,
            "srcset" => &mut srcset,
            _ => continue,
        };
        if slot.is_none() {
            *slot = Some(decode_entities(value.trim()));
        }
    }
    (src, srcset)
}

/// A candidate link made fetchable: `//host/picture.png` read as
/// `https`, an `http`/`https` link as it stands, anything else (a
/// relative path, a `data:` URI) refused.
fn normalize_candidate(candidate: &str) -> Option<String> {
    let candidate = candidate.trim();
    if let Some(rest) = candidate.strip_prefix("//") {
        let url = format!("https://{rest}");
        return is_http_url(&url).then_some(url);
    }
    is_http_url(candidate).then(|| candidate.to_owned())
}

/// The largest candidate in a `srcset`: width descriptors (`800w`) by
/// their width, density ones (`2x`) at a thousand pixels to the unit,
/// the first of equals. A link may hold commas of its own; only the
/// spaces and the comma after a descriptor divide candidates.
fn largest_srcset(srcset: &str) -> Option<String> {
    let mut best: Option<(f64, String)> = None;
    let mut tokens = srcset.split_whitespace().peekable();
    while let Some(token) = tokens.next() {
        let (url, mut score) = match token.strip_suffix(',') {
            Some(url) => (url, 0.0),
            None => {
                let mut score = 0.0;
                if let Some(descriptor) = tokens.peek() {
                    let descriptor = descriptor.strip_suffix(',').unwrap_or(descriptor);
                    let parsed = descriptor
                        .strip_suffix('w')
                        .and_then(|width| width.parse::<f64>().ok())
                        .or_else(|| {
                            descriptor
                                .strip_suffix('x')
                                .and_then(|density| density.parse::<f64>().ok())
                                .map(|density| density * 1000.0)
                        });
                    if let Some(parsed) = parsed {
                        score = parsed;
                        tokens.next();
                    }
                }
                (token, score)
            }
        };
        if score == 0.0 {
            score = 1.0;
        }
        if let Some(url) = normalize_candidate(url)
            && best
                .as_ref()
                .is_none_or(|(best_score, _)| score > *best_score)
        {
            best = Some((score, url));
        }
    }
    best.map(|(_, url)| url)
}

/// HTML entities undone: the named few a link carries (`&amp;` above
/// all) and numeric ones, decimal or hex. Anything unrecognized is left
/// as it stands.
fn decode_entities(text: &str) -> String {
    if !text.contains('&') {
        return text.to_owned();
    }
    let mut decoded = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('&') {
        decoded.push_str(&rest[..at]);
        let tail = &rest[at..];
        let entity = tail
            .find(';')
            .filter(|end| *end <= 12)
            .map(|end| (&tail[1..end], end + 1));
        let replacement = entity.and_then(|(name, _)| {
            Some(match name {
                "amp" => '&',
                "lt" => '<',
                "gt" => '>',
                "quot" => '"',
                "apos" => '\'',
                _ => {
                    let number = name.strip_prefix('#')?;
                    let number = match number
                        .strip_prefix('x')
                        .or_else(|| number.strip_prefix('X'))
                    {
                        Some(hex) => u32::from_str_radix(hex, 16).ok()?,
                        None => number.parse::<u32>().ok()?,
                    };
                    char::from_u32(number).filter(|c| !c.is_control())?
                }
            })
        });
        match (entity, replacement) {
            (Some((_, length)), Some(character)) => {
                decoded.push(character);
                rest = &tail[length..];
            }
            _ => {
                decoded.push('&');
                rest = &tail[1..];
            }
        }
    }
    decoded.push_str(rest);
    decoded
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// A PNG header and a little after it: enough for the magic check,
    /// which is all these tests ask of the bytes.
    const PNG: &[u8] = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR";
    const JPEG: &[u8] = b"\xff\xd8\xff\xe0\x00\x10JFIF\0";

    #[test]
    fn a_uri_list_is_read_line_by_line() {
        let text = "# a comment\r\nhttps://example.com/cat.png\r\n\r\n\
                    http://example.com/dog.jpg\nfile:///home/me/cat.png\n\
                    ftp://example.com/fish.gif\n";
        assert_eq!(
            urls_from_drop(Some(text), None),
            ["https://example.com/cat.png", "http://example.com/dog.jpg"]
        );
    }

    #[test]
    fn links_in_prose_are_found_without_the_sentence() {
        let text = "look at https://example.com/cat.png, and (https://example.com/dog.jpg). \
                    Also https://example.com/cat.png again.";
        assert_eq!(
            urls_from_drop(Some(text), None),
            ["https://example.com/cat.png", "https://example.com/dog.jpg"]
        );
        // A link that opens a bracket keeps the one it closes.
        assert_eq!(
            urls_from_drop(Some("https://example.com/a_(b).png"), None),
            ["https://example.com/a_(b).png"]
        );
    }

    #[test]
    fn non_web_links_are_refused() {
        for text in [
            "file:///etc/passwd",
            "data:image/png;base64,iVBORw0KGgo=",
            "javascript:alert(1)",
            "https://",
            "https:///cat.png",
            "not a link at all",
        ] {
            assert!(urls_from_drop(Some(text), None).is_empty(), "{text}");
        }
    }

    #[test]
    fn windows_html_format_gives_up_its_picture() {
        let html = "Version:0.9\r\nStartHTML:0000000105\r\nEndHTML:0000000300\r\n\
                    StartFragment:0000000141\r\nEndFragment:0000000264\r\n\
                    SourceURL:https://example.com/page\r\n\
                    <html><body><!--StartFragment-->\
                    <img src=\"https://cdn.example.com/cat.png?w=800&amp;h=600\" alt=\"Cat\">\
                    <!--EndFragment--></body></html>";
        assert_eq!(
            urls_from_drop(None, Some(html)),
            ["https://cdn.example.com/cat.png?w=800&h=600"]
        );
    }

    #[test]
    fn img_sources_are_read_as_browsers_write_them() {
        let html = "<p><IMG SRC='https://example.com/one.jpg'>\
                    <img alt=\"two\" src=https://example.com/two.png>\
                    <image src=\"https://example.com/not-an-img.png\">\
                    <img src=\"/relative/three.png\">\
                    <img src=\"//cdn.example.com/four.webp\">\
                    <img src=\"data:image/gif;base64,R0lGOD\" \
                         srcset=\"https://example.com/small.jpg 400w, \
                                 https://example.com/big.jpg 1600w\">\
                    <img src=\"https://example.com/five.gif\" \
                         srcset=\"https://example.com/five-big.gif 1600w\"></p>";
        assert_eq!(
            urls_from_drop(None, Some(html)),
            [
                "https://example.com/one.jpg",
                "https://example.com/two.png",
                "https://cdn.example.com/four.webp",
                // No usable src, so the largest srcset candidate.
                "https://example.com/big.jpg",
                // A usable src wins over srcset, however large.
                "https://example.com/five.gif",
            ]
        );
    }

    #[test]
    fn entities_in_links_are_undone() {
        let html = "<img src=\"https://example.com/a?x=1&amp;y=2&#38;z=3&#x26;w=4\">";
        assert_eq!(
            urls_from_drop(None, Some(html)),
            ["https://example.com/a?x=1&y=2&z=3&w=4"]
        );
        assert_eq!(decode_entities("&quot;cat&#39;s&quot;"), "\"cat's\"");
        assert_eq!(
            urls_from_drop(Some("https://example.com/a?x=1&amp;y=2"), None),
            ["https://example.com/a?x=1&y=2"]
        );
    }

    #[test]
    fn the_html_picture_comes_before_the_text_link() {
        // A browser drop carries both: the page in the text, the picture
        // in the HTML. The picture is the one being dropped.
        let urls = urls_from_drop(
            Some("https://example.com/page"),
            Some("<img src=\"https://example.com/cat.png\">"),
        );
        assert_eq!(
            urls,
            ["https://example.com/cat.png", "https://example.com/page"]
        );
    }

    #[test]
    fn the_first_bytes_say_the_kind() {
        let cases: &[(&[u8], &str)] = &[
            (PNG, "png"),
            (JPEG, "jpg"),
            (b"GIF89a\x01\x00", "gif"),
            (b"RIFF\x24\x00\x00\x00WEBPVP8 ", "webp"),
            (b"II*\0\x08\0\0\0", "tiff"),
            (b"MM\0*\0\0\0\x08", "tiff"),
            (b"\x00\x00\x00\x18ftypavif\x00\x00\x00\x00avifmif1", "avif"),
            (b"\x00\x00\x00\x18ftypmif1\x00\x00\x00\x00mif1avif", "avif"),
        ];
        for (bytes, extension) in cases {
            assert_eq!(magic_extension(bytes), Some(*extension));
        }
        let mut bmp = b"BM".to_vec();
        bmp.extend_from_slice(&[0; 12]);
        bmp.extend_from_slice(&40u32.to_le_bytes());
        bmp.extend_from_slice(&[0; 8]);
        assert_eq!(magic_extension(&bmp), Some("bmp"));
        // Two letters are not a BMP.
        assert_eq!(magic_extension(b"BM and then some words"), None);
        assert_eq!(magic_extension(b"<html>not a picture</html>"), None);
    }

    #[test]
    fn a_page_dressed_as_a_picture_is_refused() {
        let folder = tempfile::tempdir().expect("a folder");
        let page = b"<!DOCTYPE html><html><body>Sign in</body></html>";
        let error = save_virtual("cat.jpg", page, folder.path()).expect_err("not a picture");
        assert!(error.contains("not a picture"), "{error}");
        assert_eq!(std::fs::read_dir(folder.path()).expect("read").count(), 0);

        let error = save_virtual("drawing.svg", b"<svg xmlns='x'></svg>", folder.path())
            .expect_err("svg is refused by name");
        assert!(error.contains("SVG"), "{error}");
    }

    #[test]
    fn names_are_cleaned_and_never_overwritten() {
        let folder = tempfile::tempdir().expect("a folder");
        let first = save_virtual("My Cat!.png", PNG, folder.path()).expect("saved");
        assert_eq!(first.file_name().unwrap(), "My Cat.png");
        let second = save_virtual("My Cat!.png", JPEG, folder.path()).expect("saved");
        // The bytes say JPEG, so the name does too, and nothing was
        // overwritten to make room.
        assert_eq!(second.file_name().unwrap(), "My Cat.jpg");
        let third = save_virtual("My Cat!.png", PNG, folder.path()).expect("saved");
        assert_eq!(third.file_name().unwrap(), "My Cat-2.png");
        assert_eq!(std::fs::read(&first).expect("read"), PNG);

        // A path in the name is not a place to write.
        let placed = save_virtual("../../etc/evil.png", PNG, folder.path()).expect("saved");
        assert_eq!(placed.parent(), Some(folder.path()));
        // Nothing usable in the name at all.
        let fallback = save_virtual(".png", PNG, folder.path()).expect("saved");
        assert_eq!(fallback.file_name().unwrap(), "web-image.png");
        // A name Windows keeps for itself.
        let reserved = save_virtual("CON.png", PNG, folder.path()).expect("saved");
        assert_eq!(reserved.file_name().unwrap(), "CON-image.png");
        // jpeg and tif spellings survive when the bytes agree.
        let jpeg = save_virtual("photo.jpeg", JPEG, folder.path()).expect("saved");
        assert_eq!(jpeg.file_name().unwrap(), "photo.jpeg");
    }

    #[test]
    fn url_names_are_decoded_and_stripped() {
        assert_eq!(
            url_file_name("https://example.com/a/My%20Cat.png?w=800#top").as_deref(),
            Some("My Cat.png")
        );
        assert_eq!(url_file_name("https://example.com/"), None);
        assert_eq!(url_file_name("https://example.com"), None);
        assert_eq!(clean_stem(Some("a/b:c*d?.png")), "a-b-c-d");
        assert_eq!(clean_stem(None), "web-image");
    }

    #[test]
    fn image_paths_are_known_by_extension() {
        for path in ["cat.png", "cat.JPG", "a/b/cat.jpeg", "cat.webp", "cat.tif"] {
            assert!(is_image_path(Path::new(path)), "{path}");
        }
        for path in ["cat.svg", "cat.mp4", "cat", "cat.png.txt"] {
            assert!(!is_image_path(Path::new(path)), "{path}");
        }
    }

    #[test]
    fn a_non_web_link_is_not_downloaded() {
        let folder = tempfile::tempdir().expect("a folder");
        for url in ["file:///etc/passwd", "ftp://example.com/cat.png", "cat.png"] {
            let error = download(url, folder.path()).expect_err("refused");
            assert!(error.contains("not a web link"), "{error}");
        }
    }

    /// Serves `responses` one to a connection on a loopback port and
    /// answers the base link. Loopback never goes through a proxy, so
    /// the download under test talks to this and nothing else.
    fn serve(responses: Vec<Vec<u8>>) -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("a port");
        let port = listener.local_addr().expect("an address").port();
        std::thread::spawn(move || {
            for response in responses {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let mut request = Vec::new();
                let mut buffer = [0u8; 1024];
                while !request.windows(4).any(|window| window == b"\r\n\r\n") {
                    match stream.read(&mut buffer) {
                        Ok(0) | Err(_) => break,
                        Ok(read) => request.extend_from_slice(&buffer[..read]),
                    }
                }
                let _ = stream.write_all(&response);
                let _ = stream.flush();
            }
        });
        format!("http://127.0.0.1:{port}")
    }

    fn response(status: &str, headers: &[(&str, String)], body: &[u8]) -> Vec<u8> {
        let mut response = format!("HTTP/1.1 {status}\r\nConnection: close\r\n").into_bytes();
        for (name, value) in headers {
            response.extend_from_slice(format!("{name}: {value}\r\n").as_bytes());
        }
        response.extend_from_slice(format!("Content-Length: {}\r\n\r\n", body.len()).as_bytes());
        response.extend_from_slice(body);
        response
    }

    #[test]
    fn a_download_lands_under_its_own_name() {
        let folder = tempfile::tempdir().expect("a folder");
        // The server calls it HTML; the bytes say PNG, and bytes win.
        let base = serve(vec![response(
            "200 OK",
            &[("Content-Type", "text/html".to_owned())],
            PNG,
        )]);
        let saved = download(
            &format!("{base}/My%20Cat.png?w=800"),
            &folder.path().join("dropped"),
        )
        .expect("downloaded");
        assert_eq!(saved.file_name().unwrap(), "My Cat.png");
        assert_eq!(std::fs::read(&saved).expect("read"), PNG);
    }

    #[test]
    fn a_redirect_is_followed_to_the_picture() {
        let folder = tempfile::tempdir().expect("a folder");
        let base = serve(vec![
            response("302 Found", &[("Location", "/cdn/abc123".to_owned())], b""),
            response("200 OK", &[("Content-Type", "image/jpeg".to_owned())], JPEG),
        ]);
        let saved = download(&format!("{base}/pretty-name"), folder.path()).expect("downloaded");
        assert_eq!(saved.file_name().unwrap(), "pretty-name.jpg");
    }

    #[test]
    fn a_refused_download_says_why_in_plain_words() {
        let folder = tempfile::tempdir().expect("a folder");
        let base = serve(vec![response("403 Forbidden", &[], b"no")]);
        let error = download(&format!("{base}/cat.png"), folder.path()).expect_err("refused");
        assert!(error.contains("HTTP 403"), "{error}");
        assert!(error.contains("public pictures"), "{error}");
        assert!(error.contains("sign-in"), "{error}");

        let base = serve(vec![response(
            "200 OK",
            &[("Content-Type", "text/html".to_owned())],
            b"<html><body>Sign in to see this picture</body></html>",
        )]);
        let error = download(&format!("{base}/cat.jpg"), folder.path()).expect_err("a page");
        assert!(error.contains("not a picture"), "{error}");
    }

    #[test]
    fn an_oversized_picture_is_refused_by_its_length() {
        let folder = tempfile::tempdir().expect("a folder");
        let mut headers = b"HTTP/1.1 200 OK\r\nConnection: close\r\n\
                            Content-Type: image/png\r\n"
            .to_vec();
        headers.extend_from_slice(format!("Content-Length: {}\r\n\r\n", MAX_BYTES + 1).as_bytes());
        let base = serve(vec![headers]);
        let error = download(&format!("{base}/huge.png"), folder.path()).expect_err("too big");
        assert!(error.contains("32 MB"), "{error}");
    }
}
