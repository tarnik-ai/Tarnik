//! Chat media preparation and native IQ image records.
use base64::{Engine, engine::general_purpose::STANDARD};
use image::{DynamicImage, ImageDecoder, ImageReader, Limits};
use serde_json::{Value, json};
use std::fs::File;
use std::io::{Cursor, Read, Seek, Write};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const ALIGN: usize = 32;
const MAX_INPUT_PIXELS: usize = 64 * 1024 * 1024;
const MAX_IMAGE_PIXELS: usize = 1024 * 1024;
const MAX_FRAME_PIXELS: usize = 512 * 512;
const MAX_FRAMES: usize = 512;
// RGB encodes to four base64 bytes per pixel. Include the repeated last frame
// of odd videos in the 64 MiB request budget.
const MAX_BASE64_BYTES: usize = 64 * 1024 * 1024;
const BAD_URL: &str = "Use base64 media data URLs";
const UNSUPPORTED: &str = "unsupported media type or location";
const BAD_IMAGE: &str = "Invalid image data";
const BAD_VIDEO: &str = "video decode failed (ffmpeg required)";
const TOO_LARGE: &str = "Media input too large";
const PAD_MISMATCH: &str = "media/pad run count mismatch after template encoding";

pub struct Media(Vec<Grid>);

struct Grid {
    width: usize,
    height: usize,
    rgb: Vec<u8>,
    video: bool,
}

pub(crate) fn is_vision(kind: &str) -> bool {
    matches!(
        kind,
        "image_url" | "image" | "input_image" | "video" | "video_url"
    )
}

pub(crate) fn is_media(kind: &str) -> bool {
    is_vision(kind)
        || matches!(
            kind,
            "input_video"
                | "audio"
                | "audio_url"
                | "input_audio"
                | "file"
                | "input_file"
                | "document"
        )
}

// Look only at content blocks. A tool argument or schema can contain a
// "type": "image" field without being an actual media input.
pub fn has_media(value: &Value) -> bool {
    match value {
        Value::Array(items) => items.iter().any(has_media),
        Value::Object(_) => {
            let kind = value["type"].as_str().unwrap_or("");
            is_media(kind)
                || has_media(&value["content"])
                || (kind == "function_call_output" && has_media(&value["output"]))
        }
        _ => false,
    }
}

fn payload(part: &Value) -> Option<&str> {
    let field = match part["type"].as_str()? {
        "image" if part["source"]["type"] == "base64" => return part["source"]["data"].as_str(),
        "input_image" if part["image_url"].is_string() => &part["image_url"],
        "image_url" => &part["image_url"],
        "video" | "video_url" => part
            .get("video")
            .filter(|v| !v.is_null())
            .unwrap_or(&part["video_url"]),
        _ => return None,
    };
    let url = field.get("url").unwrap_or(field).as_str()?;
    Some(url.strip_prefix("data:")?.split_once(',')?.1)
}

/// Keep one image placeholder per current attachment. The template supplies
/// its pad token, so the encoded media no longer needs to be in the prompt.
pub fn prepare(messages: &mut [Value], vision_enabled: bool) -> Result<Media, String> {
    let last = messages.iter().rposition(|msg| msg["role"] == "user");
    let mut grids = Vec::new();
    let mut pixels_left = MAX_BASE64_BYTES / 4;
    let mut bytes_left = MAX_BASE64_BYTES;
    let mut input_left = MAX_INPUT_PIXELS;
    let deadline = Instant::now() + Duration::from_secs(60);
    for (i, msg) in messages.iter_mut().enumerate() {
        let Some(parts) = msg.get_mut("content").and_then(Value::as_array_mut) else {
            if has_media(msg) {
                return Err(BAD_URL.into());
            }
            continue;
        };
        for part in parts {
            if part.get("content").is_some_and(has_media) {
                return Err(UNSUPPORTED.into());
            }
            if !is_media(part["type"].as_str().unwrap_or("")) {
                continue;
            }
            let is_video = match part["type"].as_str() {
                Some("video" | "video_url") => true,
                Some("image_url" | "input_image" | "image") => false,
                _ => return Err(UNSUPPORTED.into()),
            };
            if Some(i) != last {
                *part = json!({"type":"text","text":"[media omitted from history]"});
                continue;
            }
            let data = payload(part).filter(|s| !s.is_empty()).ok_or(BAD_URL)?;
            if !vision_enabled {
                return Err("Media input requires --mmproj".into());
            }
            bytes_left = bytes_left.checked_sub(data.len()).ok_or(TOO_LARGE)?;
            if grids.len() >= MAX_FRAMES || Instant::now() >= deadline {
                return Err(TOO_LARGE.into());
            }
            let err = if is_video { BAD_VIDEO } else { BAD_IMAGE };
            let bytes = STANDARD.decode(data).map_err(|_| err)?;
            let grid = if is_video {
                video(&bytes, pixels_left, deadline)
            } else {
                image(&bytes, &mut input_left)
            }
            .ok_or(err)?;
            let area = grid.width * grid.height;
            let frames = grid.rgb.len() / (3 * area);
            let billed = if is_video {
                frames.next_multiple_of(2)
            } else {
                1
            };
            pixels_left = pixels_left.checked_sub(billed * area).ok_or(TOO_LARGE)?;
            grids.push(grid);
            *part = json!({"type":"image_url"});
        }
    }
    Ok(Media(grids))
}

impl Media {
    /// Expand pad runs after tokenization. KV advances by every cell, whereas
    /// RoPE advances only by the longest side of each grid.
    pub fn expand(
        self,
        ids: &mut Vec<u32>,
        pad: u32,
        mut encode: impl FnMut(&str) -> Result<Vec<u32>, String>,
    ) -> Result<Vec<Vec<u8>>, String> {
        if self.0.is_empty() {
            return Ok(Vec::new());
        }
        let mut grids = self.0.into_iter();
        let mut lines = Vec::new();
        let mut out = Vec::with_capacity(ids.len());
        let mut skipped = 0;
        let mut tokens = ids.iter().copied().peekable();
        while let Some(id) = tokens.next() {
            if id != pad {
                out.push(id);
                continue;
            }
            while tokens.next_if_eq(&pad).is_some() {}
            let Grid {
                width: w,
                height: h,
                rgb,
                video,
            } = grids.next().ok_or(PAD_MISMATCH)?;
            let (nx, ny) = (w / ALIGN, h / ALIGN);
            let size = w * h * 3;
            for (n, pair) in rgb.chunks(size * 2).enumerate() {
                if video {
                    out.extend(encode(&format!("<{n}.5 seconds>"))?);
                }
                let p0 = out.len() - skipped;
                skipped += nx * ny - nx.max(ny);
                out.resize(out.len() + nx * ny, pad);
                let name = if video { "IMG2" } else { "IMG" };
                let mut line = format!("{name} {w} {h} {pad} {nx} {ny} {p0} ");
                line.reserve_exact(if video { w * h * 8 + 1 } else { w * h * 4 });
                STANDARD.encode_string(&pair[..size], &mut line);
                if video {
                    line.push(' ');
                    STANDARD.encode_string(
                        if pair.len() == size {
                            pair
                        } else {
                            &pair[size..]
                        },
                        &mut line,
                    );
                }
                lines.push(line.into_bytes());
            }
        }
        if grids.next().is_some() {
            return Err(PAD_MISMATCH.into());
        }
        *ids = out;
        Ok(lines)
    }
}

fn resize(w: usize, h: usize, max: usize) -> (usize, usize) {
    const MIN: usize = 8 * ALIGN * ALIGN;
    let align = |x: f64| (x as usize).max(1) * ALIGN;
    let (fw, fh) = (w as f64, h as f64);
    let f = ALIGN as f64;
    let mut x = align((fw / f).round_ties_even());
    let mut y = align((fh / f).round_ties_even());
    if x * y > max {
        let beta = (fw * fh / max as f64).sqrt();
        x = align((fw / beta / f).floor());
        y = align((fh / beta / f).floor());
    } else if x * y < MIN {
        let beta = (MIN as f64 / (fw * fh)).sqrt();
        x = align((fw * beta / f).ceil());
        y = align((fh * beta / f).ceil());
    }
    if x * y > max {
        if x >= y {
            x = max / y / ALIGN * ALIGN;
        } else {
            y = max / x / ALIGN * ALIGN;
        }
    }
    (x, y)
}

// Separable antialiased bilinear filter with Q22 coefficients and an 8-bit
// intermediate image. Stride is one RGB pixel (horizontal) or row (vertical).
fn bilinear_axis(src: Vec<u8>, from: usize, to: usize, stride: usize) -> Vec<u8> {
    if from == to {
        return src;
    }
    const ONE: u32 = 1 << 22;
    let scale = from as f64 / to as f64;
    let radius = scale.max(1.0);
    let mut dst = vec![0; src.len() / from * to];
    let mut weights = Vec::new();
    for x in 0..to {
        let center = (x as f64 + 0.5) * scale;
        let left = (center + 0.5 - radius) as usize;
        let right = from.min((center + 0.5 + radius) as usize);
        let triangle = |i: usize| (1.0 - ((i as f64 + 0.5 - center) / radius).abs()).max(0.0);
        let sum = (left..right).map(triangle).sum::<f64>();
        weights.clear();
        weights.extend((left..right).map(|i| (triangle(i) / sum * ONE as f64).round() as u32));
        for (row, column) in src
            .chunks_exact(from * stride)
            .zip(dst.chunks_exact_mut(to * stride))
        {
            for (i, pixel) in column[x * stride..(x + 1) * stride]
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .enumerate()
            {
                let mut acc = [ONE / 2; 3];
                for (rgb, weight) in row[left * stride + i * 3..].chunks(stride).zip(&weights) {
                    for c in 0..3 {
                        acc[c] += rgb[c] as u32 * weight;
                    }
                }
                for c in 0..3 {
                    pixel[c] = (acc[c] / ONE).min(255) as u8;
                }
            }
        }
    }
    dst
}

fn resample(pixels: Vec<u8>, w: usize, h: usize, x: usize, y: usize) -> Vec<u8> {
    // Pillow 13 chooses the first axis by the number of removed pixels.
    // Rounding the intermediate RGB image makes that order observable.
    if h.saturating_sub(y) > 2 * w.saturating_sub(x) {
        bilinear_axis(bilinear_axis(pixels, h, y, 3 * w), w, x, 3)
    } else {
        bilinear_axis(bilinear_axis(pixels, w, x, 3), h, y, 3 * x)
    }
}

// Skip length-prefixed headers up to the first Start of Scan. Metadata can
// contain an entire thumbnail JPEG with its own End of Image marker.
fn jpeg_scan(mut bytes: &[u8]) -> Option<&[u8]> {
    while let [0xff, marker, rest @ ..] = bytes {
        bytes = match marker {
            0xff => &bytes[1..],        // fill byte
            0x01 | 0xd0..=0xd8 => rest, // standalone markers
            _ => rest.get(u16::from_be_bytes(*rest.first_chunk()?) as usize..)?,
        };
        if *marker == 0xda {
            return Some(bytes);
        }
    }
    None
}

fn image(bytes: &[u8], input_left: &mut usize) -> Option<Grid> {
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .ok()?;
    let mut limits = Limits::default();
    // Bound the intermediate resizer allocation even for extremely thin images.
    limits.max_image_width = Some(65536);
    limits.max_image_height = Some(65536);
    limits.max_alloc = Some(256 * 1024 * 1024);
    reader.limits(limits);
    let format = reader.format()?;
    // The JPEG decoder tolerates missing scan data. Require EOI, allowing trailers.
    if format == image::ImageFormat::Jpeg && !bytes.ends_with(b"\xff\xd9") {
        memchr::memmem::rfind(jpeg_scan(bytes)?, b"\xff\xd9")?;
    }
    if format == image::ImageFormat::WebP {
        // The little-endian RIFF size counts the bytes following the size field.
        let (size, body) = bytes.get(4..)?.split_first_chunk()?;
        body.get(..u32::from_le_bytes(*size) as usize)?;
    }
    let decoder = reader.into_decoder().ok()?;
    let (w, h) = decoder.dimensions();
    if w == 0 || h == 0 || decoder.total_bytes() > 256 * 1024 * 1024 {
        return None;
    }
    *input_left = input_left.checked_sub((w as usize).checked_mul(h as usize)?)?;
    let (width, height) = resize(w as usize, h as usize, MAX_IMAGE_PIXELS);
    // Pillow clips 16-bit grayscale on convert("RGB"). For multi-channel
    // 16-bit PNGs it keeps the high byte and discards alpha.
    let high = |v: u16| (v >> 8) as u8;
    let rgb = match DynamicImage::from_decoder(decoder).ok()? {
        DynamicImage::ImageLuma16(im) => {
            im.pixels().flat_map(|p| [p[0].min(255) as u8; 3]).collect()
        }
        DynamicImage::ImageLumaA16(im) => {
            // The PNG decoder expands tRNS into an alpha channel. IHDR color
            // type 0 (byte 25) still denotes grayscale, which Pillow clips.
            let gray = format == image::ImageFormat::Png && bytes.get(25) == Some(&0);
            let luma = |v: u16| if gray { v.min(255) as u8 } else { high(v) };
            im.pixels().flat_map(|p| [luma(p[0]); 3]).collect()
        }
        DynamicImage::ImageRgb16(im) => im.into_raw().into_iter().map(high).collect(),
        DynamicImage::ImageRgba16(im) => im
            .pixels()
            .flat_map(|p| [high(p[0]), high(p[1]), high(p[2])])
            .collect(),
        im => im.into_rgb8().into_raw(),
    };
    Some(Grid {
        width,
        height,
        rgb: resample(rgb, w as usize, h as usize, width, height),
        video: false,
    })
}

// Anonymous files allow seekable MP4 input without opening local paths or
// URLs. Don't block on a pipe read while the decoder can still hang.
fn run(cmd: &mut Command, input: &mut File, cap: usize, deadline: Instant) -> Option<Vec<u8>> {
    if Instant::now() >= deadline {
        return None;
    }
    input.rewind().ok()?;
    let mut output = tempfile::tempfile().ok()?;
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(cmd, 0x08000000); // CREATE_NO_WINDOW
    let mut child = cmd
        .env_remove("QWEN4_API_KEY")
        .stdin(input.try_clone().ok()?)
        .stdout(output.try_clone().ok()?)
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => break,
            Ok(None)
                if Instant::now() < deadline
                    && output.metadata().is_ok_and(|m| m.len() <= cap as u64) =>
            {
                std::thread::sleep(Duration::from_millis(10))
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
    let len = usize::try_from(output.metadata().ok()?.len()).ok()?;
    if len > cap {
        return None;
    }
    output.rewind().ok()?;
    let mut bytes = vec![0; len];
    output.read_exact(&mut bytes).ok()?;
    Some(bytes)
}

fn video(bytes: &[u8], pixels_left: usize, deadline: Instant) -> Option<Grid> {
    // Restrict both probing and decoding to self-contained containers. In
    // particular, reject playlists, concat scripts and image sequences.
    let opts = [
        "-v",
        "error",
        "-max_alloc",
        "67108864",
        "-threads",
        "1",
        "-max_pixels",
        "67108864",
        "-protocol_whitelist",
        "fd",
        "-format_whitelist",
        "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi",
        "-i",
        "fd:",
    ];
    let mut input = tempfile::tempfile().ok()?;
    input.write_all(bytes).ok()?;
    let probe = run(
        Command::new("ffprobe").args(opts).args([
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height:format=duration",
            "-of",
            "json",
        ]),
        &mut input,
        65536,
        deadline,
    )?;
    let info: Value = serde_json::from_slice(&probe).ok()?;
    let stream = &info["streams"][0];
    let w = stream["width"].as_u64()?;
    let h = stream["height"].as_u64()?;
    if w == 0 || h == 0 || w.checked_mul(h)? > MAX_INPUT_PIXELS as u64 {
        return None;
    }
    let (width, height) = resize(w as usize, h as usize, MAX_FRAME_PIXELS);
    let area = width * height;
    let max_frames = info["format"]["duration"]
        .as_str()
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|s| *s > 0.0)
        .map_or(MAX_FRAMES, |s| ((s * 2.0).ceil() as usize).min(MAX_FRAMES));
    // One extra frame detects excess uploads instead of silently truncating.
    let frames = max_frames.min(pixels_left / area + 1);
    let rgb = run(
        Command::new("ffmpeg")
            .args(["-nostdin", "-filter_threads", "1"])
            .args(opts)
            .args([
                "-map",
                "0:v:0",
                "-vf",
                &format!("fps=2,scale={width}:{height}:flags=area"),
                "-frames:v",
                &frames.to_string(),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ]),
        &mut input,
        frames * area * 3,
        deadline,
    )?;
    if rgb.is_empty() || !rgb.len().is_multiple_of(area * 3) {
        return None;
    }
    Some(Grid {
        width,
        height,
        rgb,
        video: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // A single red RGB pixel.
    const PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

    #[test]
    fn last_user_images_expand_in_order_with_grid_rope() {
        let url = format!("data:image/png;base64,{PNG}");
        let mut messages = [
            json!({"role":"user","content":[{"type":"image_url","image_url":"ignored"}]}),
            json!({"role":"user","content":[
                {"type":"image_url","image_url":{"url":url}},
                {"type":"text","text":"compare"},
                {"type":"input_image","image_url":url},
                {"type":"image","source":{"type":"base64","data":PNG}}
            ]}),
            json!({"role":"assistant","content":"ok"}),
        ];
        let media = prepare(&mut messages, true).unwrap();
        assert_eq!(
            messages[0]["content"][0]["text"],
            "[media omitted from history]"
        );
        assert_eq!(messages[1]["content"][1]["text"], "compare");
        assert!(!json!(messages).to_string().contains(PNG));
        let mut ids = vec![1, 42, 42, 2, 42, 3, 42, 4];
        let lines = media.expand(&mut ids, 42, |_| unreachable!()).unwrap();
        assert_eq!(ids.len(), 31);
        assert_eq!(lines.len(), 3);
        for (line, p0) in lines.iter().zip([1, 5, 9]) {
            assert_eq!(
                line,
                format!("IMG 96 96 42 3 3 {p0} {}", "/wAA".repeat(96 * 96)).as_bytes()
            );
        }
    }

    #[test]
    fn no_urls_unsupported_media_or_vision_without_mmproj() {
        for (part, enabled, error) in [
            (
                json!({"type":"image_url","image_url":"https://example.invalid/"}),
                true,
                BAD_URL,
            ),
            (
                json!({"type":"video","video":"file:///sample"}),
                true,
                BAD_URL,
            ),
            (json!({"type":"audio"}), true, UNSUPPORTED),
            (
                json!({"type":"tool_result","content":[{"type":"image"}]}),
                true,
                UNSUPPORTED,
            ),
            (
                json!({"type":"image","source":{"type":"base64","data":"!"}}),
                true,
                BAD_IMAGE,
            ),
            (
                json!({"type":"image_url","image_url":"data:image/png;base64,YnJva2Vu"}),
                true,
                BAD_IMAGE,
            ),
            (
                json!({"type":"image","source":{"type":"base64","data":PNG}}),
                false,
                "Media input requires --mmproj",
            ),
        ] {
            let mut messages = [json!({"role":"user","content":[part]})];
            assert_eq!(
                prepare(&mut messages, enabled).err().as_deref(),
                Some(error)
            );
        }
        assert!(has_media(
            &json!({"type":"function_call_output","output":[{"type":"input_image"}]})
        ));
        assert!(!has_media(
            &json!({"tool_calls":[{"arguments":{"type":"image"}}]})
        ));
    }

    #[test]
    fn jpeg_requires_eoi_after_metadata_and_allows_trailing_bytes() {
        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new(&mut jpeg)
            .encode(&[11, 22, 33], 1, 1, image::ExtendedColorType::Rgb8)
            .unwrap();
        // A marker inside APP1 (e.g. an EXIF thumbnail) belongs to the metadata.
        let mut with_app = b"\xff\xd8\xff\xe1\0\x04\xff\xd9".to_vec();
        with_app.extend_from_slice(&jpeg[2..]);
        let mut budget = 2;
        assert!(image(&jpeg[..jpeg.len() - 2], &mut budget).is_none());
        assert!(image(&with_app[..with_app.len() - 2], &mut budget).is_none());
        with_app.extend_from_slice(b"tail");
        assert!(image(&with_app, &mut budget).is_some());
    }

    #[test]
    fn webp_requires_declared_riff_bytes_and_allows_trailers() {
        let mut webp = STANDARD
            .decode("UklGRh4AAABXRUJQVlA4TBEAAAAvAAAAAAfQvXLWuv+BiOh/AAA=")
            .unwrap();
        let mut budget = 2;
        assert!(image(&webp[..webp.len() - 1], &mut budget).is_none());
        webp.extend_from_slice(b"tail");
        assert!(image(&webp, &mut budget).is_some());
    }

    #[test]
    fn image_limits_and_rounding() {
        assert_eq!(resize(144, 96, MAX_IMAGE_PIXELS), (128, 96));
        assert_eq!(resize(60000, 1, MAX_IMAGE_PIXELS), (32768, 32));
        assert_eq!(resize(1, 60000, MAX_FRAME_PIXELS), (32, 8192));
        let mut budget = 1;
        let png = STANDARD.decode(PNG).unwrap();
        assert!(image(&png, &mut budget).is_some());
        assert!(image(&png, &mut budget).is_none());
        // PNG with a 16384 x 16384 IHDR and no pixel payload.
        let large = STANDARD.decode("iVBORw0KGgoAAAANSUhEUgAAQAAAAEAACAIAAAAmqofTAAAACUlEQVR4nGMAAAABAAFe/335AAAAAElFTkSuQmCC").unwrap();
        let mut budget = MAX_INPUT_PIXELS;
        assert!(image(&large, &mut budget).is_none());
        assert_eq!(budget, MAX_INPUT_PIXELS);
    }

    #[test]
    fn png16_grayscale_clips_and_rgba_uses_high_bytes() {
        let mut budget = 4;
        for (payload, expected) in [
            (
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABEAAAAABq7kcWAAAAC0lEQVR4nGNgZAAAAAUAAtFmM3gAAAAASUVORK5CYII=",
                [255, 255, 255],
            ),
            // Gray 511 with tRNS=511, then gray 511 with an explicit zero alpha.
            (
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABEAAAAABq7kcWAAAAAnRSTlMB/0KKE/QAAAALSURBVHicY2D8DwABBAEBxXvUXwAAAABJRU5ErkJggg==",
                [255, 255, 255],
            ),
            (
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABEAQAAADljNBBAAAADUlEQVR4nGNg/M/AAAADBgEBtHny0gAAAABJRU5ErkJggg==",
                [1, 1, 1],
            ),
            (
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABEAYAAABPhRjKAAAAEUlEQVR4nGP4f6fhBcN/BgYAGIoEQ8WTLwwAAAAASUVORK5CYII=",
                [255, 128, 0],
            ),
        ] {
            let img = image(&STANDARD.decode(payload).unwrap(), &mut budget).unwrap();
            assert_eq!(&img.rgb[..3], &expected);
        }
    }

    #[test]
    fn pillow_bilinear_rgb() {
        // Pillow 13.0.0: Image.frombytes("RGB", (3, 3), bytes(i*37%256 for i
        // in range(27))).resize(size, Image.Resampling.BILINEAR).tobytes()
        let rgb = || (0..27).map(|i| (i * 37) as u8).collect();
        assert_eq!(
            resample(rgb(), 3, 3, 2, 5),
            [
                42, 79, 116, 180, 57, 94, 73, 110, 108, 147, 88, 86, 119, 156, 97, 97, 134, 75,
                108, 145, 143, 86, 123, 121, 100, 137, 174, 78, 115, 152
            ]
        );
        assert_eq!(
            resample(rgb(), 3, 3, 5, 2),
            [
                29, 66, 103, 73, 110, 109, 140, 177, 118, 149, 90, 89, 155, 32, 69, 125, 162, 199,
                105, 142, 141, 76, 113, 54, 85, 122, 121, 91, 128, 165
            ]
        );
    }

    #[test]
    fn two_frame_video_groups_have_midpoints_and_repeat_odd_tail() {
        let grid = || Grid {
            width: 128,
            height: 64,
            rgb: [
                vec![0; 128 * 64 * 3],
                vec![4; 128 * 64 * 3],
                vec![255; 128 * 64 * 3],
            ]
            .concat(),
            video: true,
        };
        let mut ids = vec![1, 42, 2];
        let mut times = Vec::new();
        let lines = Media(vec![grid()])
            .expand(&mut ids, 42, |s| {
                times.push(s.to_owned());
                Ok(vec![11, 12])
            })
            .unwrap();
        assert_eq!(times, ["<0.5 seconds>", "<1.5 seconds>"]);
        assert!(lines[0].starts_with(b"IMG2 128 64 42 4 2 3 "));
        assert!(lines[1].starts_with(b"IMG2 128 64 42 4 2 9 "));
        let parts: Vec<_> = lines[1].split(|b| *b == b' ').collect();
        assert_eq!(parts[7].len(), 128 * 64 * 4);
        assert!(parts[7].iter().all(|&b| b == b'/'));
        assert_eq!(parts[7], parts[8]);
        for mut mismatch in [vec![1, 2], vec![42, 3, 42]] {
            let before = mismatch.clone();
            assert_eq!(
                Media(vec![grid()])
                    .expand(&mut mismatch, 42, |_| Ok(vec![]))
                    .unwrap_err(),
                PAD_MISMATCH
            );
            assert_eq!(mismatch, before);
        }
    }

    #[test]
    #[cfg(unix)]
    fn oversized_decoder_output_is_rejected() {
        let mut input = tempfile::tempfile().unwrap();
        input.write_all(b"oversized").unwrap();
        let end = Instant::now() + Duration::from_secs(5);
        assert!(run(&mut Command::new("cat"), &mut input, 8, end).is_none());
        assert_eq!(
            run(&mut Command::new("cat"), &mut input, 9, end).unwrap(),
            b"oversized"
        );
    }

    #[test]
    #[cfg(unix)]
    fn stalled_decoder_is_reaped() {
        let start = Instant::now();
        let mut input = tempfile::tempfile().unwrap();
        assert!(
            run(
                Command::new("sleep").arg("10"),
                &mut input,
                32,
                start + Duration::from_millis(50)
            )
            .is_none()
        );
        assert!(start.elapsed() < Duration::from_secs(3));
    }
}
