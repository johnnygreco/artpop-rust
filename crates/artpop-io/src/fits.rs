//! FITS image input/output.
//!
//! Science images are written as 64-bit floats in the primary HDU with
//! `NAXIS1 = width` and `NAXIS2 = height`. Writing encodes the file in memory
//! ([`encode_image`]) with CFITSIO's header layout and value formatting, so
//! the bytes are identical to what CFITSIO would write (tested against it)
//! while the digest of the output can be taken from the same buffer. Reading
//! goes through CFITSIO (`fitsio` crate, vendored build) on Unix and a
//! pure-Rust FITS image reader on non-Unix platforms (Windows); both accept
//! primary and `IMAGE` extension HDUs across standard integer/float `BITPIX`
//! types with `BSCALE`/`BZERO` applied while converting to f64 (tile-compressed
//! `ZIMAGE` HDUs require CFITSIO on Unix).

use artpop_core::error::{Error, ErrorCode, Result};
use artpop_core::image::Image;
#[cfg(unix)]
use fitsio::FitsFile;
#[cfg(unix)]
use fitsio::hdu::HduInfo;
#[cfg(unix)]
use fitsio::images::{ImageDescription, ImageType};
#[cfg(unix)]
use std::ffi::{CStr, CString};
use std::path::Path;

pub enum Key {
    Str(String),
    F64(f64),
    I64(i64),
    Bool(bool),
}

#[cfg(unix)]
fn fits_err(e: fitsio::errors::Error, path: &Path) -> Error {
    Error::new(ErrorCode::IoError, format!("FITS error for {}: {e}", path.display()))
}

pub fn cfitsio_version() -> String {
    #[cfg(unix)]
    {
        let v = fitsio::cfitsio_version();
        format!("{v}")
    }
    #[cfg(not(unix))]
    {
        "native".to_string()
    }
}

const STRUCTURAL: [&str; 14] = ["SIMPLE", "BITPIX", "NAXIS", "EXTEND", "XTENSION", "PCOUNT", "GCOUNT", "BSCALE", "BZERO", "BLANK", "END", "CHECKSUM", "DATASUM", "EXTNAME"];

fn is_structural(card: &str) -> bool {
    let key = card.get(..8).unwrap_or(card).trim();
    STRUCTURAL.contains(&key) || (key.starts_with("NAXIS") && key[5..].chars().all(|c| c.is_ascii_digit()))
}

const RECORD: usize = 2880;

/// Format a `double` the way CFITSIO's `ffd2e(value, -15)` does: C `%.15G`,
/// then a decimal point is guaranteed (`27.`, `1.0E+20`).
pub fn format_double(v: f64) -> String {
    let mut s = if v == 0.0 {
        if v.is_sign_negative() { "-0".to_string() } else { "0".to_string() }
    } else if !v.is_finite() {
        // CFITSIO prints the C library spelling for these; they never occur in
        // our headers because every key is validated upstream.
        if v.is_nan() { "NAN".to_string() } else if v > 0.0 { "INF".to_string() } else { "-INF".to_string() }
    } else {
        let e = format!("{:.14e}", v);
        let (mant, exp) = e.split_once('e').expect("exponent form");
        let exp: i32 = exp.parse().expect("exponent");
        if !(-4..15).contains(&exp) {
            let mant = strip_trailing_zeros(mant);
            format!("{mant}E{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
        } else {
            let decimals = (15 - 1 - exp).max(0) as usize;
            strip_trailing_zeros(&format!("{:.*}", decimals, v)).to_string()
        }
    };
    if !s.contains('.') {
        if let Some(i) = s.find('E') {
            s.insert_str(i, ".0");
        } else if !s.contains("NAN") && !s.contains("INF") {
            s.push('.');
        }
    }
    s
}

fn strip_trailing_zeros(s: &str) -> &str {
    if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.') } else { s }
}

/// One 80-character header card in CFITSIO's layout: keyword padded to 8,
/// `= `, the value (strings left-justified and padded to 20 characters,
/// numbers and logicals right-justified in 20), then ` / comment`.
fn card(key: &str, value: &str, string_value: bool, comment: &str) -> [u8; 80] {
    let mut s = String::with_capacity(96);
    s.push_str(key);
    while s.len() < 8 {
        s.push(' ');
    }
    s.push_str("= ");
    if string_value {
        s.push_str(value);
        while s.len() < 30 {
            s.push(' ');
        }
    } else {
        for _ in value.len()..20 {
            s.push(' ');
        }
        s.push_str(value);
    }
    if !comment.is_empty() && s.len() < 77 {
        s.push_str(" / ");
        s.push_str(comment);
    }
    pad_card(&s)
}

fn pad_card(s: &str) -> [u8; 80] {
    let mut out = [b' '; 80];
    let bytes = s.as_bytes();
    let n = bytes.len().min(80);
    out[..n].copy_from_slice(&bytes[..n]);
    out
}

/// Quote a string value as CFITSIO does: single quotes doubled, padded to at
/// least 8 characters inside the quotes.
fn quoted(s: &str) -> String {
    let mut inner = s.replace('\'', "''");
    while inner.len() < 8 {
        inner.push(' ');
    }
    format!("'{inner}'")
}

/// The padded primary header (a multiple of 2880 bytes) of a 64-bit float
/// image of `width` x `height` pixels with the given keys and verbatim extra
/// cards (structural cards must already be filtered by the caller).
pub fn encode_header(width: usize, height: usize, keys: &[(&str, Key, &str)], extra_cards: &[String]) -> Result<Vec<u8>> {
    let mut cards: Vec<[u8; 80]> = Vec::with_capacity(16 + keys.len() + extra_cards.len());
    cards.push(card("SIMPLE", "T", false, "file does conform to FITS standard"));
    cards.push(card("BITPIX", "-64", false, "number of bits per data pixel"));
    cards.push(card("NAXIS", "2", false, "number of data axes"));
    cards.push(card("NAXIS1", &width.to_string(), false, "length of data axis 1"));
    cards.push(card("NAXIS2", &height.to_string(), false, "length of data axis 2"));
    cards.push(card("EXTEND", "T", false, "FITS dataset may contain extensions"));
    cards.push(pad_card("COMMENT   FITS (Flexible Image Transport System) format is defined in 'Astronomy"));
    cards.push(pad_card("COMMENT   and Astrophysics', volume 376, page 359; bibcode: 2001A&A...376..359H"));
    cards.push(card("EXTNAME", "'_PRIMARY'", true, ""));
    for c in extra_cards {
        if c.bytes().any(|b| b == 0) {
            return Err(Error::invalid("/header", "Header card contains a NUL byte."));
        }
        cards.push(pad_card(c));
    }
    for (name, value, comment) in keys {
        let (v, is_str) = match value {
            Key::Str(s) => (quoted(s), true),
            Key::F64(v) => (format_double(*v), false),
            Key::I64(v) => (v.to_string(), false),
            Key::Bool(v) => ((*v as i64).to_string(), false),
        };
        cards.push(card(name, &v, is_str, comment));
    }
    cards.push(pad_card("END"));
    let header_len = cards.len() * 80;
    let mut out = vec![b' '; header_len.div_ceil(RECORD) * RECORD];
    for (i, c) in cards.iter().enumerate() {
        out[i * 80..(i + 1) * 80].copy_from_slice(c);
    }
    Ok(out)
}

/// Incremental writer of a 64-bit float primary image HDU: header first, then
/// the pixel data pushed as little-endian f64 bytes in any chunking, byte-
/// swapped to FITS big-endian order, hashed, and written as it arrives. The
/// bytes are identical to [`encode_image`] of the same image.
pub struct ImageWriter {
    file: std::fs::File,
    hasher: Option<sha2::Sha256>,
    swapped: Vec<u8>,
    data_bytes_written: usize,
    data_bytes_expected: usize,
    path: std::path::PathBuf,
}

impl ImageWriter {
    /// Create `path` and write the header (computing a running SHA-256 digest).
    pub fn create(path: &Path, width: usize, height: usize, keys: &[(&str, Key, &str)], extra_cards: &[String]) -> Result<ImageWriter> {
        Self::create_with_digest(path, width, height, keys, extra_cards, true)
    }

    /// Create `path` and write the header, optionally skipping SHA-256 hashing
    /// when the caller does not report a file digest (e.g. `simulate.run`).
    pub fn create_with_digest(path: &Path, width: usize, height: usize, keys: &[(&str, Key, &str)], extra_cards: &[String], compute_digest: bool) -> Result<ImageWriter> {
        use sha2::Digest;
        use std::io::Write;
        let header = encode_header(width, height, keys, extra_cards)?;
        let mut file = std::fs::File::create(path).map_err(|e| Error::new(ErrorCode::IoError, format!("Cannot create {}: {e}", path.display())))?;
        file.write_all(&header).map_err(|e| Error::new(ErrorCode::IoError, format!("Cannot write {}: {e}", path.display())))?;
        let hasher = compute_digest.then(|| {
            let mut h = sha2::Sha256::new();
            h.update(&header);
            h
        });
        Ok(ImageWriter { file, hasher, swapped: Vec::new(), data_bytes_written: 0, data_bytes_expected: width * height * 8, path: path.to_path_buf() })
    }

    /// Append pixels given as little-endian f64 bytes (length a multiple of 8).
    pub fn push_le_f64_bytes(&mut self, le: &[u8]) -> Result<()> {
        use rayon::prelude::*;
        use sha2::Digest;
        use std::io::Write;
        if !le.len().is_multiple_of(8) || self.data_bytes_written + le.len() > self.data_bytes_expected {
            return Err(Error::internal("FITS pixel stream does not match the image shape."));
        }
        let ImageWriter { file, hasher, swapped, path, .. } = self;
        if swapped.capacity() < le.len() {
            *swapped = Vec::with_capacity(le.len());
        }
        // SAFETY: every byte in `0..le.len()` is overwritten below before any read.
        unsafe { swapped.set_len(le.len()) };
        swapped.par_chunks_mut(8 << 15).zip(le.par_chunks(8 << 15)).for_each(|(dst, src)| {
            for (d, s) in dst.as_chunks_mut::<8>().0.iter_mut().zip(src.as_chunks::<8>().0) {
                *d = u64::from_ne_bytes(*s).swap_bytes().to_ne_bytes();
            }
        });
        if let Some(h) = hasher {
            let (written, ()) = rayon::join(|| file.write_all(swapped), || h.update(&*swapped));
            written.map_err(|e| Error::new(ErrorCode::IoError, format!("Cannot write {}: {e}", path.display())))?;
        } else {
            file.write_all(swapped).map_err(|e| Error::new(ErrorCode::IoError, format!("Cannot write {}: {e}", path.display())))?;
        }
        self.data_bytes_written += le.len();
        Ok(())
    }

    /// Append native-endian `f64` pixels directly (for zero-read in-memory
    /// exports without copying through an intermediate byte buffer).
    pub fn push_f64s(&mut self, values: &[f64]) -> Result<()> {
        if cfg!(target_endian = "little") {
            // SAFETY: f64 slice viewed as little-endian bytes on a little-endian host.
            let le = unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, values.len() * 8) };
            self.push_le_f64_bytes(le)
        } else {
            let mut le = Vec::with_capacity(values.len() * 8);
            for v in values {
                le.extend_from_slice(&v.to_le_bytes());
            }
            self.push_le_f64_bytes(&le)
        }
    }

    /// Pad the data unit, flush, and return the SHA-256 hex digest (empty if disabled).
    pub fn finish(mut self) -> Result<String> {
        use sha2::Digest;
        use std::io::Write;
        if self.data_bytes_written != self.data_bytes_expected {
            return Err(Error::internal("FITS pixel stream ended before the image was complete."));
        }
        let pad = self.data_bytes_expected.div_ceil(RECORD) * RECORD - self.data_bytes_expected;
        let zeros = [0u8; RECORD];
        self.file.write_all(&zeros[..pad]).map_err(|e| Error::new(ErrorCode::IoError, format!("Cannot write {}: {e}", self.path.display())))?;
        self.file.flush().map_err(|e| Error::new(ErrorCode::IoError, format!("Cannot write {}: {e}", self.path.display())))?;
        Ok(match self.hasher {
            Some(mut h) => {
                h.update(&zeros[..pad]);
                hex_encode(&h.finalize())
            }
            None => String::new(),
        })
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

/// Encode a 64-bit float primary image HDU with the given keys and verbatim
/// extra cards (structural cards must already be filtered by the caller).
pub fn encode_image(image: &Image, keys: &[(&str, Key, &str)], extra_cards: &[String]) -> Result<Vec<u8>> {
    let header = encode_header(image.width, image.height, keys, extra_cards)?;
    let header_padded = header.len();
    let data_len = image.data.len() * 8;
    let data_padded = data_len.div_ceil(RECORD) * RECORD;
    let mut out = vec![0u8; header_padded + data_padded];
    out[..header_padded].copy_from_slice(&header);
    {
        use rayon::prelude::*;
        out[header_padded..header_padded + data_len].par_chunks_mut(8 << 15).zip(image.data.par_chunks(1 << 15)).for_each(|(dst, src)| {
            for (d, v) in dst.as_chunks_mut::<8>().0.iter_mut().zip(src) {
                *d = v.to_bits().to_be_bytes();
            }
        });
    }
    Ok(out)
}

/// Write `image` to a new file (the caller handles overwrite/atomic rename)
/// and return the SHA-256 hex digest of the bytes written.
pub fn write_image(path: &Path, image: &Image, keys: &[(&str, Key, &str)], extra_cards: &[String]) -> Result<String> {
    use sha2::Digest;
    let bytes = encode_image(image, keys, extra_cards)?;
    let (written, digest) = rayon::join(
        || std::fs::write(path, &bytes).map_err(|e| Error::new(ErrorCode::IoError, format!("Cannot write {}: {e}", path.display()))),
        || {
            let d = sha2::Sha256::digest(&bytes);
            let mut s = String::with_capacity(64);
            for b in d {
                s.push_str(&format!("{b:02x}"));
            }
            s
        },
    );
    written?;
    Ok(digest)
}

/// Reference writer through CFITSIO; kept to prove [`encode_image`] produces
/// identical bytes.
#[cfg(unix)]
#[doc(hidden)]
pub fn write_image_cfitsio(path: &Path, image: &Image, keys: &[(&str, Key, &str)], extra_cards: &[String]) -> Result<()> {
    let desc = ImageDescription { data_type: ImageType::Double, dimensions: &[image.height, image.width] };
    let mut f = FitsFile::create(path).with_custom_primary(&desc).open().map_err(|e| fits_err(e, path))?;
    let hdu = f.primary_hdu().map_err(|e| fits_err(e, path))?;
    hdu.write_image(&mut f, &image.data).map_err(|e| fits_err(e, path))?;
    for card in extra_cards {
        if is_structural(card) {
            continue;
        }
        let c = CString::new(card.as_str()).map_err(|_| Error::invalid("/header", "Header card contains a NUL byte."))?;
        let mut status = 0;
        unsafe {
            fitsio::sys::ffprec(f.as_raw(), c.as_ptr(), &mut status);
        }
        if status != 0 {
            return Err(Error::new(ErrorCode::IoError, format!("CFITSIO could not copy header card (status {status}): {card}")));
        }
    }
    for (name, value, comment) in keys {
        let r = match value {
            Key::Str(s) => hdu.write_key(&mut f, name, (s.as_str(), *comment)),
            Key::F64(v) => hdu.write_key(&mut f, name, (*v, *comment)),
            Key::I64(v) => hdu.write_key(&mut f, name, (*v, *comment)),
            Key::Bool(v) => hdu.write_key(&mut f, name, (*v as i64, *comment)),
        };
        r.map_err(|e| fits_err(e, path))?;
    }
    Ok(())
}

pub struct FitsImage {
    pub image: Image,
    pub hdu_index: usize,
    pub image_type: String,
    /// Non-structural header cards (80 characters each).
    pub cards: Vec<String>,
}

/// Read an image HDU: by index, by EXTNAME, or the first HDU with data.
pub fn read_image(path: &Path, hdu_index: Option<usize>, extname: Option<&str>) -> Result<FitsImage> {
    #[cfg(unix)]
    {
        read_image_cfitsio(path, hdu_index, extname)
    }
    #[cfg(not(unix))]
    {
        read_image_native(path, hdu_index, extname)
    }
}

#[cfg(unix)]
fn read_image_cfitsio(path: &Path, hdu_index: Option<usize>, extname: Option<&str>) -> Result<FitsImage> {
    if !path.is_file() {
        return Err(Error::new(ErrorCode::ArtifactNotFound, format!("FITS file {} does not exist.", path.display())));
    }
    let mut f = FitsFile::open(path).map_err(|e| fits_err(e, path))?;
    let n = f.num_hdus().map_err(|e| fits_err(e, path))?;
    let mut chosen = None;
    for i in 0..n {
        if hdu_index.is_some_and(|h| h != i) {
            continue;
        }
        let hdu = f.hdu(i).map_err(|e| fits_err(e, path))?;
        if let Some(name) = extname {
            let en: Option<String> = hdu.read_key(&mut f, "EXTNAME").ok();
            if en.as_deref().map(str::trim) != Some(name) {
                continue;
            }
        }
        if let HduInfo::ImageInfo { shape, image_type } = &hdu.info {
            if shape.len() == 2 && shape[0] > 0 && shape[1] > 0 {
                chosen = Some((i, shape.clone(), format!("{image_type:?}")));
                break;
            } else if hdu_index.is_some() || extname.is_some() {
                return Err(Error::new(ErrorCode::UnsupportedFormat, format!("HDU {i} is not a two-dimensional image (shape {shape:?}).")));
            }
        } else if hdu_index.is_some() || extname.is_some() {
            return Err(Error::new(ErrorCode::UnsupportedFormat, format!("HDU {i} is not an image HDU.")));
        }
    }
    let (idx, shape, image_type) = chosen.ok_or_else(|| Error::new(ErrorCode::UnsupportedFormat, "No two-dimensional image HDU matched the request."))?;
    let hdu = f.hdu(idx).map_err(|e| fits_err(e, path))?;
    let data: Vec<f64> = hdu.read_image(&mut f).map_err(|e| fits_err(e, path))?;
    let image = Image::new(shape[1], shape[0], data)?;
    // Collect header cards through the raw CFITSIO interface.
    let mut cards = Vec::new();
    unsafe {
        let raw = f.as_raw();
        let mut status = 0;
        let (mut nexist, mut nmore) = (0, 0);
        fitsio::sys::ffghsp(raw, &mut nexist, &mut nmore, &mut status);
        for k in 1..=nexist {
            let mut buf = [0 as std::os::raw::c_char; 81];
            fitsio::sys::ffgrec(raw, k, buf.as_mut_ptr(), &mut status);
            if status != 0 {
                break;
            }
            let card = CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned();
            if !is_structural(&card) {
                cards.push(card);
            }
        }
    }
    Ok(FitsImage { image, hdu_index: idx, image_type, cards })
}

#[cfg(any(not(unix), test))]
fn parse_fits_string(rhs: &str) -> Option<String> {
    let rest = rhs.trim_start().strip_prefix('\'')?;
    let mut out = String::new();
    let mut chars = rest.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\'' {
            if chars.peek() == Some(&'\'') {
                chars.next();
                out.push('\'');
            } else {
                return Some(out);
            }
        } else {
            out.push(c);
        }
    }
    Some(out)
}

#[cfg(any(not(unix), test))]
fn parse_fits_scalar(rhs: &str) -> &str {
    rhs.split('/').next().unwrap_or(rhs).trim()
}

#[cfg(any(not(unix), test))]
fn parse_fits_f64(rhs: &str) -> Option<f64> {
    let s = parse_fits_scalar(rhs);
    if s.contains('D') || s.contains('d') {
        s.replace(['D', 'd'], "E").parse().ok()
    } else {
        s.parse().ok()
    }
}

#[cfg(any(not(unix), test))]
fn parse_fits_i64(rhs: &str) -> Option<i64> {
    parse_fits_scalar(rhs).parse().ok()
}

#[cfg(any(not(unix), test))]
fn parse_fits_bool(rhs: &str) -> Option<bool> {
    match parse_fits_scalar(rhs) {
        "T" => Some(true),
        "F" => Some(false),
        _ => None,
    }
}

/// Match CFITSIO's `fits_get_img_equivtype` (`ffgiet`) effective image type name.
#[cfg(any(not(unix), test))]
fn equiv_image_type(bitpix: i32, bscale: f64, bzero: f64) -> &'static str {
    let base = match bitpix {
        8 => "UnsignedByte",
        16 => "Short",
        32 => "Long",
        64 => "LongLong",
        -32 => "Float",
        -64 => "Double",
        _ => unreachable!(),
    };
    if bscale == 1.0 && bzero == 0.0 {
        return base;
    }
    let (raw_min, raw_max) = match bitpix {
        8 => (0.0, 255.0),
        16 => (-32768.0, 32767.0),
        32 => (-2_147_483_648.0, 2_147_483_647.0),
        _ => return base,
    };
    let (min_val, max_val) = if bscale >= 0.0 {
        (bzero + bscale * raw_min, bzero + bscale * raw_max)
    } else {
        (bzero + bscale * raw_max, bzero + bscale * raw_min)
    };
    let bzero_int = bzero == 2_147_483_648.0 || (bzero.fract() == 0.0 && bzero >= i64::MIN as f64 && bzero < 2_147_483_648.0);
    let bscale_int = bscale.fract() == 0.0 && bscale >= i64::MIN as f64 && bscale <= i64::MAX as f64;
    if !bzero_int || !bscale_int {
        if bitpix == 8 || bitpix == 16 { "Float" } else { "Double" }
    } else if min_val == -128.0 && max_val == 127.0 {
        "Byte"
    } else if min_val >= -32768.0 && max_val <= 32767.0 {
        "Short"
    } else if min_val >= 0.0 && max_val <= 65535.0 {
        "UnsignedShort"
    } else if min_val >= -2_147_483_648.0 && max_val <= 2_147_483_647.0 {
        "Long"
    } else if min_val >= 0.0 && max_val < 4_294_967_296.0 {
        "UnsignedLong"
    } else {
        "Double"
    }
}

/// Pure-Rust FITS image reader supporting uncompressed and gzip-compressed
/// primary and `IMAGE` extension HDUs across all standard FITS `BITPIX` types,
/// `BSCALE`/`BZERO`, `BLANK`, `EXTNAME`, and non-structural header cards.
/// Used on Windows (where vendored CFITSIO requires pthreads) and cross-tested
/// directly against CFITSIO on Unix.
#[cfg(any(not(unix), test))]
fn read_image_native(path: &Path, hdu_index: Option<usize>, extname: Option<&str>) -> Result<FitsImage> {
    use std::collections::BTreeMap;
    use std::io::Read;

    if !path.is_file() {
        return Err(Error::new(ErrorCode::ArtifactNotFound, format!("FITS file {} does not exist.", path.display())));
    }
    let raw = std::fs::read(path).map_err(|e| Error::new(ErrorCode::IoError, format!("Cannot read {}: {e}", path.display())))?;
    let bytes = if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
        let mut dec = flate2::read::MultiGzDecoder::new(&raw[..]);
        let mut out = Vec::new();
        dec.read_to_end(&mut out).map_err(|e| Error::new(ErrorCode::IoError, format!("Cannot decompress gzipped FITS {}: {e}", path.display())))?;
        out
    } else {
        raw
    };

    let io_err = |msg: &str| Error::new(ErrorCode::IoError, format!("FITS error for {}: {msg}", path.display()));
    let mut offset = 0usize;
    let mut idx = 0usize;
    let mut saw_zimage = false;

    while offset < bytes.len() {
        let mut simple: Option<bool> = None;
        let mut xtension: Option<String> = None;
        let mut bitpix: Option<i32> = None;
        let mut naxis: Option<usize> = None;
        let mut naxes: BTreeMap<usize, usize> = BTreeMap::new();
        let mut pcount: u64 = 0;
        let mut gcount: u64 = 1;
        let mut bscale: f64 = 1.0;
        let mut bzero: f64 = 0.0;
        let mut blank: Option<i64> = None;
        let mut hdu_extname: Option<String> = None;
        let mut zimage = false;
        let mut cards: Vec<String> = Vec::new();
        let mut found_end = false;

        while offset + RECORD <= bytes.len() {
            let block = &bytes[offset..offset + RECORD];
            offset += RECORD;
            for card_bytes in block.as_chunks::<80>().0 {
                let card_str = String::from_utf8_lossy(card_bytes);
                if card_str.trim_end() == "END" {
                    found_end = true;
                    break;
                }
                if !is_structural(&card_str) {
                    cards.push(card_str.trim_end().to_string());
                }
                if card_str.get(8..10) == Some("= ") {
                    let key = card_str[..8].trim();
                    let rhs = &card_str[10..];
                    match key {
                        "SIMPLE" => simple = parse_fits_bool(rhs),
                        "XTENSION" => xtension = parse_fits_string(rhs),
                        "BITPIX" => bitpix = parse_fits_i64(rhs).and_then(|v| i32::try_from(v).ok()),
                        "NAXIS" => naxis = parse_fits_i64(rhs).and_then(|v| usize::try_from(v).ok()),
                        "PCOUNT" => {
                            if let Some(v) = parse_fits_i64(rhs).and_then(|v| u64::try_from(v).ok()) {
                                pcount = v;
                            }
                        }
                        "GCOUNT" => {
                            if let Some(v) = parse_fits_i64(rhs).and_then(|v| u64::try_from(v).ok()) {
                                gcount = v;
                            }
                        }
                        "BSCALE" => {
                            if let Some(v) = parse_fits_f64(rhs) {
                                bscale = v;
                            }
                        }
                        "BZERO" => {
                            if let Some(v) = parse_fits_f64(rhs) {
                                bzero = v;
                            }
                        }
                        "BLANK" => blank = parse_fits_i64(rhs),
                        "EXTNAME" => hdu_extname = parse_fits_string(rhs),
                        "ZIMAGE" => {
                            if parse_fits_bool(rhs) == Some(true) {
                                zimage = true;
                            }
                        }
                        _ if key.starts_with("NAXIS") && key.len() > 5 && key[5..].bytes().all(|b| b.is_ascii_digit()) => {
                            if let (Ok(axis), Some(dim)) = (key[5..].parse::<usize>(), parse_fits_i64(rhs).and_then(|v| usize::try_from(v).ok())) {
                                naxes.insert(axis, dim);
                            }
                        }
                        _ => {}
                    }
                }
            }
            if found_end {
                break;
            }
        }

        if !found_end {
            if idx == 0 {
                return Err(io_err("malformed FITS header (missing END card)"));
            }
            break;
        }
        if idx == 0 && simple != Some(true) {
            return Err(io_err("file does not begin with a valid FITS primary header (SIMPLE = T)"));
        }

        let bp = bitpix.ok_or_else(|| io_err("missing BITPIX keyword"))?;
        let elem_bytes: u64 = match bp {
            8 => 1,
            16 => 2,
            32 | -32 => 4,
            64 | -64 => 8,
            other => return Err(Error::new(ErrorCode::UnsupportedFormat, format!("Unsupported FITS BITPIX {other} in HDU {idx}."))),
        };
        let na = naxis.ok_or_else(|| io_err("missing NAXIS keyword"))?;
        let mut axis_dims = Vec::with_capacity(na);
        for axis in 1..=na {
            let dim = *naxes.get(&axis).ok_or_else(|| io_err("missing NAXISn keyword"))?;
            axis_dims.push(dim);
        }
        let axis_elems: u64 = if na == 0 {
            0
        } else {
            axis_dims.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d as u64)).ok_or_else(|| io_err("FITS axis dimensions overflow"))?
        };
        let raw_data_bytes = elem_bytes
            .checked_mul(gcount)
            .and_then(|v| v.checked_mul(pcount.checked_add(axis_elems)?))
            .ok_or_else(|| io_err("FITS HDU data size overflow"))?;
        let padded_data_bytes = raw_data_bytes.div_ceil(RECORD as u64) * RECORD as u64;
        let data_start = offset;
        let data_end = data_start.checked_add(usize::try_from(raw_data_bytes).map_err(|_| io_err("FITS data size exceeds address space"))?).ok_or_else(|| io_err("FITS offset overflow"))?;
        let next_offset = data_start.saturating_add(usize::try_from(padded_data_bytes).unwrap_or(usize::MAX));

        if zimage {
            saw_zimage = true;
        }

        let index_matches = hdu_index.is_none_or(|h| h == idx);
        let name_matches = extname.is_none_or(|want| hdu_extname.as_deref().map(str::trim) == Some(want));
        if index_matches && name_matches {
            let is_image_hdu = idx == 0 || xtension.as_deref().map(str::trim) == Some("IMAGE");
            if !is_image_hdu {
                if hdu_index.is_some() || extname.is_some() {
                    if zimage {
                        return Err(Error::new(
                            ErrorCode::UnsupportedFormat,
                            format!("HDU {idx} is a tile-compressed FITS image (ZIMAGE), which is not supported by the native FITS reader on this platform."),
                        ));
                    }
                    return Err(Error::new(ErrorCode::UnsupportedFormat, format!("HDU {idx} is not an image HDU.")));
                }
            } else if na == 2 && axis_dims[0] > 0 && axis_dims[1] > 0 {
                if data_end > bytes.len() {
                    return Err(io_err("unexpected end of file in FITS image data"));
                }
                let width = axis_dims[0];
                let height = axis_dims[1];
                let npix = width.checked_mul(height).ok_or_else(|| io_err("image dimensions overflow"))?;
                let slice = &bytes[data_start..data_end];
                let identity_scale = bscale == 1.0 && bzero == 0.0;
                let mut pixels = Vec::with_capacity(npix);
                match bp {
                    8 => {
                        for &b in slice.iter().take(npix) {
                            if blank == Some(b as i64) {
                                pixels.push(f64::NAN);
                            } else {
                                pixels.push((b as f64) * bscale + bzero);
                            }
                        }
                    }
                    16 => {
                        for chunk in slice.as_chunks::<2>().0.iter().take(npix) {
                            let v = i16::from_be_bytes(*chunk);
                            if blank == Some(v as i64) {
                                pixels.push(f64::NAN);
                            } else {
                                pixels.push((v as f64) * bscale + bzero);
                            }
                        }
                    }
                    32 => {
                        for chunk in slice.as_chunks::<4>().0.iter().take(npix) {
                            let v = i32::from_be_bytes(*chunk);
                            if blank == Some(v as i64) {
                                pixels.push(f64::NAN);
                            } else {
                                pixels.push((v as f64) * bscale + bzero);
                            }
                        }
                    }
                    64 => {
                        let unsigned_u64 = bscale == 1.0 && bzero == 9_223_372_036_854_775_808.0;
                        for chunk in slice.as_chunks::<8>().0.iter().take(npix) {
                            let v = i64::from_be_bytes(*chunk);
                            if blank == Some(v) {
                                pixels.push(f64::NAN);
                            } else if unsigned_u64 {
                                pixels.push((v.wrapping_sub(i64::MIN) as u64) as f64);
                            } else {
                                pixels.push((v as f64) * bscale + bzero);
                            }
                        }
                    }
                    -32 => {
                        for chunk in slice.as_chunks::<4>().0.iter().take(npix) {
                            let v = f32::from_be_bytes(*chunk) as f64;
                            pixels.push(if identity_scale { v } else { v * bscale + bzero });
                        }
                    }
                    -64 => {
                        for chunk in slice.as_chunks::<8>().0.iter().take(npix) {
                            let v = f64::from_be_bytes(*chunk);
                            pixels.push(if identity_scale { v } else { v * bscale + bzero });
                        }
                    }
                    _ => unreachable!(),
                }
                let image_type = equiv_image_type(bp, bscale, bzero);
                let image = Image::new(width, height, pixels)?;
                return Ok(FitsImage { image, hdu_index: idx, image_type: image_type.to_string(), cards });
            } else if hdu_index.is_some() || extname.is_some() {
                let shape_rev: Vec<usize> = axis_dims.iter().rev().copied().collect();
                return Err(Error::new(ErrorCode::UnsupportedFormat, format!("HDU {idx} is not a two-dimensional image (shape {shape_rev:?}).")));
            }
        }

        offset = next_offset;
        idx += 1;
    }

    if saw_zimage {
        return Err(Error::new(
            ErrorCode::UnsupportedFormat,
            "Only tile-compressed FITS image HDUs (ZIMAGE) were found, which are not supported by the native FITS reader on this platform.",
        ));
    }
    Err(Error::new(ErrorCode::UnsupportedFormat, "No two-dimensional image HDU matched the request."))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_non_square_with_headers() {
        let dir = std::env::temp_dir().join(format!("artpop-fits-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.fits");
        let _ = std::fs::remove_file(&p);
        let img = Image::new(3, 2, vec![0.0, 1.0, 2.0, 3.0, 4.5, -5.0]).unwrap();
        let digest = write_image(&p, &img, &[("BUNIT", Key::Str("counts".into()), "unit"), ("ZPT", Key::F64(27.0), "zero point")], &["OBSERVER= 'test'".to_string()]).unwrap();
        let bytes = std::fs::read(&p).unwrap();
        assert_eq!(bytes.len(), 2 * 2880);
        assert_eq!(digest, {
            use sha2::Digest;
            sha2::Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect::<String>()
        });
        let r = read_image(&p, None, None).unwrap();
        assert_eq!(r.image, img);
        assert!(r.cards.iter().any(|c| c.starts_with("BUNIT")));
        assert!(r.cards.iter().any(|c| c.starts_with("OBSERVER")));
        let r_native = read_image_native(&p, None, None).unwrap();
        assert_eq!(r_native.image, img);
        assert_eq!(r_native.hdu_index, r.hdu_index);
        assert_eq!(r_native.image_type, r.image_type);
        assert_eq!(r_native.cards, r.cards);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn native_reader_supports_gzip_and_extensions() {
        use flate2::Compression;
        use flate2::write::GzEncoder;
        use std::io::Write;

        let dir = std::env::temp_dir().join(format!("artpop-fits-native-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        // Build a multi-HDU FITS file: empty primary HDU (NAXIS=0) + i16 scaled IMAGE extension ("SCI").
        let mut fits_bytes = Vec::new();
        let mut h0 = vec![b' '; RECORD];
        let p_cards = [
            card("SIMPLE", "T", false, ""),
            card("BITPIX", "8", false, ""),
            card("NAXIS", "0", false, ""),
            card("EXTEND", "T", false, ""),
            pad_card("END"),
        ];
        for (i, c) in p_cards.iter().enumerate() {
            h0[i * 80..(i + 1) * 80].copy_from_slice(c);
        }
        fits_bytes.extend_from_slice(&h0);

        let mut h1 = vec![b' '; RECORD];
        let e_cards = [
            card("XTENSION", "'IMAGE   '", true, ""),
            card("BITPIX", "16", false, ""),
            card("NAXIS", "2", false, ""),
            card("NAXIS1", "3", false, ""),
            card("NAXIS2", "2", false, ""),
            card("PCOUNT", "0", false, ""),
            card("GCOUNT", "1", false, ""),
            card("EXTNAME", "'SCI     '", true, ""),
            card("BSCALE", "0.5", false, ""),
            card("BZERO", "10.0", false, ""),
            card("FILTER", "'LSST_r  '", true, "band"),
            pad_card("END"),
        ];
        for (i, c) in e_cards.iter().enumerate() {
            h1[i * 80..(i + 1) * 80].copy_from_slice(c);
        }
        fits_bytes.extend_from_slice(&h1);

        let mut data_block = vec![0u8; RECORD];
        for (i, &v) in [-2i16, 0, 4, 10, -20, 100].iter().enumerate() {
            data_block[i * 2..(i + 1) * 2].copy_from_slice(&v.to_be_bytes());
        }
        fits_bytes.extend_from_slice(&data_block);

        let plain = dir.join("multi.fits");
        std::fs::write(&plain, &fits_bytes).unwrap();
        let gz = dir.join("multi.fits.gz");
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&fits_bytes).unwrap();
        std::fs::write(&gz, enc.finish().unwrap()).unwrap();

        let want = vec![9.0, 10.0, 12.0, 15.0, 0.0, 60.0];
        for p in [&plain, &gz] {
            let r = read_image_native(p, None, Some("SCI")).unwrap();
            assert_eq!(r.hdu_index, 1);
            assert_eq!(r.image_type, "Float");
            assert_eq!((r.image.width, r.image.height), (3, 2));
            assert_eq!(r.image.data, want);
            assert!(r.cards.iter().any(|c| c.starts_with("FILTER") && c.contains("LSST_r")));
            // Auto-selecting skips empty primary HDU and picks HDU 1.
            let auto = read_image_native(p, None, None).unwrap();
            assert_eq!(auto.hdu_index, 1);
            assert_eq!(auto.image.data, want);
            // Explicitly requesting empty HDU 0 errors with UnsupportedFormat.
            let err = read_image_native(p, Some(0), None).err().unwrap();
            assert_eq!(err.code, ErrorCode::UnsupportedFormat);
        }

        // Cross-check against CFITSIO on Unix.
        #[cfg(unix)]
        {
            let cf = read_image_cfitsio(&plain, None, Some("SCI")).unwrap();
            let nat = read_image_native(&plain, None, Some("SCI")).unwrap();
            assert_eq!(nat.hdu_index, cf.hdu_index);
            assert_eq!(nat.image_type, cf.image_type);
            assert_eq!(nat.image, cf.image);
            assert_eq!(nat.cards, cf.cards);
        }

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn streaming_writer_matches_encode_image() {
        let dir = std::env::temp_dir().join(format!("artpop-fits-stream-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut st = artpop_core::rng::Seed(21).stream("fits", &[]);
        let (w, h) = (613usize, 377usize);
        let img = Image::new(w, h, (0..w * h).map(|_| st.uniform_range(-1e3, 1e3)).collect()).unwrap();
        let keys: Vec<(&str, Key, &str)> = vec![("BUNIT", Key::Str("counts".into()), "pixel unit"), ("ZPT", Key::F64(27.0), "zero point")];
        let extra = vec!["OBSERVER= 'test'".to_string()];
        let want = encode_image(&img, &keys, &extra).unwrap();
        let p = dir.join("stream.fits");
        let mut wr = ImageWriter::create(&p, w, h, &keys, &extra).unwrap();
        // SAFETY (test): little-endian host byte view of the pixel values.
        let le = unsafe { std::slice::from_raw_parts(img.data.as_ptr() as *const u8, img.data.len() * 8) };
        let mut off = 0;
        for size in [8 * 1000, 8 * 70_000, 8 * 3] {
            let end = (off + size).min(le.len());
            wr.push_le_f64_bytes(&le[off..end]).unwrap();
            off = end;
        }
        wr.push_le_f64_bytes(&le[off..]).unwrap();
        let digest = wr.finish().unwrap();
        let got = std::fs::read(&p).unwrap();
        assert!(got == want, "streamed bytes differ");
        use sha2::Digest;
        assert_eq!(digest, sha2::Sha256::digest(&want).iter().map(|b| format!("{b:02x}")).collect::<String>());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn double_formatting_matches_c_percent_15g() {
        let cases = [
            (27.0, "27."),
            (900.0, "900."),
            (4.0, "4."),
            (40627.3948706395, "40627.3948706395"),
            (0.000247309623421106, "0.000247309623421106"),
            (1e20, "1.0E+20"),
            (1.5e-7, "1.5E-07"),
            (0.1, "0.1"),
            (123456789012345.0, "123456789012345."),
            (1234567890123456.0, "1.23456789012346E+15"),
            (-0.0, "-0."),
            (0.0, "0."),
            (1.0 / 3.0, "0.333333333333333"),
            (-2.5, "-2.5"),
            (0.0001, "0.0001"),
            (0.00001, "1.0E-05"),
        ];
        for (v, want) in cases {
            assert_eq!(format_double(v), want, "{v}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn native_encoding_is_byte_identical_to_cfitsio() {
        let dir = std::env::temp_dir().join(format!("artpop-fits-cmp-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut st = artpop_core::rng::Seed(8).stream("fits", &[]);
        for (w, h) in [(3usize, 2usize), (361, 7), (101, 203)] {
            let img = Image::new(w, h, (0..w * h).map(|_| st.uniform_range(-1e6, 1e6) * if st.uniform() < 0.1 { 1e-9 } else { 1.0 }).collect()).unwrap();
            let keys: Vec<(&str, Key, &str)> = vec![
                ("BUNIT", Key::Str("flux (zpt=27)".into()), "pixel unit"),
                ("PLANE", Key::Str("image".into()), "artpop-rust plane"),
                ("ARTPOPID", Key::Str("61a855053f3a8cf59ca62dc8fd2de61df28c7f13cf8efebb2658053a2f83a149".into()), "artifact SHA-256"),
                ("ARTPOPV", Key::Str("artpop-rust 0.1.0".into()), "engine"),
                ("ALGPROF", Key::Str("rust-v1".into()), "algorithm profile"),
                ("BANDPASS", Key::Str("LSST_i".into()), "filter"),
                ("ZPT", Key::F64(27.0), "magnitude zero point"),
                ("EXPTIME", Key::F64(900.0), "exposure [s]"),
                ("SKYCNTS", Key::F64(40627.3948706395), "sky counts per pixel"),
                ("CALIB", Key::F64(0.000247309623421106), "flux per count"),
                ("RDNOISE", Key::F64(4.0), "read noise [e-]"),
                ("BIGNUM", Key::F64(1.0e20), "exponent form"),
                ("TINY", Key::F64(1.5e-7), "negative exponent"),
                ("THIRD", Key::F64(1.0 / 3.0), "repeating"),
                ("NEG", Key::F64(-1234.5678), ""),
                ("QUOTE", Key::Str("it's".into()), "doubled quote"),
                ("COUNT", Key::I64(-42), "integer"),
                ("FLAG", Key::Bool(true), "logical as integer"),
                ("PIXCONV", Key::Str("pixel-centers-v1".into()), "pixel coordinate convention"),
                ("LONGCOMM", Key::Str("v".into()), "a comment that is long enough to be truncated at the eightieth column of the card"),
            ];
            let extra = vec!["OBSERVER= 'test'".to_string(), "HISTORY embedded card".to_string(), format!("{:<80}", "CRVAL1  =                  1.5 / wcs")];
            let ours = encode_image(&img, &keys, &extra).unwrap();
            let p = dir.join(format!("ref-{w}x{h}.fits"));
            let _ = std::fs::remove_file(&p);
            write_image_cfitsio(&p, &img, &keys, &extra).unwrap();
            let theirs = std::fs::read(&p).unwrap();
            assert_eq!(ours.len(), theirs.len());
            for (i, (a, b)) in ours.chunks(80).zip(theirs.chunks(80)).enumerate().take(ours.len().div_ceil(2880).min(2) * 36) {
                assert_eq!(String::from_utf8_lossy(a), String::from_utf8_lossy(b), "card {i} of {w}x{h}");
            }
            assert!(ours == theirs, "{w}x{h} data differs");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
