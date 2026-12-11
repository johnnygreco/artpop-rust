//! MIST v2.5 (default, alpha-enhanced; Dotter et al. 2026) and v1.2 (ArtPop 0.1.2
//! parity) isochrone parsing, grid selection, and 1D/2D composition interpolation.
//!
//! The parser streams over text and fully parses only the selected age block.
//! Age selection uses exact integer indices of the nominal grid
//! (5.0 to 10.3 in steps of 0.05, 107 ages), so the literal endpoint 10.3 is
//! accepted. Off-grid `[Fe/H]` (and `[a/Fe]` in v2.5) uses row-wise linear
//! interpolation with tail extension; all corners share the same rotation and
//! version, and EEP correspondence is checked and reported.

use crate::error::{Error, ErrorCode, Result};
use serde::{Deserialize, Serialize};

pub const DEFAULT_MIST_VERSION: &str = "2.5";
pub const MIST_VERSION: &str = "2.5";
pub const AGE_GRID_START: f64 = 5.0;
pub const AGE_GRID_STEP: f64 = 0.05;
pub const AGE_GRID_LEN: usize = 107;
pub const ROTATIONS: [f64; 2] = [0.0, 0.4];

/// Supported MIST model grid versions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MistVersion {
    V2_5,
    V1_2,
}

impl MistVersion {
    pub fn as_str(self) -> &'static str {
        match self {
            MistVersion::V2_5 => "2.5",
            MistVersion::V1_2 => "1.2",
        }
    }

    pub fn parse(raw: &str, pointer: &str) -> Result<Self> {
        match raw.trim().trim_start_matches(['v', 'V']) {
            "2.5" => Ok(MistVersion::V2_5),
            "1.2" => Ok(MistVersion::V1_2),
            other => Err(Error::invalid(pointer, format!("Unsupported MIST version '{other}'; expected \"2.5\" (default) or \"1.2\"."))
                .with_details(serde_json::json!({ "supported": ["2.5", "1.2"] }))),
        }
    }
}

/// Official MIST v2.5 photometric system archive names on `mist.science/data/tarballs_v2.5/isos/`.
pub const V2_5_SYSTEMS: &[&str] = &[
    "CFHTugriz",
    "DECam",
    "GALEX",
    "HST_ACS_HRC",
    "HST_ACS_WFC",
    "HST_WFC3",
    "HST_WFPC2",
    "JWST",
    "NIRISS",
    "LSST",
    "PanSTARRS",
    "SDSSugriz",
    "SkyMapper",
    "SPITZER",
    "SPLUS",
    "HSC",
    "IPHAS",
    "Swift",
    "UBVRIplus",
    "UKIDSS",
    "UVIT",
    "VISTA",
    "WashDDOuvby",
    "Roman",
    "WISE",
];

/// Resolve a user-supplied photometric system name to its canonical MIST v2.5 archive name.
pub fn canonical_v2_5_system(name: &str) -> Option<&'static str> {
    let trimmed = name.trim();
    if let Some(&exact) = V2_5_SYSTEMS.iter().find(|s| s.eq_ignore_ascii_case(trimmed)) {
        return Some(exact);
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "wfirst" | "roman_wfi" | "roman-wfi" | "roman_ab" => Some("Roman"),
        "hst_acswf" | "acswf" | "acs_wfc" => Some("HST_ACS_WFC"),
        "hst_acshr" | "acshr" | "acs_hrc" => Some("HST_ACS_HRC"),
        "rubin" | "rubin_lsst" | "rubin/lsst" => Some("LSST"),
        "jwst_nircam" | "nircam" | "jwst/nircam" => Some("JWST"),
        "jwst_niriss" | "jwst/niriss" => Some("NIRISS"),
        "subaru_hsc" | "hypersuprimecam" => Some("HSC"),
        "spitzer_irac" | "spitzer-irac" => Some("SPITZER"),
        "s-plus" => Some("SPLUS"),
        "sdss" => Some("SDSSugriz"),
        "cfht" | "cfht_megacam" => Some("CFHTugriz"),
        _ => None,
    }
}

/// `[Fe/H]` grid for MIST v1.2 (ArtPop parity: 13 values from -3.0 to +0.5).
pub fn feh_grid() -> Vec<f64> {
    feh_grid_for(MistVersion::V1_2)
}

/// `[Fe/H]` grid for a specific MIST version.
/// - v1.2: 13 values (`-3.0, -2.5, -2.0..=+0.5` in 0.25 dex steps)
/// - v2.5: 15 values (`-4.0, -3.5, -3.0, -2.5, -2.0..=+0.5` in 0.25 dex steps)
pub fn feh_grid_for(ver: MistVersion) -> Vec<f64> {
    match ver {
        MistVersion::V1_2 => {
            let mut g = vec![-3.0, -2.5];
            for i in 0..11 {
                g.push(-2.0 + 0.25 * i as f64);
            }
            g
        }
        MistVersion::V2_5 => {
            let mut g = vec![-4.0, -3.5, -3.0, -2.5];
            for i in 0..11 {
                g.push(-2.0 + 0.25 * i as f64);
            }
            g
        }
    }
}

/// `[a/Fe]` grid for a specific MIST version.
pub fn afe_grid_for(ver: MistVersion) -> Vec<f64> {
    match ver {
        MistVersion::V1_2 => vec![0.0],
        MistVersion::V2_5 => vec![-0.2, 0.0, 0.2, 0.4, 0.6],
    }
}

/// Return `false` for compositions explicitly omitted from the MIST grid
/// (Dotter et al. 2026 excludes `[Fe/H] = +0.50, [a/Fe] = +0.60` due to `Z > 0.1`).
pub fn has_grid_point(ver: MistVersion, feh: f64, afe: f64) -> bool {
    match ver {
        MistVersion::V1_2 => (afe - 0.0).abs() < 1e-6,
        MistVersion::V2_5 => !((feh - 0.5).abs() < 1e-6 && (afe - 0.6).abs() < 1e-6),
    }
}

pub fn nominal_age(index: usize) -> f64 {
    AGE_GRID_START + AGE_GRID_STEP * index as f64
}

/// Nearest nominal grid index, ties toward the lower age.
pub fn age_index(log_age: f64) -> Result<usize> {
    let lo = AGE_GRID_START;
    let hi = nominal_age(AGE_GRID_LEN - 1);
    if !log_age.is_finite() || log_age < lo - 1e-9 || log_age > hi + 1e-9 {
        return Err(Error::domain("/log_age_yr", format!("log10(age/yr) = {log_age} is outside the MIST grid [{lo}, {hi}]."))
            .with_details(serde_json::json!({ "minimum": lo, "maximum": hi, "step": AGE_GRID_STEP })));
    }
    let t = (log_age - lo) / AGE_GRID_STEP;
    let i = t.floor().clamp(0.0, (AGE_GRID_LEN - 1) as f64) as usize;
    let j = (i + 1).min(AGE_GRID_LEN - 1);
    let (di, dj) = ((log_age - nominal_age(i)).abs(), (log_age - nominal_age(j)).abs());
    Ok(if dj < di - 1e-12 { j } else { i })
}

/// MIST v1.2 `.iso.cmd` filename (kept for ArtPop 0.1.2 compatibility).
pub fn file_name(feh: f64, rotation: f64, system: &str) -> String {
    file_name_for(MistVersion::V1_2, feh, 0.0, rotation, system)
}

/// Exact per-composition isochrone filename for MIST v1.2 or v2.5.
pub fn file_name_for(ver: MistVersion, feh: f64, afe: f64, rotation: f64, system: &str) -> String {
    match ver {
        MistVersion::V1_2 => {
            let sign = if feh < -1e-9 { 'm' } else { 'p' };
            format!("MIST_v1.2_feh_{sign}{:.2}_afe_p0.0_vvcrit{rotation:.1}_{system}.iso.cmd", feh.abs())
        }
        MistVersion::V2_5 => {
            let f_sign = if feh < -1e-9 { 'm' } else { 'p' };
            let f_code = (feh.abs() * 100.0).round() as u32;
            let a_sign = if afe < -1e-9 { 'm' } else { 'p' };
            let a_code = (afe.abs() * 10.0).round() as u32;
            format!("feh_{f_sign}{f_code:03}_afe_{a_sign}{a_code}_vvcrit{rotation:.1}_full.iso.{system}")
        }
    }
}

/// Parse a MIST v2.5 filename (`feh_m150_afe_p4_vvcrit0.4_full.iso.Roman`) -> `(feh, afe, rotation, system)`.
pub fn parse_v2_5_filename(name: &str) -> Option<(f64, f64, f64, String)> {
    let rest = name.strip_prefix("feh_")?;
    let (feh_tok, rest) = rest.split_once("_afe_")?;
    let (afe_tok, rest) = rest.split_once("_vvcrit")?;
    let (rot_tok, sys) = rest.split_once("_full.iso.")?;
    if sys.is_empty() {
        return None;
    }
    let parse_signed = |tok: &str, scale: f64| -> Option<f64> {
        let mut chars = tok.chars();
        let sign = match chars.next()? {
            'm' => -1.0,
            'p' => 1.0,
            _ => return None,
        };
        let n: u32 = chars.as_str().parse().ok()?;
        let val = sign * (n as f64) / scale;
        Some(if val == 0.0 { 0.0 } else { val })
    };
    let feh = parse_signed(feh_tok, 100.0)?;
    let afe = parse_signed(afe_tok, 10.0)?;
    let rot: f64 = rot_tok.parse().ok()?;
    Some((feh, afe, rot, sys.to_string()))
}

pub fn grid_directory(rotation: f64, system: &str) -> String {
    grid_directory_for(MistVersion::V1_2, rotation, system)
}

pub fn grid_directory_for(ver: MistVersion, rotation: f64, system: &str) -> String {
    match ver {
        MistVersion::V1_2 => format!("MIST_v1.2_vvcrit{rotation:.1}_{system}"),
        MistVersion::V2_5 => format!("MIST_v2.5_{system}"),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Header {
    pub mist_version: String,
    pub mesa_revision: String,
    pub photometric_system: String,
    pub y_init: f64,
    pub z_init: f64,
    pub feh: f64,
    pub afe: f64,
    pub v_vcrit: f64,
    pub num_ages: usize,
    pub av: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rv: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Block {
    pub log_age: f64,
    pub columns: Vec<String>,
    /// `[column][row]`
    pub data: Vec<Vec<f64>>,
}

impl Block {
    pub fn column(&self, name: &str) -> Option<&[f64]> {
        self.columns.iter().position(|c| c == name).map(|i| self.data[i].as_slice())
    }

    pub fn rows(&self) -> usize {
        self.data.first().map_or(0, |c| c.len())
    }
}

/// Non-photometric stellar structure / evolutionary columns present in MIST v1.2 and v2.5 tables.
const NON_FILTER_COLUMNS: &[&str] = &[
    "EEP",
    "log10_isochrone_age_yr",
    "initial_mass",
    "star_mass",
    "log_Teff",
    "log_R",
    "log_g",
    "log_L",
    "[Fe/H]_init",
    "[Fe/H]",
    "phase",
];

/// Return all photometric filter columns present in a MIST block (works across all v1.2 and v2.5 systems).
pub fn filter_columns(block: &Block) -> Vec<String> {
    block
        .columns
        .iter()
        .filter(|c| !NON_FILTER_COLUMNS.contains(&c.as_str()))
        .cloned()
        .collect()
}

fn corrupt(line: usize, msg: impl Into<String>) -> Error {
    Error::new(ErrorCode::DataCorrupt, msg).with_details(serde_json::json!({ "line": line + 1 }))
}

fn last_value(line: &str, n: usize) -> Result<f64> {
    line.split_whitespace().last().and_then(|v| v.parse().ok()).ok_or_else(|| corrupt(n, format!("Expected a numeric value at the end of: {line}")))
}

fn values_after_eq(line: &str, n: usize) -> Result<Vec<f64>> {
    let rhs = line.split_once('=').map(|(_, v)| v).ok_or_else(|| corrupt(n, format!("Expected '=' in header line: {line}")))?;
    let vals: Vec<f64> = rhs.split_whitespace().map(|tok| tok.parse::<f64>().map_err(|_| corrupt(n, format!("Invalid number '{tok}' in: {line}")))).collect::<Result<_>>()?;
    if vals.is_empty() {
        return Err(corrupt(n, format!("Expected numeric value after '=' in: {line}")));
    }
    Ok(vals)
}

pub fn parse_header(text: &str) -> Result<Header> {
    let lines: Vec<&str> = text.lines().take(10).collect();
    if lines.len() < 10 || !lines[0].starts_with("# MIST version number") {
        return Err(corrupt(0, "Not a MIST isochrone file (missing '# MIST version number' header)."));
    }
    let after_eq = |l: &str| l.split_once('=').map(|(_, v)| v.trim().to_string()).unwrap_or_default();
    let abun: Vec<f64> = lines[5].trim_start_matches('#').split_whitespace().map(|v| v.parse().map_err(|_| corrupt(5, "Bad abundance line"))).collect::<Result<_>>()?;
    if abun.len() != 5 {
        return Err(corrupt(5, "Abundance line must contain Yinit, Zinit, [Fe/H], [a/Fe], v/vcrit."));
    }
    // v1.2: `# extinction: Av = 0.000`; v2.5: `# extinction:   Av, Rv =  0.000 0.000`
    let ext = values_after_eq(lines[8], 8)?;
    Ok(Header {
        mist_version: after_eq(lines[0]),
        mesa_revision: after_eq(lines[1]),
        photometric_system: after_eq(lines[2]),
        y_init: abun[0],
        z_init: abun[1],
        feh: abun[2],
        afe: abun[3],
        v_vcrit: abun[4],
        num_ages: last_value(lines[7], 7)? as usize,
        av: ext[0],
        rv: ext.get(1).copied(),
    })
}

/// Parse the header, list every block age, and fully parse the block nearest
/// to `log_age` (first minimum on ties, as ArtPop's `age_index`). Streams byte
/// offsets without allocating a `Vec<&str>` of all lines in the file.
pub fn read_nearest_block(text: &str, log_age: f64) -> Result<(Header, Vec<f64>, Block)> {
    let header = parse_header(text)?;
    let bytes = text.as_bytes();
    let len = bytes.len();
    // Advance past the 10-line file header.
    let mut pos = 0usize;
    let mut line_no = 0usize;
    let step = |pos: &mut usize, line_no: &mut usize| -> Option<(&str, usize, usize)> {
        if *pos >= len {
            return None;
        }
        let start = *pos;
        let idx = *line_no;
        let rel_end = bytes[start..].iter().position(|&b| b == b'\n').unwrap_or(len - start);
        let end = start + rel_end;
        *pos = if end < len { end + 1 } else { len };
        *line_no += 1;
        let slice = if end > start && bytes[end - 1] == b'\r' { &text[start..end - 1] } else { &text[start..end] };
        Some((slice, start, idx))
    };
    while line_no < 10 && step(&mut pos, &mut line_no).is_some() {}
    // (age, data_start_offset, data_start_line_no, rows, columns)
    let mut blocks: Vec<(f64, usize, usize, usize, Vec<String>)> = Vec::with_capacity(header.num_ages);
    while let Some((l, _, idx)) = step(&mut pos, &mut line_no) {
        if l.starts_with("# number of EEPs") {
            let nums: Vec<usize> = l.split('=').nth(1).unwrap_or("").split_whitespace().filter_map(|v| v.parse().ok()).collect();
            if nums.len() != 2 {
                return Err(corrupt(idx, "Malformed '# number of EEPs, cols' line."));
            }
            let (rows, cols) = (nums[0], nums[1]);
            // Skip index line i+1, read column header at i+2.
            if step(&mut pos, &mut line_no).is_none() {
                return Err(corrupt(idx, "Truncated block header."));
            }
            let (hdr, _, hdr_idx) = step(&mut pos, &mut line_no).ok_or_else(|| corrupt(idx, "Truncated block header."))?;
            let columns: Vec<String> = hdr.trim_start_matches('#').split_whitespace().map(String::from).collect();
            if columns.len() != cols {
                return Err(corrupt(hdr_idx, format!("Header lists {} columns but the block declares {cols}.", columns.len())));
            }
            if rows == 0 {
                return Err(corrupt(idx, "Truncated age block."));
            }
            let (first_line, first_off, first_no) = step(&mut pos, &mut line_no).ok_or_else(|| corrupt(idx, "Truncated age block."))?;
            let age: f64 = first_line.split_whitespace().nth(1).and_then(|v| v.parse().ok()).ok_or_else(|| corrupt(first_no, "Missing age column."))?;
            // Skip remaining `rows - 1` data lines without parsing them.
            for _ in 1..rows {
                if step(&mut pos, &mut line_no).is_none() {
                    return Err(corrupt(idx, "Truncated age block."));
                }
            }
            blocks.push((age, first_off, first_no, rows, columns));
        }
    }
    if blocks.len() != header.num_ages {
        return Err(Error::new(ErrorCode::DataCorrupt, format!("Header declares {} ages but {} blocks were found.", header.num_ages, blocks.len())));
    }
    let ages: Vec<f64> = blocks.iter().map(|b| b.0).collect();
    let mut best = 0;
    for (k, a) in ages.iter().enumerate() {
        if (a - log_age).abs() < (ages[best] - log_age).abs() {
            best = k;
        }
    }
    let (age, first_off, first_no, rows, columns) = blocks.swap_remove(best);
    let mut data = vec![Vec::with_capacity(rows); columns.len()];
    for (r, line) in text[first_off..].lines().take(rows).enumerate() {
        let mut n = 0;
        for (c, tok) in line.split_whitespace().enumerate() {
            if c >= columns.len() {
                return Err(corrupt(first_no + r, "Row has more values than columns."));
            }
            data[c].push(tok.parse::<f64>().map_err(|_| corrupt(first_no + r, format!("Invalid number '{tok}'.")))?);
            n += 1;
        }
        if n != columns.len() {
            return Err(corrupt(first_no + r, format!("Row has {n} values; expected {}.", columns.len())));
        }
    }
    Ok((header, ages, Block { log_age: age, columns, data }))
}

#[derive(Debug, Clone, Serialize)]
pub struct FehInterpolation {
    pub feh_low: f64,
    pub feh_high: f64,
    pub weight: f64,
    pub rows_low: usize,
    pub rows_high: usize,
    pub extrapolated_tail_rows: usize,
    pub extended_endpoint: Option<&'static str>,
    pub eep_mismatched_rows: usize,
}

/// ArtPop `_interp_on_feh` (also used along `[a/Fe]` in MIST v2.5): extend the
/// shorter table with the longer table's tail increments, then interpolate
/// every column row by row. EEP is truncated to an integer as upstream.
pub fn interpolate_feh(lo: &Block, hi: &Block, feh_low: f64, feh_high: f64, feh: f64) -> Result<(Block, FehInterpolation)> {
    if lo.columns != hi.columns {
        return Err(Error::new(ErrorCode::ModelAlignment, "MIST tables at neighboring grid points have different columns."));
    }
    let w = (feh - feh_low) / (feh_high - feh_low);
    let (n0, n1) = (lo.rows(), hi.rows());
    let extend = |short: &Block, long: &Block| -> Vec<Vec<f64>> {
        let ns = short.rows();
        short
            .data
            .iter()
            .zip(&long.data)
            .map(|(s, l)| {
                let mut v = s.clone();
                for r in ns..l.len() {
                    v.push(s[ns - 1] + (l[r] - l[ns - 1]));
                }
                v
            })
            .collect()
    };
    let (y0, y1, ext) = if n0 < n1 {
        (extend(lo, hi), hi.data.clone(), Some("low"))
    } else if n0 > n1 {
        (lo.data.clone(), extend(hi, lo), Some("high"))
    } else {
        (lo.data.clone(), hi.data.clone(), None)
    };
    let eep_col = lo.columns.iter().position(|c| c == "EEP");
    let overlap = n0.min(n1);
    let mismatched = eep_col.map_or(0, |c| (0..overlap).filter(|r| lo.data[c][*r] != hi.data[c][*r]).count());
    let mut data = Vec::with_capacity(y0.len());
    for (c, (a, b)) in y0.iter().zip(&y1).enumerate() {
        let mut col: Vec<f64> = a.iter().zip(b).map(|(p, q)| p * (1.0 - w) + q * w).collect();
        if Some(c) == eep_col {
            for v in &mut col {
                *v = v.trunc();
            }
        }
        data.push(col);
    }
    let info = FehInterpolation {
        feh_low,
        feh_high,
        weight: w,
        rows_low: n0,
        rows_high: n1,
        extrapolated_tail_rows: n0.abs_diff(n1),
        extended_endpoint: ext,
        eep_mismatched_rows: mismatched,
    };
    Ok((Block { log_age: lo.log_age, columns: lo.columns.clone(), data }, info))
}

/// PARSEC CMD table: columns named by the header line whose second token
/// contains `Zini`; numeric rows are all non-comment lines.
pub fn parse_parsec(text: &str) -> Result<(Vec<String>, Vec<Vec<f64>>)> {
    let mut names: Option<Vec<String>> = None;
    for line in text.lines() {
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.len() > 1 && toks[0].starts_with('#') && toks[1].contains("Zini") {
            names = Some(toks[1..].iter().map(|s| s.to_string()).collect());
            break;
        }
    }
    let names = names.ok_or_else(|| Error::new(ErrorCode::DataCorrupt, "No PARSEC header line containing 'Zini' was found."))?;
    let mut cols = vec![Vec::new(); names.len()];
    for (n, line) in text.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let vals: Vec<&str> = t.split_whitespace().collect();
        if vals.len() != names.len() {
            return Err(corrupt(n, format!("PARSEC row has {} values; header has {} columns.", vals.len(), names.len())));
        }
        for (c, v) in vals.iter().enumerate() {
            cols[c].push(v.parse::<f64>().map_err(|_| corrupt(n, format!("Invalid number '{v}'.")))?);
        }
    }
    if cols[0].is_empty() {
        return Err(Error::new(ErrorCode::DataCorrupt, "PARSEC file contains no data rows."));
    }
    Ok((names, cols))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn age_grid_indices() {
        assert_eq!(age_index(5.0).unwrap(), 0);
        assert_eq!(age_index(10.3).unwrap(), 106);
        assert_eq!(age_index(10.0).unwrap(), 100);
        assert_eq!(age_index(8.524).unwrap(), 70);
        assert_eq!(age_index(8.525).unwrap(), 70, "tie goes to the lower age");
        assert!(age_index(10.31).is_err());
        assert_eq!(file_name(-1.0, 0.4, "LSST"), "MIST_v1.2_feh_m1.00_afe_p0.0_vvcrit0.4_LSST.iso.cmd");
        assert_eq!(file_name(0.0, 0.0, "HSC"), "MIST_v1.2_feh_p0.00_afe_p0.0_vvcrit0.0_HSC.iso.cmd");
        assert_eq!(feh_grid().len(), 13);
    }

    #[test]
    fn mist_v2_5_filenames_grids_and_header() {
        assert_eq!(feh_grid_for(MistVersion::V2_5).len(), 15);
        assert!(!feh_grid_for(MistVersion::V2_5).contains(&-2.75));
        assert!(!feh_grid_for(MistVersion::V2_5).contains(&-2.25));
        assert_eq!(afe_grid_for(MistVersion::V2_5), vec![-0.2, 0.0, 0.2, 0.4, 0.6]);
        assert!(!has_grid_point(MistVersion::V2_5, 0.5, 0.6));
        assert!(has_grid_point(MistVersion::V2_5, 0.5, 0.4));
        assert_eq!(
            file_name_for(MistVersion::V2_5, -1.5, 0.4, 0.4, "Roman"),
            "feh_m150_afe_p4_vvcrit0.4_full.iso.Roman"
        );
        assert_eq!(
            file_name_for(MistVersion::V2_5, 0.0, -0.2, 0.0, "HST_ACS_WFC"),
            "feh_p000_afe_m2_vvcrit0.0_full.iso.HST_ACS_WFC"
        );
        assert_eq!(
            parse_v2_5_filename("feh_m025_afe_m2_vvcrit0.0_full.iso.Roman"),
            Some((-0.25, -0.2, 0.0, "Roman".into()))
        );
        assert_eq!(canonical_v2_5_system("WFIRST"), Some("Roman"));
        assert_eq!(canonical_v2_5_system("HST_ACSWF"), Some("HST_ACS_WFC"));
        assert_eq!(canonical_v2_5_system("Rubin"), Some("LSST"));

        let hdr = "\
# MIST version number  = 2.5
# MESA revision number =    11701
# photometric system   = Roman (AB)
# --------------------------------------------------------------------------------------
#  Yinit        Zinit   [Fe/H]   [a/Fe]  v/vcrit
# 0.2582  7.07035E-03    -0.25    -0.20     0.00
# --------------------------------------------------------------------------------------
# number of isochrones =   107
# extinction:   Av, Rv =  0.000 3.100
# --------------------------------------------------------------------------------------
";
        let parsed = parse_header(hdr).unwrap();
        assert_eq!(parsed.mist_version, "2.5");
        assert_eq!(parsed.photometric_system, "Roman (AB)");
        assert_eq!(parsed.feh, -0.25);
        assert_eq!(parsed.afe, -0.20);
        assert_eq!(parsed.av, 0.0);
        assert_eq!(parsed.rv, Some(3.1));
    }

    #[test]
    fn tail_extension_matches_upstream_rule() {
        let lo = Block { log_age: 9.0, columns: vec!["EEP".into(), "m".into()], data: vec![vec![1.0, 2.0], vec![10.0, 20.0]] };
        let hi = Block { log_age: 9.0, columns: vec!["EEP".into(), "m".into()], data: vec![vec![1.0, 2.0, 3.0], vec![11.0, 21.0, 26.0]] };
        let (b, info) = interpolate_feh(&lo, &hi, -1.0, -0.75, -0.875).unwrap();
        // lo extended: 20 + (26 - 21) = 25 -> mean with 26 = 25.5
        assert_eq!(b.data[1], vec![10.5, 20.5, 25.5]);
        assert_eq!(b.data[0], vec![1.0, 2.0, 3.0]);
        assert_eq!(info.extrapolated_tail_rows, 1);
    }
}
