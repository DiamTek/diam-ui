// diam-ui
// Copyright (C) 2026 DiamTek / Alexéy Shishkin
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU Affero General Public License as
// published by the Free Software Foundation, either version 3 of the
// License, or (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License
// along with this program.  If not, see [https://www.gnu.org/licenses/](https://www.gnu.org/licenses/).

//! Bounded zero-copy OpenType/TrueType binary table parser.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use diam_ui_core::error::DiamUiError;

/// Maximum permitted contour points per glyph (security bound against `DoS` fonts).
pub const MAX_CONTOUR_POINTS: usize = 8_192;

/// Maximum permitted recursion depth for compound glyphs.
pub const MAX_COMPOUND_DEPTH: usize = 8;

/// Single point on a TrueType quadratic contour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutlinePoint {
    /// X coordinate in font design units.
    pub x: i16,
    /// Y coordinate in font design units.
    pub y: i16,
    /// `true` if the point lies on the curve, `false` if it is a quadratic control point.
    pub on_curve: bool,
}

/// Decoded outline for a single glyph in font design units.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GlyphOutline {
    /// Bounding box `[x_min, y_min, x_max, y_max]`.
    pub bounds: [i16; 4],
    /// Flat list of contour points.
    pub points: Vec<OutlinePoint>,
    /// Inclusive end-point index of each closed contour.
    pub contour_ends: Vec<usize>,
}

/// Horizontal metrics for a single glyph in font design units.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GlyphMetrics {
    /// Advance width in font design units.
    pub advance_width: u16,
    /// Left side bearing in font design units.
    pub left_side_bearing: i16,
}

#[derive(Clone, Copy)]
struct TableRange {
    offset: usize,
    length: usize,
}

#[derive(Clone, Copy)]
struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_u8(&mut self) -> Result<u8, DiamUiError> {
        let b = *self.data.get(self.pos).ok_or(DiamUiError::InvalidFont)?;
        self.pos = self.pos.checked_add(1).ok_or(DiamUiError::InvalidFont)?;
        Ok(b)
    }

    fn read_i8(&mut self) -> Result<i8, DiamUiError> {
        Ok(self.read_u8()?.cast_signed())
    }

    fn read_u16(&mut self) -> Result<u16, DiamUiError> {
        let end = self.pos.checked_add(2).ok_or(DiamUiError::InvalidFont)?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or(DiamUiError::InvalidFont)?;
        let arr = <[u8; 2]>::try_from(slice).map_err(|_| DiamUiError::InvalidFont)?;
        self.pos = end;
        Ok(u16::from_be_bytes(arr))
    }

    fn read_i16(&mut self) -> Result<i16, DiamUiError> {
        Ok(self.read_u16()?.cast_signed())
    }

    fn read_u32(&mut self) -> Result<u32, DiamUiError> {
        let end = self.pos.checked_add(4).ok_or(DiamUiError::InvalidFont)?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or(DiamUiError::InvalidFont)?;
        let arr = <[u8; 4]>::try_from(slice).map_err(|_| DiamUiError::InvalidFont)?;
        self.pos = end;
        Ok(u32::from_be_bytes(arr))
    }

    fn seek(&mut self, offset: usize) -> Result<(), DiamUiError> {
        if offset > self.data.len() {
            return Err(DiamUiError::InvalidFont);
        }
        self.pos = offset;
        Ok(())
    }
}

/// Zero-copy view over a validated TrueType/OpenType font byte slice.
#[derive(Clone, Copy, Debug)]
pub struct FontFace<'a> {
    data: &'a [u8],
    units_per_em: u16,
    ascender: i16,
    descender: i16,
    line_gap: i16,
    global_bounds: [i16; 4],
    num_glyphs: u16,
    num_hmetrics: u16,
    index_to_loc_format: i16,
    cmap_offset: usize,
    hmtx_offset: usize,
    loca_offset: usize,
    glyf_offset: usize,
    kern_offset: Option<usize>,
}

impl<'a> FontFace<'a> {
    /// Parses and validates a TrueType/OpenType font slice (including TrueType
    /// Collections `.ttc`, selecting font index `0`) without copying table data.
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError::InvalidFont`] (`DUI-E402`) if the font header or any required
    /// table (`head`, `hhea`, `maxp`, `hmtx`, `cmap`, `loca`, `glyf`) is missing or truncated.
    #[allow(clippy::too_many_lines)]
    pub fn parse(data: &'a [u8]) -> Result<Self, DiamUiError> {
        let mut r = Reader::new(data);
        let tag_or_version = r.read_u32()?;
        // TrueType Collection (`.ttc`) header: tag `ttcf` (`0x7474_6366`).
        if tag_or_version == 0x7474_6366 {
            let _major_minor = r.read_u32()?;
            let num_fonts = r.read_u32()?;
            if num_fonts == 0 {
                return Err(DiamUiError::InvalidFont);
            }
            let font0_offset =
                usize::try_from(r.read_u32()?).map_err(|_| DiamUiError::InvalidFont)?;
            r.seek(font0_offset)?;
            let _sfnt_version = r.read_u32()?;
        }
        let num_tables = usize::from(r.read_u16()?);
        let _search_range = r.read_u16()?;
        let _entry_selector = r.read_u16()?;
        let _range_shift = r.read_u16()?;

        let mut head = None;
        let mut hhea = None;
        let mut maxp = None;
        let mut hmtx = None;
        let mut cmap = None;
        let mut loca = None;
        let mut glyf = None;
        let mut kern = None;

        for _ in 0..num_tables {
            let tag = r.read_u32()?.to_be_bytes();
            let _checksum = r.read_u32()?;
            let offset = usize::try_from(r.read_u32()?).map_err(|_| DiamUiError::InvalidFont)?;
            let length = usize::try_from(r.read_u32()?).map_err(|_| DiamUiError::InvalidFont)?;
            let end = offset.checked_add(length).ok_or(DiamUiError::InvalidFont)?;
            if end > data.len() {
                return Err(DiamUiError::InvalidFont);
            }
            let range = TableRange { offset, length };
            match &tag {
                b"head" => head = Some(range),
                b"hhea" => hhea = Some(range),
                b"maxp" => maxp = Some(range),
                b"hmtx" => hmtx = Some(range),
                b"cmap" => cmap = Some(range),
                b"loca" => loca = Some(range),
                b"glyf" => glyf = Some(range),
                b"kern" => kern = Some(range),
                _ => {}
            }
        }

        let head = head.ok_or(DiamUiError::InvalidFont)?;
        let hhea = hhea.ok_or(DiamUiError::InvalidFont)?;
        let maxp = maxp.ok_or(DiamUiError::InvalidFont)?;
        let hmtx = hmtx.ok_or(DiamUiError::InvalidFont)?;
        let cmap = cmap.ok_or(DiamUiError::InvalidFont)?;
        let loca = loca.ok_or(DiamUiError::InvalidFont)?;
        let glyf = glyf.ok_or(DiamUiError::InvalidFont)?;

        // Parse head (54 bytes minimum).
        if head.length < 54 {
            return Err(DiamUiError::InvalidFont);
        }
        let mut hr = Reader::new(data);
        hr.seek(
            head.offset
                .checked_add(18)
                .ok_or(DiamUiError::InvalidFont)?,
        )?;
        let units_per_em = hr.read_u16()?;
        if units_per_em == 0 {
            return Err(DiamUiError::InvalidFont);
        }
        hr.seek(
            head.offset
                .checked_add(36)
                .ok_or(DiamUiError::InvalidFont)?,
        )?;
        let global_bounds = [
            hr.read_i16()?,
            hr.read_i16()?,
            hr.read_i16()?,
            hr.read_i16()?,
        ];
        hr.seek(
            head.offset
                .checked_add(50)
                .ok_or(DiamUiError::InvalidFont)?,
        )?;
        let index_to_loc_format = hr.read_i16()?;
        if index_to_loc_format != 0 && index_to_loc_format != 1 {
            return Err(DiamUiError::InvalidFont);
        }

        // Parse hhea (36 bytes minimum).
        if hhea.length < 36 {
            return Err(DiamUiError::InvalidFont);
        }
        let mut hh = Reader::new(data);
        hh.seek(hhea.offset.checked_add(4).ok_or(DiamUiError::InvalidFont)?)?;
        let ascender = hh.read_i16()?;
        let descender = hh.read_i16()?;
        let line_gap = hh.read_i16()?;
        hh.seek(
            hhea.offset
                .checked_add(34)
                .ok_or(DiamUiError::InvalidFont)?,
        )?;
        let num_hmetrics = hh.read_u16()?;

        // Parse maxp (6 bytes minimum).
        if maxp.length < 6 {
            return Err(DiamUiError::InvalidFont);
        }
        let mut mp = Reader::new(data);
        mp.seek(maxp.offset.checked_add(4).ok_or(DiamUiError::InvalidFont)?)?;
        let num_glyphs = mp.read_u16()?;

        Ok(Self {
            data,
            units_per_em,
            ascender,
            descender,
            line_gap,
            global_bounds,
            num_glyphs,
            num_hmetrics,
            index_to_loc_format,
            cmap_offset: cmap.offset,
            hmtx_offset: hmtx.offset,
            loca_offset: loca.offset,
            glyf_offset: glyf.offset,
            kern_offset: kern.map(|t| t.offset),
        })
    }

    /// Returns global font bounding box `[x_min, y_min, x_max, y_max]` from `head`.
    #[must_use]
    pub const fn global_bounds(&self) -> [i16; 4] {
        self.global_bounds
    }

    /// Returns horizontal pair kerning advance delta in font design units for `(left_gid, right_gid)`.
    #[must_use]
    pub fn kern_advance(&self, left_gid: u16, right_gid: u16) -> i16 {
        self.kerning(left_gid, right_gid)
    }

    /// Returns design units per em.
    #[must_use]
    pub const fn units_per_em(&self) -> u16 {
        self.units_per_em
    }

    /// Returns typographic ascender in font design units.
    #[must_use]
    pub const fn ascender(&self) -> i16 {
        self.ascender
    }

    /// Returns typographic descender in font design units.
    #[must_use]
    pub const fn descender(&self) -> i16 {
        self.descender
    }

    /// Returns typographic line gap in font design units.
    #[must_use]
    pub const fn line_gap(&self) -> i16 {
        self.line_gap
    }

    /// Returns the total glyph count from `maxp`.
    #[must_use]
    pub const fn num_glyphs(&self) -> u16 {
        self.num_glyphs
    }

    /// Maps a Unicode scalar value to a glyph ID via `cmap` Format 12 or Format 4.
    #[must_use]
    pub fn glyph_index(&self, ch: char) -> u16 {
        let code = ch as u32;
        self.lookup_cmap(code).unwrap_or(0)
    }

    fn lookup_cmap(&self, code: u32) -> Option<u16> {
        let mut r = Reader::new(self.data);
        r.seek(self.cmap_offset).ok()?;
        let _version = r.read_u16().ok()?;
        let num_tables = usize::from(r.read_u16().ok()?);

        let mut fmt4_offset = None;
        let mut fmt12_offset = None;
        for _ in 0..num_tables {
            let platform_id = r.read_u16().ok()?;
            let _encoding_id = r.read_u16().ok()?;
            let sub_offset = usize::try_from(r.read_u32().ok()?).ok()?;
            let abs = self.cmap_offset.checked_add(sub_offset)?;
            if platform_id == 0 || platform_id == 3 {
                let mut sr = Reader::new(self.data);
                sr.seek(abs).ok()?;
                match sr.read_u16().ok()? {
                    12 => fmt12_offset = Some(abs),
                    4 => fmt4_offset = Some(abs),
                    _ => {}
                }
            }
        }

        if let Some(off) = fmt12_offset
            && let Some(gid) = self.lookup_cmap_format12(off, code)
        {
            return Some(gid);
        }
        if code <= 0xFFFF
            && let Some(off) = fmt4_offset
        {
            return self.lookup_cmap_format4(off, u16::try_from(code).ok()?);
        }
        None
    }

    fn lookup_cmap_format12(&self, offset: usize, code: u32) -> Option<u16> {
        let mut r = Reader::new(self.data);
        r.seek(offset.checked_add(12)?).ok()?;
        let num_groups = r.read_u32().ok()?;
        for _ in 0..num_groups {
            let start_char = r.read_u32().ok()?;
            let end_char = r.read_u32().ok()?;
            let start_gid = r.read_u32().ok()?;
            if code >= start_char && code <= end_char {
                let gid = start_gid.checked_add(code.checked_sub(start_char)?)?;
                return u16::try_from(gid).ok();
            }
        }
        None
    }

    fn lookup_cmap_format4(&self, offset: usize, code: u16) -> Option<u16> {
        let mut r = Reader::new(self.data);
        r.seek(offset.checked_add(6)?).ok()?;
        let seg_count_x2 = usize::from(r.read_u16().ok()?);
        let seg_count = seg_count_x2 / 2;
        let end_codes_off = offset.checked_add(14)?;
        let start_codes_off = end_codes_off.checked_add(seg_count_x2)?.checked_add(2)?;
        let id_delta_off = start_codes_off.checked_add(seg_count_x2)?;
        let id_range_off = id_delta_off.checked_add(seg_count_x2)?;

        for i in 0..seg_count {
            let idx2 = i.checked_mul(2)?;
            let mut er = Reader::new(self.data);
            er.seek(end_codes_off.checked_add(idx2)?).ok()?;
            let end_code = er.read_u16().ok()?;
            if code > end_code {
                continue;
            }
            let mut sr = Reader::new(self.data);
            sr.seek(start_codes_off.checked_add(idx2)?).ok()?;
            let start_code = sr.read_u16().ok()?;
            if code < start_code {
                return Some(0);
            }
            let mut dr = Reader::new(self.data);
            dr.seek(id_delta_off.checked_add(idx2)?).ok()?;
            let id_delta = dr.read_i16().ok()?;

            let range_pos = id_range_off.checked_add(idx2)?;
            let mut rr = Reader::new(self.data);
            rr.seek(range_pos).ok()?;
            let range_val = rr.read_u16().ok()?;
            if range_val == 0 {
                let gid = code.cast_signed().wrapping_add(id_delta).cast_unsigned();
                return Some(gid);
            }
            let glyph_pos = range_pos
                .checked_add(usize::from(range_val))?
                .checked_add(usize::from(code.checked_sub(start_code)?).checked_mul(2)?)?;
            let mut gr = Reader::new(self.data);
            gr.seek(glyph_pos).ok()?;
            let raw_gid = gr.read_u16().ok()?;
            if raw_gid == 0 {
                return Some(0);
            }
            return Some(raw_gid.cast_signed().wrapping_add(id_delta).cast_unsigned());
        }
        Some(0)
    }

    /// Reads horizontal advance width and left side bearing for `glyph_id`.
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError::InvalidFont`] if the `hmtx` entry is out of bounds.
    pub fn glyph_metrics(&self, glyph_id: u16) -> Result<GlyphMetrics, DiamUiError> {
        let h_count = usize::from(self.num_hmetrics);
        if h_count == 0 {
            return Err(DiamUiError::InvalidFont);
        }
        let gid = usize::from(glyph_id);
        let mut r = Reader::new(self.data);
        if gid < h_count {
            let off = self
                .hmtx_offset
                .checked_add(gid.checked_mul(4).ok_or(DiamUiError::InvalidFont)?)
                .ok_or(DiamUiError::InvalidFont)?;
            r.seek(off)?;
            Ok(GlyphMetrics {
                advance_width: r.read_u16()?,
                left_side_bearing: r.read_i16()?,
            })
        } else {
            let last_off = self
                .hmtx_offset
                .checked_add(
                    (h_count - 1)
                        .checked_mul(4)
                        .ok_or(DiamUiError::InvalidFont)?,
                )
                .ok_or(DiamUiError::InvalidFont)?;
            r.seek(last_off)?;
            let advance_width = r.read_u16()?;
            let lsb_off = self
                .hmtx_offset
                .checked_add(h_count.checked_mul(4).ok_or(DiamUiError::InvalidFont)?)
                .and_then(|o| o.checked_add((gid - h_count).checked_mul(2)?))
                .ok_or(DiamUiError::InvalidFont)?;
            r.seek(lsb_off)?;
            Ok(GlyphMetrics {
                advance_width,
                left_side_bearing: r.read_i16()?,
            })
        }
    }

    /// Reads kerning adjustment in font design units from `kern` Format 0 subtable.
    #[must_use]
    pub fn kerning(&self, left: u16, right: u16) -> i16 {
        let Some(kern_off) = self.kern_offset else {
            return 0;
        };
        let Ok(mut r) = self.seek_ok(kern_off) else {
            return 0;
        };
        let Ok(_version) = r.read_u16() else {
            return 0;
        };
        let Ok(n_tables) = r.read_u16() else {
            return 0;
        };
        let mut sub_off = r.pos;
        for _ in 0..n_tables {
            let Ok(mut sr) = self.seek_ok(sub_off) else {
                return 0;
            };
            let Ok(_sub_ver) = sr.read_u16() else {
                return 0;
            };
            let Ok(length) = sr.read_u16() else {
                return 0;
            };
            let Ok(coverage) = sr.read_u16() else {
                return 0;
            };
            let format = coverage >> 8;
            if format == 0 && (coverage & 1) != 0 {
                let Ok(n_pairs) = sr.read_u16() else {
                    return 0;
                };
                let _ = sr.read_u16(); // searchRange
                let _ = sr.read_u16(); // entrySelector
                let _ = sr.read_u16(); // rangeShift
                for _ in 0..n_pairs {
                    let (Ok(l), Ok(rt), Ok(val)) = (sr.read_u16(), sr.read_u16(), sr.read_i16())
                    else {
                        return 0;
                    };
                    if l == left && rt == right {
                        return val;
                    }
                }
            }
            let Some(next) = sub_off.checked_add(usize::from(length)) else {
                return 0;
            };
            sub_off = next;
        }
        0
    }

    fn seek_ok(&self, offset: usize) -> Result<Reader<'a>, DiamUiError> {
        let mut r = Reader::new(self.data);
        r.seek(offset)?;
        Ok(r)
    }

    fn glyph_offset_range(&self, glyph_id: u16) -> Result<Option<(usize, usize)>, DiamUiError> {
        if glyph_id >= self.num_glyphs {
            return Err(DiamUiError::InvalidFont);
        }
        let gid = usize::from(glyph_id);
        let mut r = Reader::new(self.data);
        let (start, end) = if self.index_to_loc_format == 0 {
            let off = self
                .loca_offset
                .checked_add(gid.checked_mul(2).ok_or(DiamUiError::InvalidFont)?)
                .ok_or(DiamUiError::InvalidFont)?;
            r.seek(off)?;
            let s = usize::from(r.read_u16()?) * 2;
            let e = usize::from(r.read_u16()?) * 2;
            (s, e)
        } else {
            let off = self
                .loca_offset
                .checked_add(gid.checked_mul(4).ok_or(DiamUiError::InvalidFont)?)
                .ok_or(DiamUiError::InvalidFont)?;
            r.seek(off)?;
            let s = usize::try_from(r.read_u32()?).map_err(|_| DiamUiError::InvalidFont)?;
            let e = usize::try_from(r.read_u32()?).map_err(|_| DiamUiError::InvalidFont)?;
            (s, e)
        };
        if end < start {
            return Err(DiamUiError::InvalidFont);
        }
        if start == end {
            return Ok(None);
        }
        let abs_start = self
            .glyf_offset
            .checked_add(start)
            .ok_or(DiamUiError::InvalidFont)?;
        let abs_end = self
            .glyf_offset
            .checked_add(end)
            .ok_or(DiamUiError::InvalidFont)?;
        if abs_end > self.data.len() {
            return Err(DiamUiError::InvalidFont);
        }
        Ok(Some((abs_start, abs_end)))
    }

    /// Decodes a simple or compound glyph outline in font design units.
    ///
    /// # Errors
    ///
    /// Returns [`DiamUiError::InvalidFont`] if the glyph data is truncated or malformed,
    /// or [`DiamUiError::CapacityExceeded`] if contour points exceed [`MAX_CONTOUR_POINTS`]
    /// or compound recursion exceeds [`MAX_COMPOUND_DEPTH`].
    pub fn glyph_outline(&self, glyph_id: u16) -> Result<GlyphOutline, DiamUiError> {
        self.glyph_outline_inner(glyph_id, 0)
    }

    fn glyph_outline_inner(
        &self,
        glyph_id: u16,
        depth: usize,
    ) -> Result<GlyphOutline, DiamUiError> {
        if depth > MAX_COMPOUND_DEPTH {
            return Err(DiamUiError::CapacityExceeded);
        }
        let Some((abs_start, abs_end)) = self.glyph_offset_range(glyph_id)? else {
            return Ok(GlyphOutline::default());
        };
        let slice = self
            .data
            .get(abs_start..abs_end)
            .ok_or(DiamUiError::InvalidFont)?;
        let mut r = Reader::new(slice);
        let num_contours = r.read_i16()?;
        let x_min = r.read_i16()?;
        let y_min = r.read_i16()?;
        let x_max = r.read_i16()?;
        let y_max = r.read_i16()?;
        let bounds = [x_min, y_min, x_max, y_max];

        if num_contours >= 0 {
            self.decode_simple_glyph(r, usize::from(num_contours.cast_unsigned()), bounds)
        } else {
            self.decode_compound_glyph(r, bounds, depth)
        }
    }

    fn decode_simple_glyph(
        &self,
        mut r: Reader<'_>,
        num_contours: usize,
        bounds: [i16; 4],
    ) -> Result<GlyphOutline, DiamUiError> {
        let _ = self;
        if num_contours == 0 {
            return Ok(GlyphOutline {
                bounds,
                points: Vec::new(),
                contour_ends: Vec::new(),
            });
        }
        let mut contour_ends = Vec::with_capacity(num_contours);
        let mut max_end = 0_usize;
        for _ in 0..num_contours {
            let end_idx = usize::from(r.read_u16()?);
            if end_idx >= MAX_CONTOUR_POINTS {
                return Err(DiamUiError::CapacityExceeded);
            }
            contour_ends.push(end_idx);
            if end_idx > max_end {
                max_end = end_idx;
            }
        }
        let num_points = max_end
            .checked_add(1)
            .ok_or(DiamUiError::CapacityExceeded)?;
        if num_points > MAX_CONTOUR_POINTS {
            return Err(DiamUiError::CapacityExceeded);
        }

        let instr_len = usize::from(r.read_u16()?);
        r.seek(
            r.pos
                .checked_add(instr_len)
                .ok_or(DiamUiError::InvalidFont)?,
        )?;

        let mut flags = Vec::with_capacity(num_points);
        while flags.len() < num_points {
            let flag = r.read_u8()?;
            flags.push(flag);
            if (flag & 0x08) != 0 {
                let repeat = usize::from(r.read_u8()?);
                for _ in 0..repeat {
                    if flags.len() >= num_points {
                        return Err(DiamUiError::InvalidFont);
                    }
                    flags.push(flag);
                }
            }
        }

        let mut xs = Vec::with_capacity(num_points);
        let mut cur_x = 0_i16;
        for &flag in &flags {
            let dx = if (flag & 0x02) != 0 {
                let mag = i16::from(r.read_u8()?);
                if (flag & 0x10) != 0 { mag } else { -mag }
            } else if (flag & 0x10) != 0 {
                0
            } else {
                r.read_i16()?
            };
            cur_x = cur_x.wrapping_add(dx);
            xs.push(cur_x);
        }

        let mut points = Vec::with_capacity(num_points);
        let mut cur_y = 0_i16;
        for (i, &flag) in flags.iter().enumerate() {
            let dy = if (flag & 0x04) != 0 {
                let mag = i16::from(r.read_u8()?);
                if (flag & 0x20) != 0 { mag } else { -mag }
            } else if (flag & 0x20) != 0 {
                0
            } else {
                r.read_i16()?
            };
            cur_y = cur_y.wrapping_add(dy);
            let x = *xs.get(i).ok_or(DiamUiError::InvalidFont)?;
            points.push(OutlinePoint {
                x,
                y: cur_y,
                on_curve: (flag & 0x01) != 0,
            });
        }

        Ok(GlyphOutline {
            bounds,
            points,
            contour_ends,
        })
    }

    fn decode_compound_glyph(
        &self,
        mut r: Reader<'_>,
        bounds: [i16; 4],
        depth: usize,
    ) -> Result<GlyphOutline, DiamUiError> {
        let mut combined = GlyphOutline {
            bounds,
            points: Vec::new(),
            contour_ends: Vec::new(),
        };
        loop {
            let flags = r.read_u16()?;
            let component_gid = r.read_u16()?;
            let arg_is_words = (flags & 0x0001) != 0;
            let args_are_xy = (flags & 0x0002) != 0;
            let (dx, dy) = if arg_is_words {
                (r.read_i16()?, r.read_i16()?)
            } else {
                (i16::from(r.read_i8()?), i16::from(r.read_i8()?))
            };
            let mut mat_a = 1.0_f32;
            let mut mat_b = 0.0_f32;
            let mut mat_c = 0.0_f32;
            let mut mat_d = 1.0_f32;
            if (flags & 0x0008) != 0 {
                let scale = f32::from(r.read_i16()?) / 16384.0;
                mat_a = scale;
                mat_d = scale;
            } else if (flags & 0x0040) != 0 {
                mat_a = f32::from(r.read_i16()?) / 16384.0;
                mat_d = f32::from(r.read_i16()?) / 16384.0;
            } else if (flags & 0x0080) != 0 {
                mat_a = f32::from(r.read_i16()?) / 16384.0;
                mat_b = f32::from(r.read_i16()?) / 16384.0;
                mat_c = f32::from(r.read_i16()?) / 16384.0;
                mat_d = f32::from(r.read_i16()?) / 16384.0;
            }

            let sub = self.glyph_outline_inner(component_gid, depth + 1)?;
            let base = combined.points.len();
            if base.saturating_add(sub.points.len()) > MAX_CONTOUR_POINTS {
                return Err(DiamUiError::CapacityExceeded);
            }
            let (ox, oy) = if args_are_xy { (dx, dy) } else { (0, 0) };
            for pt in sub.points {
                let px = f32::from(pt.x);
                let py = f32::from(pt.y);
                let tx = mat_a * px + mat_c * py;
                let ty = mat_b * px + mat_d * py;
                #[allow(clippy::cast_possible_truncation)]
                let rx = if tx >= 0.0 {
                    (tx + 0.5) as i32
                } else {
                    (tx - 0.5) as i32
                };
                #[allow(clippy::cast_possible_truncation)]
                let ry = if ty >= 0.0 {
                    (ty + 0.5) as i32
                } else {
                    (ty - 0.5) as i32
                };
                #[allow(clippy::cast_possible_truncation)]
                let final_x =
                    rx.saturating_add(i32::from(ox))
                        .clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
                #[allow(clippy::cast_possible_truncation)]
                let final_y =
                    ry.saturating_add(i32::from(oy))
                        .clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
                combined.points.push(OutlinePoint {
                    x: final_x,
                    y: final_y,
                    on_curve: pt.on_curve,
                });
            }
            for end_idx in sub.contour_ends {
                combined.contour_ends.push(
                    base.checked_add(end_idx)
                        .ok_or(DiamUiError::CapacityExceeded)?,
                );
            }
            if (flags & 0x0020) == 0 {
                break;
            }
        }
        Ok(combined)
    }
}

#[cfg(test)]
#[allow(clippy::indexing_slicing)]
pub(crate) mod test_fixture {
    use alloc::vec;
    use alloc::vec::Vec;

    fn push_u16(out: &mut Vec<u8>, v: u16) {
        out.extend_from_slice(&v.to_be_bytes());
    }

    fn push_i16(out: &mut Vec<u8>, v: i16) {
        out.extend_from_slice(&v.to_be_bytes());
    }

    fn push_u32(out: &mut Vec<u8>, v: u32) {
        out.extend_from_slice(&v.to_be_bytes());
    }

    /// Synthesizes a valid minimal TrueType font containing:
    /// - Glyph 0 (`.notdef`): hollow/solid square `[50, 0, 450, 700]`
    /// - Glyph 1 (`A`, `0x41`): solid rectangle `[50, 0, 550, 700]`
    /// - Glyph 2 (`V`, `0x56`): solid rectangle `[50, 0, 550, 700]`
    /// - Glyph 3 (`é`, `0xE9`): solid rectangle `[50, 0, 480, 750]`
    /// - Kerning pair `(A, V) = -80`
    #[allow(clippy::too_many_lines)]
    pub(crate) fn build_minimal_ttf() -> Vec<u8> {
        let mut head = vec![0_u8; 54];
        head[18..20].copy_from_slice(&1000_u16.to_be_bytes()); // unitsPerEm
        head[50..52].copy_from_slice(&0_i16.to_be_bytes()); // short loca

        let mut hhea = vec![0_u8; 36];
        hhea[4..6].copy_from_slice(&800_i16.to_be_bytes()); // ascender
        hhea[6..8].copy_from_slice(&(-200_i16).to_be_bytes()); // descender
        hhea[8..10].copy_from_slice(&100_i16.to_be_bytes()); // lineGap
        hhea[34..36].copy_from_slice(&4_u16.to_be_bytes()); // numHMetrics

        let mut maxp = vec![0_u8; 6];
        maxp[0..4].copy_from_slice(&0x0001_0000_u32.to_be_bytes());
        maxp[4..6].copy_from_slice(&4_u16.to_be_bytes()); // numGlyphs

        let mut hmtx = Vec::new();
        for (adv, lsb) in [(500_u16, 50_i16), (600, 50), (600, 50), (530, 50)] {
            push_u16(&mut hmtx, adv);
            push_i16(&mut hmtx, lsb);
        }

        // cmap format 4 mapping 0x41->1, 0x56->2, 0xE9->3
        let mut cmap4 = Vec::new();
        let seg_count = 4_u16;
        let len_fmt4 = 16_u16 + seg_count * 8;
        push_u16(&mut cmap4, 4); // format
        push_u16(&mut cmap4, len_fmt4);
        push_u16(&mut cmap4, 0); // language
        push_u16(&mut cmap4, seg_count * 2);
        push_u16(&mut cmap4, 8); // searchRange
        push_u16(&mut cmap4, 2); // entrySelector
        push_u16(&mut cmap4, 0); // rangeShift
        for end in [0x0041_u16, 0x0056, 0x00E9, 0xFFFF] {
            push_u16(&mut cmap4, end);
        }
        push_u16(&mut cmap4, 0); // reservedPad
        for start in [0x0041_u16, 0x0056, 0x00E9, 0xFFFF] {
            push_u16(&mut cmap4, start);
        }
        // idDelta: gid = code + delta
        push_i16(&mut cmap4, 1 - 0x0041);
        push_i16(&mut cmap4, 2 - 0x0056);
        push_i16(&mut cmap4, 3 - 0x00E9);
        push_i16(&mut cmap4, 1); // 0xFFFF + 1 = 0
        for _ in 0..seg_count {
            push_u16(&mut cmap4, 0); // idRangeOffset
        }

        let mut cmap = Vec::new();
        push_u16(&mut cmap, 0); // version
        push_u16(&mut cmap, 1); // numTables
        push_u16(&mut cmap, 3); // Windows
        push_u16(&mut cmap, 1); // Unicode BMP
        push_u32(&mut cmap, 12); // offset to subtable
        cmap.extend_from_slice(&cmap4);

        // Helper for simple 4-point rectangle glyph.
        let rect_glyph = |x0: i16, y0: i16, x1: i16, y1: i16| -> Vec<u8> {
            let mut g = Vec::new();
            push_i16(&mut g, 1); // 1 contour
            push_i16(&mut g, x0);
            push_i16(&mut g, y0);
            push_i16(&mut g, x1);
            push_i16(&mut g, y1);
            push_u16(&mut g, 3); // endPtsOfContours[0]
            push_u16(&mut g, 0); // instructionLength
            // 4 on-curve flags using 16-bit signed deltas.
            g.extend_from_slice(&[0x01, 0x01, 0x01, 0x01]);
            // x deltas: x0, (x1-x0), 0, (x0-x1)
            push_i16(&mut g, x0);
            push_i16(&mut g, x1 - x0);
            push_i16(&mut g, 0);
            push_i16(&mut g, x0 - x1);
            // y deltas: y0, 0, (y1-y0), (y0-y1)
            push_i16(&mut g, y0);
            push_i16(&mut g, 0);
            push_i16(&mut g, y1 - y0);
            push_i16(&mut g, y0 - y1);
            if g.len() % 2 != 0 {
                g.push(0);
            }
            g
        };

        let mut glyf = Vec::new();
        let mut loca = Vec::new();
        for (x0, y0, x1, y1) in [
            (50_i16, 0_i16, 450_i16, 700_i16),
            (50, 0, 550, 700),
            (50, 0, 550, 700),
            (50, 0, 480, 750),
        ] {
            push_u16(&mut loca, u16::try_from(glyf.len() / 2).unwrap_or(0));
            glyf.extend_from_slice(&rect_glyph(x0, y0, x1, y1));
        }
        push_u16(&mut loca, u16::try_from(glyf.len() / 2).unwrap_or(0));

        // kern format 0 with 1 pair: (1, 2) => -80
        let mut kern = Vec::new();
        push_u16(&mut kern, 0); // version
        push_u16(&mut kern, 1); // nTables
        push_u16(&mut kern, 0); // subtable version
        push_u16(&mut kern, 20); // subtable length
        push_u16(&mut kern, 0x0001); // format 0, horizontal
        push_u16(&mut kern, 1); // nPairs
        push_u16(&mut kern, 6); // searchRange
        push_u16(&mut kern, 0); // entrySelector
        push_u16(&mut kern, 0); // rangeShift
        push_u16(&mut kern, 1); // left ('A')
        push_u16(&mut kern, 2); // right ('V')
        push_i16(&mut kern, -80);

        let tables: [(&[u8; 4], Vec<u8>); 8] = [
            (b"cmap", cmap),
            (b"glyf", glyf),
            (b"head", head),
            (b"hhea", hhea),
            (b"hmtx", hmtx),
            (b"kern", kern),
            (b"loca", loca),
            (b"maxp", maxp),
        ];

        let mut out = Vec::new();
        push_u32(&mut out, 0x0001_0000);
        push_u16(&mut out, u16::try_from(tables.len()).unwrap_or(0));
        push_u16(&mut out, 128);
        push_u16(&mut out, 3);
        push_u16(&mut out, 0);

        let mut data_offset = 12 + tables.len() * 16;
        for (tag, bytes) in &tables {
            out.extend_from_slice(*tag);
            push_u32(&mut out, 0); // checksum
            push_u32(&mut out, u32::try_from(data_offset).unwrap_or(0));
            push_u32(&mut out, u32::try_from(bytes.len()).unwrap_or(0));
            data_offset += bytes.len();
        }
        for (_, bytes) in &tables {
            out.extend_from_slice(bytes);
        }
        out
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::FontFace;
    use super::test_fixture::build_minimal_ttf;
    use diam_ui_core::error::DiamUiError;

    #[test]
    fn parses_minimal_ttf_cmap_metrics_kerning_and_outline() {
        let data = build_minimal_ttf();
        let face = FontFace::parse(&data).unwrap();
        assert_eq!(face.units_per_em(), 1000);
        assert_eq!(face.num_glyphs(), 4);
        assert_eq!(face.glyph_index('A'), 1);
        assert_eq!(face.glyph_index('V'), 2);
        assert_eq!(face.glyph_index('é'), 3);
        assert_eq!(face.glyph_index('Z'), 0); // fallback .notdef
        assert_eq!(face.kerning(1, 2), -80);
        assert_eq!(face.kern_advance(1, 2), -80);
        assert_eq!(face.kerning(2, 1), 0);
        let _ = face.global_bounds();
        let m = face.glyph_metrics(1).unwrap();
        assert_eq!(m.advance_width, 600);
        let outline = face.glyph_outline(1).unwrap();
        assert_eq!(outline.points.len(), 4);
        assert_eq!(outline.contour_ends, [3]);
    }

    #[test]
    fn rejects_truncated_and_invalid_fonts_without_panicking() {
        assert_eq!(FontFace::parse(&[]).unwrap_err(), DiamUiError::InvalidFont);
        assert_eq!(
            FontFace::parse(&[0_u8; 10]).unwrap_err(),
            DiamUiError::InvalidFont
        );
        // Malformed TTC header with zero fonts.
        let mut bad_ttc = alloc::vec![0_u8; 16];
        bad_ttc[0..4].copy_from_slice(b"ttcf");
        assert_eq!(
            FontFace::parse(&bad_ttc).unwrap_err(),
            DiamUiError::InvalidFont
        );
        let data = build_minimal_ttf();
        for cut in [12, 64, 128, data.len() - 1] {
            let _ = FontFace::parse(&data[..cut]);
        }
    }

    #[test]
    fn parses_ttc_collection_wrapper() {
        let mut ttf = build_minimal_ttf();
        let num_tables = usize::from(u16::from_be_bytes([ttf[4], ttf[5]]));
        let shift = 16_u32;
        for i in 0..num_tables {
            let off_pos = 12 + i * 16 + 8;
            let orig = u32::from_be_bytes([
                ttf[off_pos],
                ttf[off_pos + 1],
                ttf[off_pos + 2],
                ttf[off_pos + 3],
            ]);
            ttf[off_pos..off_pos + 4].copy_from_slice(&(orig + shift).to_be_bytes());
        }
        let mut ttc = alloc::vec::Vec::with_capacity(16 + ttf.len());
        ttc.extend_from_slice(b"ttcf");
        ttc.extend_from_slice(&0x0001_0000_u32.to_be_bytes());
        ttc.extend_from_slice(&1_u32.to_be_bytes());
        ttc.extend_from_slice(&shift.to_be_bytes());
        ttc.extend_from_slice(&ttf);
        let face = FontFace::parse(&ttc).unwrap();
        assert_eq!(face.units_per_em(), 1000);
        assert_eq!(face.glyph_index('A'), 1);
    }
}