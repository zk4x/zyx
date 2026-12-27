// Copyright (C) 2025 zk4x
// SPDX-License-Identifier: LGPL-3.0-only WITH Classpath-exception-2.0

//! Q4_K repack building blocks (llama.cpp `block_q4_K` layout) plus the whole
//! pipeline on 4 super-blocks. Each part tested alone with exact asserts,
//! then the whole thing byte-exact. Runs on C; that is expected.

use zyx::{DType, DTypeCapability, QDType, Tensor, ZyxError, f16};

/// One quantized reference case: dtype, raw block bytes, and the
/// `(index, expected)` spot checks.
type Case = (QDType, &'static [u8], &'static [(usize, f32)]);

// get_scale_min_k4 host reference (ggml-quants.c).
fn scale_min(j: usize, s: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (s[j] & 63, s[j + 4] & 63)
    } else {
        ((s[j + 4] & 15) | ((s[j - 4] >> 6) << 4), (s[j + 4] >> 4) | ((s[j] >> 6) << 4))
    }
}

#[test]
fn q4k_nibble_split() -> Result<(), ZyxError> {
    if !Tensor::dtype_capability(DType::U8).any() || !Tensor::dtype_capability(DType::U16).any() {
        return Ok(());
    }
    // Byte l of group g: low nibble = weight 64g+l, high = weight 64g+32+l.
    let qs: Vec<u8> = (0..128).map(|i| (i * 13 + 7) as u8).collect();
    let q = Tensor::from_vec(qs.clone(), [4, 32])?;
    let hi = &q >> 4u8;
    let lo = &q & 15u8;
    let hv: Vec<u8> = hi.to_vec()?;
    let lv: Vec<u8> = lo.to_vec()?;
    for (i, &b) in qs.iter().enumerate() {
        assert_eq!(lv[i], b & 15, "byte {i} lo");
        assert_eq!(hv[i], b >> 4, "byte {i} hi");
    }
    Ok(())
}

#[test]
fn q4k_scale_unpack() -> Result<(), ZyxError> {
    if !Tensor::dtype_capability(DType::U8).any() || !Tensor::dtype_capability(DType::U16).any() {
        return Ok(());
    }
    let s: [u8; 12] = [31, 38, 45, 52, 59, 66, 73, 80, 87, 94, 101, 108];
    let t = Tensor::from_vec(s.to_vec(), [12i64])?;
    let lanes = t.split([1i64, 1i64, 1i64, 1i64, 1i64, 1i64, 1i64, 1i64, 1i64, 1i64, 1i64, 1i64], 0)?;
    for j in 0..8usize {
        let (sc, m) = if j < 4 {
            ((&lanes[j] & 63u8).to_vec::<u8>()?[0], (&lanes[j + 4] & 63u8).to_vec::<u8>()?[0])
        } else {
            let sc = (&lanes[j + 4] & 15u8).to_vec::<u8>()?[0] | ((&lanes[j - 4] >> 6u8).to_vec::<u8>()?[0] << 4);
            let m = (&lanes[j + 4] >> 4u8).to_vec::<u8>()?[0] | ((&lanes[j] >> 6u8).to_vec::<u8>()?[0] << 4);
            (sc, m)
        };
        let (esc, em) = scale_min(j, &s);
        assert_eq!((sc, m), (esc, em), "sub-block {j}");
    }
    Ok(())
}

#[test]
fn q4k_plane_pack() -> Result<(), ZyxError> {
    if !Tensor::dtype_capability(DType::U8).any() || !Tensor::dtype_capability(DType::U16).any() {
        return Ok(());
    }
    // 4 planes of 256 nibbles -> 256 u16 and back, exact.
    let p: Vec<u16> = (0..1024).map(|i| (i * 5 + 3) as u16 % 16).collect();
    let t = Tensor::from_vec(p.clone(), [4, 256])?.cast(DType::U16);
    let planes = t.split([1i64, 1i64, 1i64, 1i64], 0)?;
    let p0 = planes[0].reshape([256])?;
    let p1 = planes[1].reshape([256])?;
    let p2 = planes[2].reshape([256])?;
    let p3 = planes[3].reshape([256])?;
    let packed = &p0 + (&p1 << 4u16) + (&p2 << 8u16) + (&p3 << 12u16);
    let pv: Vec<u16> = packed.to_vec()?;
    assert_eq!(pv.len(), 256);
    for i in 0..256 {
        assert_eq!(pv[i] & 15, p[i], "slot {i} plane 0");
        assert_eq!((pv[i] >> 4) & 15, p[256 + i], "slot {i} plane 1");
        assert_eq!((pv[i] >> 8) & 15, p[512 + i], "slot {i} plane 2");
        assert_eq!((pv[i] >> 12) & 15, p[768 + i], "slot {i} plane 3");
    }
    Ok(())
}

#[test]
fn q4k_dmin_bitcast() -> Result<(), ZyxError> {
    if !Tensor::dtype_capability(DType::F16).any() || !Tensor::dtype_capability(DType::BF16).any() {
        return Ok(());
    }
    // Byte pairs -> U16 values -> F16 bits -> BF16 values, exact.
    let bytes: Vec<u8> = vec![0x00, 0x3c, 0x00, 0x38, 0x34, 0x56, 0x00, 0x00];
    let t = Tensor::from_vec(bytes, [4, 2])?;
    let lanes = t.split([1i64, 1i64], 1)?;
    let bits = (lanes[0].cast(DType::U16) + lanes[1].cast(DType::U16) * 256u16).reshape([4])?;
    let f = bits.bitcast(DType::F16)?.cast(DType::BF16);
    let fv: Vec<zyx::bf16> = f.to_vec()?;
    let expected = [1.0f32, 0.5, zyx::f16::from_bits(0x5634).to_f32(), 0.0];
    for (i, (&g, &e)) in fv.iter().zip(expected.iter()).enumerate() {
        assert_eq!(g.to_f32(), zyx::bf16::from_f32(e).to_f32(), "lane {i}");
    }
    Ok(())
}

#[test]
fn q4k_u8_to_bf16_cast() -> Result<(), ZyxError> {
    if !Tensor::dtype_capability(DType::BF16).any() {
        return Ok(());
    }
    let v: Vec<u8> = (0..32).map(|i| (i * 7 + 3) as u8).collect();
    let t = Tensor::from_vec(v.clone(), [4, 8])?;
    let f: Vec<zyx::bf16> = t.cast(DType::BF16).to_vec()?;
    for (i, (&g, &e)) in f.iter().zip(v.iter()).enumerate() {
        assert_eq!(g.to_f32(), e as f32, "lane {i}");
    }
    Ok(())
}

#[test]
fn q4k_bf16_bcast_mul() -> Result<(), ZyxError> {
    if !Tensor::dtype_capability(DType::BF16).contains(DTypeCapability::CAST | DTypeCapability::STORAGE | DTypeCapability::MUL) {
        return Ok(());
    }
    let a: Vec<f32> = vec![1.0, 0.5, 2.0, 3.0];
    let b: Vec<f32> = (0..32).map(|i| i as f32 + 1.0).collect();
    let ta = Tensor::from_vec(a.clone(), [4, 1])?.cast(DType::BF16);
    let tb = Tensor::from_vec(b.clone(), [4, 8])?.cast(DType::BF16);
    let r: Vec<zyx::bf16> = (&ta * &tb).to_vec()?;
    assert_eq!(r.len(), 32);
    for i in 0..4 {
        for j in 0..8 {
            let exp = zyx::bf16::from_f32(a[i] * b[i * 8 + j]).to_f32();
            assert_eq!(r[i * 8 + j].to_f32(), exp, "cell {i},{j}");
        }
    }
    Ok(())
}

#[test]
fn q4k_repack_whole() -> Result<(), ZyxError> {
    if !Tensor::dtype_capability(DType::F16).any()
        || !Tensor::dtype_capability(DType::BF16)
            .contains(DTypeCapability::CAST | DTypeCapability::STORAGE | DTypeCapability::MUL)
    {
        return Ok(());
    }
    // 16 super-blocks = 64x64 weights = 4 tiles = 1 page. Full pipeline
    // inline, byte-exact, strided per-page planes like `repack_q4k`.
    let (rows, cols) = (64i64, 64i64);
    let n = (rows * cols / 256) as usize;
    let mut raw = vec![0u8; n * 144];
    for b in 0..n {
        for i in 0..144 {
            raw[b * 144 + i] = ((b * 144 + i) * 7 + 3) as u8;
        }
        raw[b * 144] = 0x00;
        raw[b * 144 + 1] = 0x3c;
        raw[b * 144 + 2] = 0x00;
        raw[b * 144 + 3] = 0x38;
    }
    let r = Tensor::from_vec(raw.clone(), [n as i64, 144])?;
    let parts = r.split([4i64, 12i64, 128i64], 1)?;
    let (dd, s, qs) = (&parts[0], &parts[1], &parts[2]);

    // Nibbles -> [N, 256] in llama order -> [rows, cols] -> tilized -> planes.
    let hi = qs >> 4u8;
    let lo = qs & 15u8;
    let lo4 = lo.reshape([n as i64, 4, 32])?.split([1i64, 1i64, 1i64, 1i64], 1)?;
    let hi4 = hi.reshape([n as i64, 4, 32])?.split([1i64, 1i64, 1i64, 1i64], 1)?;
    let mut segs = Vec::with_capacity(4);
    for g in 0..4 {
        let lg = lo4[g].reshape([n as i64, 32])?;
        let hg = hi4[g].reshape([n as i64, 32])?;
        segs.push(Tensor::cat([&lg, &hg], 1)?);
    }
    let mat = Tensor::cat(&segs, 1)?.reshape([rows, cols])?;
    let flat = mat.cast(DType::U16).reshape([rows * cols])?;
    // Strided per-page planes: page p word s holds tiles 4p+k slot s.
    let ntiles_q = rows * cols / 1024;
    assert_eq!(ntiles_q % 4, 0);
    let pages_q = ntiles_q / 4;
    let grouped = flat.reshape([pages_q, 4, 1024])?.permute([0, 2, 1])?;
    let pp = grouped.split([1i64, 1i64, 1i64, 1i64], 2)?;
    let l4q = rows * cols / 4;
    let q0 = pp[0].reshape([l4q])?;
    let q1 = pp[1].reshape([l4q])?;
    let q2 = pp[2].reshape([l4q])?;
    let q3 = pp[3].reshape([l4q])?;
    let packed = &q0 + (&q1 << 4u16) + (&q2 << 8u16) + (&q3 << 12u16);
    let pv: Vec<u16> = packed.to_vec()?;
    assert_eq!(pv.len(), (rows * cols / 4) as usize);

    // Invert: packed word 1024p+s -> tiles 4p+k slot s -> untilize.
    let l = (rows * cols) as usize;
    let mut til = vec![0u16; l];
    for (i, &w) in pv.iter().enumerate() {
        let (p, s) = (i / 1024, i % 1024);
        for k in 0..4 {
            til[(p * 4 + k) * 1024 + s] = (w >> (4 * k)) & 15;
        }
    }
    let nib: Vec<u16> = Tensor::from_vec(til, [rows, cols])?.to_vec()?;
    for b in 0..n {
        for w in 0..256 {
            let g = w / 64;
            let p = w % 64;
            let (byte, high) = if p < 32 {
                (32 * g + p, false)
            } else {
                (32 * g + p - 32, true)
            };
            let got = raw[b * 144 + 16 + byte];
            let exp = if high { (got >> 4) & 15 } else { got & 15 };
            assert_eq!(nib[b * 256 + w], u16::from(exp), "block {b} weight {w}");
        }
    }

    // Scales: unpack -> BF16 -> recover -> forward-pack -> bytes.
    let slanes = s.split([1i64, 1i64, 1i64, 1i64, 1i64, 1i64, 1i64, 1i64, 1i64, 1i64, 1i64, 1i64], 1)?;
    let lanes = dd.split([1i64, 1i64, 1i64, 1i64], 1)?;
    let d = (lanes[0].cast(DType::U16) + lanes[1].cast(DType::U16) * 256u16)
        .reshape([n as i64])?
        .bitcast(DType::F16)?
        .cast(DType::BF16);
    let dmin = (lanes[2].cast(DType::U16) + lanes[3].cast(DType::U16) * 256u16)
        .reshape([n as i64])?
        .bitcast(DType::F16)?
        .cast(DType::BF16);
    let nn = n as i64;
    let mut scp = Vec::with_capacity(8);
    let mut mp = Vec::with_capacity(8);
    for j in 0..8usize {
        if j < 4 {
            scp.push((&slanes[j] & 63u8).reshape([nn, 1])?);
            mp.push((&slanes[j + 4] & 63u8).reshape([nn, 1])?);
        } else {
            scp.push((&slanes[j + 4] & 15u8).reshape([nn, 1])? + (&slanes[j - 4] >> 6u8).reshape([nn, 1])? * 16u8);
            mp.push((&slanes[j + 4] >> 4u8).reshape([nn, 1])? + (&slanes[j] >> 6u8).reshape([nn, 1])? * 16u8);
        }
    }
    let sc_t = Tensor::cat(&scp, 1)?.cast(DType::BF16);
    let m_t = Tensor::cat(&mp, 1)?.cast(DType::BF16);
    // d = 1.0, dmin = 0.5: true scales invert exactly via round().
    let sv: Vec<zyx::bf16> = (d.reshape([nn, 1])? * sc_t).reshape([nn * 8])?.to_vec()?;
    let mv: Vec<zyx::bf16> = (dmin.reshape([nn, 1])? * m_t).reshape([nn * 8])?.to_vec()?;
    assert_eq!(sv.len(), n * 8);
    let mut rsc = vec![[0u8; 8]; n];
    let mut rm = vec![[0u8; 8]; n];
    for b in 0..n {
        for j in 0..8 {
            rsc[b][j] = sv[b * 8 + j].to_f32().round() as u8;
            rm[b][j] = (mv[b * 8 + j].to_f32() * 2.0).round() as u8;
        }
    }
    for b in 0..n {
        let mut sb = [0u8; 12];
        sb[..4].copy_from_slice(&rsc[b][..4]);
        sb[4..8].copy_from_slice(&rm[b][..4]);
        for j in 4..8 {
            sb[j + 4] = (rsc[b][j] & 15) | ((rm[b][j] & 15) << 4);
            sb[j - 4] |= (rsc[b][j] >> 4) << 6;
            sb[j] |= (rm[b][j] >> 4) << 6;
        }
        assert_eq!(&raw[b * 144 + 4..b * 144 + 16], &sb, "block {b} scales");
    }
    Ok(())
}

#[test]
fn dequantize_q3k_minimal() -> Result<(), ZyxError> {
    if !Tensor::dtype_capability(DType::F16).any()
        || !Tensor::dtype_capability(DType::U8).any()
        || !Tensor::dtype_capability(DType::U16).any()
        || !Tensor::dtype_capability(DType::I8).any()
    {
        return Ok(());
    }
    // Minimal structural reproducer: single zeroed Q3_K block.
    let t = Tensor::from_vec(vec![0u8; 110], [1i64, 110i64])?;
    let got = t.dequantize_dense(QDType::Q3_K, DType::F32)?.to_vec::<f32>()?;
    assert_eq!(got.len(), 256);
    Ok(())
}

#[test]
fn dequantize_4bit() -> Result<(), ZyxError> {
    if !Tensor::dtype_capability(DType::F16).any()
        || !Tensor::dtype_capability(DType::U8).any()
        || !Tensor::dtype_capability(DType::U16).any()
        || !Tensor::dtype_capability(DType::I8).any()
    {
        return Ok(());
    }
    // Reference vectors from gguf-py (one fixed-seed block per type,
    // ~10 evenly spaced spot checks).
    let cases: &[Case] = &[
        (
            QDType::Q4_0,
            &[
                216, 227, 36, 245, 236, 168, 81, 38, 155, 177, 28, 38, 61, 83, 130, 43, 230, 229,
            ],
            &[
                (0, 4016.0),
                (3, -0.0),
                (6, -3012.0),
                (9, 2008.0),
                (12, 6024.0),
                (15, 3012.0),
                (18, -6024.0),
                (21, 6024.0),
                (24, 7028.0),
                (27, 3012.0),
            ],
        ),
        (
            QDType::Q4_1,
            &[
                203, 75, 242, 225, 145, 166, 143, 255, 69, 251, 221, 36, 112, 52, 224, 60, 148, 67, 66, 181,
            ],
            &[
                (0, -745.414_06),
                (3, -527.210_94),
                (6, -558.382_8),
                (9, -698.65625),
                (12, -698.65625),
                (15, -683.070_3),
                (18, -636.3125),
                (21, -527.210_94),
                (24, -651.898_44),
                (27, -714.242_2),
            ],
        ),
        (
            QDType::Q4_K,
            &[
                221, 60, 115, 18, 27, 91, 116, 73, 124, 215, 193, 202, 200, 99, 215, 110, 227, 16, 219, 172, 188, 63, 157, 84,
                209, 113, 191, 38, 153, 61, 36, 138, 194, 6, 172, 36, 46, 48, 189, 77, 197, 178, 175, 120, 148, 137, 142, 155,
                22, 148, 186, 219, 124, 140, 135, 82, 41, 214, 223, 5, 104, 5, 16, 189, 209, 147, 101, 164, 90, 147, 8, 253, 232,
                51, 144, 83, 232, 15, 2, 47, 231, 67, 175, 117, 175, 60, 193, 9, 48, 96, 41, 34, 99, 74, 137, 157, 82, 85, 59,
                226, 246, 143, 11, 51, 95, 10, 108, 181, 35, 42, 92, 173, 51, 176, 82, 100, 117, 84, 188, 88, 187, 207, 26, 17,
                52, 98, 141, 75, 212, 237, 207, 50, 100, 215, 47, 192, 103, 230, 198, 204, 134, 184, 8, 243,
            ],
            &[
                (0, 98.434_21),
                (25, 65.607_06),
                (50, 328.253_4),
                (75, 316.112_5),
                (100, 76.588_806),
                (125, -0.007_872_581_5),
                (150, 106.970_146),
                (175, 207.862_76),
                (200, 307.554_5),
                (225, 401.178_2),
            ],
        ),
        (
            QDType::IQ4_NL,
            &[
                10, 119, 184, 131, 175, 221, 38, 184, 124, 85, 127, 225, 143, 132, 181, 133, 235, 184,
            ],
            &[
                (0, 28832.0),
                (3, 1989408.0),
                (6, 1528096.0),
                (9, -2998528.0),
                (12, -1009120.0),
                (15, 28832.0),
                (18, 720800.0),
                (21, 1095616.0),
                (24, -288320.0),
                (27, 28832.0),
            ],
        ),
        (
            QDType::IQ4_XS,
            &[
                121, 22, 40, 56, 76, 28, 153, 113, 65, 178, 16, 139, 66, 195, 60, 149, 108, 229, 29, 38, 50, 129, 84, 217, 61,
                46, 132, 157, 10, 72, 45, 220, 96, 137, 161, 112, 123, 83, 194, 241, 206, 192, 180, 110, 50, 243, 161, 126, 206,
                53, 173, 243, 3, 198, 151, 209, 211, 39, 181, 227, 230, 222, 22, 233, 202, 161, 56, 220, 94, 107, 50, 83, 206,
                223, 34, 238, 157, 94, 240, 72, 28, 205, 58, 65, 227, 219, 121, 87, 94, 62, 48, 51, 247, 39, 99, 217, 108, 215,
                144, 110, 90, 17, 32, 171, 89, 143, 176, 114, 248, 213, 226, 8, 104, 253, 111, 139, 242, 104, 22, 187, 124, 1,
                133, 78, 111, 142, 29, 251, 230, 48, 79, 101, 139, 117, 6, 109,
            ],
            &[
                (0, 3.286_895_8),
                (25, -2.812_824_2),
                (50, 0.006_320_953_4),
                (75, -1.232_585_9),
                (100, 1.077_722_5),
                (125, 1.077_722_5),
                (150, -4.107_039_5),
                (175, 0.540_441_5),
                (200, 0.026_864_052),
                (225, 4.108_619_7),
            ],
        ),
    ];
    for &(q, bytes, spots) in cases {
        let t = Tensor::from_vec(bytes.to_vec(), [1i64, bytes.len() as i64])?;
        let got = t.dequantize_dense(q, DType::F32)?.to_vec::<f32>()?;
        assert_eq!(got.len(), q.elems_per_block() as usize, "{q}: length");
        for &(i, e) in spots {
            let g = got[i];
            if e.is_nan() {
                assert!(g.is_nan(), "{q} idx {i}: expected NaN, got {g}");
            } else {
                let tol = 1e-5 * e.abs().max(1.0);
                assert!((g - e).abs() <= tol, "{q} idx {i}: got {g}, expected {e}");
            }
        }
    }
    Ok(())
}

#[test]
fn dequantize_5bit() -> Result<(), ZyxError> {
    if !Tensor::dtype_capability(DType::F16).any()
        || !Tensor::dtype_capability(DType::U8).any()
        || !Tensor::dtype_capability(DType::U16).any()
        || !Tensor::dtype_capability(DType::I8).any()
    {
        return Ok(());
    }
    let cases: &[Case] = &[
        (
            QDType::Q5_0,
            &[
                39, 223, 162, 143, 24, 77, 89, 91, 229, 75, 173, 245, 5, 19, 201, 104, 174, 242, 56, 222, 149, 121,
            ],
            &[
                (0, 3204.25),
                (3, 2288.75),
                (6, 5035.25),
                (9, -3662.0),
                (12, 3662.0),
                (15, -4119.75),
                (18, 915.5),
                (21, 457.75),
                (24, -5493.0),
                (27, -6866.25),
            ],
        ),
        (
            QDType::Q5_1,
            &[
                100, 194, 3, 123, 70, 55, 211, 169, 79, 74, 75, 155, 185, 183, 121, 25, 141, 172, 91, 57, 35, 171, 101, 48,
            ],
            &[
                (0, 57_392.07),
                (3, 57_404.85),
                (6, 57_360.117),
                (9, 57_350.53),
                (12, 57_379.29),
                (15, 57440.0),
                (18, 57_427.22),
                (21, 57_404.85),
                (24, 57_363.313),
                (27, 57_379.29),
            ],
        ),
        (
            QDType::Q5_K,
            &[
                121, 69, 161, 67, 248, 50, 136, 240, 61, 214, 244, 141, 146, 140, 243, 244, 159, 233, 110, 107, 185, 52, 10, 119,
                69, 101, 143, 143, 94, 167, 50, 233, 253, 148, 88, 228, 236, 56, 100, 209, 27, 19, 113, 92, 103, 96, 189, 78,
                206, 59, 137, 71, 218, 227, 0, 216, 205, 117, 21, 60, 193, 36, 213, 222, 206, 124, 225, 139, 168, 83, 70, 233,
                59, 233, 252, 93, 97, 134, 239, 141, 51, 174, 47, 27, 106, 148, 164, 123, 26, 3, 42, 31, 195, 165, 27, 253, 211,
                170, 207, 27, 77, 6, 115, 86, 29, 139, 184, 119, 223, 8, 22, 128, 100, 131, 173, 224, 58, 187, 141, 38, 44, 152,
                208, 180, 69, 231, 216, 207, 141, 210, 176, 153, 43, 79, 144, 122, 213, 173, 74, 247, 122, 131, 115, 40, 156,
                203, 160, 175, 64, 182, 251, 253, 214, 144, 128, 153, 9, 193, 207, 250, 122, 172, 163, 233, 9, 117, 222, 167, 50,
                35, 10, 12, 87, 242, 153, 147,
            ],
            &[
                (0, 8_961.381),
                (25, 7_429.037),
                (50, 3_746.941_4),
                (75, 1_158.867_2),
                (100, 5_729.537),
                (125, -49.587_89),
                (150, -34.330_08),
                (175, 1_625.203_1),
                (200, 3_973.634_8),
                (225, 7_788.908),
            ],
        ),
    ];
    for &(q, bytes, spots) in cases {
        let t = Tensor::from_vec(bytes.to_vec(), [1i64, bytes.len() as i64])?;
        let got = t.dequantize_dense(q, DType::F32)?.to_vec::<f32>()?;
        assert_eq!(got.len(), q.elems_per_block() as usize, "{q}: length");
        for &(i, e) in spots {
            let g = got[i];
            if e.is_nan() {
                assert!(g.is_nan(), "{q} idx {i}: expected NaN, got {g}");
            } else {
                let tol = 1e-5 * e.abs().max(1.0);
                assert!((g - e).abs() <= tol, "{q} idx {i}: got {g}, expected {e}");
            }
        }
    }
    Ok(())
}

#[test]
fn dequantize_8bit() -> Result<(), ZyxError> {
    if !Tensor::dtype_capability(DType::F16).any()
        || !Tensor::dtype_capability(DType::U8).any()
        || !Tensor::dtype_capability(DType::U16).any()
        || !Tensor::dtype_capability(DType::I8).any()
    {
        return Ok(());
    }
    // Q8_1 and Q8_K have no gguf-py class; vectors come from the 2-line
    // manual NumPy formulas (f16/f32 scale times signed bytes).
    let cases: &[Case] = &[
        (
            QDType::Q8_0,
            &[
                172, 229, 193, 175, 102, 216, 12, 3, 14, 65, 85, 196, 188, 158, 82, 239, 87, 15, 186, 150, 199, 226, 230, 11,
                181, 77, 87, 222, 7, 194, 238, 235, 33, 137,
            ],
            &[
                (0, 91476.0),
                (3, 58080.0),
                (6, -20328.0),
                (9, 87120.0),
                (12, -119064.0),
                (15, -21780.0),
                (18, 82764.0),
                (21, -15972.0),
                (24, -126324.0),
                (27, 90024.0),
            ],
        ),
        (
            QDType::Q8_1,
            &[
                231, 54, 99, 153, 199, 252, 23, 109, 0, 85, 35, 46, 189, 173, 135, 75, 51, 185, 196, 27, 227, 117, 7, 62, 98,
                154, 108, 212, 128, 220, 60, 203, 242, 18, 252, 65,
            ],
            &[
                (0, -24.589_6),
                (3, 47.022_217),
                (6, 15.098_877),
                (9, -35.805_91),
                (12, 22.001_22),
                (15, 11.647_705),
                (18, 3.019_775_4),
                (21, -44.002_44),
                (24, -55.21875),
                (27, -22.864_014),
            ],
        ),
        (
            QDType::Q8_K,
            &[
                202, 129, 115, 56, 78, 197, 240, 247, 111, 41, 15, 33, 22, 164, 178, 221, 92, 74, 82, 242, 232, 203, 91, 223, 73,
                3, 171, 102, 118, 29, 64, 174, 140, 250, 174, 120, 208, 110, 39, 138, 176, 156, 241, 191, 179, 136, 86, 39, 6,
                90, 115, 194, 5, 102, 202, 5, 105, 157, 123, 172, 239, 142, 22, 233, 251, 139, 158, 213, 92, 248, 224, 93, 82,
                122, 0, 211, 122, 95, 119, 184, 215, 216, 67, 247, 2, 157, 117, 37, 254, 189, 185, 94, 110, 109, 172, 233, 73,
                190, 149, 219, 229, 107, 33, 244, 196, 64, 109, 6, 224, 169, 12, 61, 231, 118, 31, 131, 15, 19, 135, 164, 227,
                105, 231, 131, 136, 185, 46, 93, 238, 170, 81, 207, 190, 168, 24, 98, 107, 254, 168, 45, 101, 32, 16, 212, 27,
                219, 29, 197, 68, 155, 74, 231, 4, 123, 246, 50, 175, 1, 78, 65, 223, 121, 104, 21, 123, 153, 92, 139, 40, 19,
                170, 203, 93, 63, 106, 134, 12, 183, 188, 151, 146, 186, 0, 167, 164, 38, 38, 61, 35, 187, 148, 235, 111, 183,
                24, 196, 189, 250, 222, 219, 88, 230, 70, 178, 17, 189, 98, 199, 22, 212, 78, 193, 107, 164, 90, 16, 130, 209,
                99, 183, 115, 129, 133, 97, 112, 66, 230, 41, 98, 188, 79, 154, 247, 52, 157, 4, 130, 208, 148, 163, 212, 148,
                51, 67, 60, 108, 103, 133, 191, 59, 176, 151, 196, 127, 241, 119, 173, 6, 188, 234, 124, 192, 249, 66, 43, 30,
                52, 162, 63, 30, 191, 28, 150, 187, 113, 176, 32, 64, 132, 127, 221, 36, 188, 210, 246, 4, 22, 39, 52, 127, 35,
                194,
            ],
            &[
                (0, 0.006_676_507_6),
                (25, 0.005_921_772),
                (50, 0.000_290_282_94),
                (75, 0.005_515_376),
                (100, 0.001_915_867_4),
                (125, 0.005_399_263),
                (150, 0.000_232_226_36),
                (175, -0.004_238_131),
                (200, 0.004_063_961),
                (225, 0.002_380_32),
            ],
        ),
    ];
    for &(q, bytes, spots) in cases {
        let t = Tensor::from_vec(bytes.to_vec(), [1i64, bytes.len() as i64])?;
        let got = t.dequantize_dense(q, DType::F32)?.to_vec::<f32>()?;
        assert_eq!(got.len(), q.elems_per_block() as usize, "{q}: length");
        for &(i, e) in spots {
            let g = got[i];
            if e.is_nan() {
                assert!(g.is_nan(), "{q} idx {i}: expected NaN, got {g}");
            } else {
                let tol = 1e-5 * e.abs().max(1.0);
                assert!((g - e).abs() <= tol, "{q} idx {i}: got {g}, expected {e}");
            }
        }
    }
    Ok(())
}

#[test]
fn dequantize_2bit() -> Result<(), ZyxError> {
    if !Tensor::dtype_capability(DType::F16).any()
        || !Tensor::dtype_capability(DType::U8).any()
        || !Tensor::dtype_capability(DType::U16).any()
        || !Tensor::dtype_capability(DType::I8).any()
    {
        return Ok(());
    }
    let cases: &[Case] = &[
        (
            QDType::Q2_K,
            &[
                196, 62, 193, 149, 218, 82, 235, 61, 125, 219, 95, 127, 178, 192, 38, 222, 182, 50, 119, 69, 37, 94, 166, 49, 95,
                61, 17, 215, 50, 25, 139, 24, 139, 213, 72, 96, 162, 155, 197, 53, 83, 78, 247, 182, 94, 213, 246, 186, 160, 118,
                29, 133, 196, 146, 221, 173, 89, 232, 142, 112, 186, 2, 88, 82, 180, 11, 171, 191, 131, 153, 30, 97, 53, 207, 72,
                170, 85, 2, 191, 19, 184, 41, 51, 214,
            ],
            &[
                (0, 1_190.607_4),
                (25, 298.813_48),
                (50, 893.134_3),
                (75, 1_289.884_3),
                (100, 1388.625),
                (125, 299.304_93),
                (150, 1_290.420_4),
                (175, 495.9375),
                (200, 1_091.151_9),
                (225, 198.643_07),
            ],
        ),
        (
            QDType::IQ2_XXS,
            &[
                54, 247, 169, 86, 155, 65, 59, 103, 180, 178, 230, 242, 197, 234, 144, 129, 40, 91, 148, 77, 85, 118, 200, 12,
                26, 164, 162, 69, 21, 233, 24, 112, 64, 8, 76, 87, 72, 117, 5, 8, 153, 7, 201, 39, 223, 90, 66, 46, 81, 52, 22,
                179, 144, 101, 187, 37, 254, 108, 229, 13, 5, 117, 38, 202, 215, 138,
            ],
            &[
                (0, 679328.0),
                (25, -679328.0),
                (50, -1015300.0),
                (75, 1938300.0),
                (100, 158756.0),
                (125, -158756.0),
                (150, 92300.0),
                (175, -206752.0),
                (200, 383968.0),
                (225, 502112.0),
            ],
        ),
        (
            QDType::IQ2_XS,
            &[
                109, 241, 21, 136, 93, 208, 215, 116, 252, 11, 149, 193, 40, 118, 254, 83, 34, 56, 179, 147, 88, 174, 25, 240,
                160, 181, 133, 239, 215, 154, 128, 219, 42, 119, 158, 95, 4, 114, 100, 203, 227, 133, 95, 138, 212, 140, 152, 53,
                172, 142, 36, 205, 217, 247, 168, 199, 120, 12, 215, 206, 246, 77, 184, 146, 6, 240, 151, 108, 128, 160, 130,
                152, 113, 177,
            ],
            &[
                (0, -520875.0),
                (25, -1134813.0),
                (50, -451425.0),
                (75, -11112.0),
                (100, 11112.0),
                (125, 729225.0),
                (150, 590325.0),
                (175, 188904.0),
                (200, 104175.0),
                (225, 33336.0),
            ],
        ),
        (
            QDType::IQ2_S,
            &[
                180, 63, 191, 23, 48, 156, 239, 15, 16, 169, 222, 193, 210, 28, 145, 11, 25, 106, 223, 253, 97, 248, 0, 65, 158,
                143, 94, 62, 21, 82, 79, 228, 88, 242, 230, 184, 12, 237, 182, 254, 6, 63, 159, 15, 117, 241, 163, 166, 180, 82,
                23, 21, 13, 56, 227, 21, 149, 13, 246, 52, 30, 19, 221, 87, 140, 35, 5, 150, 232, 0, 217, 75, 39, 48, 61, 36, 32,
                252, 37, 73, 119, 119,
            ],
            &[
                (0, 51.996_094),
                (25, 42.126_465),
                (50, -51.755_37),
                (75, -1.925_781_3),
                (100, 258.776_86),
                (125, 186.560_06),
                (150, 30.090_332),
                (175, 114.343_26),
                (200, 28.886_719),
                (225, 90.270_996),
            ],
        ),
    ];
    for &(q, bytes, spots) in cases {
        let t = Tensor::from_vec(bytes.to_vec(), [1i64, bytes.len() as i64])?;
        let got = t.dequantize_dense(q, DType::F32)?.to_vec::<f32>()?;
        assert_eq!(got.len(), q.elems_per_block() as usize, "{q}: length");
        for &(i, e) in spots {
            let g = got[i];
            if e.is_nan() {
                assert!(g.is_nan(), "{q} idx {i}: expected NaN, got {g}");
            } else {
                let tol = 1e-5 * e.abs().max(1.0);
                assert!((g - e).abs() <= tol, "{q} idx {i}: got {g}, expected {e}");
            }
        }
    }
    Ok(())
}

#[test]
fn dequantize_3bit() -> Result<(), ZyxError> {
    if !Tensor::dtype_capability(DType::F16).any()
        || !Tensor::dtype_capability(DType::U8).any()
        || !Tensor::dtype_capability(DType::U16).any()
        || !Tensor::dtype_capability(DType::I8).any()
    {
        return Ok(());
    }
    let cases: &[Case] = &[
        (
            QDType::Q3_K,
            &[
                181, 191, 159, 64, 223, 174, 218, 60, 93, 167, 173, 98, 120, 177, 64, 230, 6, 8, 27, 118, 63, 58, 89, 94, 35,
                239, 176, 49, 48, 147, 173, 22, 36, 233, 94, 222, 193, 54, 197, 55, 227, 102, 44, 28, 51, 150, 68, 13, 59, 41,
                66, 53, 208, 95, 118, 31, 85, 160, 135, 207, 80, 114, 193, 140, 83, 248, 135, 237, 68, 121, 253, 208, 128, 74,
                228, 84, 51, 41, 229, 141, 38, 94, 253, 24, 185, 190, 18, 0, 171, 70, 94, 165, 213, 189, 236, 226, 134, 171, 7,
                91, 64, 194, 21, 110, 222, 78, 36, 141, 230, 158,
            ],
            &[
                (0, -0.0),
                (25, -0.0),
                (50, 0.0),
                (75, 0.323_364_26),
                (100, 0.222_312_93),
                (125, 0.606_308),
                (150, 0.296_417_24),
                (175, -0.0),
                (200, -0.0),
                (225, 0.626_518_25),
            ],
        ),
        (
            QDType::IQ3_XXS,
            &[
                122, 94, 59, 97, 149, 216, 248, 88, 74, 52, 13, 52, 3, 75, 18, 250, 59, 27, 154, 238, 170, 41, 199, 46, 73, 114,
                63, 162, 137, 157, 80, 85, 103, 27, 152, 96, 27, 118, 216, 54, 200, 228, 44, 211, 47, 48, 204, 147, 40, 140, 230,
                68, 138, 107, 231, 243, 129, 2, 153, 187, 51, 159, 57, 76, 153, 185, 42, 243, 145, 73, 12, 53, 37, 72, 53, 123,
                208, 236, 231, 50, 170, 190, 16, 210, 242, 94, 134, 193, 123, 134, 103, 14, 45, 19, 155, 39, 63, 210,
            ],
            &[
                (0, 26113.5),
                (25, 3730.5),
                (50, -11191.5),
                (75, 84143.5),
                (100, 9533.5),
                (125, -47667.5),
                (150, -70672.25),
                (175, 7046.5),
                (200, 16165.5),
                (225, -100723.5),
            ],
        ),
        (
            QDType::IQ3_S,
            &[
                193, 193, 127, 240, 169, 151, 133, 81, 155, 160, 149, 9, 68, 64, 193, 124, 15, 77, 242, 184, 81, 238, 55, 232,
                38, 21, 12, 69, 136, 248, 146, 66, 35, 204, 220, 204, 233, 164, 67, 171, 205, 60, 253, 5, 105, 33, 249, 31, 83,
                116, 79, 122, 44, 170, 55, 204, 64, 107, 166, 29, 240, 65, 155, 125, 116, 21, 217, 183, 92, 84, 102, 156, 5, 153,
                36, 211, 71, 226, 200, 217, 104, 135, 175, 117, 120, 6, 85, 239, 115, 86, 183, 33, 47, 50, 124, 92, 226, 59, 55,
                38, 73, 109, 87, 202, 59, 186, 129, 6, 154, 64,
            ],
            &[
                (0, -94.939_45),
                (25, 129.462_89),
                (50, -48.908_203),
                (75, -261.802_73),
                (100, 14.384_766),
                (125, -8.630_859),
                (150, -422.912_1),
                (175, -382.634_77),
                (200, -8.630_859),
                (225, 181.248_05),
            ],
        ),
    ];
    for &(q, bytes, spots) in cases {
        let t = Tensor::from_vec(bytes.to_vec(), [1i64, bytes.len() as i64])?;
        let got = t.dequantize_dense(q, DType::F32)?.to_vec::<f32>()?;
        assert_eq!(got.len(), q.elems_per_block() as usize, "{q}: length");
        for &(i, e) in spots {
            let g = got[i];
            if e.is_nan() {
                assert!(g.is_nan(), "{q} idx {i}: expected NaN, got {g}");
            } else {
                let tol = 1e-5 * e.abs().max(1.0);
                assert!((g - e).abs() <= tol, "{q} idx {i}: got {g}, expected {e}");
            }
        }
    }
    Ok(())
}

#[test]
fn dequantize_1bit() -> Result<(), ZyxError> {
    if !Tensor::dtype_capability(DType::F16).any()
        || !Tensor::dtype_capability(DType::U8).any()
        || !Tensor::dtype_capability(DType::U16).any()
        || !Tensor::dtype_capability(DType::I8).any()
    {
        return Ok(());
    }
    let cases: &[Case] = &[
        (
            QDType::IQ1_S,
            &[
                78, 37, 99, 113, 128, 87, 82, 247, 190, 51, 50, 110, 28, 116, 242, 166, 122, 175, 186, 135, 237, 225, 46, 195,
                144, 98, 88, 179, 233, 141, 239, 238, 202, 217, 21, 247, 183, 92, 236, 138, 117, 209, 192, 159, 43, 67, 132, 209,
                86, 33,
            ],
            &[
                (0, -0.349_674_22),
                (25, -0.038_852_69),
                (50, 0.028_491_974),
                (75, -0.002_590_179_4),
                (100, -0.028_491_974),
                (125, 0.199_443_82),
                (150, 0.054_393_77),
                (175, 0.209_804_53),
                (200, -0.256_427_76),
                (225, -0.090_656_28),
            ],
        ),
        (
            QDType::IQ1_M,
            &[
                71, 204, 70, 9, 7, 106, 33, 191, 38, 132, 130, 71, 151, 106, 56, 62, 106, 139, 209, 113, 27, 19, 213, 185, 255,
                92, 145, 18, 52, 4, 155, 39, 201, 170, 196, 233, 160, 190, 211, 101, 236, 42, 37, 34, 204, 133, 236, 3, 126, 216,
                174, 244, 154, 230, 54, 61,
            ],
            &[
                (0, 19.872_925),
                (25, -3.275_756_8),
                (50, -1.965_454_1),
                (75, 19.872_925),
                (100, 1.091_919),
                (125, 9.827_270_5),
                (150, -13.758_179),
                (175, -7.643_432_6),
                (200, -25.550_903),
                (225, -1.965_454_1),
            ],
        ),
    ];
    for &(q, bytes, spots) in cases {
        let t = Tensor::from_vec(bytes.to_vec(), [1i64, bytes.len() as i64])?;
        let got = t.dequantize_dense(q, DType::F32)?.to_vec::<f32>()?;
        assert_eq!(got.len(), q.elems_per_block() as usize, "{q}: length");
        for &(i, e) in spots {
            let g = got[i];
            if e.is_nan() {
                assert!(g.is_nan(), "{q} idx {i}: expected NaN, got {g}");
            } else {
                let tol = 1e-5 * e.abs().max(1.0);
                assert!((g - e).abs() <= tol, "{q} idx {i}: got {g}, expected {e}");
            }
        }
    }
    Ok(())
}

#[test]
fn dequantize_6bit() -> Result<(), ZyxError> {
    if !Tensor::dtype_capability(DType::F16).any()
        || !Tensor::dtype_capability(DType::U8).any()
        || !Tensor::dtype_capability(DType::U16).any()
        || !Tensor::dtype_capability(DType::I8).any()
    {
        return Ok(());
    }
    let cases: &[Case] = &[(
        QDType::Q6_K,
        &[
            97, 235, 189, 182, 161, 67, 118, 134, 128, 202, 195, 253, 61, 169, 16, 196, 16, 171, 64, 231, 191, 50, 191, 212, 238,
            27, 186, 30, 219, 12, 209, 154, 238, 86, 78, 200, 232, 85, 222, 123, 2, 237, 179, 136, 200, 34, 6, 81, 241, 170, 213,
            167, 38, 107, 237, 121, 19, 119, 222, 93, 246, 162, 34, 166, 186, 230, 59, 97, 149, 106, 215, 173, 46, 108, 252, 178,
            232, 110, 161, 198, 82, 215, 18, 212, 125, 187, 123, 202, 171, 168, 46, 158, 85, 103, 43, 231, 182, 191, 163, 143,
            227, 99, 223, 85, 198, 214, 201, 22, 187, 223, 67, 5, 42, 231, 128, 26, 164, 120, 68, 70, 89, 55, 201, 156, 116, 155,
            0, 55, 228, 195, 99, 126, 175, 186, 33, 234, 244, 230, 67, 103, 14, 75, 236, 148, 77, 31, 137, 210, 131, 236, 171,
            213, 150, 90, 27, 180, 233, 111, 67, 168, 1, 116, 127, 107, 242, 55, 130, 113, 222, 156, 213, 7, 228, 162, 60, 61,
            213, 176, 95, 234, 107, 198, 217, 223, 1, 168, 118, 225, 66, 115, 148, 25, 67, 230, 123, 189, 9, 128, 123, 58, 157,
            167, 217, 49, 180, 237, 217, 141, 202, 205,
        ],
        &[
            (0, 48_095.53),
            (25, 6622.6875),
            (50, 7_757.343_8),
            (75, -3_126.093_8),
            (100, -39_875.063),
            (125, 8058.375),
            (150, -10_304.531),
            (175, 18_964.969),
            (200, -24638.25),
            (225, -4_515.468_8),
        ],
    )];
    for &(q, bytes, spots) in cases {
        let t = Tensor::from_vec(bytes.to_vec(), [1i64, bytes.len() as i64])?;
        let got = t.dequantize_dense(q, DType::F32)?.to_vec::<f32>()?;
        assert_eq!(got.len(), q.elems_per_block() as usize, "{q}: length");
        for &(i, e) in spots {
            let g = got[i];
            if e.is_nan() {
                assert!(g.is_nan(), "{q} idx {i}: expected NaN, got {g}");
            } else {
                let tol = 1e-5 * e.abs().max(1.0);
                assert!((g - e).abs() <= tol, "{q} idx {i}: got {g}, expected {e}");
            }
        }
    }
    Ok(())
}

/// Host reference dequantizers for the ternary / 2-bit families, written
/// straight from `ggml-quants.c`. Returns the dense values in element order.
fn ref_pq2_0(blocks: &[u8], nb: usize) -> Vec<f32> {
    let mut out = Vec::new();
    for b in 0..nb {
        let base = b * 34;
        let d = f16::from_bits(u16::from_le_bytes([blocks[base], blocks[base + 1]])).to_f32();
        for j in 0..128 {
            let q = (blocks[base + 2 + j / 4] >> (2 * (j % 4))) & 3;
            out.push((f32::from(q) - 1.0) * d);
        }
    }
    out
}

fn ref_tq2_0(blocks: &[u8]) -> Vec<f32> {
    let d = f16::from_bits(u16::from_le_bytes([blocks[0], blocks[1]])).to_f32();
    let qs = &blocks[2..66];
    let mut out = Vec::new();
    for j in (0..64).step_by(32) {
        for l in 0..4 {
            for m in 0..32 {
                let q = (qs[j + m] >> (2 * l)) & 3;
                out.push((f32::from(q) - 1.0) * d);
            }
        }
    }
    out
}

/// Base-3 trit extraction: `byte * 3^n mod 256`, then `(x * 3) >> 8`.
fn ref_trit(bytes: &[u8], pow3: &[u32], d: f32, out: &mut Vec<f32>) {
    for &pow in pow3.iter() {
        for &byte in bytes {
            let wrapped = (u32::from(byte) * pow) as u8;
            let xi = ((u16::from(wrapped) * 3) >> 8) as f32;
            out.push((xi - 1.0) * d);
        }
    }
}

fn ref_tq1_0(blocks: &[u8]) -> Vec<f32> {
    let d = f16::from_bits(u16::from_le_bytes([blocks[52], blocks[53]])).to_f32();
    let pow3 = [1, 3, 9, 27, 81];
    let mut out = Vec::new();
    ref_trit(&blocks[0..32], &pow3, d, &mut out);
    ref_trit(&blocks[32..48], &pow3, d, &mut out);
    ref_trit(&blocks[48..52], &[1, 3, 9, 27], d, &mut out);
    out
}

fn ref_ptq1_0(blocks: &[u8]) -> Vec<f32> {
    let d = f16::from_bits(u16::from_le_bytes([blocks[26], blocks[27]])).to_f32();
    let pow3 = [1, 3, 9, 27, 81];
    let mut out = Vec::new();
    ref_trit(&blocks[0..16], &pow3, d, &mut out);
    ref_trit(&blocks[16..24], &pow3, d, &mut out);
    ref_trit(&blocks[24..26], &[1, 3, 9, 27], d, &mut out);
    out
}

#[test]
fn dequantize_ternary_and_2bit() -> Result<(), ZyxError> {
    // Deterministic pseudo-random block bytes for every family.
    let fill = |seed: u32, len: usize| -> Vec<u8> { (0..len).map(|i| ((i as u32 * 37 + seed * 101 + 11) % 251) as u8).collect() };
    // A finite f16 scale in the last two bytes of each block.
    let with_scale = |mut b: Vec<u8>, at: usize| -> Vec<u8> {
        b[at] = 0x00; // 0x3c00 = 1.0 in f16
        b[at + 1] = 0x3c;
        b
    };

    let cases: Vec<(QDType, Vec<u8>, Vec<f32>)> = vec![
        {
            let b0 = with_scale(fill(0, 34), 0);
            let b1 = with_scale(fill(1, 34), 0);
            let bytes = [b0, b1].concat();
            let want = ref_pq2_0(&bytes, 2);
            (QDType::PQ2_0, bytes, want)
        },
        {
            let bytes = with_scale(fill(2, 66), 0);
            let want = ref_tq2_0(&bytes);
            (QDType::TQ2_0, bytes.clone(), want)
        },
        {
            let bytes = with_scale(fill(3, 54), 52);
            let want = ref_tq1_0(&bytes);
            (QDType::TQ1_0, bytes.clone(), want)
        },
        {
            let bytes = with_scale(fill(4, 28), 26);
            let want = ref_ptq1_0(&bytes);
            (QDType::PTQ1_0, bytes.clone(), want)
        },
    ];

    for (q, bytes, want) in cases {
        let nb = bytes.len() as i64 / q.block_bytes();
        let t = Tensor::from(bytes).reshape([nb, q.block_bytes()])?;
        let got = t.dequantize_dense(q, DType::F32)?.to_vec::<f32>()?;
        assert_eq!(got.len(), want.len(), "{q}: length");
        assert_eq!(got.len(), (nb * q.elems_per_block()) as usize, "{q}: block length");
        for (i, (g, e)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(g, e, "{q} idx {i}");
        }
        // The GGUF codes round-trip through `from_code`.
        assert_eq!(QDType::from_code(q.gguf_code()), Some(q), "{q}: code {}", q.gguf_code());
    }
    Ok(())
}
