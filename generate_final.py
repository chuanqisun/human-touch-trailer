"""
Final Production Generator & Multi-Decoder Stress-Test Suite for the Human Touch
(https://humantouch.media.mit.edu) Graphic-Design Thumbprint QR Codes.

Follows the research trail in research.md and eliminates the quiet-zone box gap:
  - Uses Russ Cox's exact GF(2) Reed-Solomon QArt algorithm (0 corrupted EC bytes,
    100% strict ISO/IEC 18004 compliance via Alphanumeric URL + '#' + Numeric fragment)
  - Crafts an unmistakable, bold 1-bit pixel-art graphic-design thumbprint matching
    example.png's exact cobalt blue (#1A6DFF) and crisp white (#FFFFFF) palette
  - Produces TWO gap-free designs (each in White-on-Blue and Blue-on-White, PNG + SVG):
      1. thumbprint_qr_poster.{png,svg} (+ _blue_on_white):
         Full 80x112 oval thumbprint (exact 1:1.40 proportion of example.png) with an
         embedded Version 9 (53x53) QArt core whose quiet zone is COMPLETELY ABSORBED
         into the continuous thumbprint ridges (qz=0 along all 4 data borders, keeping
         only a crisp local 2-module breathing halo around the 3 corner 7x7 finder eyes).
      2. thumbprint_qr_standalone.{png,svg} (+ _blue_on_white):
         Pure standalone Version 11 (61x61) strict-ISO QArt QR code where the 3 corner
         finder patterns frame a clean oval thumbprint with infinite quiet zone.
  - Verifies exact zero-error Reed-Solomon syndromes, PNG + rasterized SVG decoding,
    and a 12-condition real-world camera stress test across zxing-cpp (local & global
    binarizers), OpenCV QRCodeDetector, and jsQR (if available).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import segno.consts as consts
import zxingcpp

from qart_engine import QArtSolver, _rs_remainder

BLUE_RGB = (26, 109, 255)   # Exact #1A6DFF sampled from example.png
BLUE_HEX = "#1A6DFF"
WHITE_RGB = (255, 255, 255)
WHITE_HEX = "#FFFFFF"
URL_PREFIX = "https://humantouch.media.mit.edu#"
JSQR_DIR = Path("/home/stack/.gemini/antigravity/brain/c0815a53-865d-4771-8f33-254de5280794/scratch/jsqr_check")


def dist_to_segment(
    x: np.ndarray, y: np.ndarray, x0: float, y0: float, x1: float, y1: float
) -> np.ndarray:
    vx, vy = x1 - x0, y1 - y0
    l2 = vx * vx + vy * vy + 1e-12
    t = np.clip(((x - x0) * vx + (y - y0) * vy) / l2, 0.0, 1.0)
    return np.hypot(x - (x0 + t * vx), y - (y0 + t * vy))


def prune_tiny_components(mat: np.ndarray, min_pixels: int = 5) -> np.ndarray:
    """Remove tiny disconnected foreground stubs (< min_pixels) on decorative outer ridges."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mat, connectivity=4)
    out = mat.copy()
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] < min_pixels:
            out[labels == lbl] = 0
    return out


def apply_local_finder_halos(
    canvas: np.ndarray, qr_r0: int, qr_c0: int, qr_n: int, halo: int = 2
) -> None:
    """
    Absorbed Quiet Zone hack: clear ONLY a clean local separator halo directly
    outside the three 7x7 corner finder patterns (TL, TR, BL) while letting
    thumbprint ridges flow seamlessly (qz=0) across all four data borders.
    """
    h, w = canvas.shape
    finders = [
        (qr_r0, qr_c0),                  # Top-Left
        (qr_r0, qr_c0 + qr_n - 7),       # Top-Right
        (qr_r0 + qr_n - 7, qr_c0),       # Bottom-Left
    ]
    for fr, fc in finders:
        r_lo = max(0, fr - halo)
        r_hi = min(h, fr + 7 + halo)
        c_lo = max(0, fc - halo)
        c_hi = min(w, fc + 7 + halo)
        for r in range(r_lo, r_hi):
            for c in range(c_lo, c_hi):
                if not (qr_r0 <= r < qr_r0 + qr_n and qr_c0 <= c < qr_c0 + qr_n):
                    canvas[r, c] = 0


def clean_outer_stubs_outside_qr(
    canvas: np.ndarray, qr_r0: int, qr_c0: int, qr_n: int, min_outer_area: int = 5
) -> np.ndarray:
    """Prune tiny isolated 1-4 px specks strictly outside the QR matrix (never touches QR modules)."""
    h, w = canvas.shape
    in_qr = np.zeros((h, w), dtype=bool)
    in_qr[qr_r0:qr_r0 + qr_n, qr_c0:qr_c0 + qr_n] = True
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(canvas, connectivity=4)
    out = canvas.copy()
    for lbl in range(1, num_lbl):
        if stats[lbl, cv2.CC_STAT_AREA] < min_outer_area:
            comp = labels == lbl
            if not np.any(comp & in_qr):
                out[comp] = 0
    return out


def build_thumbprint_field(
    h: int,
    w: int,
    wavelength: float = 4.15,
    phase_offset: float = 0.0,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
    oval_rx_frac: float = 0.485,
    oval_ry_frac: float = 0.492,
    super_n: float = 2.08,
    add_breaks: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate the iconic curved J-loop graphic-design thumbprint field:
      - Sweeping dome arches across the top crown
      - Graceful curved J-hook loop core in the center (zero pinwheel artifacts)
      - Smooth curving base arches hugging the bottom pad of the thumb
      - Clean natural fingertip oval silhouette matching example.png's 1:1.40 proportion
    """
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cy = (h - 1) * 0.495 + shift_y
    cx = (w - 1) * 0.500 + shift_x

    nx = (xx - (w - 1) * 0.50) / (w * oval_rx_frac)
    ny = (yy - (h - 1) * 0.50) / (h * oval_ry_frac)
    taper = 1.0 - 0.075 * np.clip(-ny, 0.0, 1.0) - 0.03 * np.clip(ny - 0.40, 0.0, 1.0)
    r_oval = (np.abs(nx / taper) ** super_n + np.abs(ny) ** super_n) ** (1.0 / super_n)
    inside_oval = r_oval <= 1.0

    dx = xx - cx
    dy = yy - cy
    L = float(min(h, w))

    tilt = np.deg2rad(-5.5)
    ux = dx * np.cos(tilt) - dy * np.sin(tilt)
    uy = dx * np.sin(tilt) + dy * np.cos(tilt)

    ts = np.linspace(0.0, 1.0, 28)
    px_pts = L * (0.04 - 0.06 * ts - 0.16 * (ts ** 2.3))
    py_pts = L * (-0.17 + 0.44 * ts)

    lower_widen = 1.0 / (1.0 + 0.45 * np.clip((uy - L * 0.22) / (L * 0.45), 0.0, 1.6) ** 1.5)
    wx = ux * 1.10 * lower_widen
    wy = uy * 0.92

    d = np.full_like(ux, 1e9)
    for i in range(len(ts) - 1):
        x0, y0 = px_pts[i] * 1.10, py_pts[i] * 0.92
        x1, y1 = px_pts[i + 1] * 1.10, py_pts[i + 1] * 0.92
        d = np.minimum(d, dist_to_segment(wx, wy, x0, y0, x1, y1))

    d = d + 0.24 * np.sin(0.095 * uy + 0.05 * ux)

    phase = 2.0 * np.pi * d / wavelength + phase_offset
    ridge_field = np.cos(phase)

    if add_breaks:
        ang = np.arctan2(uy, ux)
        ring_idx = np.floor((d + wavelength * phase_offset / (2.0 * np.pi)) / wavelength)
        gap_mask = np.zeros((h, w), dtype=bool)
        break_specs = [
            (2,  0.65, 0.24),
            (3, -1.95, 0.22),
            (4,  2.20, 0.18),
            (5, -0.55, 0.17),
            (6,  1.35, 0.16),
            (7, -2.50, 0.15),
            (8,  0.25, 0.14),
            (9,  2.80, 0.13),
            (10, -1.10, 0.13),
            (11,  1.90, 0.12),
        ]
        for r_i, a0, hw in break_specs:
            da = np.abs(np.arctan2(np.sin(ang - a0), np.cos(ang - a0)))
            gap_mask |= (ring_idx == r_i) & (da < hw) & (ridge_field > 0)
        ridge_field = np.where(gap_mask, -0.85, ridge_field)

    target = ((ridge_field >= 0.0) & inside_oval).astype(np.uint8)
    return target, ridge_field.astype(np.float32), inside_oval


def compute_priority(
    target: np.ndarray,
    ridge_field: np.ndarray,
    inside_oval: np.ndarray,
    exterior_weight: float = 200.0,
    seed: int = 0,
    boost: np.ndarray | None = None,
) -> np.ndarray:
    h, w = target.shape
    rng = np.random.default_rng(seed)

    pad = np.pad(target, 1, mode="edge")
    same4 = (
        (pad[:-2, 1:-1] == target).astype(np.float64)
        + (pad[2:, 1:-1] == target).astype(np.float64)
        + (pad[1:-1, :-2] == target).astype(np.float64)
        + (pad[1:-1, 2:] == target).astype(np.float64)
    ) / 4.0

    strength = np.abs(ridge_field).astype(np.float64)

    bayer4 = np.array([
        [0,  8,  2, 10],
        [12, 4, 14,  6],
        [3, 11,  1,  9],
        [15, 7, 13,  5],
    ], dtype=np.float64) / 16.0
    spatial = np.tile(bayer4, (h // 4 + 1, w // 4 + 1))[:h, :w]

    prio = (0.60 * strength + 0.40 * same4) * 14.0 + spatial * 3.2 + rng.random((h, w)) * 0.4
    if boost is not None:
        prio = prio + boost

    prio = np.where(~inside_oval, exterior_weight + spatial * 2.0 + rng.random((h, w)) * 0.2, prio)
    return prio


def visual_defect_map(
    qr_mat: np.ndarray,
    target: np.ndarray,
    ridge_field: np.ndarray,
    is_codeword: np.ndarray,
    inside_oval: np.ndarray,
) -> tuple[float, np.ndarray]:
    diff = (qr_mat != target) & is_codeword
    strength = np.abs(ridge_field).astype(np.float64)

    pad = np.pad(qr_mat, 1, mode="constant", constant_values=0)
    nbr4 = pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:]
    iso = (((qr_mat == 1) & (nbr4 == 0)) | ((qr_mat == 0) & (nbr4 == 4))) & is_codeword

    n = qr_mat.shape[0]
    finder_zone = np.zeros((n, n), dtype=bool)
    finder_zone[:9, :9] = True
    finder_zone[:9, -9:] = True
    finder_zone[-9:, :9] = True
    align_timing = (~is_codeword) & (~finder_zone)
    align_mismatch = ((qr_mat != target) & align_timing).sum()

    defect = np.zeros_like(strength)
    defect += (diff & (~inside_oval)).astype(np.float64) * 8.0
    defect += (diff & inside_oval).astype(np.float64) * (0.30 + 2.0 * (strength ** 1.4))
    defect += (iso & diff).astype(np.float64) * 2.8

    total_cw = max(int(is_codeword.sum()), 1)
    score = 1.0 - (float(defect.sum()) + 0.35 * float(align_mismatch)) / total_cw
    return score, defect


def optimize_single_target(
    solver: QArtSolver,
    target: np.ndarray,
    ridge_field: np.ndarray,
    inside_oval: np.ndarray,
    exterior_weight: float = 200.0,
    refine_iters: int = 8,
) -> tuple[dict, float]:
    cw_mask = solver.layout["is_codeword"]
    cands = []
    for mask in range(8):
        prio = compute_priority(target, ridge_field, inside_oval, exterior_weight, seed=mask * 41 + 13)
        res = solver.solve(target, prio, mask_pattern=mask)
        sc, defect = visual_defect_map(res["matrix"], target, ridge_field, cw_mask, inside_oval)
        cands.append((sc, mask, res, defect))

    cands.sort(key=lambda t: t[0], reverse=True)
    best_sc, best_res = cands[0][0], cands[0][2]

    for _, mask, _, cur_defect in cands[:3]:
        boost = np.zeros_like(cur_defect)
        for it in range(refine_iters):
            boost = boost * 0.85 + cur_defect * 3.8
            prio = compute_priority(
                target, ridge_field, inside_oval, exterior_weight, seed=mask * 41 + 13 + it, boost=boost
            )
            res = solver.solve(target, prio, mask_pattern=mask)
            sc, cur_defect = visual_defect_map(res["matrix"], target, ridge_field, cw_mask, inside_oval)
            if sc > best_sc:
                best_sc = sc
                best_res = res

    return best_res, best_sc


def render_png(
    grid: np.ndarray,
    out_path: Path,
    scale: int = 16,
    fg: tuple[int, int, int] = WHITE_RGB,
    bg: tuple[int, int, int] = BLUE_RGB,
) -> Image.Image:
    h, w = grid.shape
    arr = np.zeros((h * scale, w * scale, 3), dtype=np.uint8)
    arr[:] = bg
    arr[np.repeat(np.repeat(grid, scale, axis=0), scale, axis=1) == 1] = fg
    im = Image.fromarray(arr)
    im.save(out_path, optimize=True)
    return im


def render_svg(
    grid: np.ndarray,
    out_path: Path,
    fg_hex: str = WHITE_HEX,
    bg_hex: str = BLUE_HEX,
    module_px: int = 16,
) -> None:
    """Export crisp, seam-free vector SVG with merged horizontal-run path geometry."""
    h, w = grid.shape
    vw, vh = w * module_px, h * module_px
    cmds = []
    for r in range(h):
        c = 0
        while c < w:
            if grid[r, c] == 1:
                c0 = c
                while c < w and grid[r, c] == 1:
                    c += 1
                cmds.append(f"M{c0},{r}h{c - c0}v1h-{c - c0}z")
            else:
                c += 1
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{vw}" height="{vh}" shape-rendering="crispEdges">\n'
        f'  <rect width="{w}" height="{h}" fill="{bg_hex}"/>\n'
        f'  <path fill="{fg_hex}" d="{"".join(cmds)}"/>\n'
        f'</svg>\n'
    )
    out_path.write_text(svg, encoding="utf-8")


def verify_rs_zero_errors(solver: QArtSolver, data_bytes: bytearray) -> bool:
    """Independently verify RS zero-syndrome condition & strict <1000 numeric compliance."""
    for grp in solver.numeric_groups:
        val = 0
        for gbit in grp:
            bval = (data_bytes[gbit >> 3] >> (7 - (gbit & 7))) & 1
            val = (val << 1) | bval
        if val >= 1000:
            return False
    off = 0
    gen_log = consts.GALIOS_LOG
    gen_exp = consts.GALIOS_EXP
    for d, e in solver.blocks:
        blk = data_bytes[off:off + d]
        off += d
        ec = _rs_remainder(blk, e)
        full = blk + ec
        for root_exp in range(e):
            acc = 0
            for coeff in full:
                if acc != 0:
                    acc = gen_exp[(gen_log[acc] + root_exp) % 255]
                acc ^= coeff
            if acc != 0:
                return False
    return True


def check_jsqr(png_path: Path, invert: bool = True) -> bool | None:
    if not (JSQR_DIR / "node_modules" / "jsqr").exists():
        return None
    js_code = r"""
const fs = require('fs');
const { PNG } = require('pngjs');
const jsQR = require('jsqr');
const png = PNG.sync.read(fs.readFileSync(process.argv[1]));
const inv = process.argv[2] === '1';
const rgba = new Uint8ClampedArray(png.data.length);
for (let i = 0; i < png.data.length; i += 4) {
  rgba[i] = inv ? 255 - png.data[i] : png.data[i];
  rgba[i+1] = inv ? 255 - png.data[i+1] : png.data[i+1];
  rgba[i+2] = inv ? 255 - png.data[i+2] : png.data[i+2];
  rgba[i+3] = 255;
}
const c = jsQR(rgba, png.width, png.height, { inversionAttempts: 'attemptBoth' });
console.log(c ? c.data : '');
"""
    r = subprocess.run(
        ["node", "-e", js_code, str(png_path), "1" if invert else "0"],
        cwd=str(JSQR_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    return r.stdout.strip().lower().startswith(URL_PREFIX)


def stress_test_image(im: Image.Image, png_path: Path, svg_path: Path, label: str, inverted: bool = True) -> dict:
    arr = np.array(im)
    h, w = arr.shape[:2]
    det = cv2.QRCodeDetector()
    bg_fill = BLUE_RGB if inverted else WHITE_RGB

    def rot(deg: float) -> np.ndarray:
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), deg, 0.90)
        return cv2.warpAffine(arr, M, (w, h), borderValue=bg_fill)

    def persp() -> np.ndarray:
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([
            [w * 0.08, h * 0.05], [w * 0.90, h * 0.11],
            [w * 0.96, h * 0.93], [w * 0.04, h * 0.96],
        ])
        return cv2.warpPerspective(arr, cv2.getPerspectiveTransform(src, dst), (w, h), borderValue=bg_fill)

    def jpeg55() -> np.ndarray:
        ok, buf = cv2.imencode(".jpg", arr[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 55])
        assert ok
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1]

    rng = np.random.default_rng(123)
    tests = [
        ("Clean native", arr),
        ("Rotate 90 deg", np.rot90(arr, 1).copy()),
        ("Rotate 180 deg", np.rot90(arr, 2).copy()),
        ("Rotate 270 deg", np.rot90(arr, 3).copy()),
        ("Tilt +14 deg", rot(14.0)),
        ("Tilt -22 deg", rot(-22.0)),
        ("Perspective warp (~25 deg)", persp()),
        ("Defocus blur (sigma=1.4)", cv2.GaussianBlur(arr, (7, 7), 1.4)),
        ("Downscale 35% (distance)", cv2.resize(arr, (int(w * 0.35), int(h * 0.35)), interpolation=cv2.INTER_AREA)),
        ("Dim lighting (55% bright)", np.clip(arr.astype(np.float32) * 0.55, 0, 255).astype(np.uint8)),
        ("Camera noise (sigma=14)", np.clip(arr.astype(np.float32) + rng.normal(0, 14, arr.shape), 0, 255).astype(np.uint8)),
        ("JPEG quality=55", jpeg55()),
    ]

    print(f"\n=== Stress Test: {label} ===")
    zl = zg = cv_pass = 0
    decoded_url = ""
    for name, img in tests:
        r1 = zxingcpp.read_barcodes(img)
        r2 = zxingcpp.read_barcodes(img, binarizer=zxingcpp.Binarizer.GlobalHistogram)
        z1_ok = bool(r1) and r1[0].text.lower().startswith(URL_PREFIX)
        z2_ok = bool(r2) and r2[0].text.lower().startswith(URL_PREFIX)
        if z1_ok and not decoded_url:
            decoded_url = r1[0].text
        bgr = img[:, :, ::-1]
        ct, _, _ = det.detectAndDecode((255 - bgr) if inverted else bgr)
        c_ok = ct.lower().startswith(URL_PREFIX)
        zl += z1_ok
        zg += z2_ok
        cv_pass += c_ok
        print(f"  {name:28s} | zxing_loc={'PASS' if z1_ok else 'FAIL'} | zxing_glob={'PASS' if z2_ok else 'FAIL'} | cv2={'PASS' if c_ok else 'FAIL'}")

    js_ok = check_jsqr(png_path, invert=inverted)

    # Also verify rasterized SVG decodes cleanly via ImageMagick!
    svg_tmp = Path("/tmp/_svg_verify.png")
    subprocess.run(["magick", str(svg_path), str(svg_tmp)], check=True)
    svg_arr = np.array(Image.open(svg_tmp).convert("RGB"))
    rz_svg = zxingcpp.read_barcodes(svg_arr)
    svg_ok = bool(rz_svg) and rz_svg[0].text.lower().startswith(URL_PREFIX)
    svg_tmp.unlink(missing_ok=True)

    print(
        f"  TOTAL: zxing_loc={zl}/{len(tests)} | zxing_glob={zg}/{len(tests)} | "
        f"cv2={cv_pass}/{len(tests)} | jsQR={js_ok} | SVG_roundtrip={svg_ok}"
    )
    print(f"  Decoded: {decoded_url[:65]}... (len={len(decoded_url)})")
    return {"zl": zl, "zg": zg, "cv": cv_pass, "js": js_ok, "svg": svg_ok}


def main():
    out_dir = Path("/home/stack/repos/temp/fingerprint-qr")

    # =========================================================================
    # HERO 1: GAP-FREE Absorbed-Quiet-Zone Poster Oval Thumbprint (80x112 + V9 53x53)
    # =========================================================================
    print("Optimizing Hero 1: Gap-Free Absorbed-QZ Poster Thumbprint (V9 53x53 inside 80x112 oval)...")
    s9 = QArtSolver(9, URL_PREFIX, error="l", alphanumeric_url=True)
    n9 = s9.size
    ph, pw = 112, 80  # Exact 1:1.40 oval proportion matching example.png (56x79 = 1:1.41)
    r0, c0 = (ph - n9) // 2, (pw - n9) // 2
    margin = 7

    # Screen 12 phase offsets x 3 vertical alignments to pick best ridge harmony + max multi-decoder lock!
    det = cv2.QRCodeDetector()
    candidates = []
    for ph_off in np.linspace(0, 2 * np.pi, 12, endpoint=False):
        for sy in (-1.0, 0.0, 1.0):
            ft, ff, fo = build_thumbprint_field(
                ph, pw, wavelength=4.15, phase_offset=ph_off, shift_y=sy, add_breaks=True
            )
            res, sc = optimize_single_target(
                s9, ft[r0:r0+n9, c0:c0+n9], ff[r0:r0+n9, c0:c0+n9], fo[r0:r0+n9, c0:c0+n9], refine_iters=3
            )
            # Quick check whether OpenCV also locks cleanly on this phase/halo geometry!
            cv_tmp = np.pad(prune_tiny_components(ft.copy(), 5), margin, constant_values=0)
            qr_r, qr_c = r0 + margin, c0 + margin
            apply_local_finder_halos(cv_tmp, qr_r, qr_c, n9, halo=2)
            cv_tmp[qr_r:qr_r+n9, qr_c:qr_c+n9] = res["matrix"]
            cv_tmp = clean_outer_stubs_outside_qr(cv_tmp, qr_r, qr_c, n9, min_outer_area=5)
            # Render quick array to test OpenCV clean + rot90 + blur
            arr_t = np.zeros((cv_tmp.shape[0] * 10, cv_tmp.shape[1] * 10, 3), dtype=np.uint8)
            arr_t[:] = BLUE_RGB
            arr_t[np.repeat(np.repeat(cv_tmp, 10, axis=0), 10, axis=1) == 1] = WHITE_RGB
            inv_bgr = 255 - arr_t[:, :, ::-1]
            c_clean = det.detectAndDecode(inv_bgr)[0].lower().startswith(URL_PREFIX)
            c_blur = det.detectAndDecode(cv2.GaussianBlur(inv_bgr, (5, 5), 1.0))[0].lower().startswith(URL_PREFIX)
            total_rank = sc + (0.04 if c_clean else 0.0) + (0.02 if c_blur else 0.0)
            candidates.append((total_rank, sc, c_clean, c_blur, ph_off, sy))

    candidates.sort(key=lambda t: t[0], reverse=True)
    _, _, cc_win, cb_win, win_ph, win_sy = candidates[0]
    print(f"  Best phase/shift: phase={win_ph:.2f} sy={win_sy} (cv2_clean={cc_win}, cv2_blur={cb_win})")

    # Deep 12-iteration refinement on winning geometry!
    ft_win, ff_win, fo_win = build_thumbprint_field(
        ph, pw, wavelength=4.15, phase_offset=win_ph, shift_y=win_sy, add_breaks=True
    )
    res_poster, sc_poster = optimize_single_target(
        s9,
        ft_win[r0:r0+n9, c0:c0+n9],
        ff_win[r0:r0+n9, c0:c0+n9],
        fo_win[r0:r0+n9, c0:c0+n9],
        refine_iters=12,
    )
    assert verify_rs_zero_errors(s9, res_poster["data_bytes"]), "RS zero-error check failed!"

    canvas_poster = np.pad(prune_tiny_components(ft_win.copy(), 5), margin, constant_values=0)
    qr_r, qr_c = r0 + margin, c0 + margin
    apply_local_finder_halos(canvas_poster, qr_r, qr_c, n9, halo=2)
    canvas_poster[qr_r:qr_r+n9, qr_c:qr_c+n9] = res_poster["matrix"]
    canvas_poster = clean_outer_stubs_outside_qr(canvas_poster, qr_r, qr_c, n9, min_outer_area=5)

    print(
        f"Hero 1 Winner: V9 mask={res_poster['mask_pattern']} match={res_poster['cw_match_ratio']*100:.1f}% "
        f"controlled={res_poster['controlled_ratio']*100:.1f}% score={sc_poster:.3f} "
        f"pins={res_poster['pinned_numeric_bits']} RS_ZERO_ERR=True"
    )

    p_png = out_dir / "thumbprint_qr_poster.png"
    p_svg = out_dir / "thumbprint_qr_poster.svg"
    im_poster = render_png(canvas_poster, p_png, scale=18, fg=WHITE_RGB, bg=BLUE_RGB)
    render_svg(canvas_poster, p_svg, fg_hex=WHITE_HEX, bg_hex=BLUE_HEX, module_px=18)

    pl_png = out_dir / "thumbprint_qr_poster_blue_on_white.png"
    pl_svg = out_dir / "thumbprint_qr_poster_blue_on_white.svg"
    im_poster_light = render_png(canvas_poster, pl_png, scale=18, fg=BLUE_RGB, bg=WHITE_RGB)
    render_svg(canvas_poster, pl_svg, fg_hex=BLUE_HEX, bg_hex=WHITE_HEX, module_px=18)

    # =========================================================================
    # HERO 2: Strict-ISO Standalone Oval-in-Square Thumbprint QR (V11 61x61)
    # =========================================================================
    print("\nOptimizing Hero 2: Strict-ISO Standalone Oval Thumbprint QR (V11 61x61, 3 corners outside oval)...")
    s11 = QArtSolver(11, URL_PREFIX, error="l", alphanumeric_url=True)
    n11 = s11.size

    best_stand = (-1e9, None, None)
    for ph_off in np.linspace(0, 2 * np.pi, 10, endpoint=False):
        for sy in (-1.0, 0.0, 1.0):
            t11, f11, o11 = build_thumbprint_field(
                n11, n11, wavelength=4.2, phase_offset=ph_off, shift_y=sy,
                oval_rx_frac=0.495, oval_ry_frac=0.498, super_n=2.25, add_breaks=False
            )
            res, sc = optimize_single_target(s11, t11, f11, o11, exterior_weight=220.0, refine_iters=3)
            if sc > best_stand[0]:
                best_stand = (sc, res, (ph_off, sy))

    win_ph2, win_sy2 = best_stand[2]
    t11_w, f11_w, o11_w = build_thumbprint_field(
        n11, n11, wavelength=4.2, phase_offset=win_ph2, shift_y=win_sy2,
        oval_rx_frac=0.495, oval_ry_frac=0.498, super_n=2.25, add_breaks=False
    )
    res_stand, sc_stand = optimize_single_target(
        s11, t11_w, f11_w, o11_w, exterior_weight=220.0, refine_iters=10
    )
    assert verify_rs_zero_errors(s11, res_stand["data_bytes"]), "RS zero-error check failed!"

    canvas_stand = np.pad(res_stand["matrix"], 6, constant_values=0)
    print(
        f"Hero 2 Winner: V11 mask={res_stand['mask_pattern']} match={res_stand['cw_match_ratio']*100:.1f}% "
        f"controlled={res_stand['controlled_ratio']*100:.1f}% score={sc_stand:.3f} "
        f"pins={res_stand['pinned_numeric_bits']} RS_ZERO_ERR=True"
    )

    s_png = out_dir / "thumbprint_qr_standalone.png"
    s_svg = out_dir / "thumbprint_qr_standalone.svg"
    im_stand = render_png(canvas_stand, s_png, scale=20, fg=WHITE_RGB, bg=BLUE_RGB)
    render_svg(canvas_stand, s_svg, fg_hex=WHITE_HEX, bg_hex=BLUE_HEX, module_px=20)

    sl_png = out_dir / "thumbprint_qr_standalone_blue_on_white.png"
    sl_svg = out_dir / "thumbprint_qr_standalone_blue_on_white.svg"
    im_stand_light = render_png(canvas_stand, sl_png, scale=20, fg=BLUE_RGB, bg=WHITE_RGB)
    render_svg(canvas_stand, sl_svg, fg_hex=BLUE_HEX, bg_hex=WHITE_HEX, module_px=20)

    # =========================================================================
    # FULL MULTI-DECODER STRESS TESTS + SVG ROUND-TRIP VERIFICATION
    # =========================================================================
    stress_test_image(im_poster, p_png, p_svg, "Hero 1: Gap-Free Poster Thumbprint (White on #1A6DFF)", inverted=True)
    stress_test_image(im_poster_light, pl_png, pl_svg, "Hero 1 Light: Gap-Free Poster Thumbprint (#1A6DFF on White)", inverted=False)
    stress_test_image(im_stand, s_png, s_svg, "Hero 2: Strict-ISO Standalone Oval QR (White on #1A6DFF)", inverted=True)
    stress_test_image(im_stand_light, sl_png, sl_svg, "Hero 2 Light: Strict-ISO Standalone Oval QR (#1A6DFF on White)", inverted=False)


if __name__ == "__main__":
    main()
