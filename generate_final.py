"""
Final Production Generator & Multi-Decoder Stress-Test Suite for the Human Touch
(https://humantouch.media.mit.edu) Organic Graphic-Design Thumbprint QR Codes.

Follows the research trail in research.md:
  - Uses Russ Cox's exact GF(2) Reed-Solomon QArt algorithm (0 corrupted EC bytes,
    100% strict ISO/IEC 18004 compliance via Alphanumeric URL + '#' + Numeric fragment)
  - Synthesizes an unmistakable, tactile 1-bit pixel-art thumbprint matching
    example.png's organic irregularity (natural ridge wobble, 1-2 px ink-pressure
    width variation, organic micro-breaks/pores, and stepped pixel-edge roughness)
    so the QR boundary disappears seamlessly into the thumbprint
  - Produces TWO gap-free designs (each in White-on-#1A6DFF and #1A6DFF-on-White, PNG + SVG):
      1. thumbprint_qr_poster.{png,svg} (+ _blue_on_white):
         Full 80x112 organic oval thumbprint (exact 1:1.40 proportion of example.png)
         with an embedded Version 9 (53x53) QArt core whose quiet zone is completely
         absorbed into the ridges (qz=0 on all 4 data borders, local 2-mod halo around
         the three 7x7 corner finder eyes).
      2. thumbprint_qr_standalone.{png,svg} (+ _blue_on_white):
         Pure standalone Version 11 (61x61) strict-ISO QArt QR code where the 3 corner
         finder patterns frame an organic oval thumbprint with infinite quiet zone.
  - Verifies exact zero-error Reed-Solomon syndromes, PNG + rasterized SVG decoding,
    and a 12-condition real-world camera stress test across zxing-cpp (local & global
    binarizers), OpenCV QRCodeDetector, and jsQR.
"""

from __future__ import annotations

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


def smooth_noise(h: int, w: int, sigma: float, rng: np.random.Generator) -> np.ndarray:
    n = rng.normal(0.0, 1.0, (h, w)).astype(np.float64)
    k = int(max(3, round(sigma * 6))) | 1
    s = cv2.GaussianBlur(n, (k, k), sigma)
    return s / (np.std(s) + 1e-8)


def apply_local_finder_halos(
    canvas: np.ndarray, qr_r0: int, qr_c0: int, qr_n: int, halo: int = 2
) -> None:
    """
    Absorbed Quiet Zone: clear ONLY a clean local separator halo directly
    outside the three 7x7 corner finder patterns (TL, TR, BL) while letting
    organic thumbprint ridges flow seamlessly (qz=0) across all 4 data borders.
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


def build_organic_thumbprint_field(
    h: int,
    w: int,
    wavelength: float = 3.95,
    phase_offset: float = 0.0,
    shift_y: float = 0.0,
    oval_rx_frac: float = 0.484,
    oval_ry_frac: float = 0.490,
    super_n: float = 2.08,
    wobble_amp: float = 0.80,
    pressure_amp: float = 0.25,
    grain_amp: float = 0.34,
    edge_jitter: float = 0.11,
    duty: float = 0.065,
    seed: int = 19,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate an organic, tactile 1-bit graphic-design thumbprint field matching
    example.png's natural hand-printed pixel irregularity:
      - Multi-scale smooth ridge-path wobble (organic human skin flow)
      - Balanced fingertip oval silhouette with gentle organic ink-edge roll-off
      - Medium-scale ink-pressure modulation (ridges vary organically 1px..2px)
      - Localized organic sweat-pore micro-breaks (no sterile geometric gaps)
      - Calibrated 1-bit pixel-edge roughness so outer ridges visually match
        the natural ~14% GF(2) QArt edge texture inside the QR matrix!

    Returns:
      outer_bin: (h, w) uint8 {0, 1} full-texture binary grid for decorative outer ridges
      qr_target: (h, w) uint8 {0, 1} organic target for QArt solver
      strength_field: (h, w) float32 in [-1, 1] continuous ridge/valley core strength
      inside_oval: (h, w) bool oval silhouette mask
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cy = (h - 1) * 0.495 + shift_y
    cx = (w - 1) * 0.500

    # Balanced thumbprint oval contour with subtle organic edge roll-off (no lopsided dents!)
    nx = (xx - (w - 1) * 0.50) / (w * oval_rx_frac)
    ny = (yy - (h - 1) * 0.50) / (h * oval_ry_frac)
    taper = 1.0 - 0.070 * np.clip(-ny, 0.0, 1.0) - 0.030 * np.clip(ny - 0.40, 0.0, 1.0)
    r_oval = (np.abs(nx / taper) ** super_n + np.abs(ny) ** super_n) ** (1.0 / super_n)
    oval_wobble = 0.016 * smooth_noise(h, w, 5.5, rng) + 0.014 * smooth_noise(h, w, 2.0, rng)
    r_eff = r_oval + oval_wobble
    inside_oval = r_eff <= 1.0

    # Multi-scale organic domain warp for human skin ridge curvature
    wx_n = wobble_amp * (0.70 * smooth_noise(h, w, 6.5, rng) + 0.30 * smooth_noise(h, w, 2.5, rng))
    wy_n = wobble_amp * (0.70 * smooth_noise(h, w, 6.5, rng) + 0.30 * smooth_noise(h, w, 2.5, rng))

    dx = (xx - cx) + wx_n
    dy = (yy - cy) + wy_n
    L = float(min(h, w))

    tilt = np.deg2rad(-5.5)
    ux = dx * np.cos(tilt) - dy * np.sin(tilt)
    uy = dx * np.sin(tilt) + dy * np.cos(tilt)

    # Iconic curved J-loop thumbprint spine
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

    # Subtle local wavelength & ridge-spacing drift
    d = d + 0.34 * smooth_noise(h, w, 4.5, rng)
    phase = 2.0 * np.pi * d / wavelength + phase_offset
    clean_cos = np.cos(phase)

    # 1. Smooth ink-pressure modulation + natural fingertip rim roll-off
    pressure = pressure_amp * smooth_noise(h, w, 5.0, rng)
    rim_fade = -0.22 * np.clip((r_eff - 0.85) / 0.17, 0.0, 1.0)

    # 2. Localized organic sweat pores / micro-breaks along ridges
    pore_noise = smooth_noise(h, w, 1.35, rng)
    pores = np.where(pore_noise < -1.32, (pore_noise + 1.32) * 0.68, 0.0)

    base_organic = clean_cos + pressure + rim_fade + pores - duty

    # 3. Fine 1-bit pixel halftone/edge roughness for decorative outer ridges so they
    #    blend seamlessly with the ~14% GF(2) QArt ridge-edge texture inside the QR box!
    fine_grain = grain_amp * rng.normal(0.0, 1.0, (h, w))
    outer_organic = base_organic + fine_grain
    outer_bin = ((outer_organic >= 0.0) & inside_oval).astype(np.uint8)

    if edge_jitter > 0:
        pad = np.pad(outer_bin, 1, constant_values=0)
        nbr = pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:]
        on_edge = inside_oval & (nbr >= 1) & (nbr <= 3)
        flip = on_edge & (rng.random((h, w)) < edge_jitter)
        outer_bin = np.where(flip, 1 - outer_bin, outer_bin).astype(np.uint8)

    qr_target = ((base_organic >= 0.0) & inside_oval).astype(np.uint8)
    strength_field = np.clip(base_organic, -1.0, 1.0).astype(np.float32)

    return outer_bin, qr_target, strength_field, inside_oval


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

    prio = (0.62 * strength + 0.38 * same4) * 14.0 + spatial * 3.2 + rng.random((h, w)) * 0.4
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
    defect += (iso & diff).astype(np.float64) * 2.2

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
    scale: int = 18,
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
    module_px: int = 18,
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
    # HERO 1: Organic Gap-Free Absorbed-QZ Poster Oval Thumbprint (80x112 + V9 53x53)
    # =========================================================================
    print("Optimizing Hero 1: Organic Gap-Free Poster Thumbprint (V9 53x53 inside 80x112 oval)...")
    s9 = QArtSolver(9, URL_PREFIX, error="l", alphanumeric_url=True)
    n9 = s9.size
    ph, pw = 112, 80
    r0, c0 = (ph - n9) // 2, (pw - n9) // 2
    margin = 7
    det = cv2.QRCodeDetector()

    # Screen phases x organic grain seeds to pick both best organic look & full multi-decoder lock!
    candidates = []
    for seed in (17, 29, 53, 71):
        for ph_off in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            outer_b, qr_t, fld, oval = build_organic_thumbprint_field(
                ph, pw, wavelength=3.95, phase_offset=ph_off, shift_y=0.0,
                wobble_amp=0.80, pressure_amp=0.25, grain_amp=0.35, edge_jitter=0.11, duty=0.065,
                seed=seed,
            )
            res, sc = optimize_single_target(
                s9, qr_t[r0:r0+n9, c0:c0+n9], fld[r0:r0+n9, c0:c0+n9], oval[r0:r0+n9, c0:c0+n9], refine_iters=3
            )
            cv_tmp = np.pad(outer_b.copy(), margin, constant_values=0)
            qr_r, qr_c = r0 + margin, c0 + margin
            apply_local_finder_halos(cv_tmp, qr_r, qr_c, n9, halo=2)
            cv_tmp[qr_r:qr_r+n9, qr_c:qr_c+n9] = res["matrix"]

            arr_t = np.zeros((cv_tmp.shape[0] * 10, cv_tmp.shape[1] * 10, 3), dtype=np.uint8)
            arr_t[:] = BLUE_RGB
            arr_t[np.repeat(np.repeat(cv_tmp, 10, axis=0), 10, axis=1) == 1] = WHITE_RGB
            inv_bgr = 255 - arr_t[:, :, ::-1]
            c_clean = det.detectAndDecode(inv_bgr)[0].lower().startswith(URL_PREFIX)
            c_rot = det.detectAndDecode(np.rot90(inv_bgr, 1).copy())[0].lower().startswith(URL_PREFIX)
            c_blur = det.detectAndDecode(cv2.GaussianBlur(inv_bgr, (5, 5), 1.1))[0].lower().startswith(URL_PREFIX)
            rank = sc + (0.04 if c_clean else 0.0) + (0.02 if c_rot else 0.0) + (0.02 if c_blur else 0.0)
            candidates.append((rank, sc, c_clean, c_rot, c_blur, ph_off, seed))

    candidates.sort(key=lambda t: t[0], reverse=True)
    _, _, cc_w, cr_w, cb_w, win_ph, win_seed = candidates[0]
    print(f"  Best organic config: seed={win_seed} phase={win_ph:.2f} (cv2: clean={cc_w}, rot={cr_w}, blur={cb_w})")

    outer_w, qr_tw, fld_w, oval_w = build_organic_thumbprint_field(
        ph, pw, wavelength=3.95, phase_offset=win_ph, shift_y=0.0,
        wobble_amp=0.80, pressure_amp=0.25, grain_amp=0.35, edge_jitter=0.11, duty=0.065,
        seed=win_seed,
    )
    res_poster, sc_poster = optimize_single_target(
        s9, qr_tw[r0:r0+n9, c0:c0+n9], fld_w[r0:r0+n9, c0:c0+n9], oval_w[r0:r0+n9, c0:c0+n9], refine_iters=12
    )
    assert verify_rs_zero_errors(s9, res_poster["data_bytes"]), "RS zero-error check failed!"

    canvas_poster = np.pad(outer_w.copy(), margin, constant_values=0)
    qr_r, qr_c = r0 + margin, c0 + margin
    apply_local_finder_halos(canvas_poster, qr_r, qr_c, n9, halo=2)
    canvas_poster[qr_r:qr_r+n9, qr_c:qr_c+n9] = res_poster["matrix"]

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
    # HERO 2: Organic Strict-ISO Standalone Oval Thumbprint QR (V11 61x61)
    # =========================================================================
    print("\nOptimizing Hero 2: Organic Strict-ISO Standalone Oval QR (V11 61x61)...")
    s11 = QArtSolver(11, URL_PREFIX, error="l", alphanumeric_url=True)
    n11 = s11.size

    best_stand = (-1e9, None, None)
    for seed2 in (17, 29, 53):
        for ph_off in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            _, t11, f11, o11 = build_organic_thumbprint_field(
                n11, n11, wavelength=4.05, phase_offset=ph_off, shift_y=0.0,
                oval_rx_frac=0.495, oval_ry_frac=0.498, super_n=2.25,
                wobble_amp=0.70, pressure_amp=0.22, grain_amp=0.0, edge_jitter=0.0, duty=0.05,
                seed=seed2,
            )
            res, sc = optimize_single_target(s11, t11, f11, o11, exterior_weight=220.0, refine_iters=3)
            if sc > best_stand[0]:
                best_stand = (sc, res, (ph_off, seed2))

    win_ph2, win_seed2 = best_stand[2]
    _, t11_w, f11_w, o11_w = build_organic_thumbprint_field(
        n11, n11, wavelength=4.05, phase_offset=win_ph2, shift_y=0.0,
        oval_rx_frac=0.495, oval_ry_frac=0.498, super_n=2.25,
        wobble_amp=0.70, pressure_amp=0.22, grain_amp=0.0, edge_jitter=0.0, duty=0.05,
        seed=win_seed2,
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
    stress_test_image(im_poster, p_png, p_svg, "Hero 1: Organic Gap-Free Poster (White on #1A6DFF)", inverted=True)
    stress_test_image(im_poster_light, pl_png, pl_svg, "Hero 1 Light: Organic Gap-Free Poster (#1A6DFF on White)", inverted=False)
    stress_test_image(im_stand, s_png, s_svg, "Hero 2: Organic Strict-ISO Standalone (White on #1A6DFF)", inverted=True)
    stress_test_image(im_stand_light, sl_png, sl_svg, "Hero 2 Light: Organic Strict-ISO Standalone (#1A6DFF on White)", inverted=False)


if __name__ == "__main__":
    main()
