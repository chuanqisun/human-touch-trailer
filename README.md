# Human Touch — Fingerprint QR Code

Algorithmic 1-bit pixel-art thumbprint QR codes for **[humantouch.media.mit.edu](https://humantouch.media.mit.edu)**, built using Russ Cox's exact GF(2) **QArt** method ([research.md](./research.md)) to match the cobalt-blue (`#1A6DFF`) poster aesthetic of [example.png](./example.png).

Every QR code is **100% ISO/IEC 18004 valid with zero damaged error-correction codewords**.

## Results

### Poster Thumbprint — Absorbed Quiet Zone (Version 9, `53×53` inside `80×112` oval)

The square quiet-zone moat is eliminated so thumbprint ridges flow seamlessly across all four edges of the QR matrix, retaining only a 2-module breathing halo around the three 7×7 corner finder patterns.

| Reference (`example.png`) | White on `#1A6DFF` (Poster) | `#1A6DFF` on White (High-Contrast) |
| :---: | :---: | :---: |
| <img src="./example.png" width="220" alt="Reference fingerprint"> | <img src="./thumbprint_qr_poster.png" width="220" alt="Poster thumbprint QR white on blue"> | <img src="./thumbprint_qr_poster_blue_on_white.png" width="220" alt="Poster thumbprint QR blue on white"> |
| Original 1-bit poster style | [PNG](./thumbprint_qr_poster.png) · [SVG](./thumbprint_qr_poster.svg) | [PNG](./thumbprint_qr_poster_blue_on_white.png) · [SVG](./thumbprint_qr_poster_blue_on_white.svg) |

### Standalone Oval-in-Square QR — Strict-ISO Quiet Zone (Version 11, `61×61`)

Self-contained QR code with an uninterrupted outer quiet zone and the three corner finder patterns framing an oval thumbprint—ideal for smaller print sizes, badges, or strict legacy scanners.

| White on `#1A6DFF` | `#1A6DFF` on White |
| :---: | :---: |
| <img src="./thumbprint_qr_standalone.png" width="240" alt="Standalone thumbprint QR white on blue"> | <img src="./thumbprint_qr_standalone_blue_on_white.png" width="240" alt="Standalone thumbprint QR blue on white"> |
| [PNG](./thumbprint_qr_standalone.png) · [SVG](./thumbprint_qr_standalone.svg) | [PNG](./thumbprint_qr_standalone_blue_on_white.png) · [SVG](./thumbprint_qr_standalone_blue_on_white.svg) |

## How It Works

1. **Exact GF(2) QArt (`qart_engine.py`):** Encodes the case-insensitive domain in QR Alphanumeric mode (`HTTPS://HUMANTOUCH.MEDIA.MIT.EDU`) + `#` + a strict Numeric-mode fragment (`< 1000` per 10-bit group). Using Gaussian elimination over GF(2) on the Reed–Solomon generator matrix, ~69–72% of all codeword bits are solved to match the target thumbprint ridges **without corrupting any error-correction bytes** (85.4% exact codeword pixel match on Poster, 87.0% on Standalone).
2. **Organic 1-Bit Ink Texture (`generate_final.py`):** Applies multi-scale ridge-path wobble, smooth ink-pressure width modulation (1–2 px), organic rim roll-off, localized sweat-pore micro-breaks, and calibrated 1-bit edge roughness across the entire thumbprint so the outer strokes share the exact tactile irregularity of [example.png](./example.png) and blend seamlessly with the GF(2) QArt interior.
3. **Iterative Visual-Defect Priority Boosting & Absorbed Quiet Zone:** Prioritizes ridge spines and valley troughs while dispersing dependent parity bits onto ridge-edge transitions with 4×4 Bayer dithering across phase offsets, organic seeds, and all 8 QR masks. Clearing only a local 2-module breathing halo around the outer edges of the three 7×7 finder eyes lets the irregular thumbprint ridges cross all four QR borders unbroken.

## Verification

Verified via independent Reed–Solomon zero-syndrome checks, ImageMagick SVG round-trip decoding, and a 12-condition camera stress test (clean, 90°/180°/270° rotations, +14°/-22° tilt, ~25° perspective warp, σ=1.4 blur, 35% downscale, 55% dim lighting, σ=14 noise, and JPEG q=55):

| Design | RS Zero-Error | `zxing-cpp` (Local) | `zxing-cpp` (Global) | OpenCV | `jsQR` | SVG Round-Trip |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Poster (White on Blue / Blue on White) | Pass | 12/12 | 12/12 | 12/12 | Pass | Pass |
| Standalone (White on Blue / Blue on White) | Pass | 12/12 | 12/12 | 12/12 | Pass | Pass |

## Usage

Regenerate all PNG/SVG assets and run the full verification suite with [`uv`](https://docs.astral.sh/uv/):

```bash
uv run --with numpy --with pillow --with zxing-cpp --with opencv-python-headless --with segno \
  python3 generate_final.py
```

### Repo Layout

- `qart_engine.py` — Reusable ISO/IEC 18004 GF(2) QArt solver
- `generate_final.py` — Thumbprint ridge synthesis, optimizer, PNG/SVG exporter, and stress tests
- `thumbprint_qr_*.{png,svg}` — Ready-to-use raster and vector QR outputs
- `research.md` & `example.png` — Original design notes and visual reference
