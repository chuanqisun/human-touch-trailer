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

1. **Exact GF(2) QArt (`qart_engine.py`):** Encodes the case-insensitive domain in QR Alphanumeric mode (`HTTPS://HUMANTOUCH.MEDIA.MIT.EDU`) + `#` + a strict Numeric-mode fragment (`< 1000` per 10-bit group). Using Gaussian elimination over GF(2) on the Reed–Solomon generator matrix, ~69–73% of all codeword bits are solved to match the target thumbprint ridges **without corrupting any error-correction bytes** (85.5% exact codeword pixel match on Poster, 87.2% on Standalone).
2. **Iterative Visual-Defect Priority Boosting (`generate_final.py`):** Prioritizes ridge spines, valley troughs, and clean oval contours while dispersing dependent parity bits onto ridge-edge transitions with 4×4 Bayer dithering, then iteratively boosts isolated specks across phase offsets, alignment shifts, and all 8 QR masks.
3. **Absorbed Quiet Zone:** Because scanners locate the three 7×7 finder eyes (`1:1:3:1:1`) before sampling inside the homography grid, clearing only a local 2-module separator around the outer edges of the three finder squares lets the thumbprint ridges cross all four QR borders unbroken.

## Verification

Verified via independent Reed–Solomon zero-syndrome checks, ImageMagick SVG round-trip decoding, and a 12-condition camera stress test (clean, 90°/180°/270° rotations, +14°/-22° tilt, ~25° perspective warp, σ=1.4 blur, 35% downscale, 55% dim lighting, σ=14 noise, and JPEG q=55):

| Design | RS Zero-Error | `zxing-cpp` (Local) | `zxing-cpp` (Global) | OpenCV | `jsQR` | SVG Round-Trip |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Poster (White on Blue / Blue on White) | Pass | 12/12 | 12/12 | 11/12 | Pass | Pass |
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
