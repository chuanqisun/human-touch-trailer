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

## 3D Topographic Sculptures

Four minimalist Three.js explorations built strictly in the flat `#1A6DFF` cobalt & `#FFFFFF` orthogonal 1-bit pixel aesthetic of [reference-poster.png](./reference-poster.png) (plus the multi-mode sandbox [thumbprint_qr_3d.html](./thumbprint_qr_3d.html)). Each embeds all 3,147 verified voxels from the poster QR and uses an optical dolly-zoom (`34° → 2.0°` FOV) so tilting overhead collapses the 3D mountain into the exact scannable 2D QR code (`Space` toggles 3D / Top-Down QR; `01 / 02 / 03 / 04` bottom-left links switch between designs):

- **01 — [design_1_blueprint_monolith.html](./design_1_blueprint_monolith.html)** (*Isometric Architecture*): Strictly 2 colors (`#1A6DFF` + `#FFFFFF`), zero gradients—opaque cobalt columns with crisp 1px white architectural edges, horizontal contour strata, and flat white pixel rooftops.
- **02 — [design_2_floating_strata.html](./design_2_floating_strata.html)** (*Suspended Contours*): Wafer-thin pure white 1-bit pixel plates suspended weightlessly across 10 discrete topographic elevation strata with hairline Swiss drafting plumb-lines and ground datum crosshairs.
- **03 — [design_3_stepped_relief.html](./design_3_stepped_relief.html)** (*Monolithic Relief*): Stark hard-edge 3-tone Swiss/Bauhaus stepped voxel mountain—pure `#FFFFFF` top faces and two flat darker cobalt architectural planes (`#1152D4`, `#082B8A`) with crisp contour creases and zero gradients.
- **04 — [design_4_vertical_monolith.html](./design_4_vertical_monolith.html)** (*Vertical Monolith*): Pure 2-color variant of Design 01 with all mid-wall horizontal contour lines and side top-rim lines removed—keeping only crisp vertical architectural edges and a single horizontal baseline at ground level (`y = 0`), plus an `ALL VERTICALS / MERGED WALLS` toggle.
- **Animated 9:16 Reel Poster (Silent) — [poster_reel_9x16.html](./poster_reel_9x16.html)**: Clean, zero-UI 9:16 Instagram Reel (`1080×1920` with top 12.6% and bottom 20.9% Reels overlay safe zones) using a true `OrthographicCamera` isometric projection, bold high-contrast white strokes on a sculpted non-flat alpine mountain silhouette, a 4-second overlapping helical reveal settling onto the scannable thumbprint QR, and a 1-second staggered reveal of the exact logos and pixel typography from [reference-poster.png](./reference-poster.png).
- **Multimedia Reel 1 (Minimalist Sound Wave) — [poster_reel_multimedia_1.html](./poster_reel_multimedia_1.html)** ([1080p MP4](./poster_reel_multimedia_1_1080p.mp4)): Syncs the 9:16 isometric 3D→2D reel (`9.20s` total: smooth music fade-in from silence & flat horizon `0.00s→0.75s`, `easeInOutCubic`-accelerated helical sweep settling at `6.00s`, staggered text reveal `5.88s→6.98s`, and warm sustained D-major-9th choir decay through `9.20s`) with [sound_15.html](./sound_15.html)'s 64-voice Web Audio engine (`64` unique words, `54%` mid focus, `6.0s` settle, `L→R` stereo). Pre-renders exact 44.1kHz stereo stems via `OfflineAudioContext` for locked 60–120 FPS playback and 100% authentic real-PCM visualization. Features a single crisp `#FFFFFF` live line wave below the sculpture that hands off cleanly to the poster typography at `6.00s`.
- **Multimedia Reel 2 (3D Rod Voice Visualizer) — [poster_reel_multimedia_2.html](./poster_reel_multimedia_2.html)** ([1080p MP4](./poster_reel_multimedia_2_1080p.mp4)): Uses the 3,147 3D mountain rods themselves as an authentic 64-band real-PCM voice FFT histogram visualizer (strictly vertical along `Y` so the top-down orthographic QR remains 100% invariant). Starts dead-flat in silence, blooms smoothly from the isolated fading-in musical bed before solo “AI” enters at `0.75s` (preventing any frame-1 height jump), maps authentic stereo inter-channel decorrelation (`1 - |corr(L, R)|`) directly to 3D turbulence and 1-bit cliff noise peaking right during the accelerated middle storm (`~3.50s`), calms into crystal clarity on solo “Human” at `6.00s`, and sustains the warm choir chord through `9.20s`. Hidden browser shortcuts: `W` exports the lossless `9.2s` WAV; `V` exports `1080×1920` WebM video.
- **Multimedia Reel 3 (3D Radial Acoustic Wavefield → 2D QR · 10s) — [poster_reel_multimedia_3.html](./poster_reel_multimedia_3.html)** ([1080p MP4](./poster_reel_multimedia_3_1080p.mp4)): Replaces any static mountain or 2D→3D mode switch with one unified, camera-independent 3D radial acoustic wavefield (`128×64` `uWaveFieldTex`): live stereo PCM and 64-band vocal FFT hit the central summit ridge at exact `τ = 0.00s` and radiate outward down the alpine slopes (`τ = 0.00s → 0.48s`) into the lower foreground and perimeter foothills. Driven purely by audio energy (`uSoundDepth`), multi-layered rod heights emerge progressively right inside the initial frontal view (`polar = 90°`, `azimuth = -180°`, pixel-locked lower baseline at `y = 0`) even before the original continuous orbit (`-180° → 0°`, lifting `90° → 0°`) begins — eliminating any tall front fence or abrupt 2D→3D jump before settling onto the scannable 2D QR at `6.00s` and sustaining through `10.00s`.

## Usage

Regenerate all PNG/SVG assets and run the full verification suite with [`uv`](https://docs.astral.sh/uv/):

```bash
uv run --with numpy --with pillow --with zxing-cpp --with opencv-python-headless --with segno \
  python3 generate_final.py
```

Rebuild the minimalist Three.js designs, multimedia reels, or render sharp frame-by-frame `1080×1920 @ 60fps` Instagram Reels MP4s:

```bash
uv run --with numpy --with pillow --with opencv-python-headless python3 build_3d_designs.py
uv run --with numpy --with pillow python3 build_poster_reel.py
uv run --with numpy --with pillow python3 build_poster_multimedia.py
uv run --with numpy --with pillow python3 build_poster_multimedia_3.py
uv run --with playwright python3 render_1080p_reel.py poster_reel_multimedia_3.html --fps 60 --crf 15
uv run --with playwright python3 render_1080p_reel.py poster_reel_multimedia_2.html --fps 60 --crf 15
uv run --with playwright python3 render_1080p_reel.py poster_reel_multimedia_1.html --fps 60 --crf 15
```

### Repo Layout

- `qart_engine.py` — Reusable ISO/IEC 18004 GF(2) QArt solver
- `generate_final.py` — Organic thumbprint ridge synthesis, optimizer, PNG/SVG exporter, and stress tests
- `build_poster_multimedia.py`, `build_poster_multimedia_3.py` & `poster_reel_multimedia_{1,2,3}.html` — Audio-reactive 9:16 Reels synced to `sound_15.html`
- `render_1080p_reel.py` & `poster_reel_multimedia_{1,2,3}_1080p.mp4` — Deterministic frame-by-frame `1080×1920 @ 60fps` H.264 Instagram Reels renderer & outputs
- `render_cover.py` & `poster_reel_cover_1080x1920.png` — Static `1080×1920` 3/4 orthographic 3D cover image with full poster labels
- `build_poster_reel.py` & `poster_reel_9x16.html` — Silent animated 9:16 Instagram Reel poster (`reference-poster.png` brought to 3D life)
- `build_3d_designs.py` & `design_{1,2,3,4}_*.html` — 4 poster-authentic minimalist Three.js 3D QR art pieces
- `build_3d_html.py` & `thumbprint_qr_3d.html` — Multi-mode Three.js sandbox prototype
- `thumbprint_qr_*.{png,svg}` — Ready-to-use raster and vector QR outputs
- `research.md`, `example.png`, `reference-poster.png` — Design notes and visual references
