"""
Deterministic Frame-by-Frame 1080x1920 @ 60fps Instagram Reels Renderer.

Uses headless Chromium (Playwright) to execute the exact HTML's OfflineAudioContext
sound engine, 1024-pt real-PCM FFT analyzer, Three.js WebGL shader, and poster
overlays frame-by-frame (zero dropped frames, exact 60.000 fps), piping lossless
1080x1920 PNG frames + 44.1kHz stereo WAV directly into FFmpeg to compose a
razor-sharp, color-accurate BT.709 H.264 Instagram Reel MP4.

Usage:
  uv run --with playwright python3 render_1080p_reel.py poster_reel_multimedia_2.html
  uv run --with playwright python3 render_1080p_reel.py poster_reel_multimedia_1.html --fps 60
"""

from __future__ import annotations

import argparse
import base64
import glob
import http.server
import shutil
import socketserver
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright


def find_chromium_binary() -> str | None:
    """Locate a cached Playwright Chromium or system Chrome/Chromium binary."""
    for pat in [
        str(Path.home() / ".cache/ms-playwright/chromium-*/chrome-linux*/chrome"),
        str(Path.home() / ".cache/ms-playwright/chromium-*/chrome-mac*/Chromium.app/Contents/MacOS/Chromium"),
    ]:
        hits = sorted(glob.glob(pat), reverse=True)
        if hits:
            return hits[0]
    for name in ("google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return found
    return None


def render_reel(
    html_path: Path,
    out_mp4: Path,
    width: int = 1080,
    height: int = 1920,
    fps: int = 60,
    crf: int = 15,
    keep_wav: bool = False,
) -> None:
    html_path = html_path.resolve()
    serve_dir = html_path.parent
    out_mp4 = out_mp4.resolve()

    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(serve_dir), **kwargs)

        def log_message(self, fmt, *args):
            pass

    httpd = socketserver.TCPServer(("127.0.0.1", 0), QuietHandler)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    t_start = time.time()
    chrome_bin = find_chromium_binary()
    launch_kwargs = dict(
        headless=True,
        args=[
            "--use-gl=angle",
            "--use-angle=swiftshader-webgl",
            "--enable-webgl",
            "--ignore-gpu-blocklist",
            "--autoplay-policy=no-user-gesture-required",
        ],
    )
    if chrome_bin:
        launch_kwargs["executable_path"] = chrome_bin

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = out_mp4.with_suffix(".wav") if keep_wav else Path(tmpdir) / "audio.wav"

        with sync_playwright() as p:
            browser = p.chromium.launch(**launch_kwargs)
            page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
            page_errors: list[str] = []
            page.on("pageerror", lambda e: page_errors.append(str(e)))

            url = f"http://127.0.0.1:{port}/{html_path.name}"
            print(f"[1/4] Loading {html_path.name} and rendering authentic Web Audio...")
            page.goto(url, wait_until="networkidle")
            page.evaluate("() => window.__REEL__.ready()")
            duration = float(page.evaluate("() => window.__REEL__.duration"))
            total_frames = int(round(duration * fps))
            print(f"      Audio ready ({time.time() - t_start:.2f}s) · duration={duration:.2f}s · {total_frames} frames @ {fps}fps")

            print("[2/4] Extracting exact 44.1kHz stereo WAV master...")
            wav_b64 = page.evaluate("() => window.__REEL__.getWavBase64()")
            wav_bytes = base64.b64decode(wav_b64)
            wav_path.write_bytes(wav_bytes)
            print(f"      WAV written ({len(wav_bytes) / 1024:.1f} KB)")

            page.evaluate("([w, h]) => window.__REEL__.setResolution(w, h)", [width, height])

            ffmpeg_cmd = [
                "ffmpeg", "-y", "-v", "warning",
                "-f", "image2pipe", "-vcodec", "png", "-r", str(fps), "-i", "pipe:0",
                "-i", str(wav_path),
                "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                "-c:v", "libx264",
                "-profile:v", "high",
                "-level", "4.2",
                "-preset", "slow",
                "-tune", "animation",
                "-crf", str(crf),
                "-colorspace", "bt709",
                "-color_primaries", "bt709",
                "-color_trc", "bt709",
                "-color_range", "tv",
                "-c:a", "aac",
                "-b:a", "320k",
                "-ar", "44100",
                "-ac", "2",
                "-shortest",
                "-movflags", "+faststart",
                str(out_mp4),
            ]

            print(f"[3/4] Rendering {total_frames} deterministic {width}x{height} frames -> FFmpeg...")
            ff = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
            assert ff.stdin is not None

            t_render = time.time()
            for idx in range(total_frames):
                t_sec = idx / fps
                data_url = page.evaluate("(t) => window.__REEL__.renderCompositeDataURL(t, 'image/png')", t_sec)
                png_bytes = base64.b64decode(data_url.split(",", 1)[1])
                ff.stdin.write(png_bytes)
                if (idx + 1) % 60 == 0 or idx + 1 == total_frames:
                    elapsed = time.time() - t_render
                    rate = (idx + 1) / max(elapsed, 1e-6)
                    print(f"      Frame {idx + 1:3d}/{total_frames} (t={t_sec:4.2f}s) · {rate:.1f} frames/s")

            ff.stdin.close()
            rc = ff.wait()
            browser.close()

            if page_errors:
                raise RuntimeError(f"Browser JS errors during render: {page_errors}")
            if rc != 0:
                raise RuntimeError(f"FFmpeg exited with code {rc}")

    httpd.shutdown()
    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"[4/4] Done in {time.time() - t_start:.1f}s -> {out_mp4.name} ({size_mb:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render sharp 1080x1920 @ 60fps Instagram Reel MP4 from HTML.")
    parser.add_argument("html", type=Path, help="Path to poster_reel_multimedia_[1|2].html")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output MP4 path")
    parser.add_argument("--fps", type=int, default=60, help="Frame rate (default: 60)")
    parser.add_argument("--crf", type=int, default=15, help="x264 CRF quality (lower=sharper, default: 15)")
    parser.add_argument("--keep-wav", action="store_true", help="Also keep lossless .wav beside the .mp4")
    args = parser.parse_args()

    out_mp4 = args.output or args.html.with_name(f"{args.html.stem}_1080p.mp4")
    render_reel(args.html, out_mp4, fps=args.fps, crf=args.crf, keep_wav=args.keep_wav)


if __name__ == "__main__":
    main()
