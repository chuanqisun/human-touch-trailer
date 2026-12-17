"""
Compose standalone studio-mixed stereo soundtracks from the 16 raw ElevenLabs
voice assets in `audio/raw/` using exact character-level alignment timestamps.

Produces two standalone master tracks (WAV 44.1 kHz 16-bit + MP3 192 kbps):
  1. `audio/human_touch_soundtrack.{wav,mp3}` (5.5s, timed to the 4.0s settle + 1.0s reveal poster reel):
       - 0.10s -> 2.40s: 4 diverse lead voices cascade intimately across stereo
       - 2.25s -> 4.00s: Remaining 12 diverse voices swell in across the full
         stereo field and lock in choral unison on "...is human touch.",
         completing cleanly right at t = 4.00s with a warm hall decay across
         4.00s -> 5.50s as the poster reveals the title & logos.
  2. `audio/human_touch_all16_convergence.{wav,mp3}` (~2.8s pure simultaneous convergence):
       - All 16 diverse voices utter their distinct openings naturally staggered
         by syllable length and ALL 16 converge simultaneously on "...is human touch."
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
from scipy import signal

SR = 44100


def load_audio_with_atempo(mp3_path: Path, tempo: float = 1.0) -> np.ndarray:
    """Decode MP3 to mono float32 @ 44.1 kHz via ffmpeg, optionally applying pitch-preserving atempo."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(mp3_path)]
    if abs(tempo - 1.0) > 0.005:
        cmd += ["-filter:a", f"atempo={tempo:.5f}"]
    cmd += ["-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    res = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(res.stdout, dtype=np.float32).copy()


def highpass(x: np.ndarray, cutoff_hz: float = 95.0) -> np.ndarray:
    sos = signal.butter(2, cutoff_hz / (SR * 0.5), btype="highpass", output="sos")
    return signal.sosfilt(sos, x).astype(np.float32)


def lowpass(x: np.ndarray, cutoff_hz: float) -> np.ndarray:
    sos = signal.butter(2, cutoff_hz / (SR * 0.5), btype="lowpass", output="sos")
    return signal.sosfilt(sos, x).astype(np.float32)


def peaking_eq(x: np.ndarray, f0: float, gain_db: float, q: float = 1.2) -> np.ndarray:
    """Standard RBJ biquad peaking EQ filter."""
    if abs(gain_db) < 0.05:
        return x
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * f0 / SR
    alpha = math.sin(w0) / (2.0 * q)
    b0 = 1.0 + alpha * A
    b1 = -2.0 * math.cos(w0)
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * math.cos(w0)
    a2 = 1.0 - alpha / A
    b = np.array([b0, b1, b2]) / a0
    a = np.array([1.0, a1 / a0, a2 / a0])
    return signal.lfilter(b, a, x).astype(np.float32)


def normalize_speech_rms(x: np.ndarray, t0: float, t1: float, target_rms: float = 0.11) -> np.ndarray:
    i0 = max(0, int(round(t0 * SR)))
    i1 = min(len(x), int(round(t1 * SR)))
    seg = x[i0:i1] if i1 > i0 + 100 else x
    rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
    return (x * (target_rms / rms)).astype(np.float32)


def apply_edge_fades(x: np.ndarray, fade_in_ms: float = 14.0, fade_out_ms: float = 28.0) -> np.ndarray:
    y = x.copy()
    fi = min(len(y) // 4, int(SR * fade_in_ms / 1000.0))
    fo = min(len(y) // 3, int(SR * fade_out_ms / 1000.0))
    if fi > 1:
        y[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    if fo > 1:
        y[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    return y


def pan_stereo(mono: np.ndarray, pan: float) -> np.ndarray:
    """Constant-power panning: pan in [-1 (left) .. +1 (right)]."""
    angle = (np.clip(pan, -1.0, 1.0) + 1.0) * 0.25 * math.pi
    left = mono * math.cos(angle)
    right = mono * math.sin(angle)
    return np.stack([left, right], axis=0).astype(np.float32)


def make_warm_room_ir(rt60: float = 1.15, seed: int = 7) -> np.ndarray:
    """Synthesize a clean, warm stereo acoustic hall impulse response (no metallic ringing)."""
    rng = np.random.default_rng(seed)
    n = int(SR * (rt60 + 0.25))
    t = np.arange(n, dtype=np.float32) / SR
    ir = np.zeros((2, n), dtype=np.float32)

    # Smooth exponential diffuse stereo tail (decorrelated L/R)
    decay = np.exp(-6.9077 * t / rt60)
    # Soft pre-delay onset (18 ms) so dry voice diction stays razor clear
    onset = np.clip((t - 0.016) / 0.025, 0.0, 1.0)
    for ch in range(2):
        noise = rng.normal(0.0, 1.0, n).astype(np.float32)
        tail = noise * decay * onset
        # Warm hall damping: roll off harsh sibilant highs above 3.8 kHz, trim sub < 140 Hz
        tail = highpass(lowpass(tail, 3800.0), 140.0)
        ir[ch] = tail

    # Add subtle natural early reflections (14..42 ms)
    early = [
        (0.014, 0.32, 0.12),
        (0.021, 0.14, 0.28),
        (0.029, 0.22, 0.16),
        (0.038, 0.12, 0.20),
    ]
    for delay_s, gl, gr in early:
        idx = int(delay_s * SR)
        if idx < n:
            ir[0, idx] += gl * 0.35
            ir[1, idx] += gr * 0.35

    # Normalize IR energy cleanly
    energy = float(np.sqrt(np.mean(ir * ir) + 1e-12))
    ir /= (energy * 26.0)
    return ir


def soft_limit_and_normalize(stereo: np.ndarray, ceiling_db: float = -1.0) -> np.ndarray:
    """Gentle warm soft-knee bus limiter + exact peak ceiling normalization."""
    # Gentle musical bus saturation only on peaks above 0.72
    peak = float(np.max(np.abs(stereo))) + 1e-12
    # Normalize pre-limiter to reasonable drive (~0.98)
    x = stereo / max(peak, 0.85) * 0.96
    # Smooth tanh soft-clipper with unity slope near 0
    drive = 1.25
    y = np.tanh(x * drive) / math.tanh(drive)
    # Exact peak ceiling (-1.0 dBFS = 0.891)
    target_peak = 10.0 ** (ceiling_db / 20.0)
    cur_peak = float(np.max(np.abs(y))) + 1e-12
    y = y * (target_peak / cur_peak)
    return y.astype(np.float32)


def export_wav_and_mp3(stereo: np.ndarray, wav_path: Path, mp3_path: Path) -> None:
    """Write 16-bit PCM WAV and 192 kbps MP3 via ffmpeg."""
    interleaved = np.clip(stereo.T, -1.0, 1.0)
    pcm16 = (interleaved * 32767.0).astype("<i2")
    raw_bytes = pcm16.tobytes()

    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "s16le", "-ar", str(SR), "-ac", "2", "-i", "pipe:0",
            str(wav_path),
        ],
        input=raw_bytes, check=True,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(wav_path),
            "-codec:a", "libmp3lame", "-b:a", "192k",
            str(mp3_path),
        ],
        check=True,
    )


def place_voice(
    bus: np.ndarray,
    reverb_send: np.ndarray,
    entry: dict,
    root: Path,
    *,
    align_mode: str,
    target_time: float,
    pan: float,
    gain_db: float,
    reverb_amount: float,
    tempo_target_human_dur: float | None = None,
    presence_db: float = 0.0,
    mud_cut_db: float = -1.5,
    air_lp_hz: float | None = None,
) -> dict:
    """
    Load, tempo-align, EQ, pan, and mix one voice entry into dry `bus` and `reverb_send`.
    align_mode:
      - 'start': place speech_start at target_time
      - 'human': place t_human at target_time (for tight choral unison on "HUMAN TOUCH"!)
      - 'end':   place t_touch_end at target_time
    """
    raw_h_dur = (entry["t_touch_end"] - entry["t_human"]) if (entry["t_touch_end"] and entry["t_human"]) else 0.62
    tempo = 1.0
    if tempo_target_human_dur is not None:
        tempo = float(np.clip(raw_h_dur / tempo_target_human_dur, 0.84, 1.30))

    audio = load_audio_with_atempo(root / entry["file"], tempo=tempo)
    # Scale timestamps cleanly by 1 / tempo
    s_start = entry["speech_start"] / tempo
    s_is = entry["t_is"] / tempo
    s_human = entry["t_human"] / tempo
    s_end = entry["t_touch_end"] / tempo

    # Trim excess silence after touch_end (keep ~0.22s natural breath release)
    trim_end = min(len(audio), int(round((s_end + 0.24) * SR)))
    trim_start = max(0, int(round(max(0.0, s_start - 0.025) * SR)))
    audio = audio[trim_start:trim_end]
    t_shift = trim_start / SR
    s_start -= t_shift
    s_is -= t_shift
    s_human -= t_shift
    s_end -= t_shift

    # Vocal sculpting
    audio = highpass(audio, 95.0)
    audio = peaking_eq(audio, 270.0, mud_cut_db, q=1.1)
    if abs(presence_db) > 0.05:
        audio = peaking_eq(audio, 3400.0, presence_db, q=1.0)
    if air_lp_hz is not None:
        audio = lowpass(audio, air_lp_hz)

    audio = normalize_speech_rms(audio, s_start, s_end, target_rms=0.115)
    audio = apply_edge_fades(audio, fade_in_ms=12.0, fade_out_ms=45.0)

    # Determine start offset on timeline
    if align_mode == "start":
        offset_s = target_time - s_start
    elif align_mode == "human":
        offset_s = target_time - s_human
    elif align_mode == "end":
        offset_s = target_time - s_end
    else:
        raise ValueError(align_mode)

    gain = 10.0 ** (gain_db / 20.0)
    st = pan_stereo(audio * gain, pan)

    start_idx = int(round(offset_s * SR))
    n = st.shape[1]
    src_i0 = max(0, -start_idx)
    dst_i0 = max(0, start_idx)
    copy_len = min(n - src_i0, bus.shape[1] - dst_i0)
    if copy_len > 0:
        bus[:, dst_i0:dst_i0 + copy_len] += st[:, src_i0:src_i0 + copy_len]
        reverb_send[:, dst_i0:dst_i0 + copy_len] += st[:, src_i0:src_i0 + copy_len] * reverb_amount

    return {
        "slug": entry["slug"],
        "text": entry["text"],
        "tempo": round(tempo, 3),
        "pan": pan,
        "gain_db": gain_db,
        "timeline_start": round(offset_s + s_start, 3),
        "timeline_is": round(offset_s + s_is, 3),
        "timeline_human": round(offset_s + s_human, 3),
        "timeline_end": round(offset_s + s_end, 3),
    }


def compose_reel_soundtrack(manifest: list[dict], root: Path, ir: np.ndarray) -> dict:
    """
    Mix 1 (Hero 5.5s Reel-Timed Soundtrack):
      - Act I  (0.12s -> 2.65s): 4 diverse lead voices step out across the stereo field
        during the side-profile mountain spin and start of the vertical lift.
      - Act II (2.45s -> 4.00s): Remaining 12 diverse voices swell in across the full
        stereo panorama, converging in breathtaking unison on "...is HUMAN TOUCH."
        with "HUMAN" locked at t = 3.38s and "TOUCH." resolving cleanly at t = 4.00s
        (exact moment the 3D mountain settles onto the QR code & reveals the poster text!).
      - Act III (4.00s -> 5.50s): Warm acoustic hall tail blooms cleanly under the
        1-second staggered poster title & logo reveal.
    """
    by_slug = {e["slug"]: e for e in manifest}
    total_dur = 5.60
    n_samples = int(SR * total_dur)
    dry = np.zeros((2, n_samples), dtype=np.float32)
    send = np.zeros((2, n_samples), dtype=np.float32)
    schedule = []

    # --- ACT I: 3 Intimate Lead Voices (clean dynamic buildup across 0.08s -> 2.80s) ---
    # Kept dry & intimate (-4.5..-3.0 dB) so the 13-voice convergence finale blooms dramatically!
    leads = [
        # (slug, start_s, pan, gain_db, rev, presence_db)
        ("01_sarah_curiosity",     0.08, -0.38, -4.2, 0.16, +1.5),
        ("03_lily_empathy",        0.84, +0.44, -3.6, 0.20, +1.2),
        ("04_george_imagination",  1.32, -0.32, -3.2, 0.26, +0.8),
    ]
    for slug, t_start, pan, gdb, rev, pres in leads:
        info = place_voice(
            dry, send, by_slug[slug], root,
            align_mode="start", target_time=t_start,
            pan=pan, gain_db=gdb, reverb_amount=rev,
            tempo_target_human_dur=None,
            presence_db=pres, mud_cut_db=-1.2,
        )
        info["role"] = "lead_cascade"
        schedule.append(info)

    # --- ACT II: 13-Voice Stereo Choral Convergence on "...is HUMAN TOUCH." ending dead-on 4.00s! ---
    # Target: t_human = 3.38s, human_to_touch_end = 0.62s -> t_touch_end = 4.00s!
    # Tiny organic human ensemble micro-spread (±16ms) keeps the chorus lush & real (zero flange).
    TARGET_HUMAN = 3.38
    TARGET_H_DUR = 0.62

    choir = [
        # (slug, pan, gain_db, human_jitter_ms, rev, presence_db, air_lp)
        # Center-stage anchors (commanding, warm, crisp)
        ("14_brian_courage",         -0.14,  0.0,   0.0, 0.48, +2.0, None),
        ("16_jessica_staying_human", +0.12, -0.2,  +5.0, 0.48, +2.0, None),
        ("05_bill_mastery",          +0.26, -1.2,  -7.0, 0.50, +1.2, None),
        ("10_alice_craft",           -0.28, -1.4,  +8.0, 0.50, +1.2, None),
        # Mid-stereo voices (rich global accents & vocal range)
        ("15_kanna_asking_why",      +0.38, -2.0,  -4.0, 0.54, +0.8, 9800.0),
        ("02_charlie_agency",        +0.50, -2.4, -11.0, 0.56, +0.4, 9500.0),
        ("06_amy_connection",        -0.50, -2.4, +12.0, 0.56, +0.6, 9500.0),
        ("09_ryan_wisdom",           -0.40, -2.2,  -6.0, 0.55,  0.0, 9000.0),
        ("11_emmaline_wonder",       +0.58, -2.6, +10.0, 0.58, +0.6, 9500.0),
        # Wide stereo wings (immersive human tapestry)
        ("07_river_creativity",      -0.68, -3.4, -14.0, 0.64, -0.4, 7800.0),
        ("08_lucky_discovery",       +0.72, -3.2, +15.0, 0.64, -0.4, 7800.0),
        ("12_jane_presence",         -0.80, -3.6,  +7.0, 0.68, -0.4, 7500.0),
        ("13_ren_listening",         +0.82, -3.4, -13.0, 0.68, -0.4, 7500.0),
    ]
    for slug, pan, gdb, j_ms, rev, pres, lp in choir:
        info = place_voice(
            dry, send, by_slug[slug], root,
            align_mode="human",
            target_time=TARGET_HUMAN + j_ms / 1000.0,
            pan=pan, gain_db=gdb, reverb_amount=rev,
            tempo_target_human_dur=TARGET_H_DUR,
            presence_db=pres, mud_cut_db=-2.6, air_lp_hz=lp,
        )
        info["role"] = "chorus_convergence"
        schedule.append(info)

    # Convolve shared warm acoustic hall reverb
    wet = np.zeros_like(dry)
    for ch in range(2):
        conv = signal.fftconvolve(send[ch], ir[ch], mode="full")[:n_samples]
        wet[ch] = conv.astype(np.float32)

    mix = dry + wet * 0.42
    # Gentle smooth tail fade out over final 0.35s so zero click at file end
    fo = int(SR * 0.35)
    mix[:, -fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[None, :]

    master = soft_limit_and_normalize(mix, ceiling_db=-1.0)
    out_wav = root / "audio" / "human_touch_soundtrack.wav"
    out_mp3 = root / "audio" / "human_touch_soundtrack.mp3"
    export_wav_and_mp3(master, out_wav, out_mp3)

    return {
        "file_wav": str(out_wav.relative_to(root)),
        "file_mp3": str(out_mp3.relative_to(root)),
        "duration_s": total_dur,
        "convergence_human_s": TARGET_HUMAN,
        "convergence_end_s": round(TARGET_HUMAN + TARGET_H_DUR, 2),
        "peak_dbfs": round(20.0 * math.log10(float(np.max(np.abs(master))) + 1e-12), 2),
        "voices": schedule,
    }


def compose_all16_convergence(manifest: list[dict], root: Path, ir: np.ndarray) -> dict:
    """
    Mix 2 (Pure All-16 Simultaneous Convergence, 3.4s):
      - All 16 diverse voices utter their distinct openings naturally staggered
        across 0.15s -> 1.15s by each phrase's syllable length, and ALL 16
        lock together in massive choral unison on "...is HUMAN TOUCH." ending at t = 1.95s,
        followed by a warm 1.45s hall decay!
    """
    total_dur = 3.40
    n_samples = int(SR * total_dur)
    dry = np.zeros((2, n_samples), dtype=np.float32)
    send = np.zeros((2, n_samples), dtype=np.float32)
    schedule = []

    TARGET_HUMAN = 1.32
    TARGET_H_DUR = 0.63  # resolves cleanly at 1.95s

    # Evenly alternating stereo positions & organic ±18ms human micro-spread across all 16
    pans = [
        -0.10, +0.46, -0.34, +0.20, -0.22, -0.58, -0.72, +0.66,
        -0.44, +0.32, +0.56, -0.82, +0.82, +0.08, -0.64, +0.16,
    ]
    jitters_ms = [
        0, -10, +8, -6, +12, -14, +15, -12,
        +6, -8, +14, -16, +11, -3, +16, +4,
    ]

    for idx, entry in enumerate(manifest):
        pan = pans[idx]
        dist_center = abs(pan)
        gdb = -1.0 - dist_center * 3.8
        rev = 0.36 + dist_center * 0.28
        pres = 1.6 - dist_center * 2.2
        lp = 8200.0 if dist_center > 0.55 else None
        info = place_voice(
            dry, send, entry, root,
            align_mode="human",
            target_time=TARGET_HUMAN + jitters_ms[idx] / 1000.0,
            pan=pan, gain_db=gdb, reverb_amount=rev,
            tempo_target_human_dur=TARGET_H_DUR,
            presence_db=pres, mud_cut_db=-2.8, air_lp_hz=lp,
        )
        schedule.append(info)

    wet = np.zeros_like(dry)
    for ch in range(2):
        wet[ch] = signal.fftconvolve(send[ch], ir[ch], mode="full")[:n_samples].astype(np.float32)

    mix = dry + wet * 0.45
    fo = int(SR * 0.35)
    mix[:, -fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[None, :]

    master = soft_limit_and_normalize(mix, ceiling_db=-1.0)
    out_wav = root / "audio" / "human_touch_all16_convergence.wav"
    out_mp3 = root / "audio" / "human_touch_all16_convergence.mp3"
    export_wav_and_mp3(master, out_wav, out_mp3)

    return {
        "file_wav": str(out_wav.relative_to(root)),
        "file_mp3": str(out_mp3.relative_to(root)),
        "duration_s": total_dur,
        "convergence_human_s": TARGET_HUMAN,
        "convergence_end_s": round(TARGET_HUMAN + TARGET_H_DUR, 2),
        "peak_dbfs": round(20.0 * math.log10(float(np.max(np.abs(master))) + 1e-12), 2),
        "voices": schedule,
    }


def main():
    root = Path("/home/stack/repos/temp/fingerprint-qr")
    manifest = json.loads((root / "audio" / "raw" / "manifest.json").read_text(encoding="utf-8"))
    ir = make_warm_room_ir(rt60=1.15)

    meta_reel = compose_reel_soundtrack(manifest, root, ir)
    meta_all16 = compose_all16_convergence(manifest, root, ir)

    mix_meta = {
        "reel_soundtrack": meta_reel,
        "all16_convergence": meta_all16,
    }
    meta_path = root / "audio" / "mix_manifest.json"
    meta_path.write_text(json.dumps(mix_meta, indent=2), encoding="utf-8")

    print("=== Mix 1: Reel-Timed Cascade -> 12-Voice Convergence (5.6s) ===")
    print(f"  Output: {meta_reel['file_wav']} & {meta_reel['file_mp3']} | peak={meta_reel['peak_dbfs']} dBFS")
    for v in meta_reel["voices"]:
        print(
            f"  [{v['role'][:4]}] {v['slug']:25s} | pan={v['pan']:+.2f} | tempo={v['tempo']:.2f}x | "
            f"start={v['timeline_start']:4.2f}s -> human={v['timeline_human']:4.2f}s -> end={v['timeline_end']:4.2f}s"
        )

    print("\n=== Mix 2: Pure All-16 Simultaneous Convergence (3.4s) ===")
    print(f"  Output: {meta_all16['file_wav']} & {meta_all16['file_mp3']} | peak={meta_all16['peak_dbfs']} dBFS")
    starts = [v["timeline_start"] for v in meta_all16["voices"]]
    ends = [v["timeline_end"] for v in meta_all16["voices"]]
    print(f"  16 voices span: starts={min(starts):.2f}s..{max(starts):.2f}s | all end={min(ends):.2f}s..{max(ends):.2f}s")


if __name__ == "__main__":
    main()
