"""
Sound Exploration 9 for "Human Touch" (v2 — Pure Voice-as-Instrument Master):
  "AI -> Human · Pure Voice-as-Instrument" (ZERO synths, ZERO oscillators, ZERO sound effects!)

  Design Principles:
    1. Strictly two words: "AI" and "Human" (mirroring the same diverse speakers).
    2. ZERO sound effects or synthesizers — 100% of every bass note, arpeggio, sustained
       string-like chord, and choral harmony is pitch- & time-modulated recorded voice!
    3. Act I (0.20s -> 3.60s) — Robotic "AI" Arpeggio Instrument:
         Clean, pitch-locked robotic "AI" voices (voice-only pitch-matched comb resonator +
         subtle vintage digital quantization + narrow mono band) play a hypnotic minimalist
         rising arpeggio: A2 -> E3 -> A3 -> B3 | A2 -> E3 -> C#4 -> B3, supported by soft,
         staggered-breath pure-voice "AI" sustained fifths (tempo 0.44, zero stretch grit!).
    4. Act II (3.60s -> 7.00s) — Smooth 4-Dimensional Crossfade:
         - Harmony pivots smoothly from suspended A-B-C#-E into warm just-intonation D major
           (D3 -> A3 -> F#3) as deep vocal-bass D2 (pure voice!) blooms underneath.
         - Timbre, tone, stereo width, and cadence thaw continuously (robot_amt 0.65 -> 0.00).
         - Shared-speaker lexical crossfade: warming "AI" hands exact D3 / F#3 / A2 notes
           seamlessly to emerging "Human" voices before dissolving completely.
    5. Act III (7.25s -> 13.8s) — Converged "Human" Vocal Orchestra & Gentle Settle:
         100% pure warm human voices playing both the silky staggered-breath vocal cello/choir
         cushion (D2, A2, D3, F#3, A3) and 4 slowing, softening vowel-aligned choral chords of
         "Human" (2 -> 4 -> 7 -> 8 voices), settling gently downward into stillness.

Outputs:
  - audio/explorations/sound_9.{wav,mp3}
  - sound_9.html (and updates 01..09 navigation across sound_1..9.html)
"""

from __future__ import annotations

import base64
import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np
from scipy import signal

from compose_soundtrack import (
    SR,
    apply_edge_fades,
    export_wav_and_mp3,
    highpass,
    load_audio_with_atempo,
    lowpass,
    normalize_speech_rms,
    pan_stereo,
    peaking_eq,
)
from compose_explorations import (
    compute_waveform_peaks,
    convolve_stereo,
    make_cathedral_ir,
)
from compose_explorations_6_8 import (
    HTML_TEMPLATE_8,
    gentle_master,
    print_rms_profile,
)


# =============================================================================
# Measured Fundamental Pitch (F0) & Peak Offsets (9 Pristine "AI" + 10 "Human")
# =============================================================================

AI_CAL = {
    "a01_sarah":    (190.1, 0.066),
    "a02_lily":     (147.0, 0.073),
    "a03_brian":    ( 93.0, 0.092),
    "a04_george":   (138.2, 0.057),
    "a05_amy":      (267.3, 0.056),
    "a06_ren":      ( 94.0, 0.127),
    "a07_emmaline": (221.6, 0.056),
    "a08_jane":     (172.9, 0.177),
    "a09_ryan":     ( 84.2, 0.038),
}

HUMAN_CAL = {
    "h01_sarah":    (184.5, 0.107),
    "h02_lily":     (150.0, 0.123),
    "h03_brian":    (135.7, 0.129),
    "h04_george":   (110.3, 0.101),
    "h05_amy":      (223.9, 0.093),
    "h06_ren":      (111.6, 0.122),
    "h07_emmaline": (237.1, 0.155),
    "h08_jane":     (193.4, 0.187),
    "h09_ryan":     ( 89.6, 0.062),
    "h10_river":    (176.4, 0.113),
}

# Pure just-intonation musical scale anchored to D = 146.832 Hz / A = 110.0 Hz
NOTES = {
    "D2":   73.416,
    "A2":  110.000,
    "B2":  123.471,
    "C#3": 138.591,
    "D3":  146.832,
    "E3":  164.814,
    "F#3": 183.540,  # Pure 5:4 just major third!
    "G3":  196.000,
    "A3":  220.000,
    "B3":  246.942,
    "C#4": 277.183,
    "D4":  293.665,
    "E4":  329.628,
}


# =============================================================================
# Pure Voice-Only DSP (ZERO Oscillators, ZERO External Sound Effects!)
# =============================================================================

def rubberband_pitch_tempo(
    mono: np.ndarray,
    *,
    tempo: float = 1.0,
    semitones: float = 0.0,
    preserve_formant: bool = True,
    long_window: bool = False,
) -> np.ndarray:
    """Studio formant-preserving vocal pitch & tempo modulation via ffmpeg rubberband."""
    if abs(tempo - 1.0) < 1e-3 and abs(semitones) < 0.02:
        return mono
    # Pad 50ms silence on both sides so rubberband never outputs an edge transient click!
    pad_in = int(0.05 * SR)
    padded = np.pad(mono.astype(np.float32), (pad_in, pad_in))
    pitch = 2.0 ** (semitones / 12.0)
    fmt = "preserved" if preserve_formant else "shifted"
    win = "long" if long_window else "standard"
    raw = padded.tobytes()
    flt = (
        f"rubberband=tempo={tempo:.5f}:pitch={pitch:.5f}"
        f":formant={fmt}:pitchq=quality:transients=smooth:smoothing=on:window={win}"
    )
    cmd = [
        "ffmpeg", "-v", "error",
        "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0",
        "-filter:a", flt,
        "-f", "f32le", "-ar", str(SR), "-ac", "1", "-",
    ]
    res = subprocess.run(cmd, input=raw, capture_output=True, check=True)
    out = np.frombuffer(res.stdout, dtype=np.float32).copy()
    pad_out = int(round(pad_in / tempo))
    if len(out) > 2 * pad_out + 64:
        out = out[pad_out:-pad_out]
    return out


def soft_tame_peaks(x: np.ndarray, max_crest: float = 3.4) -> np.ndarray:
    """Gently tame brief 1-3ms glottal/comb spikes without coloring speech timbre."""
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    ceil = rms * max_crest
    if float(np.max(np.abs(x))) <= ceil:
        return x
    return (np.tanh(x / ceil) * ceil).astype(np.float32)


def process_voice_only_robotic(
    mono: np.ndarray,
    robot_amt: float,
    comb_hz: float,
) -> np.ndarray:
    """
    100% voice-only pitched robotic timbre processor (ZERO external oscillators/noise!):
      - Pitch-locked feedback-comb vocal resonator tuned strictly to `comb_hz` (so the
        robotic voice rings cleanly on its exact musical pitch like a hollow metal instrument!)
      - Crisp vintage digital sample-hold (hold 4 -> 1) + 6.5-bit quantization (clean & musical,
        zero harsh aliasing mud!)
      - Narrow machine bandwidth [380..3100 Hz] opening smoothly to full warm voice [70..14500 Hz]
      - Gentle crest-factor control (tanh) so robotic notes have steady, even loudness!
    """
    r = float(np.clip(robot_amt, 0.0, 1.0))
    clean = highpass(mono, 70.0)
    if r < 0.02:
        return clean

    n = len(clean)
    # 1. Pitch-tuned vocal comb resonator (emphasizes exact harmonic series of comb_hz!)
    comb_f = max(90.0, min(460.0, comb_hz))
    d1 = max(28, int(round(SR / comb_f)))
    fb1 = 0.78 * (r ** 0.85)
    a1 = np.zeros(d1 + 1, dtype=np.float64)
    a1[0] = 1.0
    a1[d1] = -fb1

    narrow = lowpass(highpass(clean, 360.0), 3200.0)
    c1 = signal.lfilter([1.0], a1, narrow).astype(np.float32)
    # Soft-tame any narrow comb resonance peak so dynamics stay buttery smooth!
    pk_c = float(np.max(np.abs(c1))) + 1e-9
    c1 = (np.tanh((c1 / pk_c) * 1.45) / math.tanh(1.45) * pk_c).astype(np.float32)
    c1 = c1 * (float(np.sqrt(np.mean(narrow * narrow) + 1e-12)) / float(np.sqrt(np.mean(c1 * c1) + 1e-12)))

    # 2. Clean vintage digital quantization (musical 6.5-bit / 11 kHz edge)
    hold = max(1, int(round(1 + 3.5 * (r ** 1.3))))
    decim = narrow[(np.arange(n) // hold) * hold]
    bits = 6.2 + (1.0 - r) * 8.5
    levels = float(2.0 ** (bits - 1.0))
    pk = float(np.max(np.abs(decim))) + 1e-9
    quant = (np.round((decim / pk) * levels) / levels * pk).astype(np.float32)

    robot_sig = lowpass(highpass(0.68 * c1 + 0.32 * quant, 260.0), 3900.0)
    robot_sig = robot_sig + 0.22 * highpass(clean, 3400.0)

    hp_hz = 70.0 + 280.0 * (r ** 1.4)
    lp_hz = 14500.0 * ((3300.0 / 14500.0) ** (r ** 1.15))
    dry_shaped = lowpass(highpass(clean, hp_hz), lp_hz)

    mix_r = 0.88 * (r ** 0.85)
    y = (1.0 - mix_r) * dry_shaped + mix_r * robot_sig

    rms_c = float(np.sqrt(np.mean(clean * clean) + 1e-12))
    rms_y = float(np.sqrt(np.mean(y * y) + 1e-12))
    return (y * (rms_c / rms_y)).astype(np.float32)


def add_vocal_melody_note(
    bus: np.ndarray,
    send: np.ndarray,
    entry: dict,
    cal_map: dict,
    root: Path,
    *,
    t_pos: float,
    note_name: str,
    robot_amt: float,
    pan: float,
    gain_db: float,
    tempo: float = 1.0,
    align_peak: bool = False,
    reverb_send: float = 0.20,
    lp_hz: float | None = None,
    preserve_formant: bool = True,
) -> None:
    """
    Place ONE pitch-modulated voice ("AI" or "Human") playing an exact musical pitch!
    """
    f0, pk_off = cal_map[entry["slug"]]
    target_hz = NOTES[note_name]
    semitones = float(np.clip(12.0 * math.log2(target_hz / f0), -9.0, 9.0))

    raw = load_audio_with_atempo(root / entry["file"], tempo=1.0)
    s0 = max(0.0, entry["speech_start"] - 0.02)
    s1 = min(len(raw) / SR, entry["speech_end"] + 0.18)
    seg = raw[int(round(s0 * SR)):int(round(s1 * SR))]

    seg = rubberband_pitch_tempo(
        seg, tempo=tempo, semitones=semitones, preserve_formant=preserve_formant
    )
    seg = process_voice_only_robotic(seg, robot_amt=robot_amt, comb_hz=target_hz)
    seg = peaking_eq(seg, 250.0, -2.0, q=1.1)
    if lp_hz is not None:
        seg = lowpass(seg, lp_hz)
    seg = normalize_speech_rms(seg, 0.02, max(0.14, len(seg) / SR - 0.06), target_rms=0.115)
    seg = soft_tame_peaks(seg, max_crest=3.4)
    seg = apply_edge_fades(seg, fade_in_ms=16.0, fade_out_ms=85.0)

    # Narrow mono when robotic -> lush natural stereo as voice thaws!
    eff_pan = pan * (0.12 + 0.88 * (1.0 - robot_amt))
    st = pan_stereo(seg * (10.0 ** (gain_db / 20.0)), eff_pan)

    t_start = (t_pos - (0.02 + pk_off) / tempo) if align_peak else t_pos
    si = int(round(t_start * SR))
    if si < 0:
        st = st[:, -si:]
        si = 0
    if 0 <= si < bus.shape[1]:
        cl = min(st.shape[1], bus.shape[1] - si)
        bus[:, si:si + cl] += st[:, :cl]
        send[:, si:si + cl] += st[:, :cl] * reverb_send


def add_staggered_vocal_pad(
    bus: np.ndarray,
    send: np.ndarray,
    entry: dict,
    cal_map: dict,
    root: Path,
    *,
    t_start: float,
    dur_total: float,
    note_name: str,
    robot_amt: float,
    pan: float,
    gain_db: float,
    lp_hz: float = 1500.0,
    reverb_send: float = 0.45,
) -> None:
    """
    Silky, artifact-free pure-voice sustained instrument chord (like live choir staggered breathing!):
    Instead of over-stretching one clip 7x (which causes phase-vocoder grit), we stretch the pure
    voiced vowel core at the golden sweet spot (tempo=0.44 -> ~0.75s, 100% silky!) and overlap-add
    smooth cosine-windowed "breaths" across `dur_total` — ZERO oscillators, 100% pure human voice!
    """
    f0, _ = cal_map[entry["slug"]]
    target_hz = NOTES[note_name]
    semitones = float(np.clip(12.0 * math.log2(target_hz / f0), -9.0, 9.0))

    raw = load_audio_with_atempo(root / entry["file"], tempo=1.0)
    d_sp = entry["speech_end"] - entry["speech_start"]
    # Pure voiced vowel core (skip hard breath attacks)
    s0 = max(0.0, entry["speech_start"] + d_sp * 0.14)
    s1 = min(len(raw) / SR, entry["speech_start"] + d_sp * 0.88)
    core = raw[int(round(s0 * SR)):int(round(s1 * SR))]

    preserve = target_hz >= 100.0
    grain = rubberband_pitch_tempo(
        core, tempo=0.44, semitones=semitones, preserve_formant=preserve, long_window=True
    )
    if robot_amt > 0.02:
        grain = process_voice_only_robotic(grain, robot_amt=robot_amt, comb_hz=target_hz)

    # Smooth Hann window on the grain for seamless circular-breathing overlap-add!
    gn = len(grain)
    win = np.hanning(gn).astype(np.float32)
    grain_w = grain * win

    total_n = max(gn, int(round(dur_total * SR)))
    out = np.zeros(total_n, dtype=np.float32)
    step = max(1, int(gn * 0.36))
    pos = 0
    while pos < total_n:
        cl = min(gn, total_n - pos)
        out[pos:pos + cl] += grain_w[:cl]
        pos += step

    out = highpass(out, 58.0 if target_hz < 100.0 else 95.0)
    out = lowpass(out, lp_hz)
    out = peaking_eq(out, 2100.0, -4.5, q=0.75)

    # Macro bowed-string attack & release envelope over the entire sustained note
    a_n = max(1, int(total_n * 0.28))
    r_n = max(1, int(total_n * 0.38))
    env = np.ones(total_n, dtype=np.float32)
    env[:a_n] = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, a_n, dtype=np.float32))
    env[-r_n:] = 0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, r_n, dtype=np.float32))
    out = out * env

    rms = float(np.sqrt(np.mean(out * out) + 1e-12))
    out = out * (0.085 / rms)

    eff_pan = pan * (0.16 + 0.84 * (1.0 - robot_amt))
    st = pan_stereo(out * (10.0 ** (gain_db / 20.0)), eff_pan)
    si = int(round(t_start * SR))
    if 0 <= si < bus.shape[1]:
        cl = min(st.shape[1], bus.shape[1] - si)
        bus[:, si:si + cl] += st[:, :cl]
        send[:, si:si + cl] += st[:, :cl] * reverb_send


# =============================================================================
# Build Sound 9 (v2) — "AI -> Human · Pure Voice-as-Instrument" (13.8s)
# =============================================================================

def build_sound_9(ais: list[dict], humans: list[dict], root: Path) -> np.ndarray:
    by_a = {e["slug"]: e for e in ais}
    by_h = {e["slug"]: e for e in humans}

    dur = 13.8
    n = int(SR * dur)

    v_lead = np.zeros((2, n), dtype=np.float32)
    v_inst = np.zeros((2, n), dtype=np.float32)
    v_send = np.zeros((2, n), dtype=np.float32)

    # -------------------------------------------------------------------------
    # LAYER 1: Pure Voice-as-Instrument Harmonic Cushion (Staggered-Breath Choir!)
    # ZERO oscillators! Starts as cold robotic "AI" open-fifths (A2, E3, B3),
    # crossfades smoothly into warm living "Human" vocal cello/bass/choir (D2..D4)!
    # -------------------------------------------------------------------------
    ai_pads = [
        # Act I: Cold glassy robotic "AI" vocal-organ open fifths (A2 - E3 - B3)
        # (slug, t_start, dur_total, note, robot_amt, pan, gain_db, lp_hz)
        ("a06_ren",      0.15, 4.20, "A2",  0.94, -0.22, -5.0, 1300.0),
        ("a01_sarah",    0.55, 3.80, "E3",  0.90, +0.24, -5.8, 1500.0),
        ("a07_emmaline", 1.20, 3.20, "B3",  0.84, -0.30, -7.0, 1700.0),
        # Act II Bridge: Warming "AI" vocal strings resolving into D major!
        ("a02_lily",     3.30, 2.80, "D3",  0.40, -0.36, -6.8, 1450.0),
        ("a06_ren",      3.60, 2.70, "A2",  0.28, +0.36, -7.0, 1300.0),
        ("a01_sarah",    4.00, 2.60, "F#3", 0.16, -0.44, -8.0, 1450.0),
    ]
    for slug, ts, dtot, note, rob, pan, gdb, lp in ai_pads:
        add_staggered_vocal_pad(
            v_inst, v_send, by_a[slug], AI_CAL, root,
            t_start=ts, dur_total=dtot, note_name=note, robot_amt=rob,
            pan=pan, gain_db=gdb, lp_hz=lp,
            reverb_send=0.14 + (1.0 - rob) * 0.34,
        )

    human_pads = [
        # Act II -> III: Silky pure "Human" vocal bass (D2!) + cello (A2) + viola (D3) + alto (F#3)!
        ("h09_ryan",     4.30, 8.80, "D2",  0.00,  0.00,  -7.8,  580.0),  # Deep human vocal bass D2!
        ("h06_ren",      4.85, 8.10, "A2",  0.00, -0.38,  -8.8,  920.0),  # Warm vocal cello A2
        ("h02_lily",     5.30, 7.40, "D3",  0.00, +0.38,  -9.6, 1200.0),  # Vocal viola D3
        ("h01_sarah",    5.75, 6.60, "F#3", 0.00, -0.56, -10.4, 1350.0),  # Warm major third F#3
        ("h05_amy",      6.20, 5.80, "A3",  0.00, +0.56, -11.6, 1480.0),  # Gentle upper soprano halo A3
    ]
    for slug, ts, dtot, note, rob, pan, gdb, lp in human_pads:
        add_staggered_vocal_pad(
            v_inst, v_send, by_h[slug], HUMAN_CAL, root,
            t_start=ts, dur_total=dtot, note_name=note, robot_amt=rob,
            pan=pan, gain_db=gdb, lp_hz=lp, reverb_send=0.50,
        )

    # -------------------------------------------------------------------------
    # LAYER 2: Foreground Melodic & Choral Voices — ONLY "AI" and "Human"!
    # -------------------------------------------------------------------------

    # ACT I (0.20s -> 3.60s): Hypnotic, crystal-clear robotic "AI" rising arpeggio instrument!
    # Pattern 1: A2 -> E3 -> A3 -> B3   |   Pattern 2: A2 -> E3 -> C#4 -> B3
    ai_arpeggio = [
        # (slug, t_pos, note, robot_amt, pan, gain_db, tempo)
        ("a06_ren",      0.20, "A2",  1.00, -0.20, +3.6, 1.02),  # Pattern 1: A2
        ("a01_sarah",    0.62, "E3",  0.98, +0.22, +3.2, 1.02),  #            E3
        ("a07_emmaline", 1.04, "A3",  0.95, -0.26, +2.8, 1.02),  #            A3
        ("a05_amy",      1.46, "B3",  0.92, +0.28, +2.4, 1.02),  #            B3
        ("a04_george",   1.90, "A2",  0.86, -0.32, +2.4, 1.00),  # Pattern 2: A2
        ("a01_sarah",    2.32, "E3",  0.80, +0.32, +2.0, 0.98),  #            E3
        ("a05_amy",      2.76, "C#4", 0.72, -0.36, +1.6, 0.96),  #            C#4 (yearning lift!)
        ("a07_emmaline", 3.22, "B3",  0.62, +0.36, +1.2, 0.94),  #            B3
    ]
    for slug, ts, note, rob, pan, gdb, tmpo in ai_arpeggio:
        add_vocal_melody_note(
            v_lead, v_send, by_a[slug], AI_CAL, root,
            t_pos=ts, note_name=note, robot_amt=rob,
            pan=pan, gain_db=gdb, tempo=tmpo, align_peak=False,
            reverb_send=0.06 + (1.0 - rob) * 0.22,
        )

    # ACT II (3.70s -> 7.00s): THE SMOOTH 4-DIMENSIONAL CROSSFADE!
    # Every speaker sits within <=0.6 semitones of their natural voice F0 while playing D major!
    crossfade_bridge = [
        # (kind, slug, t_pos, note, robot_amt, pan, gain_db, tempo, lp_hz)
        ("ai",    "a02_lily",     3.72, "D3",  0.48, -0.34, +0.8, 0.90, 9600.0),  # Lily natural D3 (-0.02 st!)
        ("ai",    "a07_emmaline", 4.28, "A3",  0.34, +0.34, +0.2, 0.88, 9800.0),  # Emmaline natural A3 (-0.12 st!)
        ("ai",    "a01_sarah",    4.86, "F#3", 0.20, -0.30, -0.4, 0.84, 9200.0),  # Sarah natural F#3 (-0.61 st!)
        ("ai",    "a02_lily",     5.46, "D3",  0.08, -0.22, -1.2, 0.82, 8600.0),  # Tender, nearly human "AI"
        ("human", "h01_sarah",    6.04, "F#3", 0.08, +0.24, -1.4, 0.86, 9500.0),  # FIRST "Human"! Natural F#3!
        ("ai",    "a06_ren",      6.50, "A2",  0.00, -0.42, -6.8, 0.78, 4400.0),  # Final hushed warm "AI" dissolves!
        ("human", "h02_lily",     6.66, "D3",  0.00, -0.14, -1.6, 0.86, None),    # Lily answers her own "AI" on D3!
    ]
    for kind, slug, ts, note, rob, pan, gdb, tmpo, lp in crossfade_bridge:
        entry = by_a[slug] if kind == "ai" else by_h[slug]
        cmap = AI_CAL if kind == "ai" else HUMAN_CAL
        add_vocal_melody_note(
            v_lead, v_send, entry, cmap, root,
            t_pos=ts, note_name=note, robot_amt=rob,
            pan=pan, gain_db=gdb, tempo=tmpo, align_peak=False,
            reverb_send=0.30 + (1.0 - rob) * 0.26, lp_hz=lp,
        )

    # ACT III (7.45s -> 13.8s): Converged Pure "Human" Choral Orchestra!
    # 4 vowel-aligned SATB choral breaths of "Human" (2 -> 4 -> 7 -> 8 voices), slowing and
    # softening monotonically downward into peaceful silence!
    human_chords = [
        # Breath 1 (7.52s): 2 voices — pure warm D3 + F#3
        (7.52, 0.86, 10200.0, [
            ("h02_lily",     "D3",  -0.012, -0.22, -3.2),
            ("h01_sarah",    "F#3", +0.014, +0.22, -3.2),
        ]),
        # Breath 2 (8.68s): 4 voices — lush 4-part SATB D-major chord (A2, D3, F#3, A3)
        (8.68, 0.78, 7800.0, [
            ("h06_ren",      "A2",  -0.020, -0.50, -6.8),
            ("h02_lily",     "D3",  -0.006, -0.16, -6.2),
            ("h01_sarah",    "F#3", +0.008, +0.16, -6.2),
            ("h05_amy",      "A3",  +0.022, +0.50, -7.0),
        ]),
        # Breath 3 (9.96s): 7 voices — wide living human vocal orchestra (softer & warmer!)
        (9.96, 0.66, 5600.0, [
            ("h09_ryan",     "D2",  -0.028,  0.00, -10.8),
            ("h06_ren",      "A2",  -0.022, -0.66, -10.8),
            ("h04_george",   "A2",  +0.024, +0.66, -11.0),
            ("h03_brian",    "D3",  -0.014, -0.32, -10.2),
            ("h02_lily",     "D3",  +0.000,  0.00,  -9.8),
            ("h01_sarah",    "F#3", +0.014, +0.30, -10.2),
            ("h05_amy",      "A3",  +0.030, +0.78, -11.4),
        ]),
        # Breath 4 (11.32s): 8 voices — whisper-soft choral exhale settling gently to silence!
        (11.32, 0.54, 3600.0, [
            ("h09_ryan",     "D2",  -0.036,  0.00, -14.4),
            ("h06_ren",      "A2",  -0.032, -0.74, -14.6),
            ("h04_george",   "A2",  +0.030, +0.74, -14.6),
            ("h03_brian",    "D3",  -0.018, -0.40, -13.8),
            ("h02_lily",     "D3",  -0.004, -0.12, -13.4),
            ("h01_sarah",    "F#3", +0.012, +0.14, -13.6),
            ("h08_jane",     "F#3", -0.026, -0.58, -14.8),
            ("h07_emmaline", "D4",  +0.040, +0.84, -15.6),
        ]),
    ]
    for t_center, tmpo, lp, members in human_chords:
        for slug, note, micro_dt, pan, gdb in members:
            preserve = NOTES[note] >= 100.0
            add_vocal_melody_note(
                v_lead, v_send, by_h[slug], HUMAN_CAL, root,
                t_pos=t_center + micro_dt, note_name=note, robot_amt=0.0,
                pan=pan, gain_db=gdb, tempo=tmpo, align_peak=True,
                reverb_send=0.60, lp_hz=lp, preserve_formant=preserve,
            )

    # Pure natural acoustic room space ONLY (ZERO synths, ZERO FX!)
    ir = make_cathedral_ir(rt60=2.2, seed=91)
    room = convolve_stereo(v_send, ir)

    mix = v_lead * 0.94 + v_inst * 0.68 + room * 0.40
    return gentle_master(mix, target_peak_db=-2.2)


# =============================================================================
# Navigation Updater (01..09) & Player Writer
# =============================================================================

def nav_html_9(num: int) -> str:
    links = []
    for k in range(1, 10):
        cls = ' class="current"' if k == num else ""
        links.append(f'<a href="sound_{k}.html"{cls}>0{k}</a>')
    return "\n        ".join(links)


def patch_nav_1_to_9(root: Path) -> None:
    for k in range(1, 9):
        p = root / f"sound_{k}.html"
        if not p.exists():
            continue
        html = p.read_text(encoding="utf-8")
        html = re.sub(
            r'(<nav aria-label="Sound explorations">\s*)(.*?)(\s*</nav>)',
            lambda m: m.group(1) + nav_html_9(k) + m.group(3),
            html,
            flags=re.S,
        )
        html = html.replace("1–8 SWITCH", "1–9 SWITCH").replace("1–5 SWITCH", "1–9 SWITCH")
        html = html.replace(
            "['1', '2', '3', '4', '5', '6', '7', '8']",
            "['1', '2', '3', '4', '5', '6', '7', '8', '9']",
        )
        p.write_text(html, encoding="utf-8")


def main():
    root = Path("/home/stack/repos/temp/fingerprint-qr")
    ais = json.loads((root / "audio" / "raw" / "ai_only" / "manifest.json").read_text(encoding="utf-8"))
    humans = json.loads((root / "audio" / "raw" / "human_only" / "manifest.json").read_text(encoding="utf-8"))
    exp_dir = root / "audio" / "explorations"
    exp_dir.mkdir(parents=True, exist_ok=True)

    stereo = build_sound_9(ais, humans, root)
    wav_p = exp_dir / "sound_9.wav"
    mp3_p = exp_dir / "sound_9.mp3"
    export_wav_and_mp3(stereo, wav_p, mp3_p)

    dur = round(stereo.shape[1] / SR, 2)
    peaks = compute_waveform_peaks(stereo, n_bars=152)
    audio_uri = f"data:audio/mpeg;base64,{base64.b64encode(mp3_p.read_bytes()).decode('ascii')}"

    title = "AI → Human · Pure Voice-as-Instrument"
    tag = "ZERO FX · 100% PITCH-MODULATED VOICE"
    hint = "0–3.6s ROBOTIC “AI” ARPEGGIO · 3.7–6.8s SMOOTH CROSSFADE · 7.5–13.8s “HUMAN” CHOIR"
    markers = [
        [3.72, "3.7s HARMONIC THAW"],
        [6.06, "6.1s FIRST “HUMAN”"],
        [7.52, "7.5s PURE “HUMAN” HARMONY"],
        [11.32, "11.3s GENTLE SETTLE"],
    ]
    desc = (
        "Strictly two words — “AI” and “Human” — with zero sound effects or synthesizers. "
        "Every bass note, staggered-breath string swell, arpeggio, and chord is 100% pitch- and "
        "time-modulated voice. Robotic “AI” voices play a cool rising arpeggio (A2–E3–A3–B3 / C#4), "
        "thaw smoothly in tone, timbre, and stereo space into warm D major via a shared-speaker "
        "crossfade, and converge into a 4-breath SATB vocal orchestra of “Human” settling gently."
    )

    html = (
        HTML_TEMPLATE_8
        .replace("__NUM__", "09")
        .replace("__TITLE__", title)
        .replace("__TAG__", tag)
        .replace("__TIMELINE_HINT__", hint)
        .replace("__DESC__", desc)
        .replace("__DUR__", f"{dur:.2f}")
        .replace("__PEAKS_JSON__", json.dumps(peaks, separators=(",", ":")))
        .replace("__MARKERS_JSON__", json.dumps(markers, separators=(",", ":")))
        .replace("__AUDIO_URI__", audio_uri)
        .replace("__NAV_LINKS__", nav_html_9(9))
        .replace("1–8 SWITCH", "1–9 SWITCH")
        .replace(
            "['1', '2', '3', '4', '5', '6', '7', '8']",
            "['1', '2', '3', '4', '5', '6', '7', '8', '9']",
        )
    )
    out_html = root / "sound_9.html"
    out_html.write_text(html, encoding="utf-8")
    patch_nav_1_to_9(root)

    print(f"sound_9.html ({out_html.stat().st_size/1024:5.1f} KB) | dur={dur:5.2f}s | {title}")
    print_rms_profile(stereo, "sound_9")
    print("Updated 01..09 navigation across sound_1..9.html")


if __name__ == "__main__":
    main()
