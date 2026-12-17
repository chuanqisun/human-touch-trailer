"""
Sound Explorations 6, 7, and 8 for "Human Touch" (v2 — Distinct First-Principles Designs):
  1. Spend generous, unhurried time on pure concept nouns (5.3s-6.0s, zero "is human touch")
  2. Three distinct parametric Robotic -> Human engines (both voices AND converging sound bed):
       - Sound 6: 24-band Kraftwerk channel vocoder + consonant bypass -> vocal-formant choir bed
       - Sound 7: Vintage digital speech-chip (sample-hold + bit-depth + ring-mod) -> velvet pad
       - Sound 8: Metallic feedback comb-filter + narrow radio band -> austere glass-to-hum halo
  3. Two-stage convergence: SOUND converges FIRST into a quiet cradling D-major bed (with a calm
     breath pause), THEN VOICE converges SECOND so the bed augments rather than competes.
  4. Ending utterance is strictly "human" — reserved exclusively for the ending — woven into
     three genuinely different, tender musical harmonies that settle gently (NO volume spike, NO screaming):
       - Sound 6: Pitch-tuned overlapping choral canon (rubberband formant-preserved D-major)
       - Sound 7: 5-breath synchronized choral mantra (1 -> 2 -> 4 -> 7 -> 8 voices, decrescendo)
       - Sound 8: Pure unshifted natural spoken tapestry + sympathetic D-major vocal-hum halo

Outputs:
  - audio/explorations/sound_{6,7,8}.{wav,mp3}
  - sound_6.html, sound_7.html, sound_8.html (and updates 01..08 nav across sound_1..8.html)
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
    biquad_bandpass,
    compute_waveform_peaks,
    convolve_stereo,
    make_cathedral_ir,
    smoothstep,
)


# =============================================================================
# Calibrated Speaker Data for Our 10 Standalone "Human." Clips
# Measured natural F0 + minimal formant-preserved semitone shifts onto pure D major!
# =============================================================================

# (target_note_label, natural_semitone_shift_to_D_major, vowel_peak_offset_sec)
HUMAN_SPEAKER_CAL = {
    "h01_sarah":    ("F#3", +0.05, 0.107),  # Natural 184.5 Hz -> 185.0 Hz F#3
    "h02_lily":     ("D3",  -0.37, 0.123),  # Natural 150.0 Hz -> 146.8 Hz D3
    "h03_brian":    ("D3",  +1.36, 0.129),  # Natural 135.7 Hz -> 146.8 Hz D3
    "h04_george":   ("A2",  -0.04, 0.101),  # Natural 110.3 Hz -> 110.0 Hz A2
    "h05_amy":      ("A3",  -0.30, 0.093),  # Natural 223.9 Hz -> 220.0 Hz A3
    "h06_ren":      ("A2",  -0.25, 0.122),  # Natural 111.6 Hz -> 110.0 Hz A2
    "h07_emmaline": ("A3",  -1.30, 0.155),  # Natural 237.1 Hz -> 220.0 Hz A3 (or +3.70 for D4!)
    "h08_jane":     ("F#3", -0.77, 0.187),  # Natural 193.4 Hz -> 185.0 Hz F#3
    "h09_ryan":     ("F#2", +0.55, 0.062),  # Natural  89.6 Hz ->  92.5 Hz F#2
    "h10_river":    ("F#3", +0.82, 0.113),  # Natural 176.4 Hz -> 185.0 Hz F#3
}


# =============================================================================
# Three Distinct Parametric Robotic -> Human Voice Engines
# =============================================================================

# --- Engine A (Sound 6): 24-Band Intelligent Channel Vocoder + Consonant Bypass ---
_VOC_BANDS = np.geomspace(130.0, 6200.0, 24)
_VOC_FILTERS = []
for _fc in _VOC_BANDS:
    _lo = max(85.0, _fc / 1.125)
    _hi = min(SR * 0.45, _fc * 1.125)
    _VOC_FILTERS.append(
        signal.butter(2, [_lo / (SR * 0.5), _hi / (SR * 0.5)], btype="bandpass", output="sos")
    )
_VOC_ENV_LP = signal.butter(2, 54.0 / (SR * 0.5), btype="lowpass", output="sos")


def vocode_24band(mono: np.ndarray, carrier_hz: float = 146.83) -> np.ndarray:
    """
    Studio 24-band acoustic channel vocoder with smart unvoiced-consonant bypass:
    imposes crisp human syllable envelopes onto a rigid mechanical pulse/saw carrier
    while passing high-frequency dry fricatives (>3.4 kHz) so EVERY word is crystal clear
    even at 100% robotic!
    """
    n = len(mono)
    t = np.arange(n, dtype=np.float64) / SR
    carrier = np.zeros(n, dtype=np.float64)
    for k in range(1, 32):
        fk = k * carrier_hz
        if fk > 6800.0:
            break
        # Bright mechanical odd-dominant pulse timbre (zero pitch wobble!)
        amp = (1.0 if (k % 2 == 1) else 0.52) / (k ** 0.65)
        carrier += amp * np.sin(2.0 * math.pi * fk * t)
    carrier = (carrier / (np.std(carrier) + 1e-8)).astype(np.float32)

    out = np.zeros(n, dtype=np.float32)
    for sos in _VOC_FILTERS:
        mod_b = signal.sosfilt(sos, mono)
        env = signal.sosfilt(_VOC_ENV_LP, np.abs(mod_b))
        car_b = signal.sosfilt(sos, carrier)
        out += (car_b * env).astype(np.float32)

    # Smart consonant articulation bypass ('s', 't', 'c', 'k', 'f' stay razor-crisp!)
    hi_cons = highpass(mono, 3300.0)
    rms_v = float(np.sqrt(np.mean(out * out) + 1e-12))
    rms_m = float(np.sqrt(np.mean(mono * mono) + 1e-12))
    out = out * (rms_m / rms_v)
    out = 0.88 * out + 0.42 * hi_cons

    rms_f = float(np.sqrt(np.mean(out * out) + 1e-12))
    return (out * (rms_m / rms_f)).astype(np.float32)


def process_voice_vocoder(mono: np.ndarray, robot_amt: float, carrier_hz: float = 146.83) -> np.ndarray:
    """Engine A (Sound 6): 24-band robotic vocoder -> warm natural human voice."""
    r = float(np.clip(robot_amt, 0.0, 1.0))
    clean = highpass(mono, 88.0)
    if r < 0.02:
        return clean
    voc = vocode_24band(clean, carrier_hz=carrier_hz)
    # Bandwidth smoothly opens from cold machine [310..3800 Hz] -> lush full voice [88..14500 Hz]
    hp_hz = 88.0 + 230.0 * (r ** 1.4)
    lp_hz = 14500.0 * ((3600.0 / 14500.0) ** (r ** 1.15))
    dry_shaped = lowpass(highpass(clean, hp_hz), lp_hz)
    voc_mix = 0.90 * (r ** 0.85)
    y = (1.0 - voc_mix) * dry_shaped + voc_mix * voc
    rms_c = float(np.sqrt(np.mean(clean * clean) + 1e-12))
    rms_y = float(np.sqrt(np.mean(y * y) + 1e-12))
    return (y * (rms_c / rms_y)).astype(np.float32)


# --- Engine B (Sound 7): Digital Speech-Chip Quantizer + Ring-Mod Thaw ---
def process_voice_chip(mono: np.ndarray, robot_amt: float, ring_hz: float = 58.0) -> np.ndarray:
    """
    Engine B (Sound 7): Retro digital speech-chip thaw:
      - Sample-and-hold decimation: 4.4 kHz (hold=10) -> 44.1 kHz (hold=1)
      - Bit-depth quantization: ~5-bit -> pristine float
      - Metallic ring modulation (58 Hz -> 0 Hz)
      - Narrow machine bandpass [380..2900 Hz] -> full warmth [88..14500 Hz]
    100% crisp speech intelligibility at every step while unmistakably digital->human!
    """
    r = float(np.clip(robot_amt, 0.0, 1.0))
    clean = highpass(mono, 88.0)
    if r < 0.02:
        return clean

    n = len(clean)
    t = np.arange(n, dtype=np.float64) / SR
    # Narrow band before crunch so aliasing sounds musical & vintage-digital
    pre = lowpass(highpass(clean, 360.0), 3200.0)
    hold = max(1, int(round(1 + 9.0 * (r ** 1.25))))
    idx = (np.arange(n) // hold) * hold
    decim = pre[idx]

    bits = 4.8 + (1.0 - r) * 9.0
    levels = float(2.0 ** (bits - 1.0))
    pk = float(np.max(np.abs(decim))) + 1e-9
    quant = (np.round((decim / pk) * levels) / levels * pk).astype(np.float32)

    # Subtle ring-mod metallic sheen early on
    rm = (quant * (0.52 + 0.48 * np.sin(2.0 * math.pi * ring_hz * t))).astype(np.float32)
    chip = lowpass(highpass(0.55 * quant + 0.45 * rm, 320.0), 3800.0)
    # Preserve clean top consonant edge so words pop sharply
    chip = chip + 0.25 * highpass(clean, 3500.0)

    hp_hz = 88.0 + 260.0 * (r ** 1.5)
    lp_hz = 14500.0 * ((3400.0 / 14500.0) ** (r ** 1.2))
    dry_shaped = lowpass(highpass(clean, hp_hz), lp_hz)
    mix_r = 0.88 * (r ** 0.90)
    y = (1.0 - mix_r) * dry_shaped + mix_r * chip

    rms_c = float(np.sqrt(np.mean(clean * clean) + 1e-12))
    rms_y = float(np.sqrt(np.mean(y * y) + 1e-12))
    return (y * (rms_c / rms_y)).astype(np.float32)


# --- Engine C (Sound 8): Metallic Feedback Comb-Filter & Radio Telemetry Thaw ---
def process_voice_comb(mono: np.ndarray, robot_amt: float, comb_hz: float = 146.83) -> np.ndarray:
    """
    Engine C (Sound 8): Hollow metallic android feedback-comb resonator + narrow radio filter:
      - Feedback comb delay D = SR / comb_hz (D3/A2), feedback g: 0.78 -> 0.0
      - Narrow AM/telemetry band [440..2500 Hz] -> intimate close-mic [85..14500 Hz]
    Spooky, ultra-clean metallic android voice that literally warms into intimate human breath!
    """
    r = float(np.clip(robot_amt, 0.0, 1.0))
    clean = highpass(mono, 85.0)
    if r < 0.02:
        return clean

    delay = max(40, int(round(SR / comb_hz)))
    fb = 0.78 * (r ** 0.85)
    a = np.zeros(delay + 1, dtype=np.float64)
    a[0] = 1.0
    a[delay] = -fb
    radio = lowpass(highpass(clean, 430.0), 2600.0)
    comb = signal.lfilter([1.0], a, radio).astype(np.float32)
    comb = highpass(lowpass(comb, 3400.0), 260.0)
    # Tiny gentle metallic harmonic shimmer on second comb octave (2*comb_hz)
    d2 = max(20, delay // 2)
    a2 = np.zeros(d2 + 1, dtype=np.float64)
    a2[0] = 1.0
    a2[d2] = -0.52 * (r ** 0.95)
    comb2 = signal.lfilter([1.0], a2, radio).astype(np.float32)
    robot_sig = 0.62 * comb + 0.38 * comb2 + 0.22 * highpass(clean, 3400.0)

    hp_hz = 85.0 + 300.0 * (r ** 1.45)
    lp_hz = 14500.0 * ((2900.0 / 14500.0) ** (r ** 1.15))
    dry_shaped = lowpass(highpass(clean, hp_hz), lp_hz)
    mix_r = 0.86 * (r ** 0.88)
    y = (1.0 - mix_r) * dry_shaped + mix_r * robot_sig

    rms_c = float(np.sqrt(np.mean(clean * clean) + 1e-12))
    rms_y = float(np.sqrt(np.mean(y * y) + 1e-12))
    return (y * (rms_c / rms_y)).astype(np.float32)


# =============================================================================
# Formant-Preserving Rubberband Vocal Tuning & Time-Stretch
# =============================================================================

def rubberband_vocal(mono: np.ndarray, tempo: float = 1.0, semitones: float = 0.0) -> np.ndarray:
    """
    Studio formant-preserving pitch & tempo adjustment via ffmpeg rubberband.
    Keeps human vocal-tract formants completely natural while tuning pitches onto pure D major!
    """
    if abs(tempo - 1.0) < 1e-3 and abs(semitones) < 0.03:
        return mono
    pitch = 2.0 ** (semitones / 12.0)
    raw = mono.astype(np.float32).tobytes()
    flt = (
        f"rubberband=tempo={tempo:.5f}:pitch={pitch:.5f}"
        f":formant=preserved:pitchq=quality:transients=smooth:smoothing=on"
    )
    cmd = [
        "ffmpeg", "-v", "error",
        "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0",
        "-filter:a", flt,
        "-f", "f32le", "-ar", str(SR), "-ac", "1", "-",
    ]
    res = subprocess.run(cmd, input=raw, capture_output=True, check=True)
    return np.frombuffer(res.stdout, dtype=np.float32).copy()


def harmonic_chord_resonator(
    stereo: np.ndarray,
    chord_freqs: list[float],
    q: float = 30.0,
    lp_hz: float = 2400.0,
) -> np.ndarray:
    """
    Sympathetic acoustic resonator tuned strictly to a pure just-intonation chord
    (excited ONLY by real human voices so repeated 'human' utterances literally bloom
    into a tender, glowing vocal hum!).
    """
    out = np.zeros_like(stereo)
    for ch in range(2):
        acc = np.zeros(stereo.shape[1], dtype=np.float32)
        for f0 in chord_freqs:
            b, a = signal.iirpeak(f0 / (SR * 0.5), q)
            acc += signal.lfilter(b, a, stereo[ch]).astype(np.float32)
        out[ch] = lowpass(highpass(acc / len(chord_freqs), 95.0), lp_hz)
    return out


# =============================================================================
# Gentle Robotic -> Warm Human-Formant Bed (Converges FIRST, Quiet & Cradling!)
# =============================================================================

def synthesize_gentle_converging_bed(
    dur: float,
    t_glide_start: float,
    t_sound_converge: float,
    t_voice_start: float,
    t_settle_fade: float,
    style: str = "vocal_choir",  # 'vocal_choir' | 'velvet_pad' | 'whisper_hum'
    seed: int = 55,
) -> np.ndarray:
    """
    THX-inspired harmonic convergence redesigned from first principles:
      1. Starts as a cold, rigid, narrow-stereo robotic synth cluster (odd harmonics, zero warmth).
      2. Converges FIRST (completing lock at `t_sound_converge`, BEFORE "human" voices begin!),
         parametrically morphing its timbre into a warm, breathing human vocal-formant D-major cradle.
      3. Gently ducks (-2.5 dB) as the "human" harmony enters at `t_voice_start` so it AUGMENTS
         rather than competes — ZERO sudden volume spikes, ZERO screaming!
      4. Settles tenderly with spectral rolloff (highs fade first, warm low D lingers last).
    """
    rng = np.random.default_rng(seed)
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float64) / SR

    d2 = 73.416
    if style == "whisper_hum":
        tiers = [
            (d2 * 0.5, 2, 0.55),   # D1 subtle warmth
            (d2 * 1.0, 3, 1.00),   # D2
            (d2 * 1.5, 2, 0.85),   # A2
            (d2 * 2.0, 3, 0.80),   # D3
            (d2 * 2.5, 2, 0.60),   # F#3 gentle just 3rd
            (d2 * 3.0, 2, 0.45),   # A3
        ]
    elif style == "velvet_pad":
        tiers = [
            (d2 * 0.5, 2, 0.78),   # D1
            (d2 * 1.0, 4, 1.05),   # D2
            (d2 * 1.5, 3, 0.90),   # A2
            (d2 * 2.0, 4, 0.92),   # D3
            (d2 * 2.5, 3, 0.72),   # F#3
            (d2 * 3.0, 3, 0.62),   # A3
            (d2 * 4.0, 2, 0.40),   # D4
        ]
    else:  # vocal_choir
        tiers = [
            (d2 * 0.5, 2, 0.72),   # D1
            (d2 * 1.0, 4, 1.05),   # D2
            (d2 * 1.5, 3, 0.92),   # A2
            (d2 * 2.0, 4, 0.96),   # D3
            (d2 * 2.5, 3, 0.78),   # F#3 warm just major third
            (d2 * 3.0, 3, 0.68),   # A3
            (d2 * 4.0, 2, 0.42),   # D4
        ]

    voices = []
    for f, cnt, w in tiers:
        for k in range(cnt):
            det = (k - (cnt - 1) * 0.5) * 0.0034
            voices.append((f * (1.0 + det), w))

    # Calm, non-screaming amplitude trajectory:
    # Quiet mechanical start -> gentle warm arrival at t_sound_converge -> polite duck when voices enter -> soft fade!
    fade_in = smoothstep(0.0, 0.85, t)
    gentle_arrive = 0.50 + 0.50 * smoothstep(t_glide_start, t_sound_converge, t)
    polite_duck = 1.0 - 0.28 * smoothstep(t_voice_start - 0.25, t_voice_start + 1.8, t)
    decay_lo = 1.0 - smoothstep(t_settle_fade, dur - 0.15, t) ** 1.35
    decay_hi = 1.0 - smoothstep(t_settle_fade - 0.9, dur - 1.1, t) ** 1.15

    # Parametric robotic (0.0) -> warm living human choir/pad (1.0)
    warmth = smoothstep(t_glide_start, t_sound_converge, t)

    stereo = np.zeros((2, n), dtype=np.float64)
    for vi, (f_target, weight) in enumerate(voices):
        f0 = float(rng.uniform(195.0, 355.0))
        # Rigid mechanical flutter early -> smooth organic breathing vibrato once converged!
        mech_drift = 0.032 * np.sin(2.0 * math.pi * rng.uniform(0.35, 0.85) * t + rng.uniform(0, 6.28))
        g = smoothstep(
            t_glide_start + rng.uniform(-0.25, 0.30),
            t_sound_converge + rng.uniform(-0.30, 0.08),
            t,
        ) ** 1.28
        human_vib = 0.0036 * np.sin(2.0 * math.pi * rng.uniform(4.1, 5.1) * t + rng.uniform(0, 6.28)) * g
        freq = np.exp((1.0 - g) * (math.log(f0) + mech_drift) + g * math.log(f_target) + human_vib)
        phase = 2.0 * math.pi * np.cumsum(freq) / SR + rng.uniform(0, 6.28)

        sig = np.zeros(n, dtype=np.float64)
        max_h = 8 if f_target < 150 else 5
        for k in range(1, max_h + 1):
            is_even = (k % 2 == 0)
            a_robot = (0.08 if is_even else 1.0) / (k ** 1.02)
            a_warm = 1.0 / (k ** 1.95)  # Ultra-smooth velvet rolloff!
            amp = (1.0 - warmth) * a_robot + warmth * a_warm
            h_dec = (decay_hi ** (0.45 * (k - 1))) if k > 1 else 1.0
            sig += amp * h_dec * np.sin(k * phase)

        is_low = f_target < 125.0
        env = fade_in * gentle_arrive * polite_duck * (decay_lo if is_low else (0.28 * decay_lo + 0.72 * decay_hi))
        # Narrow mono machine early -> lush wide stereo cradle once converged!
        pan = ((vi % 2) * 2 - 1) * (0.12 if is_low else rng.uniform(0.28, 0.90)) * (0.18 + 0.82 * warmth)
        ang = (pan + 1.0) * 0.25 * math.pi
        v = sig * env * weight
        stereo[0] += v * np.cos(ang)
        stereo[1] += v * np.sin(ang)

    out = (stereo / (len(voices) * 0.55)).astype(np.float32)

    if style == "vocal_choir":
        # Morph cold narrow robotic spectrum into authentic human /u:/ + /o:/ choir formants!
        res = np.zeros_like(out)
        w32 = warmth.astype(np.float32)
        for ch in range(2):
            sub = lowpass(out[ch], 175.0) * 0.88
            cold = highpass(lowpass(out[ch], 2500.0), 210.0) * 0.58
            choir = (
                biquad_bandpass(out[ch], 340.0, 110.0) * 1.05
                + biquad_bandpass(out[ch], 780.0, 170.0) * 0.62
                + biquad_bandpass(out[ch], 2450.0, 320.0) * 0.14
            )
            res[ch] = sub + (1.0 - w32) * cold + w32 * choir
        out = res
    elif style == "velvet_pad":
        for ch in range(2):
            out[ch] = lowpass(out[ch], 1250.0)
    else:  # whisper_hum
        for ch in range(2):
            out[ch] = lowpass(out[ch], 860.0)

    # Carve a generous clarity pocket (1.3-3.2 kHz) so voices float effortlessly on top!
    for ch in range(2):
        out[ch] = peaking_eq(out[ch], 2000.0, -4.5, q=0.75)
    return out


# =============================================================================
# Placement & Mastering Helpers
# =============================================================================

def add_noun_voice(
    bus: np.ndarray,
    send: np.ndarray,
    entry: dict,
    root: Path,
    *,
    t_start: float,
    robot_amt: float,
    engine: str,  # 'vocoder' | 'chip' | 'comb'
    param_hz: float,
    pan: float,
    gain_db: float,
    reverb_send: float = 0.28,
    tempo: float = 0.94,
) -> None:
    """Slice ONLY the concept noun (before 'is'), run chosen robotic->human engine, place cleanly."""
    raw = load_audio_with_atempo(root / entry["file"], tempo=tempo)
    s0 = max(0.0, entry["speech_start"] / tempo - 0.02)
    s1 = max(s0 + 0.25, entry["t_is"] / tempo - 0.015)
    seg = raw[int(round(s0 * SR)):int(round(s1 * SR))]

    if engine == "vocoder":
        seg = process_voice_vocoder(seg, robot_amt=robot_amt, carrier_hz=param_hz)
    elif engine == "chip":
        seg = process_voice_chip(seg, robot_amt=robot_amt, ring_hz=param_hz)
    else:
        seg = process_voice_comb(seg, robot_amt=robot_amt, comb_hz=param_hz)

    seg = peaking_eq(seg, 250.0, -1.8, q=1.1)
    seg = normalize_speech_rms(seg, 0.02, max(0.18, len(seg) / SR - 0.02), target_rms=0.105)
    seg = apply_edge_fades(seg, fade_in_ms=14.0, fade_out_ms=65.0)

    # Stereo width also thaws from narrow mono (robotic) -> full pan (human)!
    eff_pan = pan * (0.22 + 0.78 * (1.0 - robot_amt))
    st = pan_stereo(seg * (10.0 ** (gain_db / 20.0)), eff_pan)
    si = int(round(t_start * SR))
    n = st.shape[1]
    if 0 <= si < bus.shape[1]:
        cl = min(n, bus.shape[1] - si)
        bus[:, si:si + cl] += st[:, :cl]
        send[:, si:si + cl] += st[:, :cl] * reverb_send


def add_human_word(
    bus: np.ndarray,
    send: np.ndarray,
    entry: dict,
    root: Path,
    *,
    t_pos: float,
    align_vowel: bool = False,
    pan: float,
    gain_db: float,
    reverb_send: float = 0.60,
    tempo: float = 0.88,
    semitones: float = 0.0,
    lp_hz: float | None = None,
) -> None:
    """
    Place one standalone "Human." utterance with formant-preserving rubberband tuning/stretch.
    If `align_vowel=True`, `t_pos` aligns the exact 'u' vowel core (for tight synchronized choir!).
    """
    raw = load_audio_with_atempo(root / entry["file"], tempo=1.0)
    s0 = max(0.0, entry["speech_start"] - 0.025)
    s1 = min(len(raw) / SR, entry["speech_end"] + 0.22)
    seg = raw[int(round(s0 * SR)):int(round(s1 * SR))]

    seg = rubberband_vocal(seg, tempo=tempo, semitones=semitones)
    seg = highpass(seg, 85.0)
    seg = peaking_eq(seg, 250.0, -2.2, q=1.1)
    if lp_hz is not None:
        seg = lowpass(seg, lp_hz)
    seg = normalize_speech_rms(seg, 0.02, max(0.18, len(seg) / SR - 0.08), target_rms=0.10)
    seg = apply_edge_fades(seg, fade_in_ms=18.0, fade_out_ms=95.0)

    if align_vowel:
        _, _, v_off = HUMAN_SPEAKER_CAL[entry["slug"]]
        # Account for the 0.025s pre-roll + scaled vowel offset
        t_start = t_pos - (0.025 + v_off) / tempo
    else:
        t_start = t_pos

    st = pan_stereo(seg * (10.0 ** (gain_db / 20.0)), pan)
    si = int(round(t_start * SR))
    n = st.shape[1]
    if si < 0:
        st = st[:, -si:]
        n = st.shape[1]
        si = 0
    if 0 <= si < bus.shape[1]:
        cl = min(n, bus.shape[1] - si)
        bus[:, si:si + cl] += st[:, :cl]
        send[:, si:si + cl] += st[:, :cl] * reverb_send


def gentle_master(stereo: np.ndarray, target_peak_db: float = -2.2) -> np.ndarray:
    """
    Smooth, calm audiophile mastering with slow 400ms downward RMS leveling so stacking
    voices NEVER spikes or screams, preserving a tender downward settle to silence.
    """
    mono_sq = 0.5 * (stereo[0] ** 2 + stereo[1] ** 2)
    win = int(SR * 0.40)
    rms_env = np.sqrt(np.convolve(mono_sq, np.ones(win, dtype=np.float32) / win, mode="same") + 1e-8)

    active = rms_env[rms_env > 0.006]
    thresh = float(np.percentile(active, 68)) * 1.10 if len(active) else 0.1
    gain = np.where(rms_env > thresh, (thresh / (rms_env + 1e-9)) ** 0.65, 1.0).astype(np.float32)
    sm = int(SR * 0.14)
    gain = np.convolve(gain, np.ones(sm, dtype=np.float32) / sm, mode="same")
    leveled = stereo * gain[None, :]

    pk = float(np.max(np.abs(leveled))) + 1e-12
    x = leveled / max(pk, 0.80) * 0.86
    y = np.tanh(x * 1.10) / math.tanh(1.10)
    ceil = 10.0 ** (target_peak_db / 20.0)
    y = y * (ceil / (float(np.max(np.abs(y))) + 1e-12))

    # Clean final 0.55s fade to absolute silence
    fo = int(SR * 0.55)
    y[:, -fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[None, :]
    return y.astype(np.float32)


# =============================================================================
# Sound 6, Sound 7, Sound 8 Builders — Three Radically Distinct Explorations
# =============================================================================

def build_sound_6(nouns: list[dict], humans: list[dict], root: Path, ir: np.ndarray) -> np.ndarray:
    """
    06: Vocoder-to-Flesh · Pitch-Tuned Overlapping Choral Canon of "Human" (12.4s)
      - 0.20s -> 5.45s: 11 unhurried pure nouns thawing parametrically through our crisp
        24-band channel vocoder + consonant bypass (robot_amt 1.0 -> 0.0).
      - 1.60s -> 5.10s: Robotic pulse cluster converges FIRST into a quiet, warm human
        vocal-formant ("ooo") D-major cradle chord, followed by a calm 0.70s breath.
      - 5.85s -> 12.4s: Pitch-tuned overlapping canon of "human" (each voice subtly tuned
        with formant-preserved rubberband by <=1.36 st onto exact D-major notes: F#3, D3, A2, A3),
        progressively slowing (tempo 0.90 -> 0.58) and quieting (-0.5 -> -8.2 dB) into a serene
        cathedral choral settle!
    """
    by_n = {e["slug"]: e for e in nouns}
    by_h = {e["slug"]: e for e in humans}
    dur = 12.4
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float32) / SR

    bed = synthesize_gentle_converging_bed(
        dur=dur,
        t_glide_start=1.60,
        t_sound_converge=5.10,
        t_voice_start=5.85,
        t_settle_fade=9.80,
        style="vocal_choir",
        seed=61,
    )

    v_dry = np.zeros((2, n), dtype=np.float32)
    v_send = np.zeros((2, n), dtype=np.float32)

    # 11 spacious, unhurried nouns (~0.50s spacing, 100% intelligible even at robot=1.0!)
    noun_plan = [
        # (slug, t_start, robot_amt, carrier_hz, pan, gain_db)
        ("01_sarah_curiosity",    0.20, 1.00, 146.83, -0.30, +0.4),
        ("02_charlie_agency",     0.85, 0.92, 110.00, +0.34, +0.0),
        ("04_george_imagination", 1.38, 0.80, 146.83, -0.40, -0.4),
        ("10_alice_craft",        2.02, 0.68, 146.83, +0.42, -0.8),
        ("11_emmaline_wonder",    2.50, 0.54, 183.54, -0.46, -1.0),
        ("08_lucky_discovery",    2.94, 0.42, 146.83, +0.46, -1.2),
        ("09_ryan_wisdom",        3.40, 0.30, 110.00, -0.44, -1.3),
        ("12_jane_presence",      3.82, 0.18, 146.83, +0.40, -1.3),
        ("13_ren_listening",      4.22, 0.08, 110.00, -0.34, -1.2),
        ("06_amy_connection",     4.65, 0.02, 146.83, +0.26, -1.1),
        ("03_lily_empathy",       5.02, 0.00, 146.83, -0.16, -1.0),
    ]
    for slug, ts, rob, chz, pan, gdb in noun_plan:
        add_noun_voice(
            v_dry, v_send, by_n[slug], root,
            t_start=ts, robot_amt=rob, engine="vocoder", param_hz=chz,
            pan=pan, gain_db=gdb, reverb_send=0.18 + (1.0 - rob) * 0.30,
            tempo=0.94,
        )

    # Overlapping pitch-tuned D-major choral canon of "human":
    # Notice gains step gently DOWNWARD and tempo slows as voices weave into harmony!
    canon = [
        # (slug, t_pos, pan, gain_db, tempo, extra_st, lp_hz)
        ("h01_sarah",    5.85,  0.00, -0.6, 0.90, 0.0,  None),    # Solo F#3 anchor (pure!)
        ("h02_lily",     6.52, -0.34, -1.8, 0.86, 0.0,  9800.0),  # D3 answers gently
        ("h06_ren",      7.08, +0.36, -2.5, 0.84, 0.0,  9000.0),  # A2 warm foundation
        ("h05_amy",      7.56, -0.54, -3.2, 0.80, 0.0,  8400.0),  # A3 upper glow
        ("h03_brian",    8.00, +0.54, -3.8, 0.76, 0.0,  7600.0),  # D3 baritone cushion
        ("h08_jane",     8.40, -0.68, -5.2, 0.72, 0.0,  6600.0),  # F#3 wide left
        ("h04_george",   8.76, +0.68, -6.0, 0.70, 0.0,  6000.0),  # A2 wide right
        ("h10_river",    9.10, -0.40, -6.8, 0.66, 0.0,  5200.0),  # F#3 gentle shimmer
        ("h07_emmaline", 9.42, +0.42, -7.6, 0.62, 0.0,  4600.0),  # A3 soft halo
        ("h02_lily",     9.72, -0.18, -8.6, 0.58, 0.0,  3800.0),  # D3 hushed exhale
        ("h01_sarah",    9.98, +0.18, -9.4, 0.56, 0.0,  3400.0),  # F#3 final whisper settle
    ]
    for slug, ts, pan, gdb, tmpo, extra, lp in canon:
        _, cal_st, _ = HUMAN_SPEAKER_CAL[slug]
        add_human_word(
            v_dry, v_send, by_h[slug], root,
            t_pos=ts, align_vowel=False, pan=pan, gain_db=gdb,
            reverb_send=0.66, tempo=tmpo, semitones=cal_st + extra, lp_hz=lp,
        )

    # Sympathetic D-major vocal shimmer excited strictly by the "human" canon!
    h_gate = smoothstep(5.6, 6.6, t)[None, :]
    symp = harmonic_chord_resonator(
        v_dry * h_gate, [110.0, 146.83, 185.0, 220.0, 293.66, 370.0], q=32.0, lp_hz=2300.0
    )

    wet = convolve_stereo(v_send + bed * 0.60 + symp * 1.10, ir)
    mix = v_dry * 0.92 + bed * 0.30 + symp * 0.58 + wet * 0.50
    return gentle_master(mix, target_peak_db=-2.2)


def build_sound_7(nouns: list[dict], humans: list[dict], root: Path, ir: np.ndarray) -> np.ndarray:
    """
    07: Speech-Chip Thaw · 5-Breath Synchronized Choral Mantra of "Human" (12.8s)
      - 0.20s -> 5.65s: 11 spacious nouns thawing parametrically from retro digital speech-chip
        (4.4 kHz sample-hold + 5-bit quantization + ring-mod) -> warm full-range human voice.
      - 1.50s -> 5.30s: Velvet D-major harmonic bed converges FIRST and settles calmly, followed
        by an 0.80s warm breathing space.
      - 6.10s -> 12.8s: 5 synchronized breathing cycles of "human" (1 -> 2 -> 4 -> 7 -> 8 voices
        vowel-aligned like a real SATB choir on exact D-major pitches!), slowing down like a
        calming heartbeat and getting SOFTER and WARMER each breath until it exhales to silence!
    """
    by_n = {e["slug"]: e for e in nouns}
    by_h = {e["slug"]: e for e in humans}
    dur = 13.5
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float32) / SR

    bed = synthesize_gentle_converging_bed(
        dur=dur,
        t_glide_start=1.50,
        t_sound_converge=5.30,
        t_voice_start=6.10,
        t_settle_fade=10.60,
        style="velvet_pad",
        seed=73,
    )

    v_dry = np.zeros((2, n), dtype=np.float32)
    v_send = np.zeros((2, n), dtype=np.float32)

    noun_plan = [
        ("01_sarah_curiosity",     0.20, 1.00, 62.0, -0.34, -1.8),
        ("07_river_creativity",    0.86, 0.90, 56.0, +0.38, -1.8),
        ("05_bill_mastery",        1.42, 0.78, 48.0, -0.42, -1.7),
        ("02_charlie_agency",      1.94, 0.66, 40.0, +0.46, -1.6),
        ("04_george_imagination",  2.46, 0.52, 32.0, -0.48, -1.6),
        ("10_alice_craft",         3.10, 0.38, 22.0, +0.44, -1.5),
        ("14_brian_courage",       3.56, 0.26, 14.0, -0.40, -1.5),
        ("11_emmaline_wonder",     3.98, 0.16,  8.0, +0.36, -1.4),
        ("13_ren_listening",       4.40, 0.08,  0.0, -0.30, -1.3),
        ("06_amy_connection",      4.86, 0.02,  0.0, +0.24, -1.2),
        ("03_lily_empathy",        5.26, 0.00,  0.0, -0.14, -1.0),
    ]
    for slug, ts, rob, rhz, pan, gdb in noun_plan:
        add_noun_voice(
            v_dry, v_send, by_n[slug], root,
            t_start=ts, robot_amt=rob, engine="chip", param_hz=rhz,
            pan=pan, gain_db=gdb, reverb_send=0.16 + (1.0 - rob) * 0.32,
            tempo=0.95,
        )

    # 5 Synchronized Breathing Cycles of Harmonized "Human" (vowel-aligned!)
    # Per-voice gains decrease faster than 1/sqrt(N) so each richer choir breath is ALSO softer!
    breaths = [
        # Breath 1 (6.20s): 1 voice — intimate solo D3
        (6.20, 0.92, None, [
            ("h02_lily",    0.000,  0.00, -0.8, 0.0),
        ]),
        # Breath 2 (7.30s): 2 voices — warm gentle D3 + F#3 dyad
        (7.30, 0.88, 9500.0, [
            ("h02_lily",   -0.012, -0.24, -3.8, 0.0),
            ("h01_sarah",  +0.016, +0.24, -3.8, 0.0),
        ]),
        # Breath 3 (8.48s): 4 voices — lush SATB D-major chord (A2, D3, F#3, A3)
        (8.48, 0.80, 7800.0, [
            ("h06_ren",    -0.022, -0.52, -7.2, 0.0),
            ("h02_lily",   -0.006, -0.18, -6.5, 0.0),
            ("h01_sarah",  +0.010, +0.18, -6.5, 0.0),
            ("h05_amy",    +0.026, +0.52, -7.2, 0.0),
        ]),
        # Breath 4 (9.74s): 7 voices — wide, tender full-choir D-major harmony (softer!)
        (9.74, 0.68, 5800.0, [
            ("h06_ren",    -0.032, -0.68, -10.8, 0.0),
            ("h04_george", +0.028, +0.68, -10.8, 0.0),
            ("h03_brian",  -0.018, -0.34, -10.0, 0.0),
            ("h02_lily",   +0.000,  0.00,  -9.6, 0.0),
            ("h01_sarah",  +0.014, +0.30, -10.0, 0.0),
            ("h08_jane",   -0.024, -0.82, -11.4, 0.0),
            ("h05_amy",    +0.034, +0.82, -11.4, 0.0),
        ]),
        # Breath 5 (11.02s): 8 voices — feather-soft choral exhale settling into stillness!
        (11.02, 0.56, 3900.0, [
            ("h06_ren",    -0.040, -0.76, -13.6, 0.0),
            ("h04_george", +0.036, +0.76, -13.6, 0.0),
            ("h03_brian",  -0.022, -0.42, -13.0, 0.0),
            ("h02_lily",   -0.004, -0.12, -12.6, 0.0),
            ("h01_sarah",  +0.010, +0.14, -12.6, 0.0),
            ("h10_river",  -0.030, -0.58, -13.8, 0.0),
            ("h05_amy",    +0.024, +0.54, -13.4, 0.0),
            ("h07_emmaline", +0.044, +0.88, -14.5, +5.0),  # Delicate whisper D4 upper halo!
        ]),
    ]
    for t_center, tmpo, lp, members in breaths:
        for slug, micro_dt, pan, gdb, extra_st in members:
            _, cal_st, _ = HUMAN_SPEAKER_CAL[slug]
            add_human_word(
                v_dry, v_send, by_h[slug], root,
                t_pos=t_center + micro_dt, align_vowel=True,
                pan=pan, gain_db=gdb, reverb_send=0.70,
                tempo=tmpo, semitones=cal_st + extra_st, lp_hz=lp,
            )

    h_gate = smoothstep(5.8, 6.8, t)[None, :]
    symp = harmonic_chord_resonator(
        v_dry * h_gate, [110.0, 146.83, 185.0, 220.0, 293.66, 370.0], q=34.0, lp_hz=2200.0
    )

    wet = convolve_stereo(v_send + bed * 0.58 + symp * 1.15, ir)
    mix = v_dry * 0.94 + bed * 0.28 + symp * 0.55 + wet * 0.52
    return gentle_master(mix, target_peak_db=-2.2)


def build_sound_8(nouns: list[dict], humans: list[dict], root: Path, ir: np.ndarray) -> np.ndarray:
    """
    08: Minimalist Comb-Android → Pure Unshifted Hushed "Human" Tapestry (13.0s)
      - Most poetic, spacious, and organically untouched of all 8 explorations!
      - 0.25s -> 5.85s: 9 contemplative nouns with generous breathing space, morphing through
        a hollow metallic feedback-comb android resonator + narrow radio band -> warm close-mic voice.
      - 1.90s -> 5.55s: Whisper-quiet austere sine cluster converges FIRST into a barely-there
        warm low D-major hum (-24 dBFS cradle — pure space, zero competition).
      - 6.35s -> 13.0s: 100% UNSHIFTED natural human voices softly repeating "human" across wide
        stereo while a high-Q sympathetic D-major resonator catches ONLY their natural vocal
        harmonics and sustains them as a tender, hushed human hum fading gently into silence!
    """
    by_n = {e["slug"]: e for e in nouns}
    by_h = {e["slug"]: e for e in humans}
    dur = 13.0
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float32) / SR

    bed = synthesize_gentle_converging_bed(
        dur=dur,
        t_glide_start=1.90,
        t_sound_converge=5.55,
        t_voice_start=6.35,
        t_settle_fade=10.40,
        style="whisper_hum",
        seed=88,
    )

    v_dry = np.zeros((2, n), dtype=np.float32)
    v_send = np.zeros((2, n), dtype=np.float32)

    # 9 spacious, contemplative nouns (~0.66s breathing room each!)
    noun_plan = [
        ("01_sarah_curiosity",    0.25, 1.00, 146.83, -0.24, -1.8),
        ("10_alice_craft",        1.02, 0.88, 146.83, +0.28, -1.8),
        ("02_charlie_agency",     1.66, 0.74, 110.00, -0.34, -1.8),
        ("04_george_imagination", 2.30, 0.58, 146.83, +0.36, -1.7),
        ("09_ryan_wisdom",        3.08, 0.42, 110.00, -0.36, -1.6),
        ("13_ren_listening",      3.66, 0.26, 110.00, +0.32, -1.5),
        ("12_jane_presence",      4.24, 0.12, 146.83, -0.26, -1.4),
        ("06_amy_connection",     4.86, 0.03, 146.83, +0.20, -1.2),
        ("03_lily_empathy",       5.40, 0.00, 146.83, -0.14, -1.0),
    ]
    for slug, ts, rob, chz, pan, gdb in noun_plan:
        add_noun_voice(
            v_dry, v_send, by_n[slug], root,
            t_start=ts, robot_amt=rob, engine="comb", param_hz=chz,
            pan=pan, gain_db=gdb, reverb_send=0.14 + (1.0 - rob) * 0.34,
            tempo=0.92,
        )

    # Pure UNSHIFTED (semitones=0.0!) repeating "human" tapestry — stepping calmly softer & warmer!
    tapestry = [
        ("h02_lily",     6.38,  0.00, -0.8, 0.88, None),
        ("h03_brian",    7.04, -0.28, -2.2, 0.86, 9500.0),
        ("h01_sarah",    7.60, +0.30, -3.0, 0.86, 8800.0),
        ("h06_ren",      8.10, -0.50, -4.0, 0.84, 8000.0),
        ("h05_amy",      8.54, +0.52, -4.8, 0.84, 7400.0),
        ("h04_george",   8.92, -0.68, -5.6, 0.82, 6600.0),
        ("h07_emmaline", 9.26, +0.68, -6.2, 0.80, 6000.0),
        ("h08_jane",     9.56, -0.42, -6.8, 0.78, 5200.0),
        ("h10_river",    9.84, +0.42, -7.4, 0.76, 4600.0),
        ("h09_ryan",    10.10, -0.20, -8.2, 0.74, 4000.0),
        ("h02_lily",    10.36, +0.16, -9.0, 0.70, 3500.0),
    ]
    for slug, ts, pan, gdb, tmpo, lp in tapestry:
        add_human_word(
            v_dry, v_send, by_h[slug], root,
            t_pos=ts, align_vowel=False, pan=pan, gain_db=gdb,
            reverb_send=0.74, tempo=tmpo, semitones=0.0, lp_hz=lp,
        )

    # High-Q sympathetic D-major vocal hum excited EXCLUSIVELY by the natural spoken voices!
    h_gate = smoothstep(6.1, 7.2, t)[None, :]
    symp = harmonic_chord_resonator(
        v_dry * h_gate, [110.0, 146.83, 185.0, 220.0, 293.66], q=42.0, lp_hz=1900.0
    )

    wet = convolve_stereo(v_send + bed * 0.50 + symp * 1.35, ir)
    mix = v_dry * 0.94 + bed * 0.16 + symp * 0.72 + wet * 0.56
    return gentle_master(mix, target_peak_db=-2.2)


# =============================================================================
# HTML Player Builder (01..08 Unified Navigation)
# =============================================================================

HTML_TEMPLATE_8 = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Human Touch — Sound __NUM__ · __TITLE__</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    html, body {
      width: 100%;
      height: 100%;
      overflow: hidden;
      background: #1A6DFF;
      color: #FFFFFF;
      font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
      -webkit-font-smoothing: antialiased;
      user-select: none;
    }

    .stage {
      position: fixed;
      inset: 0;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      padding: 28px 34px;
    }

    header {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 20px;
    }

    .title-block h1 {
      font-size: 13px;
      font-weight: 700;
      letter-spacing: 0.24em;
      text-transform: uppercase;
    }

    .title-block .sub {
      margin-top: 6px;
      font-size: 11px;
      letter-spacing: 0.1em;
      opacity: 0.82;
      text-transform: uppercase;
    }

    .badge {
      font-size: 10.5px;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      border: 1px solid rgba(255, 255, 255, 0.55);
      padding: 5px 10px;
      white-space: nowrap;
    }

    main {
      flex: 1;
      display: flex;
      flex-direction: column;
      justify-content: center;
      align-items: center;
      gap: 24px;
      max-width: 980px;
      width: 100%;
      margin: 0 auto;
    }

    .viz-wrap {
      position: relative;
      width: 100%;
      height: 240px;
      border-top: 1px solid rgba(255, 255, 255, 0.35);
      border-bottom: 1px solid rgba(255, 255, 255, 0.35);
      cursor: pointer;
    }

    canvas { display: block; width: 100%; height: 100%; }

    .timeline-row {
      width: 100%;
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 11px;
      letter-spacing: 0.11em;
      opacity: 0.85;
    }

    .desc {
      max-width: 740px;
      text-align: center;
      font-size: 12px;
      line-height: 1.65;
      letter-spacing: 0.03em;
      opacity: 0.92;
    }

    .actions { display: flex; align-items: center; gap: 10px; }

    button {
      appearance: none;
      border: 1px solid #FFFFFF;
      background: #1A6DFF;
      color: #FFFFFF;
      font-family: inherit;
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.16em;
      text-transform: uppercase;
      padding: 10px 22px;
      border-radius: 0;
      cursor: pointer;
      transition: background 0.15s ease, color 0.15s ease;
    }

    button:hover, button.active { background: #FFFFFF; color: #1A6DFF; }

    footer {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
      font-size: 11px;
      letter-spacing: 0.12em;
    }

    nav { display: flex; gap: 6px; flex-wrap: wrap; }

    nav a {
      color: #FFFFFF;
      text-decoration: none;
      padding: 5px 9px;
      border: 1px solid rgba(255, 255, 255, 0.35);
      opacity: 0.65;
      transition: all 0.15s ease;
    }

    nav a:hover { opacity: 1; border-color: #FFFFFF; }

    nav a.current {
      opacity: 1;
      background: #FFFFFF;
      color: #1A6DFF;
      border-color: #FFFFFF;
      font-weight: 700;
    }

    .meta-right { opacity: 0.72; font-size: 10.5px; text-transform: uppercase; }
  </style>
</head>
<body>
  <div class="stage">
    <header>
      <div class="title-block">
        <h1>HUMAN TOUCH · SOUND __NUM__</h1>
        <div class="sub">__TITLE__</div>
      </div>
      <div class="badge">__TAG__</div>
    </header>

    <main>
      <div id="viz-wrap" class="viz-wrap" title="Click anywhere to seek / play">
        <canvas id="viz"></canvas>
      </div>
      <div class="timeline-row">
        <span id="time-cur">0.00s</span>
        <span>__TIMELINE_HINT__</span>
        <span id="time-dur">__DUR__s</span>
      </div>
      <p class="desc">__DESC__</p>
      <div class="actions">
        <button id="btn-play">PLAY [SPACE]</button>
        <button id="btn-loop">LOOP: OFF</button>
      </div>
    </main>

    <footer>
      <nav aria-label="Sound explorations">
        __NAV_LINKS__
      </nav>
      <div class="meta-right">SPACE PLAY/PAUSE · R REPLAY · 1–8 SWITCH</div>
    </footer>
  </div>

  <audio id="player" preload="auto" src="__AUDIO_URI__"></audio>

  <script>
    const PEAKS = __PEAKS_JSON__;
    const MARKERS = __MARKERS_JSON__;
    const DUR = __DUR__;
    const audio = document.getElementById('player');
    const canvas = document.getElementById('viz');
    const ctx = canvas.getContext('2d');
    const vizWrap = document.getElementById('viz-wrap');
    const btnPlay = document.getElementById('btn-play');
    const btnLoop = document.getElementById('btn-loop');
    const timeCurEl = document.getElementById('time-cur');

    let audioCtx = null;
    let analyser = null;
    let freqData = null;

    function ensureAnalyser() {
      if (audioCtx) {
        if (audioCtx.state === 'suspended') audioCtx.resume();
        return;
      }
      const AC = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AC();
      const src = audioCtx.createMediaElementSource(audio);
      analyser = audioCtx.createAnalyser();
      analyser.fftSize = 256;
      analyser.smoothingTimeConstant = 0.78;
      src.connect(analyser);
      analyser.connect(audioCtx.destination);
      freqData = new Uint8Array(analyser.frequencyBinCount);
    }

    function togglePlay() {
      ensureAnalyser();
      if (audio.paused) {
        if (audio.currentTime >= (audio.duration || DUR) - 0.05) audio.currentTime = 0;
        audio.play();
      } else {
        audio.pause();
      }
    }

    function replay() {
      ensureAnalyser();
      audio.currentTime = 0;
      audio.play();
    }

    btnPlay.addEventListener('click', togglePlay);
    btnLoop.addEventListener('click', () => {
      audio.loop = !audio.loop;
      btnLoop.textContent = audio.loop ? 'LOOP: ON' : 'LOOP: OFF';
      btnLoop.classList.toggle('active', audio.loop);
    });

    vizWrap.addEventListener('click', (e) => {
      ensureAnalyser();
      const rect = vizWrap.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      audio.currentTime = frac * (audio.duration || DUR);
      audio.play();
    });

    audio.addEventListener('play', () => { btnPlay.textContent = 'PAUSE [SPACE]'; btnPlay.classList.add('active'); });
    audio.addEventListener('pause', () => { btnPlay.textContent = 'PLAY [SPACE]'; btnPlay.classList.remove('active'); });
    audio.addEventListener('ended', () => { btnPlay.textContent = 'REPLAY [SPACE]'; btnPlay.classList.remove('active'); });

    window.addEventListener('keydown', (e) => {
      if (e.code === 'Space') { e.preventDefault(); togglePlay(); }
      else if (e.key === 'r' || e.key === 'R') { e.preventDefault(); replay(); }
      else if (['1', '2', '3', '4', '5', '6', '7', '8'].includes(e.key)) {
        window.location.href = `sound_${e.key}.html`;
      }
    });

    function resize() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const r = vizWrap.getBoundingClientRect();
      canvas.width = Math.max(1, Math.round(r.width * dpr));
      canvas.height = Math.max(1, Math.round(r.height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    resize();
    window.addEventListener('resize', resize);

    function draw() {
      requestAnimationFrame(draw);
      const w = vizWrap.clientWidth;
      const h = vizWrap.clientHeight;
      const dur = audio.duration || DUR;
      const cur = audio.currentTime || 0;
      const prog = Math.max(0, Math.min(1, cur / dur));

      timeCurEl.textContent = `${cur.toFixed(2)}s`;
      ctx.clearRect(0, 0, w, h);

      for (const [sec, label] of MARKERS) {
        if (sec < dur) {
          const x = Math.round((sec / dur) * w) + 0.5;
          ctx.strokeStyle = 'rgba(255,255,255,0.28)';
          ctx.lineWidth = 1;
          ctx.setLineDash([3, 4]);
          ctx.beginPath();
          ctx.moveTo(x, 0);
          ctx.lineTo(x, h);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = 'rgba(255,255,255,0.68)';
          ctx.font = '10px ui-monospace, monospace';
          ctx.fillText(label, x + 5, 14);
        }
      }

      const nBars = PEAKS.length;
      const step = w / nBars;
      const barW = Math.max(2, Math.floor(step * 0.65));
      const midY = h * 0.52;

      if (analyser && !audio.paused) analyser.getByteFrequencyData(freqData);

      for (let i = 0; i < nBars; i++) {
        const frac = i / nBars;
        const amp = PEAKS[i];
        const barH = Math.max(2, amp * (h * 0.78));
        const x = Math.floor(i * step);
        ctx.fillStyle = frac <= prog ? '#FFFFFF' : 'rgba(255,255,255,0.34)';
        ctx.fillRect(x, Math.round(midY - barH / 2), barW, Math.round(barH));
      }

      if (analyser && !audio.paused && freqData) {
        const bins = 48;
        const bw = w / bins;
        ctx.fillStyle = 'rgba(255,255,255,0.22)';
        for (let b = 0; b < bins; b++) {
          const v = freqData[b] / 255;
          const bh = Math.round(v * 26);
          ctx.fillRect(Math.floor(b * bw), h - bh, Math.max(2, Math.floor(bw - 2)), bh);
        }
      }

      ctx.fillStyle = '#FFFFFF';
      ctx.fillRect(Math.round(prog * w), 0, 2, h);
    }

    requestAnimationFrame(draw);
  </script>
</body>
</html>
"""


def nav_html_for(num: int) -> str:
    links = []
    for k in range(1, 9):
        cls = ' class="current"' if k == num else ""
        links.append(f'<a href="sound_{k}.html"{cls}>0{k}</a>')
    return "\n        ".join(links)


def patch_nav_in_existing_players(root: Path) -> None:
    """Update sound_1..5.html bottom navigation & keyboard shortcut to include 06, 07, 08."""
    for k in range(1, 6):
        p = root / f"sound_{k}.html"
        if not p.exists():
            continue
        html = p.read_text(encoding="utf-8")
        html = re.sub(
            r'(<nav aria-label="Sound explorations">\s*)(.*?)(\s*</nav>)',
            lambda m: m.group(1) + nav_html_for(k) + m.group(3),
            html,
            flags=re.S,
        )
        html = html.replace("1–5 SWITCH", "1–8 SWITCH")
        html = html.replace("['1', '2', '3', '4', '5']", "['1', '2', '3', '4', '5', '6', '7', '8']")
        p.write_text(html, encoding="utf-8")


def print_rms_profile(stereo: np.ndarray, label: str) -> None:
    """Verify smooth, non-screaming loudness trajectory across 1-second buckets."""
    dur = int(stereo.shape[1] / SR)
    vals = []
    for s in range(dur):
        seg = stereo[:, s * SR:(s + 1) * SR]
        r = 20.0 * math.log10(float(np.sqrt(np.mean(seg * seg) + 1e-12)))
        vals.append(f"{s}s:{r:5.1f}")
    print(f"  {label} 1s RMS (dBFS): " + " | ".join(vals))


def main():
    root = Path("/home/stack/repos/temp/fingerprint-qr")
    nouns = json.loads((root / "audio" / "raw" / "manifest.json").read_text(encoding="utf-8"))
    humans = json.loads((root / "audio" / "raw" / "human_only" / "manifest.json").read_text(encoding="utf-8"))
    exp_dir = root / "audio" / "explorations"
    exp_dir.mkdir(parents=True, exist_ok=True)

    ir = make_cathedral_ir(rt60=2.6, seed=29)

    specs = [
        (
            6,
            "Vocoder-to-Flesh · Pitch-Tuned “Human” Choral Canon",
            "24-BAND VOCODER → HUMAN · TUNED CHORAL CANON",
            "0–5.4s VOCODED→HUMAN NOUNS · 5.1s SOUND LOCKS · 5.8–11.8s TUNED “HUMAN” CANON",
            [[5.10, "5.1s SOUND CONVERGES"], [5.85, "5.85s VOICE CANON"], [9.40, "9.4s GENTLE SETTLE"]],
            "11 unhurried concept nouns thaw parametrically from a crisp 24-band robotic channel vocoder into intimate natural speech. The background sound converges FIRST (5.1s) from a cold pulse cluster into a quiet vocal-formant D-major cradle, then diverse voices tuned subtly to exact D-major intervals repeat “human” in a slowing, quieting cathedral canon.",
            lambda: build_sound_6(nouns, humans, root, ir),
        ),
        (
            7,
            "Speech-Chip Thaw · 5-Breath Choral Mantra of “Human”",
            "BIT-THAW → HUMAN · 5-BREATH SATB CHORAL MANTRA",
            "0–5.6s DIGITAL→HUMAN NOUNS · 5.3s VELVET BED · 6.2–12.4s 1→2→4→7→8 “HUMAN” BREATHS",
            [[5.30, "5.3s SOUND CONVERGES"], [6.20, "6.2s BREATH 1 (SOLO)"], [8.48, "8.5s 4-PART CHORD"], [11.02, "11.0s EXHALE"]],
            "11 spacious nouns thaw parametrically from a vintage 4.4 kHz / 5-bit speech-chip with subtle ring-modulation into warm stereo human speech while a velvet D-major pad settles FIRST at 5.3s. Then 5 vowel-aligned breathing cycles of “human” grow from 1 → 2 → 4 → 7 → 8 harmonized SATB voices—slowing and softening with every breath into stillness.",
            lambda: build_sound_7(nouns, humans, root, ir),
        ),
        (
            8,
            "Comb-Android → Pure Unshifted “Human” Tapestry & Hum",
            "MINIMALIST · UNSHIFTED VOICES + SYMPATHETIC HUM",
            "0–5.8s COMB-ANDROID→INTIMATE NOUNS · 5.55s HUM LOCKS · 6.4–12.6s HUSHED TAPESTRY",
            [[5.55, "5.55s HUM SETTLES"], [6.38, "6.4s PURE “HUMAN”"], [9.60, "9.6s SYMPATHETIC SETTLE"]],
            "The most restrained and untouched exploration: 9 spacious nouns shed a hollow metallic feedback-comb android resonance over an austere tone that settles FIRST (5.55s) into a whisper-quiet D-major hum. Then 100% unshifted natural voices gently repeat “human” across wide stereo while their own vocal harmonics excite a serene, glowing sympathetic hum.",
            lambda: build_sound_8(nouns, humans, root, ir),
        ),
    ]

    for num, title, tag, hint, markers, desc, builder in specs:
        stereo = builder()
        wav_p = exp_dir / f"sound_{num}.wav"
        mp3_p = exp_dir / f"sound_{num}.mp3"
        export_wav_and_mp3(stereo, wav_p, mp3_p)

        dur = round(stereo.shape[1] / SR, 2)
        peaks = compute_waveform_peaks(stereo, n_bars=148)
        audio_uri = f"data:audio/mpeg;base64,{base64.b64encode(mp3_p.read_bytes()).decode('ascii')}"
        html = (
            HTML_TEMPLATE_8
            .replace("__NUM__", f"0{num}")
            .replace("__TITLE__", title)
            .replace("__TAG__", tag)
            .replace("__TIMELINE_HINT__", hint)
            .replace("__DESC__", desc)
            .replace("__DUR__", f"{dur:.2f}")
            .replace("__PEAKS_JSON__", json.dumps(peaks, separators=(",", ":")))
            .replace("__MARKERS_JSON__", json.dumps(markers, separators=(",", ":")))
            .replace("__AUDIO_URI__", audio_uri)
            .replace("__NAV_LINKS__", nav_html_for(num))
        )
        out_html = root / f"sound_{num}.html"
        out_html.write_text(html, encoding="utf-8")
        print(f"sound_{num}.html ({out_html.stat().st_size/1024:5.1f} KB) | dur={dur:5.2f}s | {title}")
        print_rms_profile(stereo, f"sound_{num}")

    patch_nav_in_existing_players(root)
    print("Updated 01..08 navigation across sound_1..8.html")


if __name__ == "__main__":
    main()
