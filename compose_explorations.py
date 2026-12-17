"""
First-Principles Sound Design Explorations for "Human Touch" (inspired by the
acoustic architecture of Andy Moorer's 1983 THX Deep Note).

Generates 5 distinct standalone soundscapes (WAV + MP3 in `audio/explorations/`)
and packages each into a minimalist, self-contained HTML listening room
(`sound_1.html` through `sound_5.html`) matching the #1A6DFF / #FFFFFF aesthetic:

  sound_1.html — 01 / Digital-to-Human Deep Note (No Voice: 32-osc 1-bit pulse -> warm 5-octave chord)
  sound_2.html — 02 / Vocal-Tract Formant Choir (No Recorded Voice: 24-voice Klatt vowel-formant swarm -> cathedral chord)
  sound_3.html — 03 / 16 Voices + Deep Note Convergence (All 16 voices lock at 4.0s, caught by a 3s held harmonic bloom)
  sound_4.html — 04 / Pure Voice-Only Deep Note (Zero Synths: subject cluster -> spectral-frozen vocal choir -> unhurried unison)
  sound_5.html — 05 / Crowd to Intimate Solo (15-voice accelerating swarm -> dramatic drop -> unhurried solo revelation over sub-chord)
"""

from __future__ import annotations

import base64
import json
import math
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
    soft_limit_and_normalize,
)


def make_cathedral_ir(rt60: float = 2.4, seed: int = 19) -> np.ndarray:
    """
    First-principles frequency-dependent concert-hall impulse response:
    bright harmonics decay faster than warm low fundamentals (just like THX Deep Note!).
    """
    rng = np.random.default_rng(seed)
    n = int(SR * (rt60 + 0.5))
    t = np.arange(n, dtype=np.float32) / SR
    ir = np.zeros((2, n), dtype=np.float32)

    onset = np.clip((t - 0.018) / 0.032, 0.0, 1.0)
    decay_low = np.exp(-6.9077 * t / rt60)
    decay_mid = np.exp(-6.9077 * t / (rt60 * 0.68))
    decay_hi = np.exp(-6.9077 * t / (rt60 * 0.35))

    for ch in range(2):
        n_lo = rng.normal(0.0, 1.0, n).astype(np.float32)
        n_md = rng.normal(0.0, 1.0, n).astype(np.float32)
        n_hi = rng.normal(0.0, 1.0, n).astype(np.float32)
        b_lo = highpass(lowpass(n_lo, 450.0), 45.0) * decay_low
        b_md = highpass(lowpass(n_md, 2400.0), 420.0) * decay_mid
        b_hi = highpass(lowpass(n_hi, 5500.0), 2200.0) * decay_hi
        ir[ch] = (b_lo * 0.95 + b_md * 0.65 + b_hi * 0.25) * onset

    # Subtle spacious early reflections
    for delay_s, gl, gr in [(0.017, 0.28, 0.10), (0.029, 0.12, 0.26), (0.044, 0.20, 0.14), (0.063, 0.10, 0.18)]:
        idx = int(delay_s * SR)
        if idx < n:
            ir[0, idx] += gl * 0.28
            ir[1, idx] += gr * 0.28

    energy = float(np.sqrt(np.mean(ir * ir) + 1e-12))
    ir /= (energy * 32.0)
    return ir


def convolve_stereo(stereo: np.ndarray, ir: np.ndarray) -> np.ndarray:
    n = stereo.shape[1]
    out = np.zeros_like(stereo)
    for ch in range(2):
        out[ch] = signal.fftconvolve(stereo[ch], ir[ch], mode="full")[:n].astype(np.float32)
    return out


def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(1e-9, e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def make_thx_chord_targets() -> list[tuple[float, float]]:
    """
    Just-intonation D-major open-fifth chord + sweet 5/4 high third (D1 = 36.71 Hz):
    Returns 32 (target_freq_hz, voice_weight) tuples spanning 5 octaves.
    """
    d1 = 36.708
    # (freq, count, weight)
    tiers = [
        (d1 * 1.0,  3, 1.15),   # D1  36.7 Hz (tactile sub foundation)
        (d1 * 1.5,  3, 0.95),   # A1  55.1 Hz (pure 3:2 fifth)
        (d1 * 2.0,  4, 1.05),   # D2  73.4 Hz
        (d1 * 3.0,  4, 0.90),   # A2 110.1 Hz
        (d1 * 4.0,  4, 0.85),   # D3 146.8 Hz
        (d1 * 6.0,  4, 0.72),   # A3 220.2 Hz
        (d1 * 8.0,  4, 0.62),   # D4 293.7 Hz
        (d1 * 12.0, 3, 0.45),   # A4 440.5 Hz
        (d1 * 16.0, 1, 0.28),   # D5 587.3 Hz
        (d1 * 20.0, 2, 0.34),   # F#5 734.2 Hz (pure 5/4 radiant major 3rd bloom!)
    ]
    out = []
    for f, cnt, w in tiers:
        for k in range(cnt):
            # Subtle living chorus detune (±0.15%..±0.45%) so held chord breathes warmly!
            det = (k - (cnt - 1) * 0.5) * 0.0028
            out.append((f * (1.0 + det), w))
    return out


def synthesize_deep_note_bed(
    dur: float = 7.4,
    t_glide_start: float = 1.35,
    t_arrive: float = 4.00,
    t_hold_end: float = 5.45,
    digital_morph: bool = True,
    sub_only_after: float | None = None,
    seed: int = 42,
) -> np.ndarray:
    """
    First-principles band-limited additive synthesis of a THX-inspired harmonic
    convergence bed:
      - Act I  (0 -> t_glide_start): narrow random pitch cluster [190..380 Hz], quiet, narrow stereo
      - Act II (t_glide_start -> t_arrive): exponential log-frequency bifurcation across 5 octaves
      - Act III (t_arrive -> t_hold_end): lush held just-intonation chord (unhurried breathing sustain!)
      - Act IV (t_hold_end -> dur): spectral-rolloff decay (upper harmonics fade first, warm sub lingers!)
    """
    rng = np.random.default_rng(seed)
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float64) / SR
    targets = make_thx_chord_targets()
    n_voices = len(targets)

    stereo = np.zeros((2, n), dtype=np.float64)

    # Global envelope: quiet cluster -> dramatic swell -> steady held plateau -> unhurried warm decay
    fade_in = smoothstep(0.0, 0.55, t)
    swell = 0.16 + 0.84 * (smoothstep(t_glide_start - 0.1, t_arrive, t) ** 1.6)
    decay_base = 1.0 - smoothstep(t_hold_end, dur - 0.12, t) ** 1.35
    decay_high = 1.0 - smoothstep(t_hold_end - 0.25, dur - 0.65, t) ** 1.15
    if sub_only_after is not None:
        # For Sound 5: drop bright upper voices sharply at sub_only_after, holding warm deep sub-chord!
        drop_hi = 1.0 - smoothstep(sub_only_after - 0.18, sub_only_after + 0.14, t)
    else:
        drop_hi = np.ones_like(t)

    # Smooth morph from odd-harmonic digital pulse (1-bit pixel feel!) -> warm cello/brass sawtooth
    morph_warm = smoothstep(t_glide_start, t_arrive - 0.2, t) if digital_morph else np.ones_like(t)
    # Brightness curve (controls harmonic richness over time)
    bright_env = (0.18 + 0.82 * smoothstep(t_glide_start + 0.2, t_arrive + 0.15, t)) * decay_high

    for vi, (f_target, weight) in enumerate(targets):
        # Random starting pitch inside tense midrange cluster [185..390 Hz]
        f0 = float(rng.uniform(185.0, 390.0))
        # Slow organic pitch wandering during Act I
        w_rate1 = rng.uniform(0.45, 1.15)
        w_rate2 = rng.uniform(0.90, 1.85)
        w_ph1, w_ph2 = rng.uniform(0, 2 * math.pi, 2)
        wander = (0.055 * np.sin(2 * math.pi * w_rate1 * t + w_ph1) + 0.03 * np.cos(2 * math.pi * w_rate2 * t + w_ph2))

        # Slightly staggered per-voice glide start & lock arrival (organic inevitability!)
        vs = t_glide_start + rng.uniform(-0.22, 0.28)
        va = t_arrive + rng.uniform(-0.18, 0.10)
        g = smoothstep(vs, va, t)
        # S-shaped power glide for thrilling convergence pull into the target chord
        g = g ** 1.35

        log_f = (1.0 - g) * (math.log(f0) + wander) + g * math.log(f_target)
        # Tiny slow living vibrato once locked in the held chord
        vib = 0.0014 * np.sin(2 * math.pi * rng.uniform(3.2, 4.8) * t + rng.uniform(0, 6.28)) * g
        freq = np.exp(log_f + vib)

        # Exact phase integration (zero clicks, smooth continuous glissando!)
        phase = 2.0 * math.pi * np.cumsum(freq) / SR + rng.uniform(0, 2 * math.pi)

        # Band-limited additive harmonics (up to 10 harmonics, staying cleanly below Nyquist & harsh fizz)
        max_h = 10 if f_target < 120 else (7 if f_target < 300 else 4)
        sig = np.zeros(n, dtype=np.float64)
        for k in range(1, max_h + 1):
            # Digital odd-harmonic emphasis early -> smooth full-harmonic warmth at arrival
            is_even = (k % 2 == 0)
            h_amp_digital = (0.12 if is_even else 1.0) / (k ** 1.05)
            h_amp_warm = 1.0 / (k ** 1.25)
            h_amp = (1.0 - morph_warm) * h_amp_digital + morph_warm * h_amp_warm
            # Higher harmonics bloom as brightness rises & roll off FIRST during decay!
            h_gate = (bright_env ** (0.45 * (k - 1))) if k > 1 else 1.0
            sig += h_amp * h_gate * np.sin(k * phase)

        # Per-voice envelope:
        # High sweet F#5 enters gently late so the arrival shimmers into warmth
        is_third = f_target > 650.0
        is_bass = f_target < 120.0
        v_env = fade_in * swell * (decay_base if is_bass else (0.35 * decay_base + 0.65 * decay_high))
        if is_third:
            v_env = v_env * smoothstep(t_arrive - 0.85, t_arrive + 0.25, t)
        if not is_bass:
            v_env = v_env * drop_hi
        else:
            # Bass stays grounded and warm in Sound 5 too
            if sub_only_after is not None:
                v_env = v_env * (0.48 + 0.52 * drop_hi)

        # Dynamic stereo panning: starts narrow in the cluster, opens wide as the chord blooms!
        pan_target = ((vi % 2) * 2 - 1) * (0.12 if is_bass else rng.uniform(0.22, 0.92))
        pan_t = pan_target * (0.20 + 0.80 * smoothstep(t_glide_start, t_arrive, t))
        ang = (pan_t + 1.0) * 0.25 * math.pi
        v_out = sig * v_env * weight
        stereo[0] += v_out * np.cos(ang)
        stereo[1] += v_out * np.sin(ang)

    stereo /= (n_voices * 0.42)
    return stereo.astype(np.float32)


def biquad_bandpass(x: np.ndarray, f0: float, bw: float) -> np.ndarray:
    """Clean constant-peak resonant formant filter."""
    q = max(1.0, f0 / max(bw, 20.0))
    b, a = signal.iirpeak(f0 / (SR * 0.5), q)
    return signal.lfilter(b, a, x).astype(np.float32)


def synthesize_formant_choir(dur: float = 7.4, seed: int = 101) -> np.ndarray:
    """
    Sound 2 (No Recorded Voices — Pure Vocal-Tract Formant Physics):
    24 gliding glottal-pulse voices + organic breath aspiration passed through
    smoothly morphing human vowel formants (/uː/ hum -> radiant /ɑː/ cathedral choir),
    converging along a THX trajectory into a held human-sounding harmonic chord!
    """
    rng = np.random.default_rng(seed)
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float64) / SR

    # Vocal-range open D-major choir chord (D2=73.4 .. F#5=734.2 + subtle D1 sub warmth)
    d2 = 73.416
    chord = [
        (d2 * 0.5, 2, 0.80),   # D1 sub breath foundation
        (d2 * 1.0, 4, 1.05),   # D2 bass singers
        (d2 * 1.5, 4, 0.95),   # A2 baritones
        (d2 * 2.0, 4, 1.00),   # D3 tenors
        (d2 * 3.0, 4, 0.85),   # A3 altos
        (d2 * 4.0, 3, 0.72),   # D4 sopranos
        (d2 * 5.0, 3, 0.55),   # F#4 warm major third
        (d2 * 6.0, 2, 0.40),   # A4 luminous upper overtone
    ]
    voices = []
    for f, cnt, w in chord:
        for k in range(cnt):
            det = (k - (cnt - 1) * 0.5) * 0.0042
            voices.append((f * (1.0 + det), w))

    # Synthesize raw glottal source bus (L/R)
    src = np.zeros((2, n), dtype=np.float64)
    breath = np.zeros((2, n), dtype=np.float64)

    t_start_g = 1.35
    t_arr = 4.00
    t_hold = 5.55

    fade_in = smoothstep(0.0, 0.65, t)
    swell = 0.14 + 0.86 * (smoothstep(1.2, t_arr, t) ** 1.55)
    decay_lo = 1.0 - smoothstep(t_hold, dur - 0.12, t) ** 1.3
    decay_hi = 1.0 - smoothstep(t_hold - 0.3, dur - 0.7, t) ** 1.1

    for vi, (f_target, w) in enumerate(voices):
        f0 = float(rng.uniform(160.0, 340.0))
        wander = 0.06 * np.sin(2 * math.pi * rng.uniform(0.5, 1.2) * t + rng.uniform(0, 6.28))
        g = smoothstep(t_start_g + rng.uniform(-0.25, 0.25), t_arr + rng.uniform(-0.18, 0.12), t) ** 1.3
        # Expressive human vibrato (5.0..5.8 Hz) blooming once voices lock into the choir chord!
        vib_rate = rng.uniform(4.8, 5.8)
        vib = 0.0055 * np.sin(2 * math.pi * vib_rate * t + rng.uniform(0, 6.28)) * smoothstep(2.6, 4.1, t)
        freq = np.exp((1.0 - g) * (math.log(f0) + wander) + g * math.log(f_target) + vib)
        phase = 2.0 * math.pi * np.cumsum(freq) / SR + rng.uniform(0, 6.28)

        # Soft Rosenberg-style glottal spectrum (rich low/mid harmonics, naturally warm highs)
        sig = np.zeros(n, dtype=np.float64)
        max_h = 14 if f_target < 180 else (9 if f_target < 350 else 5)
        for k in range(1, max_h + 1):
            sig += (1.0 / (k ** 1.12)) * np.sin(k * phase)

        is_low = f_target < 150.0
        env = fade_in * swell * (decay_lo if is_low else (0.3 * decay_lo + 0.7 * decay_hi))
        if f_target > 350.0:
            env = env * smoothstep(2.8, 4.1, t)

        pan = ((vi % 2) * 2 - 1) * rng.uniform(0.15, 0.90) * (0.25 + 0.75 * smoothstep(1.3, 4.0, t))
        ang = (pan + 1.0) * 0.25 * math.pi
        v_sig = sig * env * w
        src[0] += v_sig * np.cos(ang)
        src[1] += v_sig * np.sin(ang)

    # Organic tactile breath / soft human exhalation texture (swells subtly toward 4.0s!)
    for ch in range(2):
        wn = rng.normal(0.0, 1.0, n).astype(np.float32)
        b_noise = highpass(lowpass(wn, 2800.0), 600.0)
        b_env = fade_in * (0.35 + 0.65 * smoothstep(1.5, 3.9, t)) * (1.0 - smoothstep(4.2, 6.4, t))
        breath[ch] = b_noise * b_env * 0.14

    src = (src / (len(voices) * 0.45)).astype(np.float32)

    # Crossfade between two parallel human vowel-tract formant banks:
    #   Bank A (/uː/ warm closed hum: F1=320, F2=840, F3=2250) -> early wandering cluster
    #   Bank B (/ɑː/ radiant open cathedral choir: F1=660, F2=1160, F3=2550) -> 4.0s arrival & hold!
    open_mix = (smoothstep(1.8, 4.05, t) * (1.0 - 0.65 * smoothstep(5.4, 7.0, t))).astype(np.float32)

    out = np.zeros((2, n), dtype=np.float32)
    for ch in range(2):
        s_ch = src[ch]
        sub_body = lowpass(s_ch, 165.0) * 0.75
        vowel_u = (
            biquad_bandpass(s_ch, 320.0, 90.0) * 1.10
            + biquad_bandpass(s_ch, 840.0, 140.0) * 0.65
            + biquad_bandpass(s_ch, 2250.0, 260.0) * 0.25
        )
        vowel_a = (
            biquad_bandpass(s_ch, 660.0, 140.0) * 1.00
            + biquad_bandpass(s_ch, 1160.0, 180.0) * 0.75
            + biquad_bandpass(s_ch, 2550.0, 300.0) * 0.35
        )
        out[ch] = sub_body + (1.0 - open_mix) * vowel_u + open_mix * vowel_a + breath[ch].astype(np.float32)

    return out


def synthesize_vocal_spectral_drone(manifest: list[dict], root: Path, dur: float = 7.2) -> np.ndarray:
    """
    For Sound 4 (100% Pure Human Voice Only — ZERO Synths!):
    Extracts actual vowel segments ('hu-' / 'ma-') from our real ElevenLabs voices
    and builds a lush, sustained, multi-octave human vocal drone using granular
    overlap-add spectral looping (pure real human vocal timbre pitched to unison,
    sub-octave 0.5x, and warm fifth 1.5x!).
    """
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float64) / SR
    stereo = np.zeros((2, n), dtype=np.float32)

    # Pick 6 rich resonant speakers whose "human" vowel is pure and sustained
    donor_specs = [
        # (slug, pitch_ratio, pan, gain)
        ("14_brian_courage",         0.50, -0.18, 0.75),  # Deep sub-bass human hum (real voice @ 0.5x!)
        ("09_ryan_wisdom",           0.50, +0.22, 0.68),  # Deep British elder bass hum
        ("03_lily_empathy",          1.00, -0.48, 0.62),  # Warm velvety alto drone
        ("01_sarah_curiosity",       1.00, +0.46, 0.62),  # Clear warm mezzo drone
        ("13_ren_listening",         0.75, -0.68, 0.52),  # Deep fifth-below harmonic hum
        ("11_emmaline_wonder",       1.50, +0.66, 0.38),  # Luminous upper fifth shimmer
    ]
    by_slug = {e["slug"]: e for e in manifest}
    rng = np.random.default_rng(33)

    for slug, ratio, pan, gain in donor_specs:
        entry = by_slug[slug]
        raw = load_audio_with_atempo(root / entry["file"], tempo=1.0)
        # Extract clean ~210ms vowel core from inside "human"
        i0 = int(round((entry["t_human"] + 0.04) * SR))
        glen = int(0.21 * SR)
        grain = raw[i0:min(len(raw), i0 + glen)]
        if len(grain) < 1024:
            continue
        new_len = max(512, int(round(len(grain) / ratio)))
        grain = signal.resample(grain, new_len).astype(np.float32)
        win = np.hanning(len(grain)).astype(np.float32)
        wgrain = grain * win
        drone = np.zeros(n, dtype=np.float32)
        pos = int(rng.integers(0, len(grain) // 4))
        step = max(256, len(grain) // 4)
        while pos + len(grain) < n:
            j = int(rng.integers(-step // 8, step // 8 + 1))
            p = max(0, min(n - len(grain), pos + j))
            drone[p:p + len(grain)] += wgrain
            pos += step

        drone = highpass(lowpass(drone, 1650.0 if ratio >= 1.0 else 340.0), 50.0)
        rms = float(np.sqrt(np.mean(drone * drone) + 1e-12))
        drone /= rms

        # Envelope: gentle whisper swell during 1.4s -> 4.0s -> lush sustained hold -> warm decay!
        is_sub = ratio < 0.8
        env = (
            smoothstep(1.1, 4.05, t) ** 1.4
            * (1.0 - smoothstep(5.45 if is_sub else 5.05, dur - 0.15, t) ** 1.25)
        ).astype(np.float32)
        stereo += pan_stereo(drone * env * gain * 0.16, pan)

    return stereo


def mix_voice_segment(
    bus: np.ndarray,
    send: np.ndarray,
    entry: dict,
    root: Path,
    *,
    slice_end_mode: str = "full",  # 'full' or 'subject_only'
    align_mode: str = "start",     # 'start', 'human', 'end'
    target_time: float = 0.0,
    tempo: float = 1.0,
    pan: float = 0.0,
    gain_db: float = 0.0,
    reverb_send: float = 0.3,
    presence_db: float = 0.0,
    mud_cut_db: float = -1.5,
    lp_hz: float | None = None,
) -> None:
    audio = load_audio_with_atempo(root / entry["file"], tempo=tempo)
    s_start = entry["speech_start"] / tempo
    s_is = (entry["t_is"] / tempo) if entry.get("t_is") is not None else s_start
    s_human = (entry["t_human"] / tempo) if entry.get("t_human") is not None else s_start
    s_end = (entry["t_touch_end"] / tempo) if entry.get("t_touch_end") is not None else (entry["speech_end"] / tempo)

    if slice_end_mode == "subject_only":
        # Cleanly slice ONLY the opening subject word(s) before "is"
        t0 = max(0.0, s_start - 0.02)
        t1 = max(t0 + 0.25, s_is - 0.015)
        fade_out_ms = 55.0
    else:
        t0 = max(0.0, s_start - 0.025)
        t1 = min(len(audio) / SR, s_end + 0.24)
        fade_out_ms = 45.0

    i0, i1 = int(round(t0 * SR)), int(round(t1 * SR))
    audio = audio[i0:i1]
    t_off = i0 / SR
    s_start -= t_off
    s_human -= t_off
    s_end -= t_off

    audio = highpass(audio, 92.0)
    audio = peaking_eq(audio, 270.0, mud_cut_db, q=1.1)
    if abs(presence_db) > 0.05:
        audio = peaking_eq(audio, 3400.0, presence_db, q=1.0)
    if lp_hz is not None:
        audio = lowpass(audio, lp_hz)

    ref_end = min(len(audio) / SR, s_end if slice_end_mode == "full" else len(audio) / SR)
    audio = normalize_speech_rms(audio, max(0.0, s_start), ref_end, target_rms=0.115)
    audio = apply_edge_fades(audio, fade_in_ms=14.0, fade_out_ms=fade_out_ms)

    if align_mode == "start":
        offset_s = target_time - s_start
    elif align_mode == "human":
        offset_s = target_time - s_human
    elif align_mode == "end":
        offset_s = target_time - s_end
    else:
        raise ValueError(align_mode)

    st = pan_stereo(audio * (10.0 ** (gain_db / 20.0)), pan)
    start_idx = int(round(offset_s * SR))
    n = st.shape[1]
    src_i0 = max(0, -start_idx)
    dst_i0 = max(0, start_idx)
    copy_len = min(n - src_i0, bus.shape[1] - dst_i0)
    if copy_len > 0:
        bus[:, dst_i0:dst_i0 + copy_len] += st[:, src_i0:src_i0 + copy_len]
        send[:, dst_i0:dst_i0 + copy_len] += st[:, src_i0:src_i0 + copy_len] * reverb_send


# =============================================================================
# Build the 5 First-Principles Sound Explorations
# =============================================================================

def build_sound_1(ir: np.ndarray) -> np.ndarray:
    """01: Digital-to-Human Deep Note (No Voice) — 7.4s."""
    bed = synthesize_deep_note_bed(
        dur=7.4, t_glide_start=1.35, t_arrive=4.00, t_hold_end=5.45, digital_morph=True, seed=42
    )
    wet = convolve_stereo(bed, ir)
    mix = bed * 0.85 + wet * 0.45
    return soft_limit_and_normalize(mix, ceiling_db=-1.0)


def build_sound_2(ir: np.ndarray) -> np.ndarray:
    """02: Vocal-Tract Formant Choir (No Recorded Voice) — 7.4s."""
    choir = synthesize_formant_choir(dur=7.4, seed=101)
    wet = convolve_stereo(choir, ir)
    mix = choir * 0.78 + wet * 0.58
    return soft_limit_and_normalize(mix, ceiling_db=-1.0)


def build_sound_3(manifest: list[dict], anchors: dict[str, dict], root: Path, ir: np.ndarray) -> np.ndarray:
    """
    03: Concept Constellation -> Unhurried Choral "is... human touch." + THX Deep Note (7.6s):
      - Act I & II (0.12s -> 3.35s): ZERO premature "is human touch"! 14 diverse voices speak
        ONLY their concept nouns ("Curiosity", "Empathy", "Imagination", "Craft", "Wonder",
        "Agency", "Wisdom", "Connection", "Discovery", "Presence", "Listening", "Courage",
        "Asking why", "Staying human") in a rising stereo constellation over the THX glide!
      - Act III (3.45s -> 4.95s): Right as the 5-octave just-intonation chord locks in at 4.00s,
        a stately multi-voice chorus delivers the unhurried resolution "...is... human touch."
        ("human" blooming right on 4.00s, "touch." landing unhurriedly at ~4.85s!)
      - Act IV (4.95s -> 7.60s): Luminous held D-A-F# harmonic bloom & warm cathedral decay!
    """
    by_slug = {e["slug"]: e for e in manifest}
    dur = 7.6
    n = int(SR * dur)

    bed = synthesize_deep_note_bed(
        dur=dur, t_glide_start=1.30, t_arrive=4.00, t_hold_end=5.75, digital_morph=False, seed=77
    )
    for ch in range(2):
        bed[ch] = peaking_eq(bed[ch], 1850.0, -3.5, q=0.9)

    v_dry = np.zeros((2, n), dtype=np.float32)
    v_send = np.zeros((2, n), dtype=np.float32)

    # 14 diverse speakers utter ONLY their concept words in an accelerating stereo constellation
    concepts = [
        # (slug, t_start, pan, gain_db, lp)
        ("01_sarah_curiosity",       0.12, -0.32, -2.5, None),
        ("03_lily_empathy",          0.68, +0.38, -2.5, None),
        ("04_george_imagination",    1.18, -0.44, -2.2, None),
        ("10_alice_craft",           1.65, +0.48, -2.2, None),
        ("11_emmaline_wonder",       2.02, -0.54, -2.4, 9500.0),
        ("02_charlie_agency",        2.26, +0.58, -2.4, 9500.0),
        ("09_ryan_wisdom",           2.46, -0.62, -2.6, 9000.0),
        ("06_amy_connection",        2.62, +0.66, -2.6, 9000.0),
        ("08_lucky_discovery",       2.75, -0.70, -2.8, 8400.0),
        ("12_jane_presence",         2.86, +0.74, -2.8, 8200.0),
        ("13_ren_listening",         2.96, -0.78, -3.0, 8000.0),
        ("05_bill_mastery",          3.05, +0.52, -2.6, 8500.0),
        ("15_kanna_asking_why",      3.12, -0.42, -2.4, 9000.0),
        ("07_river_creativity",      3.20, +0.28, -2.6, 9000.0),
    ]
    for slug, ts, pan, gdb, lp in concepts:
        mix_voice_segment(
            v_dry, v_send, by_slug[slug], root,
            slice_end_mode="subject_only", align_mode="start", target_time=ts,
            tempo=0.98, pan=pan, gain_db=gdb, reverb_send=0.40,
            presence_db=1.2, mud_cut_db=-1.8, lp_hz=lp,
        )

    # Unhurried multi-voice resolution "...is... human touch." centered right on the 4.00s arrival!
    # Lily & George anchor the deliberate "is... human touch." (with "human" blooming at 4.00s!)
    TARGET_HUMAN = 4.00
    TARGET_HDUR = 0.84  # Stately, unhurried "human touch" (ends ~4.84s right as poster text finishes!)
    for slug, pan, gdb, j_ms, pres in [
        ("a3_lily_is_human_touch",   -0.18, +1.5,  0, +2.0),
        ("a4_george_is_human_touch", +0.18, +1.2, +8, +1.8),
    ]:
        e = anchors[slug]
        raw_h = e["t_touch_end"] - e["t_human"]
        tempo = float(np.clip(raw_h / TARGET_HDUR, 0.80, 1.12))
        mix_voice_segment(
            v_dry, v_send, e, root,
            align_mode="human", target_time=TARGET_HUMAN + j_ms / 1000.0,
            tempo=tempo, pan=pan, gain_db=gdb, reverb_send=0.65,
            presence_db=pres, mud_cut_db=-1.5,
        )

    # Layer 6 soft wide choral voices ONLY on the tail "is human touch." (aligned to human=4.00s!)
    tail_choir = [
        ("14_brian_courage",         -0.44, -3.2, -10),
        ("16_jessica_staying_human", +0.44, -3.2, +11),
        ("06_amy_connection",        -0.66, -4.4, +14),
        ("08_lucky_discovery",       +0.68, -4.4, -14),
        ("12_jane_presence",         -0.82, -5.0,  +7),
        ("13_ren_listening",         +0.82, -5.0, -12),
    ]
    for slug, pan, gdb, j_ms in tail_choir:
        e = by_slug[slug]
        raw_h = e["t_touch_end"] - e["t_human"]
        tempo = float(np.clip(raw_h / TARGET_HDUR, 0.74, 1.05))
        raw = load_audio_with_atempo(root / e["file"], tempo=tempo)
        i_is = max(0, int(round((e["t_is"] / tempo - 0.025) * SR)))
        i_end = min(len(raw), int(round((e["t_touch_end"] / tempo + 0.25) * SR)))
        seg = apply_edge_fades(highpass(lowpass(raw[i_is:i_end], 7800.0), 100.0), 30.0, 55.0)
        seg = normalize_speech_rms(seg, 0.02, max(0.2, len(seg) / SR - 0.05), target_rms=0.115)
        st = pan_stereo(seg * (10.0 ** (gdb / 20.0)), pan)
        h_in_seg = (e["t_human"] / tempo) - (i_is / SR)
        si = int(round((TARGET_HUMAN + j_ms / 1000.0 - h_in_seg) * SR))
        if 0 <= si and si + st.shape[1] <= n:
            v_dry[:, si:si + st.shape[1]] += st
            v_send[:, si:si + st.shape[1]] += st * 0.72

    wet_all = convolve_stereo(v_send + bed * 0.75, ir)
    t = np.arange(n, dtype=np.float32) / SR
    bed_bloom = (0.68 + 0.45 * smoothstep(3.60, 4.25, t))[None, :]
    mix = v_dry * 0.90 + bed * 0.56 * bed_bloom + wet_all * 0.50
    return soft_limit_and_normalize(mix, ceiling_db=-1.0)


def build_sound_4(manifest: list[dict], anchors: dict[str, dict], root: Path, ir: np.ndarray) -> np.ndarray:
    """
    04: Pure Voice-Only Deep Note — Concept Swell + Split "Human... touch." (ZERO Synths — 7.6s):
      - 100% real human voices only (zero synthetic oscillators!).
      - Act I & II (0.10s -> 3.45s): 12 diverse voices whisper & speak ONLY their concept words
        ("Curiosity", "Empathy", "Craft", "Wonder", "Agency", "Presence", "Wisdom", "Listening",
        "Discovery", "Connection", "Courage", "Asking why") in an accelerating stereo cloud,
        underpinned by a swelling spectral-frozen real-voice choral drone (@ 0.5x/0.75x/1x/1.5x!).
      - Act III (3.90s -> 5.30s): The concept cloud clears cleanly at 3.65s; right on the 4.00s
        QR settle, two contrasting anchor voices + soft choir deliver the spacious split phrase:
        "Human..." (3.95s -> 4.38s) ... resonant pause ... "...touch." (4.62s -> 5.15s),
        blooming into a 2.4-second frozen vocal-choir decay!
    """
    by_slug = {e["slug"]: e for e in manifest}
    dur = 7.6
    n = int(SR * dur)
    v_dry = np.zeros((2, n), dtype=np.float32)
    v_send = np.zeros((2, n), dtype=np.float32)

    fragments = [
        ("01_sarah_curiosity",   0.10, -0.24, -4.5, 8500.0),
        ("03_lily_empathy",      0.56, +0.28, -4.5, 8500.0),
        ("10_alice_craft",       1.00, -0.36, -4.2, 8500.0),
        ("11_emmaline_wonder",   1.38, +0.40, -4.2, 8200.0),
        ("02_charlie_agency",    1.72, -0.48, -3.8, 8200.0),
        ("12_jane_presence",     2.00, +0.52, -3.8, 7800.0),
        ("09_ryan_wisdom",       2.25, -0.58, -3.5, 7600.0),
        ("13_ren_listening",     2.46, +0.62, -3.5, 7600.0),
        ("08_lucky_discovery",   2.64, -0.68, -3.4, 7400.0),
        ("06_amy_connection",    2.80, +0.72, -3.4, 7400.0),
        ("14_brian_courage",     2.94, -0.45, -3.2, 8000.0),
        ("15_kanna_asking_why",  3.06, +0.42, -3.0, 8200.0),
    ]
    for slug, ts, pan, gdb, lp in fragments:
        mix_voice_segment(
            v_dry, v_send, by_slug[slug], root,
            slice_end_mode="subject_only", align_mode="start", target_time=ts,
            tempo=0.96, pan=pan, gain_db=gdb, reverb_send=0.52,
            presence_db=0.6, lp_hz=lp,
        )

    # Spacious, unhurried split ending: "Human..." (3.96s) ... breath ... "...touch." (4.64s -> 5.15s)
    # Using our specially recorded "Human... touch." anchors (Jessica + Ryan elder British baritone)!
    mix_voice_segment(
        v_dry, v_send, anchors["a6_jessica_human_touch"], root,
        align_mode="start", target_time=3.96, tempo=0.90,
        pan=+0.10, gain_db=+1.8, reverb_send=0.72, presence_db=+1.8,
    )
    # Align Ryan's "Human" at 3.97s and his "touch" cleanly with Jessica's second half (4.70s!)
    ryan = anchors["a5_ryan_human_touch"]
    raw_ryan = load_audio_with_atempo(root / ryan["file"], tempo=0.88)
    # Split Ryan into "Human" (0..0.46s) and "touch" (0.50s..end) so his pause matches Jessica's spacious breath!
    r_h_end = int(round((ryan["words"][0]["end"] / 0.88 + 0.04) * SR))
    r_t_start = max(0, int(round((ryan["words"][1]["start"] / 0.88 - 0.03) * SR)))
    seg_h = apply_edge_fades(highpass(raw_ryan[:r_h_end], 90.0), 12.0, 45.0)
    seg_t = apply_edge_fades(highpass(raw_ryan[r_t_start:], 90.0), 25.0, 60.0)
    seg_h = normalize_speech_rms(seg_h, 0.02, len(seg_h) / SR - 0.02, target_rms=0.115)
    seg_t = normalize_speech_rms(seg_t, 0.02, len(seg_t) / SR - 0.04, target_rms=0.115)
    for seg, t_place in [(seg_h, 3.97), (seg_t, 4.70)]:
        st = pan_stereo(seg * (10.0 ** (+1.2 / 20.0)), -0.14)
        si = int(round(t_place * SR))
        if si + st.shape[1] <= n:
            v_dry[:, si:si + st.shape[1]] += st
            v_send[:, si:si + st.shape[1]] += st * 0.78

    # Soft distant stereo whisper halo of 4 other speakers ONLY on "...touch." at 4.72s!
    for slug, pan, gdb in [
        ("03_lily_empathy",    -0.55, -7.5),
        ("04_george_imagination", +0.55, -7.5),
        ("12_jane_presence",   -0.78, -8.5),
        ("13_ren_listening",   +0.78, -8.5),
    ]:
        e = by_slug[slug]
        raw = load_audio_with_atempo(root / e["file"], tempo=0.86)
        i_t0 = max(0, int(round((e["t_touch"] / 0.86 - 0.025) * SR)))
        i_t1 = min(len(raw), int(round((e["t_touch_end"] / 0.86 + 0.25) * SR)))
        seg = apply_edge_fades(highpass(lowpass(raw[i_t0:i_t1], 6500.0), 100.0), 25.0, 60.0)
        seg = normalize_speech_rms(seg, 0.02, max(0.15, len(seg) / SR - 0.04), target_rms=0.115)
        st = pan_stereo(seg * (10.0 ** (gdb / 20.0)), pan)
        si = int(round(4.71 * SR))
        if si + st.shape[1] <= n:
            v_dry[:, si:si + st.shape[1]] += st
            v_send[:, si:si + st.shape[1]] += st * 0.90

    vocal_drone = synthesize_vocal_spectral_drone(manifest, root, dur=dur)
    wet = convolve_stereo(v_send + vocal_drone * 0.85, ir)
    mix = v_dry * 0.90 + vocal_drone * 1.05 + wet * 0.58
    return soft_limit_and_normalize(mix, ceiling_db=-1.0)


def build_sound_5(manifest: list[dict], anchors: dict[str, dict], root: Path, ir: np.ndarray) -> np.ndarray:
    """
    05: Concept Swarm -> Dramatic Breath Drop -> Intimate Solo "This... is human touch." (7.8s):
      - Act I (0.08s -> 3.48s): All 16 diverse voices utter ONLY rapid, accelerating concept
        words ("Curiosity", "Agency", "Empathy", "Imagination", "Mastery", "Connection", ...)
        over an ascending THX tension glide — zero "is human touch" yet, pure mounting wonder!
      - The Drop (3.52s -> 3.92s): Swarm & upper tension evaporate into a lush hall exhale,
        leaving complete spacious stillness anchored ONLY by a deep warm D1/A1/D2 sub-chord!
      - Act III (4.02s -> 5.85s, right as the poster title reveals): Into that serene space,
        ONE warm, crystal-clear, unhurried solo voice ("This... is human touch." — Sarah @ 0.88x,
        softly echoed by Brian's deep baritone -9 dB on "...is human touch.") speaks with zero
        rush, followed by a warm 1.9-second resonant decay!
    """
    dur = 7.8
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float32) / SR

    bed = synthesize_deep_note_bed(
        dur=dur, t_glide_start=0.80, t_arrive=3.65, t_hold_end=6.00,
        digital_morph=True, sub_only_after=3.56, seed=123,
    )

    swarm_dry = np.zeros((2, n), dtype=np.float32)
    swarm_send = np.zeros((2, n), dtype=np.float32)

    # 15 diverse voices speak ONLY crisp opening concept words completing cleanly BEFORE the 3.55s breath drop!
    swarm_entries = [e for e in manifest if e["slug"] != "16_jessica_staying_human"]
    onsets = [0.08, 0.46, 0.80, 1.12, 1.40, 1.64, 1.86, 2.05, 2.22, 2.38, 2.52, 2.65, 2.76, 2.86, 2.95]
    pans = [-0.28, +0.34, -0.44, +0.48, -0.54, +0.60, -0.66, +0.70, -0.74, +0.78, -0.50, +0.54, -0.82, +0.82, -0.35]
    for idx, (entry, ts, pan) in enumerate(zip(swarm_entries, onsets, pans)):
        gdb = -4.2 + (idx / 14.0) * 2.4
        mix_voice_segment(
            swarm_dry, swarm_send, entry, root,
            slice_end_mode="subject_only", align_mode="start", target_time=ts,
            tempo=1.06 if idx >= 6 else 0.98,
            pan=pan, gain_db=gdb, reverb_send=0.58,
            presence_db=0.6, mud_cut_db=-2.2, lp_hz=8800.0,
        )

    # Smooth tail gate after the final swarm word completes (~3.52s -> 3.80s) into clean open breath!
    swarm_dry *= (1.0 - smoothstep(3.52, 3.80, t))[None, :]
    swarm_send *= (1.0 - smoothstep(3.58, 3.86, t))[None, :]

    # Unhurried intimate solo revelation at t = 4.02s -> 5.82s: "This... is human touch."!
    solo_dry = np.zeros((2, n), dtype=np.float32)
    solo_send = np.zeros((2, n), dtype=np.float32)
    sarah_a = anchors["a1_sarah_this_is_human_touch"]
    mix_voice_segment(
        solo_dry, solo_send, sarah_a, root,
        align_mode="start", target_time=4.02, tempo=0.88,
        pan=0.0, gain_db=+2.6, reverb_send=0.40, presence_db=+2.0, mud_cut_db=-0.8,
    )

    # Whisper-warm baritone shadow (Brian) entering softly ONLY on "...is human touch." (-9.5 dB)!
    sarah_h_t = 4.02 + (sarah_a["t_human"] - sarah_a["speech_start"]) / 0.88
    sarah_hdur = (sarah_a["t_touch_end"] - sarah_a["t_human"]) / 0.88
    brian_a = anchors["a2_brian_this_is_human_touch"]
    b_tempo = float(np.clip((brian_a["t_touch_end"] - brian_a["t_human"]) / sarah_hdur, 0.78, 1.15))
    raw_b = load_audio_with_atempo(root / brian_a["file"], tempo=b_tempo)
    i_is = max(0, int(round((brian_a["t_is"] / b_tempo - 0.025) * SR)))
    i_end = min(len(raw_b), int(round((brian_a["t_touch_end"] / b_tempo + 0.28) * SR)))
    seg_b = apply_edge_fades(highpass(lowpass(raw_b[i_is:i_end], 5200.0), 85.0), 40.0, 65.0)
    seg_b = normalize_speech_rms(seg_b, 0.02, max(0.2, len(seg_b) / SR - 0.04), target_rms=0.115)
    h_in_b = (brian_a["t_human"] / b_tempo) - (i_is / SR)
    si = int(round((sarah_h_t - h_in_b) * SR))
    if 0 <= si and si + len(seg_b) <= n:
        # Subtle warm stereo halo around Sarah's center voice
        st_b = pan_stereo(seg_b * (10.0 ** (-9.2 / 20.0)), -0.22)
        solo_dry[:, si:si + len(seg_b)] += st_b
        solo_send[:, si:si + len(seg_b)] += st_b * 0.85

    wet = convolve_stereo(swarm_send * 0.85 + solo_send * 0.85 + bed * 0.45, ir)
    mix = swarm_dry * 0.82 + solo_dry * 1.05 + bed * 0.46 + wet * 0.50
    return soft_limit_and_normalize(mix, ceiling_db=-1.0)


# =============================================================================
# Minimalist Poster-Authentic HTML Listening Room Template (sound_1..5.html)
# =============================================================================

HTML_PLAYER_TEMPLATE = r"""<!DOCTYPE html>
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
      gap: 26px;
      max-width: 960px;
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

    canvas {
      display: block;
      width: 100%;
      height: 100%;
    }

    .timeline-row {
      width: 100%;
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 11px;
      letter-spacing: 0.12em;
      opacity: 0.85;
    }

    .desc {
      max-width: 680px;
      text-align: center;
      font-size: 12px;
      line-height: 1.65;
      letter-spacing: 0.03em;
      opacity: 0.9;
    }

    .actions {
      display: flex;
      align-items: center;
      gap: 10px;
    }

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

    button:hover, button.active {
      background: #FFFFFF;
      color: #1A6DFF;
    }

    footer {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
      font-size: 11px;
      letter-spacing: 0.12em;
    }

    nav {
      display: flex;
      gap: 8px;
    }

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

    .meta-right {
      opacity: 0.72;
      font-size: 10.5px;
      text-transform: uppercase;
    }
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
        <span>4.00s QR SETTLE · 5.00s TITLE REVEAL · HOLD &amp; DECAY</span>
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
      <div class="meta-right">SPACE PLAY/PAUSE · R REPLAY · 1–5 SWITCH</div>
    </footer>
  </div>

  <audio id="player" preload="auto" src="__AUDIO_URI__"></audio>

  <script>
    const PEAKS = __PEAKS_JSON__;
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
      else if (['1', '2', '3', '4', '5'].includes(e.key)) {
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

      // Subtle poster sync cue verticals (4.00s QR settle & 5.00s title reveal)
      for (const [sec, label] of [[4.0, '4.0s QR'], [5.0, '5.0s TITLE']]) {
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
          ctx.fillStyle = 'rgba(255,255,255,0.62)';
          ctx.font = '10px ui-monospace, monospace';
          ctx.fillText(label, x + 5, 14);
        }
      }

      // Live crisp 1-bit pixel bars for waveform envelope (authentic to reference-poster.png!)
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
        const passed = frac <= prog;
        ctx.fillStyle = passed ? '#FFFFFF' : 'rgba(255,255,255,0.34)';
        ctx.fillRect(x, Math.round(midY - barH / 2), barW, Math.round(barH));
      }

      // Subtle live FFT micro-blocks along bottom edge while playing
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

      // Crisp 2px playhead
      const px = Math.round(prog * w);
      ctx.fillStyle = '#FFFFFF';
      ctx.fillRect(px, 0, 2, h);
    }

    requestAnimationFrame(draw);
  </script>
</body>
</html>
"""


def compute_waveform_peaks(stereo: np.ndarray, n_bars: int = 120) -> list[float]:
    mono = 0.5 * (np.abs(stereo[0]) + np.abs(stereo[1]))
    chunk = max(1, len(mono) // n_bars)
    peaks = []
    for i in range(n_bars):
        seg = mono[i * chunk:(i + 1) * chunk]
        # Blend RMS and peak for clean visual dynamic readability
        val = 0.65 * float(np.sqrt(np.mean(seg * seg) + 1e-12)) + 0.35 * float(np.max(seg) if len(seg) else 0.0)
        peaks.append(val)
    m = max(peaks) + 1e-9
    return [round(p / m, 3) for p in peaks]


def write_player_html(
    root: Path,
    num: int,
    title: str,
    tag: str,
    desc: str,
    stereo: np.ndarray,
    mp3_path: Path,
) -> Path:
    dur = round(stereo.shape[1] / SR, 2)
    peaks = compute_waveform_peaks(stereo, n_bars=128)
    b64 = base64.b64encode(mp3_path.read_bytes()).decode("ascii")
    audio_uri = f"data:audio/mpeg;base64,{b64}"

    nav = []
    for k in range(1, 6):
        cls = ' class="current"' if k == num else ""
        nav.append(f'<a href="sound_{k}.html"{cls}>0{k}</a>')

    html = (
        HTML_PLAYER_TEMPLATE
        .replace("__NUM__", f"0{num}")
        .replace("__TITLE__", title)
        .replace("__TAG__", tag)
        .replace("__DESC__", desc)
        .replace("__DUR__", f"{dur:.2f}")
        .replace("__PEAKS_JSON__", json.dumps(peaks, separators=(",", ":")))
        .replace("__AUDIO_URI__", audio_uri)
        .replace("__NAV_LINKS__", "\n        ".join(nav))
    )
    out = root / f"sound_{num}.html"
    out.write_text(html, encoding="utf-8")
    return out


def main():
    root = Path("/home/stack/repos/temp/fingerprint-qr")
    manifest = json.loads((root / "audio" / "raw" / "manifest.json").read_text(encoding="utf-8"))
    anchors_list = json.loads((root / "audio" / "raw" / "anchors" / "manifest.json").read_text(encoding="utf-8"))
    anchors = {e["slug"]: e for e in anchors_list}
    exp_dir = root / "audio" / "explorations"
    exp_dir.mkdir(parents=True, exist_ok=True)

    ir = make_cathedral_ir(rt60=2.35)

    specs = [
        (
            1,
            "Digital-to-Human Deep Note",
            "NO VOICE · PURE SYNTHESIS",
            "32 oscillators begin as a quiet 1-bit odd-harmonic pixel cluster (185–390 Hz), then bifurcate exponentially across 5 octaves while morphing into warm harmonic brass/cello tone—locking at 4.00s into a just-intonation D–A–F# chord that holds through 5.45s and decays with upper harmonics rolling off first.",
            lambda: build_sound_1(ir),
        ),
        (
            2,
            "Vocal-Tract Formant Choir",
            "NO RECORDED VOICE · FORMANT PHYSICS",
            "Zero recorded speech: 24 gliding glottal-pulse voices and tactile breath aspiration pass through physical Klatt vocal-tract resonators, morphing from a closed wandering /uː/ hum into an open radiant /ɑː/ cathedral choir chord held gracefully from 4.00s through 5.55s.",
            lambda: build_sound_2(ir),
        ),
        (
            3,
            "Concept Constellation → Unison Resolution",
            "DECONSTRUCTED PARTS + DEEP NOTE BED",
            "Sentences broken into parts: 14 diverse speakers utter ONLY their concept nouns (“Curiosity”, “Empathy”, “Craft”, “Wonder”, “Asking why”…) in a rising stereo constellation over the THX glide—with zero premature repetition—before an unhurried multi-voice choir resolves cleanly on “is… human touch” right at 4.00s over a held 5-octave harmonic bloom.",
            lambda: build_sound_3(manifest, anchors, root, ir),
        ),
        (
            4,
            "Pure Voice-Only Deep Note (Split Resolution)",
            "100% HUMAN VOICE · ZERO SYNTHS",
            "Zero synthetic oscillators: 12 staggered concept-word fragments swirl into a swelling spectral-frozen choir drone built strictly from our speakers’ own vowels (0.5×/0.75×/1×/1.5×), then part at 3.96s for a spacious split ending—“Human…” (breath) “…touch.”—blooming into 2.4 seconds of vocal resonance.",
            lambda: build_sound_4(manifest, anchors, root, ir),
        ),
        (
            5,
            "Concept Swarm → Breath Drop → Intimate Solo",
            "16-VOICE SWARM → SOLO REVELATION",
            "Maximum contrast and space: all 16 voices accelerate through rapid concept words over an ascending tension bed, then cut cleanly at 3.60s into a serene deep D1/A1 sub-harmonic floor—giving one intimate, unhurried voice total stillness at 4.02s to deliver “This… is human touch.”",
            lambda: build_sound_5(manifest, anchors, root, ir),
        ),
    ]

    for num, title, tag, desc, builder in specs:
        stereo = builder()
        wav_p = exp_dir / f"sound_{num}.wav"
        mp3_p = exp_dir / f"sound_{num}.mp3"
        export_wav_and_mp3(stereo, wav_p, mp3_p)
        html_p = write_player_html(root, num, title, tag, desc, stereo, mp3_p)
        rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(stereo * stereo) + 1e-12)))
        pk_db = 20.0 * math.log10(float(np.max(np.abs(stereo)) + 1e-12))
        print(
            f"sound_{num}.html ({html_p.stat().st_size/1024:5.1f} KB) | "
            f"dur={stereo.shape[1]/SR:4.2f}s | RMS={rms_db:5.1f} dBFS | peak={pk_db:4.1f} dBFS | {title}"
        )


if __name__ == "__main__":
    main()
