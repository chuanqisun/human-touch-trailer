"""
Sound Explorations 10, 11, 12, and 13 for "Human Touch":
  STRICT 5.00-SECOND TIMING · SETTLE AT t = 4.00s (matching poster_reel_9x16.html!)

  2 x 2 Exploration Matrix:
    - sound_10.html: Structure A ("AI is [adjectives] is Human") · WITH 5s Soundtrack
    - sound_11.html: Structure A ("AI is [adjectives] is Human") · WITHOUT Soundtrack (Pure Voices)
    - sound_12.html: Structure B ("AI" -> [machine..tool..friend..lover] -> "Human") · WITH 5s Soundtrack
    - sound_13.html: Structure B ("AI" -> [machine..tool..friend..lover] -> "Human") · WITHOUT Soundtrack

  Every HTML page embeds the decomposed modular word clips + live Web Audio parametric DSP
  engine so you can interactively explore Voices (4-18), Blend/Overlap, Robotic Morph,
  Pitch Convergence, Soundtrack Level, Space/FX, Solo Voice, and export custom 5s WAVs!
"""

from __future__ import annotations

import base64
import json
import math
import re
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
from compose_explorations_6_8 import (
    gentle_master,
    print_rms_profile,
    process_voice_vocoder,
)
from compose_sound_9 import (
    NOTES,
    process_voice_only_robotic,
    rubberband_pitch_tempo,
    soft_tame_peaks,
)


DUR_5S = 5.00
SETTLE_T = 4.00


# =============================================================================
# 5.00-Second Converging Soundtrack Stem (Locks at t = 3.82s, Settles 4.0 -> 5.0s)
# =============================================================================

def synthesize_5s_bed(seed: int = 101) -> np.ndarray:
    """
    Tight 5.00-second THX-inspired Diverge -> Converge soundtrack stem:
      - 0.00 -> 0.55s: Subtle cold narrow robotic pulse shimmer underneath solo "AI"
      - 0.55 -> 3.82s: Smooth log-frequency divergence/convergence morphing from cold
        odd-harmonic synth into warm human vocal-formant D-major cradle chord (D1..D4)
      - 3.82 -> 5.00s: Quiet settled chord cradling solo "Human." (t = 4.00s!) and
        exhaling gently (highs first, low D warm last) to pure silence at 5.00s!
    """
    rng = np.random.default_rng(seed)
    n = int(SR * DUR_5S)
    t = np.arange(n, dtype=np.float64) / SR

    d2 = 73.416
    tiers = [
        (d2 * 0.5, 2, 0.78),   # D1 tactile floor
        (d2 * 1.0, 4, 1.05),   # D2
        (d2 * 1.5, 3, 0.90),   # A2
        (d2 * 2.0, 4, 0.94),   # D3
        (d2 * 2.5, 3, 0.76),   # F#3 warm just major third
        (d2 * 3.0, 3, 0.64),   # A3
        (d2 * 4.0, 2, 0.40),   # D4 soft upper shimmer
    ]

    voices = []
    for f, cnt, w in tiers:
        for k in range(cnt):
            det = (k - (cnt - 1) * 0.5) * 0.0035
            voices.append((f * (1.0 + det), w))

    # Calm non-screaming 5s envelope:
    # Quiet start -> smooth warm arrival peaking softly around 3.65s -> polite duck for solo "Human" at 4.0s -> clean fade to 5.0s!
    fade_in = smoothstep(0.0, 0.35, t)
    arrive = 0.42 + 0.58 * smoothstep(0.55, 3.72, t)
    # Polite dip right at 3.85..4.55s so solo "Human." gleams effortlessly!
    solo_pocket = 1.0 - 0.24 * smoothstep(3.75, 4.10, t)
    decay_hi = 1.0 - smoothstep(3.85, 4.78, t) ** 1.15
    decay_lo = 1.0 - smoothstep(4.15, 4.96, t) ** 1.35

    warmth = smoothstep(0.65, 3.78, t)

    stereo = np.zeros((2, n), dtype=np.float64)
    for vi, (f_target, weight) in enumerate(voices):
        f0 = float(rng.uniform(190.0, 350.0))
        drift = 0.04 * np.sin(2.0 * math.pi * rng.uniform(0.8, 1.6) * t + rng.uniform(0, 6.28))
        g = smoothstep(0.55 + rng.uniform(-0.12, 0.18), 3.82 + rng.uniform(-0.18, 0.04), t) ** 1.25
        vib = 0.0034 * np.sin(2.0 * math.pi * rng.uniform(4.0, 5.0) * t + rng.uniform(0, 6.28)) * g
        freq = np.exp((1.0 - g) * (math.log(f0) + drift) + g * math.log(f_target) + vib)
        phase = 2.0 * math.pi * np.cumsum(freq) / SR + rng.uniform(0, 6.28)

        sig = np.zeros(n, dtype=np.float64)
        max_h = 8 if f_target < 150 else 5
        for k in range(1, max_h + 1):
            is_even = (k % 2 == 0)
            a_robot = (0.08 if is_even else 1.0) / (k ** 1.05)
            a_warm = 1.0 / (k ** 1.92)
            amp = (1.0 - warmth) * a_robot + warmth * a_warm
            h_dec = (decay_hi ** (0.45 * (k - 1))) if k > 1 else 1.0
            sig += amp * h_dec * np.sin(k * phase)

        is_low = f_target < 125.0
        env = fade_in * arrive * solo_pocket * (decay_lo if is_low else (0.30 * decay_lo + 0.70 * decay_hi))
        # Diverge -> Converge stereo spread on bed!
        diverge_w = 0.18 + 0.82 * np.sin(math.pi * np.clip(t / 4.2, 0.0, 1.0)) * 0.75 + 0.25 * warmth
        pan = ((vi % 2) * 2 - 1) * (0.14 if is_low else rng.uniform(0.32, 0.90)) * np.clip(diverge_w, 0.15, 1.0)
        ang = (pan + 1.0) * 0.25 * math.pi
        v = sig * env * weight
        stereo[0] += v * np.cos(ang)
        stereo[1] += v * np.sin(ang)

    out = (stereo / (len(voices) * 0.52)).astype(np.float32)

    # Parametric vocal-formant morph (cold narrow synth -> warm human "ooo" cradle!)
    res = np.zeros_like(out)
    w32 = warmth.astype(np.float32)
    for ch in range(2):
        sub = lowpass(out[ch], 175.0) * 0.90
        cold = highpass(lowpass(out[ch], 2400.0), 220.0) * 0.55
        choir = (
            biquad_bandpass(out[ch], 350.0, 115.0) * 1.05
            + biquad_bandpass(out[ch], 800.0, 175.0) * 0.60
        )
        y = sub + (1.0 - w32) * cold + w32 * choir
        y = peaking_eq(y, 2000.0, -5.0, q=0.75)
        res[ch] = y

    # Normalize bed stem cleanly to -6 dBFS peak so both offline & WebAudio live mix scale evenly
    pk = float(np.max(np.abs(res))) + 1e-12
    res = res * (0.50 / pk)
    fo = int(SR * 0.16)
    res[:, -fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[None, :]
    return res.astype(np.float32)


# =============================================================================
# Offline 5.00-Second Studio Master Builder (Matches Live Parametric Defaults!)
# =============================================================================

# Harmonic trajectory for Diverge -> Converge pitch modulation (cool A-sus -> warm D major!)
CLOUD_NOTES = ["A2", "E3", "B3", "C#4", "A3", "E3", "D3", "A3", "F#3", "D3", "A2", "F#3", "D3", "A3", "F#3", "D3", "A3", "F#3"]


# Priority ranks (1..18) so ANY voice count (4..18) picks the most iconic words in semantic order!
ADJ_PRIORITY = {
    "Fast": 1, "Precise": 5, "Logical": 7, "Vast": 15, "Tireless": 9, "Sharp": 13,
    "Endless": 16, "Curious": 2, "Searching": 8, "Learning": 14, "Dreaming": 6,
    "Listening": 12, "Fragile": 10, "Tender": 3, "Warm": 11, "Kind": 17, "Alive": 4, "Real": 18,
}
NOUN_PRIORITY = {
    "Machine": 1, "Computer": 5, "Code": 9, "Signal": 14, "Tool": 2, "Engine": 15,
    "Mirror": 8, "Voice": 16, "Guide": 10, "Teacher": 13, "Partner": 12, "Neighbor": 18,
    "Companion": 6, "Friend": 3, "Sister": 11, "Brother": 7, "Lover": 4, "Soul": 17,
}


def select_by_priority(items: list[dict], count: int, prio_map: dict[str, int]) -> list[dict]:
    """Pick the `count` highest-priority iconic words, preserving Machine -> Human order."""
    indexed = list(enumerate(items))
    chosen = sorted(indexed, key=lambda pair: prio_map.get(pair[1]["word"], 99))[:count]
    chosen.sort(key=lambda pair: pair[0])
    return [pair[1] for pair in chosen]


def place_clip(bus: np.ndarray, send: np.ndarray, mono: np.ndarray, t_start: float, pan: float, gain_db: float, rev: float) -> None:
    st = pan_stereo(mono * (10.0 ** (gain_db / 20.0)), pan)
    si = int(round(t_start * SR))
    if si < 0:
        st = st[:, -si:]
        si = 0
    if 0 <= si < bus.shape[1]:
        cl = min(st.shape[1], bus.shape[1] - si)
        bus[:, si:si + cl] += st[:, :cl]
        send[:, si:si + cl] += st[:, :cl] * rev


def build_5s_exploration(
    *,
    structure: str,         # "adj_bridge" ("AI is ___ is Human") | "noun_spectrum" ("AI" -> nouns -> "Human")
    with_soundtrack: bool,
    word_bank: dict,
    ais: list[dict],
    humans: list[dict],
    bed_5s: np.ndarray,
    ir: np.ndarray,
    root: Path,
    solo_speaker: str = "Lily",
    n_voices: int = 12,
) -> np.ndarray:
    """
    Compose an exact 5.00-second Diverge -> Converge studio master settling dead-on at t = 4.00s!
    """
    n = int(SR * DUR_5S)
    v_dry = np.zeros((2, n), dtype=np.float32)
    v_send = np.zeros((2, n), dtype=np.float32)

    by_conn = {c["slug"]: c for c in word_bank["connectors"]}
    by_a = {e["name"]: e for e in ais}
    by_h = {e["name"]: e for e in humans}

    sp_key = solo_speaker.lower()
    if structure == "adj_bridge":
        c_open = by_conn[f"c03_{sp_key}_ai_is"] if sp_key == "lily" else by_conn[f"c05_{sp_key}_ai_is"] if sp_key == "brian" else by_conn["c01_sarah_ai_is"]
        c_close = by_conn[f"c04_{sp_key}_is_human"] if sp_key == "lily" else by_conn[f"c06_{sp_key}_is_human"] if sp_key == "brian" else by_conn["c02_sarah_is_human"]

        # 1. SOLO ROBOTIC OPENING: "AI is" (0.04s -> 0.66s, single voice, center mono, unmistakable robot!)
        raw_open = load_audio_with_atempo(root / c_open["file"], 1.0)
        ai_end = c_open["words"]["is"][1]
        seg_open = raw_open[0:int(min(len(raw_open), (ai_end + 0.04) * SR))]
        seg_open = rubberband_pitch_tempo(seg_open, tempo=1.18, semitones=0.0, preserve_formant=True)
        # Bold crisp 24-band vocoder + comb hybrid so "AI is" is 100% robotic AND razor-clear!
        voc_o = process_voice_vocoder(seg_open, robot_amt=0.92, carrier_hz=146.83)
        cmb_o = process_voice_only_robotic(seg_open, robot_amt=0.95, comb_hz=146.83)
        seg_open = 0.55 * voc_o + 0.45 * cmb_o
        seg_open = normalize_speech_rms(seg_open, 0.02, max(0.18, len(seg_open) / SR - 0.04), target_rms=0.145)
        seg_open = soft_tame_peaks(seg_open, 3.0)
        seg_open = apply_edge_fades(seg_open, fade_in_ms=10.0, fade_out_ms=42.0)
        place_clip(v_dry, v_send, seg_open, t_start=0.04, pan=0.0, gain_db=+4.2, rev=0.08)

        cloud_items = select_by_priority(word_bank["adjectives"], n_voices, ADJ_PRIORITY)
        t_cloud_start = 0.66
        t_cloud_end = 3.12

        # 3. SOLO WARM CLOSING: "is human." -> "Human" lands DEAD-ON at t = 4.00s!
        raw_close = load_audio_with_atempo(root / c_close["file"], 1.0)
        t_hum_rel = c_close["words"]["human"][0]  # ~0.244s for Lily
        seg_close = raw_close[0:int(min(len(raw_close), (c_close["speech_end"] + 0.25) * SR))]
        seg_close = highpass(seg_close, 82.0)
        seg_close = peaking_eq(seg_close, 250.0, -1.8, q=1.1)
        seg_close = normalize_speech_rms(seg_close, 0.02, max(0.25, len(seg_close) / SR - 0.14), target_rms=0.140)
        seg_close = soft_tame_peaks(seg_close, 3.2)
        seg_close = apply_edge_fades(seg_close, fade_in_ms=14.0, fade_out_ms=120.0)
        # Align so "human" begins at 3.92s (vowel peak right at t = 4.00s!)
        place_clip(v_dry, v_send, seg_close, t_start=3.92 - t_hum_rel, pan=0.0, gain_db=+3.4, rev=0.42)

    else:
        # Structure B: Solo Robotic "AI." -> [machine..computer..tool..friend..brother..lover] -> Solo Warm "Human."
        e_ai = by_a[solo_speaker]
        e_hum = by_h[solo_speaker]

        # 1. SOLO ROBOTIC OPENING: "AI." (0.04s -> 0.48s, single voice, center mono!)
        raw_ai = load_audio_with_atempo(root / e_ai["file"], 1.0)
        seg_ai = raw_ai[0:int(min(len(raw_ai), (e_ai["speech_end"] + 0.06) * SR))]
        seg_ai = rubberband_pitch_tempo(seg_ai, tempo=1.06, semitones=0.0, preserve_formant=True)
        voc_a = process_voice_vocoder(seg_ai, robot_amt=0.92, carrier_hz=146.83)
        cmb_a = process_voice_only_robotic(seg_ai, robot_amt=0.95, comb_hz=146.83)
        seg_ai = 0.55 * voc_a + 0.45 * cmb_a
        seg_ai = normalize_speech_rms(seg_ai, 0.02, max(0.16, len(seg_ai) / SR - 0.04), target_rms=0.145)
        seg_ai = soft_tame_peaks(seg_ai, 3.0)
        seg_ai = apply_edge_fades(seg_ai, fade_in_ms=10.0, fade_out_ms=42.0)
        place_clip(v_dry, v_send, seg_ai, t_start=0.04, pan=0.0, gain_db=+4.4, rev=0.08)

        cloud_items = select_by_priority(word_bank["nouns"], n_voices, NOUN_PRIORITY)
        t_cloud_start = 0.54
        t_cloud_end = 3.24

        # 3. SOLO WARM CLOSING: "Human." landing DEAD-ON at t = 4.00s (single natural human voice!)
        raw_h = load_audio_with_atempo(root / e_hum["file"], 1.0)
        s0_h = max(0.0, e_hum["speech_start"] - 0.02)
        seg_h = raw_h[int(s0_h * SR):int(min(len(raw_h), (e_hum["speech_end"] + 0.25) * SR))]
        seg_h = rubberband_pitch_tempo(seg_h, tempo=0.94, semitones=0.0, preserve_formant=True)
        seg_h = highpass(seg_h, 82.0)
        seg_h = peaking_eq(seg_h, 250.0, -1.8, q=1.1)
        seg_h = normalize_speech_rms(seg_h, 0.02, max(0.20, len(seg_h) / SR - 0.14), target_rms=0.142)
        seg_h = soft_tame_peaks(seg_h, 3.2)
        seg_h = apply_edge_fades(seg_h, fade_in_ms=14.0, fade_out_ms=120.0)
        place_clip(v_dry, v_send, seg_h, t_start=3.90, pan=0.0, gain_db=+3.6, rev=0.44)

    # 2. DIVERGE -> CONVERGE STAGGERED WORD CLOUD (0.54/0.66s -> 3.36/3.26s)
    # Stereo pan diverges wide in the middle (sin(pi*u)) then pulls tightly back to center!
    # Timbre morphs smoothly from robotic (0.88) -> pure natural warm human voice (0.00)!
    # Pitch gently modulates voices into musical convergence (stronger when without soundtrack!)
    pitch_amt = 0.45 if with_soundtrack else 0.85
    m = len(cloud_items)
    for idx, item in enumerate(cloud_items):
        u = idx / max(1, m - 1)  # 0.0 (first word) -> 1.0 (last word)
        # Slightly denser in the divergent center, spacious at edges!
        t_pos = t_cloud_start + u * (t_cloud_end - t_cloud_start)
        robot_amt = max(0.0, (1.0 - u) ** 1.25 * 0.88)

        # Diverge -> Converge stereo envelope: narrow -> wide +-0.88 -> narrow!
        arch = math.sin(math.pi * u)
        side = -1.0 if (idx % 2 == 0) else +1.0
        pan = side * (0.14 + 0.76 * arch)

        # Tempo slightly brisker in dense middle so every word lands cleanly BEFORE 3.82s!
        word_tempo = 1.06 + 0.12 * arch if m >= 10 else 1.02

        raw_w = load_audio_with_atempo(root / item["file"], 1.0)
        s0 = max(0.0, item["speech_start"] - 0.015)
        s1 = min(len(raw_w) / SR, item["speech_end"] + 0.10)
        seg = raw_w[int(s0 * SR):int(s1 * SR)]

        # Subtle musical pitch modulation toward converging D-major chord tones!
        target_note = CLOUD_NOTES[idx % len(CLOUD_NOTES)]
        target_hz = NOTES[target_note]
        f0 = float(item.get("f0_hz", 165.0))
        raw_st = 12.0 * math.log2(target_hz / max(75.0, f0))
        # Wrap by octaves so shift stays ultra-natural within [-5, +5] semitones!
        while raw_st > 5.0:
            raw_st -= 12.0
        while raw_st < -5.0:
            raw_st += 12.0
        semi = raw_st * pitch_amt

        seg = rubberband_pitch_tempo(seg, tempo=word_tempo, semitones=semi, preserve_formant=True)
        if robot_amt > 0.03:
            seg = process_voice_only_robotic(seg, robot_amt=robot_amt, comb_hz=target_hz)
        seg = highpass(seg, 88.0)
        seg = peaking_eq(seg, 260.0, -2.2, q=1.1)
        seg = normalize_speech_rms(seg, 0.02, max(0.14, len(seg) / SR - 0.04), target_rms=0.105)
        seg = soft_tame_peaks(seg, 3.2)
        seg = apply_edge_fades(seg, fade_in_ms=12.0, fade_out_ms=65.0)

        # Gentle envelope: slightly softer in peak overlap so stacking never spikes or screams!
        density_trim = -2.2 * arch if m >= 10 else -1.0 * arch
        # Make sure the final words (e.g. "lover", "real") stay clear & warm before solo "Human"!
        gain_db = -1.6 + density_trim
        rev = 0.14 + (1.0 - robot_amt) * 0.28
        place_clip(v_dry, v_send, seg, t_start=t_pos, pan=pan, gain_db=gain_db, rev=rev)

    # Pure-voice harmonic pitch cushion ONLY for the NO-SOUNDTRACK explorations (11 & 13)
    # Made 100% from subtle stretched human voice humming D3/A2/F#3 softly into t=4.0s!
    if not with_soundtrack:
        h_lily = by_h["Lily"]
        h_sarah = by_h["Sarah"]
        h_ren = by_h["Ren"]
        voice_inst_notes = [
            (h_ren,   "A2",  0.80, 3.60, -0.35, -13.5, 900.0),
            (h_lily,  "D3",  1.35, 3.30, +0.35, -13.5, 1150.0),
            (h_sarah, "F#3", 2.00, 2.75, -0.25, -14.0, 1250.0),
        ]
        for ent, note, ts, dur_pad, pan, gdb, lp in voice_inst_notes:
            raw_p = load_audio_with_atempo(root / ent["file"], 1.0)
            d_sp = ent["speech_end"] - ent["speech_start"]
            core = raw_p[int((ent["speech_start"] + d_sp * 0.15) * SR):int((ent["speech_start"] + d_sp * 0.85) * SR)]
            f0_map = {"Ren": 111.6, "Lily": 150.0, "Sarah": 184.5}
            st_shift = 12.0 * math.log2(NOTES[note] / f0_map[ent["name"]])
            grain = rubberband_pitch_tempo(core, tempo=0.45, semitones=st_shift, preserve_formant=True, long_window=True)
            gn = len(grain)
            gw = grain * np.hanning(gn).astype(np.float32)
            tn = max(gn, int(dur_pad * SR))
            pad = np.zeros(tn, dtype=np.float32)
            step = max(1, int(gn * 0.36))
            pos = 0
            while pos < tn:
                cl = min(gn, tn - pos)
                pad[pos:pos + cl] += gw[:cl]
                pos += step
            pad = lowpass(highpass(pad, 85.0), lp)
            a_n, r_n = int(tn * 0.35), int(tn * 0.35)
            env = np.ones(tn, dtype=np.float32)
            env[:a_n] = 0.5 - 0.5 * np.cos(np.linspace(0, math.pi, a_n, dtype=np.float32))
            env[-r_n:] = 0.5 + 0.5 * np.cos(np.linspace(0, math.pi, r_n, dtype=np.float32))
            pad = pad * env
            pad = pad * (0.085 / (float(np.sqrt(np.mean(pad * pad) + 1e-12))))
            place_clip(v_dry, v_send, pad, t_start=ts, pan=pan, gain_db=gdb, rev=0.40)

    # Natural room space + clean 5.00s truncation & fade
    wet = convolve_stereo(v_send + (bed_5s * 0.38 if with_soundtrack else 0.0), ir)
    if with_soundtrack:
        mix = v_dry * 0.96 + bed_5s * 0.36 + wet * 0.32
    else:
        mix = v_dry * 0.98 + wet * 0.28

    out = gentle_master(mix, target_peak_db=-2.0)
    # Clean crisp 0.25s settle fade at exact 5.00s end!
    fo = int(SR * 0.25)
    out[:, -fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[None, :]
    return out.astype(np.float32)


# =============================================================================
# Interactive Live Parametric HTML Template (Decomposed Word Engine + 01..13 Nav)
# =============================================================================

PARAMETRIC_HTML_TEMPLATE = r"""<!DOCTYPE html>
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
      padding: 22px 30px;
      gap: 14px;
    }

    header {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 16px;
    }

    .title-block h1 {
      font-size: 13px;
      font-weight: 700;
      letter-spacing: 0.24em;
      text-transform: uppercase;
    }

    .title-block .sub {
      margin-top: 5px;
      font-size: 11px;
      letter-spacing: 0.1em;
      opacity: 0.85;
      text-transform: uppercase;
    }

    .badge {
      font-size: 10px;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      border: 1px solid rgba(255, 255, 255, 0.6);
      padding: 5px 10px;
      white-space: nowrap;
    }

    main {
      flex: 1;
      display: flex;
      flex-direction: column;
      justify-content: center;
      align-items: center;
      gap: 14px;
      max-width: 1040px;
      width: 100%;
      margin: 0 auto;
      min-height: 0;
    }

    .viz-wrap {
      position: relative;
      width: 100%;
      height: 200px;
      border-top: 1px solid rgba(255, 255, 255, 0.4);
      border-bottom: 1px solid rgba(255, 255, 255, 0.4);
      cursor: pointer;
    }

    canvas { display: block; width: 100%; height: 100%; }

    .timeline-row {
      width: 100%;
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 10.5px;
      letter-spacing: 0.11em;
      opacity: 0.88;
    }

    .controls-grid {
      width: 100%;
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 10px 22px;
      padding: 12px 16px;
      border: 1px solid rgba(255, 255, 255, 0.35);
      background: rgba(255, 255, 255, 0.05);
    }

    .ctrl {
      display: flex;
      flex-direction: column;
      gap: 5px;
    }

    .ctrl-head {
      display: flex;
      justify-content: space-between;
      font-size: 10px;
      letter-spacing: 0.13em;
      text-transform: uppercase;
      opacity: 0.92;
    }

    .ctrl-val { font-weight: 700; }

    input[type="range"] {
      -webkit-appearance: none;
      appearance: none;
      width: 100%;
      height: 2px;
      background: rgba(255, 255, 255, 0.4);
      outline: none;
      cursor: pointer;
    }

    input[type="range"]::-webkit-slider-thumb {
      -webkit-appearance: none;
      appearance: none;
      width: 11px;
      height: 11px;
      background: #FFFFFF;
      border: none;
      cursor: pointer;
    }

    input[type="range"]::-moz-range-thumb {
      width: 11px;
      height: 11px;
      background: #FFFFFF;
      border: none;
      border-radius: 0;
      cursor: pointer;
    }

    .toolbar {
      width: 100%;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 10px;
    }

    .actions, .pills { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }

    button {
      appearance: none;
      border: 1px solid #FFFFFF;
      background: #1A6DFF;
      color: #FFFFFF;
      font-family: inherit;
      font-size: 10.5px;
      font-weight: 700;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      padding: 8px 16px;
      border-radius: 0;
      cursor: pointer;
      transition: background 0.12s ease, color 0.12s ease;
    }

    button.sub-btn {
      border-color: rgba(255, 255, 255, 0.5);
      padding: 6px 10px;
      font-size: 10px;
      font-weight: 600;
    }

    button:hover, button.active { background: #FFFFFF; color: #1A6DFF; border-color: #FFFFFF; }

    .pill-label {
      font-size: 9.5px;
      letter-spacing: 0.14em;
      opacity: 0.72;
      text-transform: uppercase;
      margin-right: 2px;
    }

    .desc {
      max-width: 820px;
      text-align: center;
      font-size: 11.5px;
      line-height: 1.55;
      letter-spacing: 0.025em;
      opacity: 0.9;
    }

    footer {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 10px;
      font-size: 10.5px;
      letter-spacing: 0.11em;
    }

    nav { display: flex; gap: 5px; flex-wrap: wrap; }

    nav a {
      color: #FFFFFF;
      text-decoration: none;
      padding: 4px 8px;
      border: 1px solid rgba(255, 255, 255, 0.35);
      opacity: 0.65;
      transition: all 0.12s ease;
    }

    nav a:hover { opacity: 1; border-color: #FFFFFF; }

    nav a.current {
      opacity: 1;
      background: #FFFFFF;
      color: #1A6DFF;
      border-color: #FFFFFF;
      font-weight: 700;
    }

    .meta-right { opacity: 0.72; font-size: 10px; text-transform: uppercase; }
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
      <div id="viz-wrap" class="viz-wrap" title="Click to play from start">
        <canvas id="viz"></canvas>
      </div>

      <div class="timeline-row">
        <span id="time-cur">0.00s</span>
        <span id="live-status">5.00s REEL · SETTLE AT t=4.00s · DIVERGE → CONVERGE</span>
        <span>5.00s</span>
      </div>

      <div class="controls-grid">
        <label class="ctrl">
          <span class="ctrl-head"><span>Voices (Cloud)</span><span class="ctrl-val" id="v-voices">12</span></span>
          <input id="sl-voices" type="range" min="4" max="18" step="1" value="__DEF_VOICES__" />
        </label>
        <label class="ctrl">
          <span class="ctrl-head"><span>Blend / Overlap</span><span class="ctrl-val" id="v-blend">55%</span></span>
          <input id="sl-blend" type="range" min="0" max="100" step="1" value="__DEF_BLEND__" />
        </label>
        <label class="ctrl">
          <span class="ctrl-head"><span>Robotic → Human</span><span class="ctrl-val" id="v-robot">88%</span></span>
          <input id="sl-robot" type="range" min="0" max="100" step="1" value="__DEF_ROBOT__" />
        </label>
        <label class="ctrl">
          <span class="ctrl-head"><span>Pitch Instrument</span><span class="ctrl-val" id="v-pitch">50%</span></span>
          <input id="sl-pitch" type="range" min="0" max="100" step="1" value="__DEF_PITCH__" />
        </label>
        <label class="ctrl">
          <span class="ctrl-head"><span>Soundtrack Bed</span><span class="ctrl-val" id="v-bed">0%</span></span>
          <input id="sl-bed" type="range" min="0" max="100" step="1" value="__DEF_BED__" />
        </label>
        <label class="ctrl">
          <span class="ctrl-head"><span>Space &amp; Stereo</span><span class="ctrl-val" id="v-space">50%</span></span>
          <input id="sl-space" type="range" min="0" max="100" step="1" value="__DEF_SPACE__" />
        </label>
      </div>

      <div class="toolbar">
        <div class="actions">
          <button id="btn-play">PLAY [SPACE]</button>
          <button id="btn-loop" class="sub-btn">LOOP: OFF</button>
          <button id="btn-export" class="sub-btn">EXPORT 5s WAV</button>
          <button id="btn-reset" class="sub-btn">RESET</button>
        </div>
        <div class="pills">
          <span class="pill-label">ENGINE:</span>
          <button id="mode-live" class="sub-btn active">LIVE PARAMETRIC</button>
          <button id="mode-master" class="sub-btn">STUDIO MASTER</button>
          <span class="pill-label" style="margin-left:8px;">SOLO:</span>
          <button class="sub-btn solo-btn active" data-solo="Lily">LILY</button>
          <button class="sub-btn solo-btn" data-solo="Sarah">SARAH</button>
          <button class="sub-btn solo-btn" data-solo="Brian">BRIAN</button>
        </div>
      </div>

      <p class="desc">__DESC__</p>
    </main>

    <footer>
      <nav aria-label="Sound explorations">
        __NAV_LINKS__
      </nav>
      <div class="meta-right">SPACE PLAY/STOP · R REPLAY · 5.00s EXACT</div>
    </footer>
  </div>

  <script>
    const CONFIG = __CONFIG_JSON__;
    const DUR = 5.0;
    const SETTLE_T = 4.0;
    const CLOUD_NOTES_HZ = [110.0, 164.81, 246.94, 277.18, 220.0, 164.81, 146.83, 220.0, 183.54, 146.83, 110.0, 183.54, 146.83, 220.0, 183.54, 146.83, 220.0, 183.54];

    const canvas = document.getElementById('viz');
    const ctx = canvas.getContext('2d');
    const vizWrap = document.getElementById('viz-wrap');
    const timeCurEl = document.getElementById('time-cur');
    const statusEl = document.getElementById('live-status');
    const btnPlay = document.getElementById('btn-play');
    const btnLoop = document.getElementById('btn-loop');
    const btnExport = document.getElementById('btn-export');
    const btnReset = document.getElementById('btn-reset');
    const btnLive = document.getElementById('mode-live');
    const btnMaster = document.getElementById('mode-master');
    const soloBtns = Array.from(document.querySelectorAll('.solo-btn'));

    const sl = {
      voices: document.getElementById('sl-voices'),
      blend:  document.getElementById('sl-blend'),
      robot:  document.getElementById('sl-robot'),
      pitch:  document.getElementById('sl-pitch'),
      bed:    document.getElementById('sl-bed'),
      space:  document.getElementById('sl-space'),
    };
    const vl = {
      voices: document.getElementById('v-voices'),
      blend:  document.getElementById('v-blend'),
      robot:  document.getElementById('v-robot'),
      pitch:  document.getElementById('v-pitch'),
      bed:    document.getElementById('v-bed'),
      space:  document.getElementById('v-space'),
    };

    let state = {
      mode: 'live',
      solo: 'Lily',
      loop: false,
      playing: false,
      startCtxTime: 0,
      curTime: 0,
    };

    let audioCtx = null;
    let analyser = null;
    let freqData = null;
    let decoded = null;
    let decodingPromise = null;
    let activeNodes = [];
    let stopTimer = null;

    function getParams() {
      return {
        voices: parseInt(sl.voices.value, 10),
        blend:  parseInt(sl.blend.value, 10) / 100,
        robot:  parseInt(sl.robot.value, 10) / 100,
        pitch:  parseInt(sl.pitch.value, 10) / 100,
        bed:    parseInt(sl.bed.value, 10) / 100,
        space:  parseInt(sl.space.value, 10) / 100,
        solo:   state.solo,
      };
    }

    function syncLabels() {
      vl.voices.textContent = sl.voices.value;
      vl.blend.textContent  = `${sl.blend.value}%`;
      vl.robot.textContent  = `${sl.robot.value}%`;
      vl.pitch.textContent  = `${sl.pitch.value}%`;
      vl.bed.textContent    = `${sl.bed.value}%`;
      vl.space.textContent  = `${sl.space.value}%`;
    }
    syncLabels();

    function selectByPriority(arr, count) {
      const chosen = arr.slice().sort((a, b) => (a.prio || 99) - (b.prio || 99)).slice(0, count);
      chosen.sort((a, b) => a.idx - b.idx);
      return chosen;
    }

    function computeSchedule(p) {
      const items = selectByPriority(CONFIG.cloud, p.voices);
      const isAdj = CONFIG.structure === 'adj_bridge';
      const tStart = isAdj ? 0.65 : 0.53;
      const tEnd   = isAdj ? 3.12 : 3.24;
      // Blend tightens/widens cloud spread & overlap density around the middle
      const spanScale = 1.0 - p.blend * 0.24;
      const mid = 0.5 * (tStart + tEnd);
      const half = 0.5 * (tEnd - tStart) * spanScale;
      const t0 = mid - half;
      const t1 = mid + half;

      const events = [];
      events.push({
        kind: 'open',
        label: isAdj ? 'AI is' : 'AI',
        t: 0.04,
        pan: 0,
        robot: p.robot,
        rate: isAdj ? 1.15 : 1.05,
        gain: 1.32,
        dur: isAdj ? 0.64 : 0.44,
      });

      const m = items.length;
      for (let i = 0; i < m; i++) {
        const u = m > 1 ? i / (m - 1) : 0.5;
        const arch = Math.sin(Math.PI * u);
        const side = (i % 2 === 0) ? -1 : 1;
        const pan = side * (0.12 + 0.78 * arch) * (0.35 + 0.65 * p.space);
        const rob = Math.max(0, Math.pow(1 - u, 1.25) * p.robot * 0.92);

        // Musical pitch ratio toward converging D-major chord
        const targetHz = CLOUD_NOTES_HZ[i % CLOUD_NOTES_HZ.length];
        const f0 = items[i].f0 || 165;
        let st = 12 * Math.log2(targetHz / Math.max(75, f0));
        while (st > 5) st -= 12;
        while (st < -5) st += 12;
        const baseTempo = 1.02 + (0.14 * arch * (0.4 + 0.6 * p.blend));
        const pitchRatio = Math.pow(2, (st * p.pitch * 0.65) / 12);
        // Gentle per-voice leveling as cloud grows
        const densityGain = (0.76 - 0.18 * arch) * Math.min(1.0, Math.sqrt(10 / Math.max(4, m)));

        events.push({
          kind: 'cloud',
          idx: items[i].idx,
          label: items[i].word,
          t: t0 + u * (t1 - t0),
          pan,
          robot: rob,
          rate: Math.max(0.75, Math.min(1.42, baseTempo * pitchRatio)),
          gain: densityGain,
          dur: Math.max(0.28, (items[i].speech_end - items[i].speech_start) / baseTempo),
          combHz: targetHz,
          u,
        });
      }

      const closeMeta = CONFIG.solos[p.solo].close;
      const tClose = isAdj ? Math.max(3.52, 3.92 - (closeMeta.t_human || 0.24)) : 3.90;
      events.push({
        kind: 'close',
        label: isAdj ? 'is Human' : 'Human',
        t: tClose,
        tHuman: 3.92,
        pan: 0,
        robot: 0,
        rate: isAdj ? 1.0 : 0.94,
        gain: 1.28,
        dur: 0.68,
      });

      return events;
    }

    function b64ToArrayBuffer(b64) {
      const bin = atob(b64);
      const len = bin.length;
      const bytes = new Uint8Array(len);
      for (let i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
      return bytes.buffer;
    }

    function makeRoomIR(ac, rt60 = 1.7) {
      const sr = ac.sampleRate;
      const len = Math.floor(sr * 1.9);
      const buf = ac.createBuffer(2, len, sr);
      for (let ch = 0; ch < 2; ch++) {
        const d = buf.getChannelData(ch);
        let lp = 0;
        let seed = 1337 + ch * 7919;
        for (let i = 0; i < len; i++) {
          seed = (seed * 16807) % 2147483647;
          const rnd = (seed / 1073741824) - 1;
          const env = Math.exp(-6.9078 * (i / sr) / rt60);
          lp = lp * 0.62 + rnd * 0.38;
          d[i] = lp * env * 0.38;
        }
      }
      return buf;
    }

    function makeBitCrushCurve(bits) {
      const n = 2048;
      const curve = new Float32Array(n);
      const steps = Math.pow(2, Math.max(3, bits));
      for (let i = 0; i < n; i++) {
        const x = (i * 2) / n - 1;
        curve[i] = Math.round(x * steps) / steps;
      }
      return curve;
    }

    async function ensureDecoded(ac) {
      if (decoded) return decoded;
      if (decodingPromise) return decodingPromise;
      statusEl.textContent = 'DECODING MODULAR VOICE BANK...';
      decodingPromise = (async () => {
        const decodeB64 = (b64) => ac.decodeAudioData(b64ToArrayBuffer(b64));
        const cloudBufs = await Promise.all(CONFIG.cloud.map((c) => decodeB64(c.b64)));
        const solos = {};
        for (const [name, obj] of Object.entries(CONFIG.solos)) {
          solos[name] = {
            open: await decodeB64(obj.open.b64),
            close: await decodeB64(obj.close.b64),
          };
        }
        const bedBuf = await decodeB64(CONFIG.bed_b64);
        const masterBuf = await decodeB64(CONFIG.master_b64);
        decoded = { cloudBufs, solos, bedBuf, masterBuf };
        statusEl.textContent = '5.00s REEL · SETTLE AT t=4.00s · DIVERGE → CONVERGE';
        return decoded;
      })();
      return decodingPromise;
    }

    function scheduleGraph(ac, dest, bufs, p, t0, collect) {
      const master = ac.createGain();
      master.gain.setValueAtTime(0.92, t0);
      // Clean settle fade to 0 right at exact 5.00s!
      master.gain.setValueAtTime(0.92, t0 + 4.74);
      master.gain.linearRampToValueAtTime(0.0001, t0 + DUR);

      const comp = ac.createDynamicsCompressor();
      comp.threshold.value = -10;
      comp.knee.value = 12;
      comp.ratio.value = 3.2;
      comp.attack.value = 0.015;
      comp.release.value = 0.16;

      master.connect(comp);
      comp.connect(dest);

      // Room reverb bus
      const conv = ac.createConvolver();
      conv.buffer = makeRoomIR(ac, 1.55);
      const revGain = ac.createGain();
      revGain.gain.value = 0.10 + p.space * 0.48;
      conv.connect(revGain);
      revGain.connect(master);

      if (state.mode === 'master' && !collect.forceLive) {
        const src = ac.createBufferSource();
        src.buffer = bufs.masterBuf;
        src.connect(dest);
        src.start(t0);
        src.stop(t0 + DUR);
        collect.nodes.push(src);
        return;
      }

      // Optional 5.00s converging soundtrack bed
      if (p.bed > 0.01) {
        const bsrc = ac.createBufferSource();
        bsrc.buffer = bufs.bedBuf;
        const bg = ac.createGain();
        bg.gain.value = p.bed * 0.68;
        bsrc.connect(bg);
        bg.connect(master);
        bsrc.start(t0);
        bsrc.stop(t0 + DUR);
        collect.nodes.push(bsrc);
      }

      const events = computeSchedule(p);
      for (const ev of events) {
        const src = ac.createBufferSource();
        let meta = null;
        if (ev.kind === 'open') {
          src.buffer = bufs.solos[p.solo].open;
          meta = CONFIG.solos[p.solo].open;
        } else if (ev.kind === 'close') {
          src.buffer = bufs.solos[p.solo].close;
          meta = CONFIG.solos[p.solo].close;
        } else {
          src.buffer = bufs.cloudBufs[ev.idx];
          meta = CONFIG.cloud[ev.idx];
        }
        src.playbackRate.value = ev.rate;

        // Parametric Bandwidth Filter (narrow telephone robotic -> warm full-range human!)
        const r = ev.robot;
        const hp = ac.createBiquadFilter();
        hp.type = 'highpass';
        hp.frequency.value = 82 + 310 * Math.pow(r, 1.35);

        const lp = ac.createBiquadFilter();
        lp.type = 'lowpass';
        lp.frequency.value = 14000 * Math.pow(2900 / 14000, Math.pow(r, 1.15));

        src.connect(hp);
        hp.connect(lp);

        let chainOut = lp;

        // Live Robotic Effect Chain (metallic comb resonator + vintage quantizer + ring shimmer)
        if (r > 0.05) {
          const dryG = ac.createGain();
          dryG.gain.value = 1.0 - r * 0.72;
          const wetG = ac.createGain();
          wetG.gain.value = r * 0.85;
          const sum = ac.createGain();

          // Pitch-locked metallic feedback comb resonator!
          const combDelay = ac.createDelay(0.05);
          combDelay.delayTime.value = 1 / Math.max(100, Math.min(360, ev.combHz || 146.83));
          const combFb = ac.createGain();
          combFb.gain.value = 0.72 * Math.pow(r, 0.85);

          const shaper = ac.createWaveShaper();
          shaper.curve = makeBitCrushCurve(4.5 + (1 - r) * 6);
          shaper.oversample = 'none';

          const robBp = ac.createBiquadFilter();
          robBp.type = 'bandpass';
          robBp.frequency.value = 1150;
          robBp.Q.value = 0.85;

          lp.connect(dryG);
          dryG.connect(sum);

          lp.connect(shaper);
          shaper.connect(combDelay);
          combDelay.connect(combFb);
          combFb.connect(combDelay);
          combDelay.connect(robBp);
          robBp.connect(wetG);
          wetG.connect(sum);

          chainOut = sum;
        }

        const pan = ac.createStereoPanner();
        pan.pan.value = Math.max(-1, Math.min(1, ev.pan));

        const g = ac.createGain();
        const at = t0 + ev.t;
        const playDur = Math.min(DUR - ev.t, Math.max(0.22, (meta.speech_end - meta.speech_start + 0.16) / ev.rate));
        g.gain.setValueAtTime(0.0001, at);
        g.gain.linearRampToValueAtTime(ev.gain, at + 0.015);
        g.gain.setValueAtTime(ev.gain, at + Math.max(0.05, playDur - 0.07));
        g.gain.linearRampToValueAtTime(0.0001, at + playDur + 0.05);

        chainOut.connect(pan);
        pan.connect(g);
        g.connect(master);

        // Room send grows warmer as voices shed robotic shell
        const sendG = ac.createGain();
        sendG.gain.value = ev.kind === 'open' ? 0.08 : (ev.kind === 'close' ? 0.50 : (0.14 + (1 - r) * 0.34));
        g.connect(sendG);
        sendG.connect(conv);

        const offset = Math.max(0, (meta.speech_start || 0) - 0.01);
        src.start(at, offset, playDur + 0.08);
        collect.nodes.push(src);
      }
    }

    function stopPlayback() {
      if (stopTimer) { clearTimeout(stopTimer); stopTimer = null; }
      for (const n of activeNodes) {
        try { n.stop(); } catch (_) {}
      }
      activeNodes = [];
      state.playing = false;
      btnPlay.textContent = 'PLAY [SPACE]';
      btnPlay.classList.remove('active');
    }

    async function startPlayback() {
      stopPlayback();
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!audioCtx) {
        audioCtx = new AC();
        analyser = audioCtx.createAnalyser();
        analyser.fftSize = 256;
        analyser.smoothingTimeConstant = 0.78;
        analyser.connect(audioCtx.destination);
        freqData = new Uint8Array(analyser.frequencyBinCount);
      }
      if (audioCtx.state === 'suspended') await audioCtx.resume();
      const bufs = await ensureDecoded(audioCtx);
      const p = getParams();
      const t0 = audioCtx.currentTime + 0.04;
      const collect = { nodes: [], forceLive: false };
      scheduleGraph(audioCtx, analyser, bufs, p, t0, collect);
      activeNodes = collect.nodes;
      state.playing = true;
      state.startCtxTime = t0;
      state.curTime = 0;
      btnPlay.textContent = 'STOP [SPACE]';
      btnPlay.classList.add('active');

      stopTimer = setTimeout(() => {
        if (state.loop) {
          startPlayback();
        } else {
          stopPlayback();
          state.curTime = DUR;
        }
      }, DUR * 1000 + 80);
    }

    function encodeWav(audioBuffer) {
      const numCh = audioBuffer.numberOfChannels;
      const len = audioBuffer.length;
      const sr = audioBuffer.sampleRate;
      const buf = new ArrayBuffer(44 + len * numCh * 2);
      const view = new DataView(buf);
      const writeStr = (o, s) => { for (let i = 0; i < s.length; i++) view.setUint8(o + i, s.charCodeAt(i)); };
      writeStr(0, 'RIFF');
      view.setUint32(4, 36 + len * numCh * 2, true);
      writeStr(8, 'WAVE');
      writeStr(12, 'fmt ');
      view.setUint32(16, 16, true);
      view.setUint16(20, 1, true);
      view.setUint16(22, numCh, true);
      view.setUint32(24, sr, true);
      view.setUint32(28, sr * numCh * 2, true);
      view.setUint16(32, numCh * 2, true);
      view.setUint16(34, 16, true);
      writeStr(36, 'data');
      view.setUint32(40, len * numCh * 2, true);
      const chs = Array.from({ length: numCh }, (_, c) => audioBuffer.getChannelData(c));
      let pos = 44;
      for (let i = 0; i < len; i++) {
        for (let c = 0; c < numCh; c++) {
          const s = Math.max(-1, Math.min(1, chs[c][i]));
          view.setInt16(pos, s < 0 ? s * 32768 : s * 32767, true);
          pos += 2;
        }
      }
      return new Blob([buf], { type: 'audio/wav' });
    }

    async function exportLiveWav() {
      btnExport.textContent = 'RENDERING...';
      try {
        const AC = window.AudioContext || window.webkitAudioContext;
        if (!audioCtx) audioCtx = new AC();
        const bufs = await ensureDecoded(audioCtx);
        const off = new OfflineAudioContext(2, Math.floor(44100 * DUR), 44100);
        const collect = { nodes: [], forceLive: state.mode === 'live' };
        scheduleGraph(off, off.destination, bufs, getParams(), 0.0, collect);
        const rendered = await off.startRendering();
        const blob = encodeWav(rendered);
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `human_touch_sound___NUM___5s.wav`;
        a.click();
        setTimeout(() => URL.revokeObjectURL(url), 4000);
      } finally {
        btnExport.textContent = 'EXPORT 5s WAV';
      }
    }

    btnPlay.addEventListener('click', () => state.playing ? stopPlayback() : startPlayback());
    vizWrap.addEventListener('click', () => startPlayback());
    btnLoop.addEventListener('click', () => {
      state.loop = !state.loop;
      btnLoop.textContent = state.loop ? 'LOOP: ON' : 'LOOP: OFF';
      btnLoop.classList.toggle('active', state.loop);
    });
    btnExport.addEventListener('click', exportLiveWav);
    btnReset.addEventListener('click', () => {
      sl.voices.value = CONFIG.defaults.voices;
      sl.blend.value  = CONFIG.defaults.blend;
      sl.robot.value  = CONFIG.defaults.robot;
      sl.pitch.value  = CONFIG.defaults.pitch;
      sl.bed.value    = CONFIG.defaults.bed;
      sl.space.value  = CONFIG.defaults.space;
      syncLabels();
      if (state.playing) startPlayback();
    });

    btnLive.addEventListener('click', () => {
      state.mode = 'live';
      btnLive.classList.add('active');
      btnMaster.classList.remove('active');
      if (state.playing) startPlayback();
    });
    btnMaster.addEventListener('click', () => {
      state.mode = 'master';
      btnMaster.classList.add('active');
      btnLive.classList.remove('active');
      if (state.playing) startPlayback();
    });

    for (const b of soloBtns) {
      b.addEventListener('click', () => {
        state.solo = b.dataset.solo;
        for (const x of soloBtns) x.classList.toggle('active', x === b);
        if (state.mode !== 'live') {
          state.mode = 'live';
          btnLive.classList.add('active');
          btnMaster.classList.remove('active');
        }
        if (state.playing) startPlayback();
      });
    }

    for (const el of Object.values(sl)) {
      el.addEventListener('input', () => {
        syncLabels();
        if (state.mode !== 'live') {
          state.mode = 'live';
          btnLive.classList.add('active');
          btnMaster.classList.remove('active');
        }
      });
    }

    window.addEventListener('keydown', (e) => {
      if (e.code === 'Space') { e.preventDefault(); state.playing ? stopPlayback() : startPlayback(); }
      else if (e.key === 'r' || e.key === 'R') { e.preventDefault(); startPlayback(); }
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
      if (state.playing && audioCtx) {
        state.curTime = Math.max(0, Math.min(DUR, audioCtx.currentTime - state.startCtxTime));
      }
      const cur = state.curTime;
      const prog = cur / DUR;
      timeCurEl.textContent = `${cur.toFixed(2)}s`;

      ctx.clearRect(0, 0, w, h);

      // Diverge -> Converge geometric envelope guide lines (0.0s -> 4.0s)
      const midY = h * 0.50;
      const xSettle = (SETTLE_T / DUR) * w;
      const p = getParams();
      const spreadH = h * (0.16 + 0.24 * p.space);

      ctx.strokeStyle = 'rgba(255,255,255,0.22)';
      ctx.lineWidth = 1;
      for (const sgn of [-1, 1]) {
        ctx.beginPath();
        for (let i = 0; i <= 80; i++) {
          const frac = i / 80;
          const tx = frac * SETTLE_T;
          const x = (tx / DUR) * w;
          const env = Math.sin(Math.PI * Math.max(0, Math.min(1, (tx - 0.35) / 3.35)));
          const y = midY + sgn * Math.max(0, env) * spreadH;
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }

      // Vertical settle marker at t = 4.00s
      ctx.strokeStyle = 'rgba(255,255,255,0.55)';
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(Math.round(xSettle) + 0.5, 0);
      ctx.lineTo(Math.round(xSettle) + 0.5, h);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = 'rgba(255,255,255,0.85)';
      ctx.font = '10px ui-monospace, monospace';
      ctx.fillText('4.00s SETTLE', xSettle + 6, 14);
      ctx.fillText('0.00s SOLO', 6, 14);

      // Draw decomposed word events across the diverge -> converge field
      const events = computeSchedule(p);
      for (const ev of events) {
        const x = (ev.t / DUR) * w;
        const bw = Math.max(8, (ev.dur / DUR) * w);
        const y = midY + ev.pan * (h * 0.38);
        const active = state.playing && cur >= ev.t && cur <= ev.t + ev.dur + 0.12;
        const passed = cur >= ev.t;

        ctx.fillStyle = active
          ? '#FFFFFF'
          : (passed ? 'rgba(255,255,255,0.72)' : 'rgba(255,255,255,0.30)');
        const barH = ev.kind === 'cloud' ? 3 : 6;
        ctx.fillRect(x, y - barH / 2, bw, barH);

        ctx.font = ev.kind === 'cloud' ? '9.5px ui-monospace, monospace' : 'bold 11px ui-monospace, monospace';
        ctx.fillStyle = active ? '#FFFFFF' : (passed ? 'rgba(255,255,255,0.82)' : 'rgba(255,255,255,0.48)');
        ctx.fillText(ev.label.toUpperCase(), x, y - (ev.kind === 'cloud' ? 6 : 9));
      }

      // Live FFT spectrum strip along bottom
      if (analyser && state.playing && freqData) {
        analyser.getByteFrequencyData(freqData);
        const bins = 48;
        const bw = w / bins;
        ctx.fillStyle = 'rgba(255,255,255,0.22)';
        for (let b = 0; b < bins; b++) {
          const bh = Math.round((freqData[b] / 255) * 24);
          ctx.fillRect(Math.floor(b * bw), h - bh, Math.max(2, Math.floor(bw - 2)), bh);
        }
      }

      // Playhead
      ctx.fillStyle = '#FFFFFF';
      ctx.fillRect(Math.round(prog * w), 0, 2, h);
    }

    requestAnimationFrame(draw);
  </script>
</body>
</html>
"""


def nav_html_13(num: int) -> str:
    links = []
    for k in range(1, 14):
        cls = ' class="current"' if k == num else ""
        label = f"{k:02d}"
        links.append(f'<a href="sound_{k}.html"{cls}>{label}</a>')
    return "\n        ".join(links)


def patch_nav_1_to_13(root: Path) -> None:
    for k in range(1, 10):
        p = root / f"sound_{k}.html"
        if not p.exists():
            continue
        html = p.read_text(encoding="utf-8")
        html = re.sub(
            r'(<nav aria-label="Sound explorations">\s*)(.*?)(\s*</nav>)',
            lambda m: m.group(1) + nav_html_13(k) + m.group(3),
            html,
            flags=re.S,
        )
        html = html.replace("1–9 SWITCH", "01–13 EXPLORATIONS").replace("1–8 SWITCH", "01–13 EXPLORATIONS")
        p.write_text(html, encoding="utf-8")


def b64_file(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def build_solo_bundle(structure: str, word_bank: dict, ais: list[dict], humans: list[dict], root: Path) -> dict:
    by_conn = {c["slug"]: c for c in word_bank["connectors"]}
    by_a = {e["name"]: e for e in ais}
    by_h = {e["name"]: e for e in humans}
    solos = {}
    for sp, c_open_slug, c_close_slug in [
        ("Lily",  "c03_lily_ai_is",  "c04_lily_is_human"),
        ("Sarah", "c01_sarah_ai_is", "c02_sarah_is_human"),
        ("Brian", "c05_brian_ai_is", "c06_brian_is_human"),
    ]:
        if structure == "adj_bridge":
            co = by_conn[c_open_slug]
            cc = by_conn[c_close_slug]
            solos[sp] = {
                "open": {
                    "b64": b64_file(root / co["file"]),
                    "speech_start": co["speech_start"],
                    "speech_end": co["words"]["is"][1],
                },
                "close": {
                    "b64": b64_file(root / cc["file"]),
                    "speech_start": cc["speech_start"],
                    "speech_end": cc["speech_end"],
                    "t_human": cc["words"]["human"][0],
                },
            }
        else:
            ea = by_a[sp]
            eh = by_h[sp]
            solos[sp] = {
                "open": {
                    "b64": b64_file(root / ea["file"]),
                    "speech_start": ea["speech_start"],
                    "speech_end": ea["speech_end"],
                },
                "close": {
                    "b64": b64_file(root / eh["file"]),
                    "speech_start": eh["speech_start"],
                    "speech_end": eh["speech_end"],
                    "t_human": 0.0,
                },
            }
    return solos


def main():
    root = Path("/home/stack/repos/temp/fingerprint-qr")
    word_bank = json.loads((root / "audio" / "raw" / "words" / "manifest.json").read_text(encoding="utf-8"))
    ais = json.loads((root / "audio" / "raw" / "ai_only" / "manifest.json").read_text(encoding="utf-8"))
    humans = json.loads((root / "audio" / "raw" / "human_only" / "manifest.json").read_text(encoding="utf-8"))

    exp_dir = root / "audio" / "explorations"
    exp_dir.mkdir(parents=True, exist_ok=True)

    ir = make_cathedral_ir(rt60=1.8, seed=107)

    # 1. Synthesize & save shared 5.00s converging soundtrack stem
    bed_5s = synthesize_5s_bed(seed=101)
    bed_wav = exp_dir / "bed_5s.wav"
    bed_mp3 = exp_dir / "bed_5s.mp3"
    export_wav_and_mp3(bed_5s, bed_wav, bed_mp3)
    bed_b64 = b64_file(bed_mp3)
    print(f"Rendered 5.00s soundtrack stem: {bed_mp3.name} ({bed_mp3.stat().st_size/1024:.1f} KB)")
    print_rms_profile(bed_5s, "bed_5s")

    # Pre-encode modular cloud banks (with curated semantic priority ranks!)
    adj_cloud = [
        {
            "idx": i,
            "prio": ADJ_PRIORITY.get(it["word"], 99),
            "word": it["word"],
            "speaker": it["speaker"],
            "f0": it["f0_hz"],
            "speech_start": it["speech_start"],
            "speech_end": it["speech_end"],
            "b64": b64_file(root / it["file"]),
        }
        for i, it in enumerate(word_bank["adjectives"])
    ]
    noun_cloud = [
        {
            "idx": i,
            "prio": NOUN_PRIORITY.get(it["word"], 99),
            "word": it["word"],
            "speaker": it["speaker"],
            "f0": it["f0_hz"],
            "speech_start": it["speech_start"],
            "speech_end": it["speech_end"],
            "b64": b64_file(root / it["file"]),
        }
        for i, it in enumerate(word_bank["nouns"])
    ]
    solos_adj = build_solo_bundle("adj_bridge", word_bank, ais, humans, root)
    solos_noun = build_solo_bundle("noun_spectrum", word_bank, ais, humans, root)

    specs = [
        (
            10,
            "adj_bridge",
            True,
            "“AI is [Adjectives] is Human” · With 5s Soundtrack",
            "5.00s · SETTLE t=4.00s · WITH SOUNDTRACK",
            "Single robotic voice opens “AI is”, diverges into staggered diverse voices uttering machine-to-human adjectives (fast → precise → logical → tireless → curious → searching → dreaming → fragile → tender → alive) over a gentle 5s converging vocal-formant bed, and resolves to a single warm “is Human” landing at t=4.00s.",
            {"voices": 10, "blend": 55, "robot": 88, "pitch": 45, "bed": 65, "space": 50},
        ),
        (
            11,
            "adj_bridge",
            False,
            "“AI is [Adjectives] is Human” · Pure Voices (No Soundtrack)",
            "5.00s · SETTLE t=4.00s · PURE VOICES ONLY",
            "Same “AI is [adjectives] is Human” diverge→converge structure with zero external soundtrack: pitch-modulated voices act as harmonic instruments pulling out of robotic precision into warm D-major convergence, landing cleanly on solo “Human” at t=4.00s.",
            {"voices": 10, "blend": 58, "robot": 88, "pitch": 78, "bed": 0, "space": 52},
        ),
        (
            12,
            "noun_spectrum",
            True,
            "“AI” → [Machine … Tool … Friend … Lover] → “Human” · With Soundtrack",
            "5.00s · SETTLE t=4.00s · NOUN SPECTRUM + BED",
            "Single robotic voice utters “AI”, diverges across a semantic & acoustic spectrum of nouns (machine → computer → code → tool → mirror → guide → companion → friend → brother → lover) over the converging 5s bed, and settles on solo warm “Human” at t=4.00s.",
            {"voices": 10, "blend": 55, "robot": 88, "pitch": 45, "bed": 65, "space": 52},
        ),
        (
            13,
            "noun_spectrum",
            False,
            "“AI” → [Machine … Tool … Friend … Lover] → “Human” · Pure Voices",
            "5.00s · SETTLE t=4.00s · NOUN SPECTRUM · NO BED",
            "Pure-voice noun spectrum (no soundtrack): solo robotic “AI” fractures into pitch-modulated diverse voices tracing machine → computer → code → tool → mirror → guide → companion → friend → brother → lover, pulling inward to land on one intimate human voice saying “Human” at t=4.00s.",
            {"voices": 10, "blend": 58, "robot": 88, "pitch": 80, "bed": 0, "space": 54},
        ),
    ]

    for num, structure, with_bed, title, tag, desc, defs in specs:
        stereo = build_5s_exploration(
            structure=structure,
            with_soundtrack=with_bed,
            word_bank=word_bank,
            ais=ais,
            humans=humans,
            bed_5s=bed_5s,
            ir=ir,
            root=root,
            solo_speaker="Lily",
            n_voices=defs["voices"],
        )
        wav_p = exp_dir / f"sound_{num}.wav"
        mp3_p = exp_dir / f"sound_{num}.mp3"
        export_wav_and_mp3(stereo, wav_p, mp3_p)

        cfg = {
            "structure": structure,
            "defaults": defs,
            "cloud": adj_cloud if structure == "adj_bridge" else noun_cloud,
            "solos": solos_adj if structure == "adj_bridge" else solos_noun,
            "bed_b64": bed_b64,
            "master_b64": b64_file(mp3_p),
        }

        html = (
            PARAMETRIC_HTML_TEMPLATE
            .replace("__NUM__", f"{num:02d}")
            .replace("__TITLE__", title)
            .replace("__TAG__", tag)
            .replace("__DESC__", desc)
            .replace("__DEF_VOICES__", str(defs["voices"]))
            .replace("__DEF_BLEND__", str(defs["blend"]))
            .replace("__DEF_ROBOT__", str(defs["robot"]))
            .replace("__DEF_PITCH__", str(defs["pitch"]))
            .replace("__DEF_BED__", str(defs["bed"]))
            .replace("__DEF_SPACE__", str(defs["space"]))
            .replace("__NAV_LINKS__", nav_html_13(num))
            .replace("__CONFIG_JSON__", json.dumps(cfg, separators=(",", ":")))
        )
        out_html = root / f"sound_{num}.html"
        out_html.write_text(html, encoding="utf-8")
        print(f"sound_{num}.html ({out_html.stat().st_size/1024:5.1f} KB) | dur={stereo.shape[1]/SR:.2f}s | {title}")
        print_rms_profile(stereo, f"sound_{num}")

    patch_nav_1_to_13(root)
    print("Updated 01..13 navigation across sound_1..13.html")


if __name__ == "__main__":
    main()
