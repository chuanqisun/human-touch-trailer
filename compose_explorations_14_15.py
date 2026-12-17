"""
Sound Explorations 14 and 15 for "Human Touch":
  STRICT 5.00-SECOND TIMING · SETTLE AT t = 4.00s
  - Pitch converges UPWARD (low cold mechanical cluster -> luminous elevated D-major-add9)
  - Stereo dimension: LEFT = AI (-1.0) -> sweeps & blooms -> RIGHT = HUMAN (+1.0)
  - Symmetric SPARSE -> DENSE -> SPARSE timing so opening & closing words are crystal clear
  - 64 UNIQUE NON-REPEATING WORDS in BOTH sound_14 (64 unique adjectives) and sound_15 (64 unique nouns)
  - Natural full-utterance solo bookends in sound_14: "AI is fast." -> [4..64 unique adjectives] -> "Kind is human."
  - Solo bookends in sound_15: "AI." -> [4..64 unique nouns] -> "Human."
  - Parametric GAP AFTER AI (-350ms..+400ms), GAP BEFORE HUMAN (-450ms..+400ms), Soundtrack Vol (0..100%)
"""

from __future__ import annotations

import base64
import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np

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
    process_voice_only_robotic,
    rubberband_pitch_tempo,
    soft_tame_peaks,
)


DUR_5S = 5.00
SETTLE_T = 4.00

ASCENDING_HZ = [
    110.00,  # A2
    123.47,  # B2
    146.83,  # D3
    164.81,  # E3
    183.54,  # F#3 (just 5:4)
    220.00,  # A3
    246.94,  # B3
    293.66,  # D4
    329.63,  # E4
    367.08,  # F#4
]

# Iconic core words prioritized first; remaining words fill dyadically across all 64 slots!
ADJ_CORE_FIRST = [
    "Instant", "Precise", "Logical", "Electric", "Tireless", "Sharp", "Vast", "Infinite",
    "Awake", "Curious", "Searching", "Learning", "Dreaming", "Listening", "Hopeful", "Fragile",
    "Vulnerable", "Gentle", "Honest", "Brave", "Tender", "Warm", "Loving", "Present", "Alive", "Real", "Beloved",
]
NOUN_CORE_FIRST = [
    "Machine", "Circuit", "Computer", "Algorithm", "Code", "Signal", "Tool", "Engine",
    "Spark", "Mirror", "Bridge", "Voice", "Memory", "Guide", "Muse", "Teacher",
    "Partner", "Neighbor", "Companion", "Friend", "Sister", "Brother", "Mother", "Father",
    "Child", "Lover", "Heart", "Soul",
]


def build_priority_map(items: list[dict], core_words: list[str]) -> dict[str, int]:
    """
    Assign unique priority ranks 1..64 so ANY subset count (4..64):
      1. Never repeats a single word
      2. Keeps iconic core words across the whole Machine -> Human arc
      3. Fills evenly between them via dyadic binary-subdivision order!
    """
    n = len(items)
    core_set = set(core_words)
    prio: dict[str, int] = {}
    rank = 1
    # Spread core words across the arc by selecting them in dyadic order over core_words!
    core_items = [it["word"] for it in items if it["word"] in core_set]
    rem_items = [it["word"] for it in items if it["word"] not in core_set]

    def dyadic_order(lst: list[str]) -> list[str]:
        if not lst:
            return []
        m = len(lst)
        out_idx = [0]
        if m > 1:
            out_idx.append(m - 1)
        seen = set(out_idx)
        # BFS midpoint subdivision
        queue = [(0, m - 1)]
        while queue:
            a, b = queue.pop(0)
            mid = (a + b) // 2
            if mid not in seen:
                out_idx.append(mid)
                seen.add(mid)
            if mid - a > 1:
                queue.append((a, mid))
            if b - mid > 1:
                queue.append((mid, b))
        for i in range(m):
            if i not in seen:
                out_idx.append(i)
        return [lst[i] for i in out_idx]

    for w in dyadic_order(core_items) + dyadic_order(rem_items):
        prio[w] = rank
        rank += 1
    assert len(prio) == n
    return prio


def select_unique_voices(items: list[dict], count: int, prio_map: dict[str, int]) -> list[dict]:
    """Select `count` UNIQUE words (4..64) in chronological Machine -> Human order — ZERO repeats!"""
    k = max(1, min(len(items), count))
    indexed = list(enumerate(items))
    chosen = sorted(indexed, key=lambda p: prio_map[p[1]["word"]])[:k]
    chosen.sort(key=lambda p: p[0])
    return [p[1] for p in chosen]


def warp_distribution(u: float, dist: float = 0.55) -> float:
    """
    Continuous symmetric voice distribution on [0, 1] satisfying f(0)=0, f(0.5)=0.5, f(1)=1 & f(1-u)=1-f(u):
      - dist = 0.00 (  0%): 100% fully even linear spread
      - dist = 0.55 ( 55%): balanced symmetric sparse -> dense -> sparse
      - dist = 1.00 (100%): extremely concentrated in the exact middle, ultra-clear edges
    """
    if dist <= 0.001:
        return u
    power = 1.0 + 5.8 * (dist ** 1.45)
    pinch = (1.0 - (1.0 - dist) ** 2.4) * 0.985
    x = 2.0 * u - 1.0
    g = 0.5 + 0.5 * (1.0 if x >= 0.0 else -1.0) * (abs(x) ** power)
    return (1.0 - pinch) * u + pinch * g


# =============================================================================
# 5.00s UPWARD-CONVERGING L->R Soundtrack Stem (Low Cold Left -> Radiant High Right!)
# =============================================================================

def synthesize_5s_upward_bed(seed: int = 141) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(SR * DUR_5S)
    t = np.arange(n, dtype=np.float64) / SR

    d3 = 146.832
    tiers = [
        (d3 * 0.50, 2, 0.58),   # D2 warm grounding anchor
        (d3 * 1.00, 4, 0.95),   # D3
        (d3 * 1.50, 4, 0.98),   # A3
        (d3 * 2.00, 4, 1.00),   # D4 radiant center
        (d3 * 2.25, 3, 0.72),   # E4 luminous add9 lift
        (d3 * 2.50, 3, 0.80),   # F#4 pure just major 3rd
        (d3 * 3.00, 3, 0.58),   # A4 airy sunrise halo
    ]

    voices = []
    for f, cnt, w in tiers:
        for k in range(cnt):
            det = (k - (cnt - 1) * 0.5) * 0.0034
            voices.append((f * (1.0 + det), w))

    fade_in = smoothstep(0.0, 0.30, t)
    arrive = 0.44 + 0.56 * smoothstep(0.45, 3.72, t)
    solo_pocket = 1.0 - 0.24 * smoothstep(3.75, 4.10, t)
    decay_hi = 1.0 - smoothstep(3.92, 4.78, t) ** 1.15
    decay_lo = 1.0 - smoothstep(4.20, 4.96, t) ** 1.35

    warmth = smoothstep(0.55, 3.78, t)
    lr_sweep = -0.75 + 1.43 * smoothstep(0.35, 3.85, t)
    bloom_w = 0.45 * np.sin(math.pi * np.clip((t - 0.30) / 3.55, 0.0, 1.0))

    stereo = np.zeros((2, n), dtype=np.float64)
    for vi, (f_target, weight) in enumerate(voices):
        lo_f = min(68.0, f_target * 0.62)
        hi_f = max(lo_f + 4.0, min(138.0, f_target * 0.88))
        f0 = float(rng.uniform(lo_f, hi_f))
        drift = 0.038 * np.sin(2.0 * math.pi * rng.uniform(0.8, 1.6) * t + rng.uniform(0, 6.28))
        g = smoothstep(0.45 + rng.uniform(-0.10, 0.16), 3.82 + rng.uniform(-0.18, 0.04), t) ** 1.18
        vib = 0.0036 * np.sin(2.0 * math.pi * rng.uniform(4.2, 5.2) * t + rng.uniform(0, 6.28)) * g
        freq = np.exp((1.0 - g) * (math.log(f0) + drift) + g * math.log(f_target) + vib)
        phase = 2.0 * math.pi * np.cumsum(freq) / SR + rng.uniform(0, 6.28)

        sig = np.zeros(n, dtype=np.float64)
        max_h = 7 if f_target < 180 else 4
        for k in range(1, max_h + 1):
            is_even = (k % 2 == 0)
            a_robot = (0.08 if is_even else 1.0) / (k ** 1.08)
            a_warm = 1.0 / (k ** 2.05)
            amp = (1.0 - warmth) * a_robot + warmth * a_warm
            h_dec = (decay_hi ** (0.45 * (k - 1))) if k > 1 else 1.0
            sig += amp * h_dec * np.sin(k * phase)

        is_low = f_target < 160.0
        env = fade_in * arrive * solo_pocket * (decay_lo if is_low else (0.35 * decay_lo + 0.65 * decay_hi))

        side = -1.0 if (vi % 2 == 0) else +1.0
        pan = np.clip(lr_sweep + side * bloom_w * rng.uniform(0.35, 1.0), -0.96, 0.96)
        ang = (pan + 1.0) * 0.25 * math.pi
        v = sig * env * weight
        stereo[0] += v * np.cos(ang)
        stereo[1] += v * np.sin(ang)

    out = (stereo / (len(voices) * 0.50)).astype(np.float32)

    res = np.zeros_like(out)
    w32 = warmth.astype(np.float32)
    for ch in range(2):
        sub = lowpass(out[ch], 210.0) * 0.85
        cold = highpass(lowpass(out[ch], 1900.0), 160.0) * 0.58
        choir = (
            biquad_bandpass(out[ch], 430.0, 145.0) * 0.95
            + biquad_bandpass(out[ch], 1020.0, 240.0) * 0.62
            + biquad_bandpass(out[ch], 2550.0, 400.0) * 0.16
        )
        y = sub + (1.0 - w32) * cold + w32 * choir
        y = peaking_eq(y, 2200.0, -4.5, q=0.75)
        res[ch] = y

    pk = float(np.max(np.abs(res))) + 1e-12
    res = res * (0.50 / pk)
    fo = int(SR * 0.16)
    res[:, -fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[None, :]
    return res.astype(np.float32)


def place_clip(bus: np.ndarray, send: np.ndarray, mono: np.ndarray, t_start: float, pan: float, gain_db: float, rev: float) -> None:
    st = pan_stereo(mono * (10.0 ** (gain_db / 20.0)), float(np.clip(pan, -1.0, 1.0)))
    si = int(round(t_start * SR))
    if si < 0:
        st = st[:, -si:]
        si = 0
    if 0 <= si < bus.shape[1]:
        cl = min(st.shape[1], bus.shape[1] - si)
        bus[:, si:si + cl] += st[:, :cl]
        send[:, si:si + cl] += st[:, :cl] * rev


def build_5s_upward_lr(
    *,
    structure: str,          # "adj_bridge" (sound_14: "AI is fast." -> 64 adj -> "Kind is human.") | "noun_spectrum" (sound_15)
    word_bank: dict,
    prio_map: dict[str, int],
    ais: list[dict],
    humans: list[dict],
    bed_up: np.ndarray,
    ir: np.ndarray,
    root: Path,
    solo_speaker: str = "Lily",
    n_voices: int = 48,
    mid_dist: float = 0.55,
    gap_after_ai_ms: float = -110.0,
    gap_before_human_ms: float = -60.0,
    soundtrack_vol: float = 0.60,
) -> np.ndarray:
    n = int(SR * DUR_5S)
    v_dry = np.zeros((2, n), dtype=np.float32)
    v_send = np.zeros((2, n), dtype=np.float32)

    by_book = {b["slug"]: b for b in word_bank["bookends_14"]}
    by_a = {e["name"]: e for e in ais}
    by_h = {e["name"]: e for e in humans}
    sp_key = solo_speaker.lower()

    if structure == "adj_bridge":
        b_open = by_book[f"b01_{sp_key}_ai_is_fast"] if sp_key == "lily" else by_book[f"b03_{sp_key}_ai_is_fast"] if sp_key == "sarah" else by_book["b05_brian_ai_is_fast"]
        b_close = by_book[f"b02_{sp_key}_kind_is_human"] if sp_key == "lily" else by_book[f"b04_{sp_key}_kind_is_human"] if sp_key == "sarah" else by_book["b06_brian_kind_is_human"]

        # 1. FULL NATURAL ROBOTIC OPENING ON THE LEFT (-0.82): "AI is fast."
        raw_open = load_audio_with_atempo(root / b_open["file"], 1.0)
        seg_open = raw_open[0:int(min(len(raw_open), (b_open["speech_end"] + 0.04) * SR))]
        seg_open = rubberband_pitch_tempo(seg_open, tempo=1.14, semitones=-1.4, preserve_formant=True)
        voc_o = process_voice_vocoder(seg_open, robot_amt=0.92, carrier_hz=110.0)
        cmb_o = process_voice_only_robotic(seg_open, robot_amt=0.95, comb_hz=110.0)
        seg_open = 0.55 * voc_o + 0.45 * cmb_o
        seg_open = normalize_speech_rms(seg_open, 0.02, max(0.20, len(seg_open) / SR - 0.04), target_rms=0.145)
        seg_open = soft_tame_peaks(seg_open, 3.0)
        seg_open = apply_edge_fades(seg_open, fade_in_ms=10.0, fade_out_ms=42.0)
        t_open_start = 0.04
        t_open_end = t_open_start + len(seg_open) / SR
        place_clip(v_dry, v_send, seg_open, t_start=t_open_start, pan=-0.82, gain_db=+4.2, rev=0.08)

        # 3. FULL NATURAL WARM CLOSING ON THE RIGHT (+0.82): "Kind is human." ("human" hits t = 4.00s!)
        raw_close = load_audio_with_atempo(root / b_close["file"], 1.0)
        t_hum_rel = b_close["words"]["human"][0]  # 0.546s for Lily!
        seg_close = raw_close[0:int(min(len(raw_close), (b_close["speech_end"] + 0.25) * SR))]
        seg_close = highpass(seg_close, 82.0)
        seg_close = peaking_eq(seg_close, 250.0, -1.8, q=1.1)
        seg_close = normalize_speech_rms(seg_close, 0.02, max(0.30, len(seg_close) / SR - 0.14), target_rms=0.146)
        seg_close = soft_tame_peaks(seg_close, 3.2)
        seg_close = apply_edge_fades(seg_close, fade_in_ms=14.0, fade_out_ms=120.0)
        # Align so "human" begins at 3.92s (vowel peak right at t = 4.00s!)
        t_close_start = 3.92 - t_hum_rel
        place_clip(v_dry, v_send, seg_close, t_start=t_close_start, pan=+0.82, gain_db=+3.8, rev=0.42)

        cloud_items = select_unique_voices(word_bank["adjectives"], n_voices, prio_map)
    else:
        e_ai = by_a[solo_speaker]
        e_hum = by_h[solo_speaker]

        # 1. SOLO ROBOTIC OPENING ON THE LEFT (-0.82): "AI."
        raw_ai = load_audio_with_atempo(root / e_ai["file"], 1.0)
        seg_ai = raw_ai[0:int(min(len(raw_ai), (e_ai["speech_end"] + 0.05) * SR))]
        seg_ai = rubberband_pitch_tempo(seg_ai, tempo=1.08, semitones=-1.5, preserve_formant=True)
        voc_a = process_voice_vocoder(seg_ai, robot_amt=0.92, carrier_hz=110.0)
        cmb_a = process_voice_only_robotic(seg_ai, robot_amt=0.95, comb_hz=110.0)
        seg_ai = 0.55 * voc_a + 0.45 * cmb_a
        seg_ai = normalize_speech_rms(seg_ai, 0.02, max(0.15, len(seg_ai) / SR - 0.03), target_rms=0.145)
        seg_ai = soft_tame_peaks(seg_ai, 3.0)
        seg_ai = apply_edge_fades(seg_ai, fade_in_ms=10.0, fade_out_ms=40.0)
        t_open_start = 0.04
        t_open_end = t_open_start + len(seg_ai) / SR
        place_clip(v_dry, v_send, seg_ai, t_start=t_open_start, pan=-0.82, gain_db=+4.4, rev=0.08)

        # 3. SOLO WARM CLOSING ON THE RIGHT (+0.82): "Human." lands DEAD-ON t = 4.00s!
        raw_h = load_audio_with_atempo(root / e_hum["file"], 1.0)
        s0_h = max(0.0, e_hum["speech_start"] - 0.02)
        seg_h = raw_h[int(s0_h * SR):int(min(len(raw_h), (e_hum["speech_end"] + 0.25) * SR))]
        seg_h = rubberband_pitch_tempo(seg_h, tempo=0.94, semitones=0.0, preserve_formant=True)
        seg_h = highpass(seg_h, 82.0)
        seg_h = peaking_eq(seg_h, 250.0, -1.8, q=1.1)
        seg_h = normalize_speech_rms(seg_h, 0.02, max(0.20, len(seg_h) / SR - 0.14), target_rms=0.146)
        seg_h = soft_tame_peaks(seg_h, 3.2)
        seg_h = apply_edge_fades(seg_h, fade_in_ms=14.0, fade_out_ms=120.0)
        t_close_start = 3.90
        place_clip(v_dry, v_send, seg_h, t_start=t_close_start, pan=+0.82, gain_db=+3.8, rev=0.44)

        cloud_items = select_unique_voices(word_bank["nouns"], n_voices, prio_map)

    # 2. SYMMETRIC SPARSE -> DENSE -> SPARSE L->R CLOUD (ZERO REPEATED WORDS!)
    t_cloud_start = max(0.08, t_open_end + gap_after_ai_ms / 1000.0)
    avg_last_dur = 0.36
    t_cloud_end = max(t_cloud_start + 0.35, min(4.25, t_close_start - avg_last_dur - gap_before_human_ms / 1000.0))

    m = len(cloud_items)
    density_scale_db = 20.0 * math.log10(math.sqrt(9.0 / max(9.0, float(m))))

    for idx, item in enumerate(cloud_items):
        u = idx / max(1, m - 1)
        u_time = warp_distribution(u, dist=mid_dist)
        t_pos = t_cloud_start + u_time * (t_cloud_end - t_cloud_start)
        robot_amt = max(0.0, (1.0 - u) ** 1.25 * 0.95)

        arch = math.sin(math.pi * u)
        center_dense = (arch ** (1.4 + 1.8 * mid_dist)) * (0.25 + 0.75 * mid_dist)
        side = -1.0 if (idx % 2 == 0) else +1.0
        base_lr = -0.82 + 1.64 * u_time
        pan = float(np.clip(base_lr + side * 0.38 * arch, -0.96, 0.96))

        note_idx = min(len(ASCENDING_HZ) - 1, int(u * (len(ASCENDING_HZ) - 0.01)))
        target_hz = ASCENDING_HZ[note_idx]
        f0 = float(item.get("f0_hz", 165.0))
        raw_st = 12.0 * math.log2(target_hz / max(75.0, f0))
        while raw_st > 5.5:
            raw_st -= 12.0
        while raw_st < -5.5:
            raw_st += 12.0
        ascent_bias = -1.8 + 3.8 * u
        semi = float(np.clip(raw_st * 0.55 + ascent_bias * 0.45, -6.0, 6.0))

        word_tempo = 1.02 + 0.22 * center_dense
        raw_w = load_audio_with_atempo(root / item["file"], 1.0)
        s0 = max(0.0, item["speech_start"] - 0.015)
        s1 = min(len(raw_w) / SR, item["speech_end"] + 0.09)
        seg = raw_w[int(s0 * SR):int(s1 * SR)]

        seg = rubberband_pitch_tempo(seg, tempo=word_tempo, semitones=semi, preserve_formant=True)
        if robot_amt > 0.03:
            seg = process_voice_only_robotic(seg, robot_amt=robot_amt, comb_hz=max(105.0, target_hz))
        seg = highpass(seg, 115.0)
        seg = peaking_eq(seg, 280.0, -2.8, q=1.0)
        seg = normalize_speech_rms(seg, 0.02, max(0.14, len(seg) / SR - 0.04), target_rms=0.105)
        seg = soft_tame_peaks(seg, 3.0)
        seg = apply_edge_fades(seg, fade_in_ms=12.0, fade_out_ms=60.0)

        gain_db = +0.6 + density_scale_db * (0.35 + 0.85 * center_dense) - 4.4 * center_dense
        rev = 0.14 + (1.0 - robot_amt) * 0.34
        place_clip(v_dry, v_send, seg, t_start=t_pos, pan=pan, gain_db=gain_db, rev=rev)

    wet = convolve_stereo(v_send + bed_up * (0.35 * soundtrack_vol), ir)
    mix = v_dry * 0.96 + bed_up * (0.48 * soundtrack_vol) + wet * 0.30
    out = gentle_master(mix, target_peak_db=-2.0)
    fo = int(SR * 0.24)
    out[:, -fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[None, :]
    return out.astype(np.float32)


# =============================================================================
# Interactive 64-Unique-Word Parametric HTML Template
# =============================================================================

HTML_TEMPLATE_14_15 = r"""<!DOCTYPE html>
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
      padding: 20px 28px;
      gap: 12px;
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
      margin-top: 4px;
      font-size: 10.5px;
      letter-spacing: 0.1em;
      opacity: 0.86;
      text-transform: uppercase;
    }

    .badge {
      font-size: 10px;
      letter-spacing: 0.13em;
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
      gap: 12px;
      max-width: 1080px;
      width: 100%;
      margin: 0 auto;
      min-height: 0;
    }

    .viz-wrap {
      position: relative;
      width: 100%;
      height: 196px;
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
      font-size: 10px;
      letter-spacing: 0.11em;
      opacity: 0.9;
    }

    .controls-grid {
      width: 100%;
      display: grid;
      grid-template-columns: repeat(5, 1fr);
      gap: 10px 14px;
      padding: 11px 14px;
      border: 1px solid rgba(255, 255, 255, 0.35);
      background: rgba(255, 255, 255, 0.05);
    }

    @media (max-width: 820px) {
      .controls-grid { grid-template-columns: repeat(2, 1fr); }
    }

    .ctrl {
      display: flex;
      flex-direction: column;
      gap: 5px;
    }

    .ctrl-head {
      display: flex;
      justify-content: space-between;
      font-size: 9.5px;
      letter-spacing: 0.11em;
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
      width: 10px;
      height: 10px;
      background: #FFFFFF;
      border: none;
      cursor: pointer;
    }

    input[type="range"]::-moz-range-thumb {
      width: 10px;
      height: 10px;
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
      gap: 8px;
    }

    .actions, .pills { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }

    button {
      appearance: none;
      border: 1px solid #FFFFFF;
      background: #1A6DFF;
      color: #FFFFFF;
      font-family: inherit;
      font-size: 10px;
      font-weight: 700;
      letter-spacing: 0.13em;
      text-transform: uppercase;
      padding: 7px 14px;
      border-radius: 0;
      cursor: pointer;
      transition: background 0.12s ease, color 0.12s ease;
    }

    button.sub-btn {
      border-color: rgba(255, 255, 255, 0.5);
      padding: 5px 9px;
      font-size: 9.5px;
      font-weight: 600;
    }

    button:hover, button.active { background: #FFFFFF; color: #1A6DFF; border-color: #FFFFFF; }

    .pill-label {
      font-size: 9px;
      letter-spacing: 0.13em;
      opacity: 0.72;
      text-transform: uppercase;
      margin-left: 4px;
    }

    .desc {
      max-width: 880px;
      text-align: center;
      font-size: 11px;
      line-height: 1.5;
      letter-spacing: 0.02em;
      opacity: 0.9;
    }

    footer {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 8px;
      font-size: 10px;
      letter-spacing: 0.1em;
    }

    nav { display: flex; gap: 4px; flex-wrap: wrap; }

    nav a {
      color: #FFFFFF;
      text-decoration: none;
      padding: 4px 7px;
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

    .meta-right { opacity: 0.72; font-size: 9.5px; text-transform: uppercase; }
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
        <span id="live-status">64 UNIQUE WORDS · L(AI) → R(HUMAN) · SETTLE t=4.00s</span>
        <span id="time-dur">5.00s</span>
      </div>

      <div class="controls-grid">
        <label class="ctrl">
          <span class="ctrl-head"><span>Unique Voices (4–64)</span><span class="ctrl-val" id="v-voices">48</span></span>
          <input id="sl-voices" type="range" min="4" max="64" step="1" value="__DEF_VOICES__" />
        </label>
        <label class="ctrl">
          <span class="ctrl-head"><span>Mid Focus (Even→Mid)</span><span class="ctrl-val" id="v-dist">55%</span></span>
          <input id="sl-dist" type="range" min="0" max="100" step="1" value="__DEF_DIST__" />
        </label>
        <label class="ctrl">
          <span class="ctrl-head"><span>Settle Target (4–8s)</span><span class="ctrl-val" id="v-settle">4.0s</span></span>
          <input id="sl-settle" type="range" min="4.0" max="8.0" step="0.1" value="__DEF_SETTLE__" />
        </label>
        <label class="ctrl">
          <span class="ctrl-head"><span>Gap After Open</span><span class="ctrl-val" id="v-gap1">-110ms</span></span>
          <input id="sl-gap1" type="range" min="-350" max="400" step="10" value="__DEF_GAP1__" />
        </label>
        <label class="ctrl">
          <span class="ctrl-head"><span>Gap Before Close</span><span class="ctrl-val" id="v-gap2">-60ms</span></span>
          <input id="sl-gap2" type="range" min="-450" max="400" step="10" value="__DEF_GAP2__" />
        </label>
        <label class="ctrl">
          <span class="ctrl-head"><span>Soundtrack Vol</span><span class="ctrl-val" id="v-bed">60%</span></span>
          <input id="sl-bed" type="range" min="0" max="100" step="1" value="__DEF_BED__" />
        </label>
        <label class="ctrl">
          <span class="ctrl-head"><span>Robotic → Human</span><span class="ctrl-val" id="v-robot">100%</span></span>
          <input id="sl-robot" type="range" min="0" max="100" step="1" value="__DEF_ROBOT__" />
        </label>
        <label class="ctrl">
          <span class="ctrl-head"><span>Pitch Ascent ↑</span><span class="ctrl-val" id="v-pitch">65%</span></span>
          <input id="sl-pitch" type="range" min="0" max="100" step="1" value="__DEF_PITCH__" />
        </label>
        <label class="ctrl">
          <span class="ctrl-head"><span>Stereo L→R Width</span><span class="ctrl-val" id="v-width">90%</span></span>
          <input id="sl-width" type="range" min="0" max="100" step="1" value="__DEF_WIDTH__" />
        </label>
        <label class="ctrl">
          <span class="ctrl-head"><span>Room &amp; Space</span><span class="ctrl-val" id="v-space">100%</span></span>
          <input id="sl-space" type="range" min="0" max="100" step="1" value="__DEF_SPACE__" />
        </label>
      </div>

      <div class="toolbar">
        <div class="actions">
          <button id="btn-play">PLAY [SPACE]</button>
          <button id="btn-loop" class="sub-btn">LOOP: OFF</button>
          <button id="btn-export" class="sub-btn">EXPORT 5.0s WAV</button>
          <button id="btn-reset" class="sub-btn">RESET</button>
        </div>
        <div class="pills">
          <span class="pill-label">STEREO:</span>
          <button id="st-lr" class="sub-btn active">L(AI) → R(HUMAN)</button>
          <button id="st-div" class="sub-btn">DIVERGE ↔ CONVERGE</button>
          <span class="pill-label">SOLO:</span>
          <button class="sub-btn solo-btn active" data-solo="Lily">LILY</button>
          <button class="sub-btn solo-btn" data-solo="Sarah">SARAH</button>
          <button class="sub-btn solo-btn" data-solo="Brian">BRIAN</button>
          <span class="pill-label">SRC:</span>
          <button id="mode-live" class="sub-btn active">LIVE</button>
          <button id="mode-master" class="sub-btn">MASTER</button>
        </div>
      </div>

      <p class="desc">__DESC__</p>
    </main>

    <footer>
      <nav aria-label="Sound explorations">
        __NAV_LINKS__
      </nav>
      <div class="meta-right">SPACE PLAY/STOP · R REPLAY · DYNAMIC 4–8s SETTLE</div>
    </footer>
  </div>

  <script>
    const CONFIG = __CONFIG_JSON__;
    const ASCENDING_HZ = [110.0, 123.47, 146.83, 164.81, 183.54, 220.0, 246.94, 293.66, 329.63, 367.08];

    const canvas = document.getElementById('viz');
    const ctx = canvas.getContext('2d');
    const vizWrap = document.getElementById('viz-wrap');
    const timeCurEl = document.getElementById('time-cur');
    const timeDurEl = document.getElementById('time-dur');
    const statusEl = document.getElementById('live-status');
    const btnPlay = document.getElementById('btn-play');
    const btnLoop = document.getElementById('btn-loop');
    const btnExport = document.getElementById('btn-export');
    const btnReset = document.getElementById('btn-reset');
    const btnLive = document.getElementById('mode-live');
    const btnMaster = document.getElementById('mode-master');
    const btnStLR = document.getElementById('st-lr');
    const btnStDiv = document.getElementById('st-div');
    const soloBtns = Array.from(document.querySelectorAll('.solo-btn'));

    const sl = {
      voices: document.getElementById('sl-voices'),
      dist:   document.getElementById('sl-dist'),
      settle: document.getElementById('sl-settle'),
      gap1:   document.getElementById('sl-gap1'),
      gap2:   document.getElementById('sl-gap2'),
      bed:    document.getElementById('sl-bed'),
      robot:  document.getElementById('sl-robot'),
      pitch:  document.getElementById('sl-pitch'),
      width:  document.getElementById('sl-width'),
      space:  document.getElementById('sl-space'),
    };
    const vl = {
      voices: document.getElementById('v-voices'),
      dist:   document.getElementById('v-dist'),
      settle: document.getElementById('v-settle'),
      gap1:   document.getElementById('v-gap1'),
      gap2:   document.getElementById('v-gap2'),
      bed:    document.getElementById('v-bed'),
      robot:  document.getElementById('v-robot'),
      pitch:  document.getElementById('v-pitch'),
      width:  document.getElementById('v-width'),
      space:  document.getElementById('v-space'),
    };

    let state = {
      mode: 'live',
      stereoMode: 'lr',
      solo: 'Lily',
      loop: false,
      playing: false,
      startCtxTime: 0,
      curTime: 0,
      activeDur: 5.0,
    };

    let audioCtx = null;
    let analyser = null;
    let freqData = null;
    let decoded = null;
    let decodingPromise = null;
    let activeNodes = [];
    let stopTimer = null;

    function fmtMs(v) {
      const n = parseInt(v, 10);
      return (n > 0 ? `+${n}` : `${n}`) + 'ms';
    }

    function getParams() {
      const settle = parseFloat(sl.settle.value);
      return {
        voices: parseInt(sl.voices.value, 10),
        dist:   parseInt(sl.dist.value, 10) / 100,
        settle,
        dur:    settle + 1.0,
        gap1:   parseInt(sl.gap1.value, 10) / 1000,
        gap2:   parseInt(sl.gap2.value, 10) / 1000,
        bed:    parseInt(sl.bed.value, 10) / 100,
        robot:  parseInt(sl.robot.value, 10) / 100,
        pitch:  parseInt(sl.pitch.value, 10) / 100,
        width:  parseInt(sl.width.value, 10) / 100,
        space:  parseInt(sl.space.value, 10) / 100,
        solo:   state.solo,
        stereoMode: state.stereoMode,
      };
    }

    function syncLabels() {
      const p = getParams();
      vl.voices.textContent = sl.voices.value;
      vl.dist.textContent   = `${sl.dist.value}%`;
      vl.settle.textContent = `${p.settle.toFixed(1)}s`;
      vl.gap1.textContent   = fmtMs(sl.gap1.value);
      vl.gap2.textContent   = fmtMs(sl.gap2.value);
      vl.bed.textContent    = `${sl.bed.value}%`;
      vl.robot.textContent  = `${sl.robot.value}%`;
      vl.pitch.textContent  = `${sl.pitch.value}%`;
      vl.width.textContent  = `${sl.width.value}%`;
      vl.space.textContent  = `${sl.space.value}%`;
      timeDurEl.textContent = `${p.dur.toFixed(2)}s`;
      btnExport.textContent = `EXPORT ${p.dur.toFixed(1)}s WAV`;
      if (!decodingPromise || decoded) {
        const distLabel = p.dist < 0.05 ? 'EVEN' : (p.dist > 0.85 ? 'EXTREME MID' : `MID ${Math.round(p.dist * 100)}%`);
        statusEl.textContent = `64 UNIQUE WORDS · ${distLabel} · SETTLE t=${p.settle.toFixed(2)}s`;
      }
    }
    syncLabels();

    function selectUniqueVoices(arr, count) {
      const k = Math.max(1, Math.min(arr.length, count));
      const chosen = arr.slice().sort((a, b) => (a.prio || 999) - (b.prio || 999)).slice(0, k);
      chosen.sort((a, b) => a.idx - b.idx);
      return chosen;
    }

    function warpDistribution(u, dist) {
      if (dist <= 0.001) return u;
      const power = 1.0 + 5.8 * Math.pow(dist, 1.45);
      const pinch = (1.0 - Math.pow(1.0 - dist, 2.4)) * 0.985;
      const x = 2 * u - 1;
      const g = 0.5 + 0.5 * (x >= 0 ? 1 : -1) * Math.pow(Math.abs(x), power);
      return (1 - pinch) * u + pinch * g;
    }

    function computeSchedule(p) {
      const isAdj = CONFIG.structure === 'adj_bridge';
      const openMeta = CONFIG.solos[p.solo].open;
      const closeMeta = CONFIG.solos[p.solo].close;
      const openRate = isAdj ? 1.14 : 1.08;
      const openDur = Math.max(0.32, (openMeta.speech_end - openMeta.speech_start) / openRate);
      const tOpen = 0.04;
      const tOpenEnd = tOpen + openDur;

      // Align solo "Human" vowel peak right onto p.settle (4.0s .. 8.0s)!
      const tHumanOnset = p.settle - 0.08;
      const tClose = isAdj ? Math.max(1.2, tHumanOnset - (closeMeta.t_human || 0.546)) : (p.settle - 0.10);
      const avgLastDur = 0.36;

      const tCloudStart = Math.max(0.06, Math.min(tClose - 0.40, tOpenEnd + p.gap1));
      const tCloudEnd = Math.max(tCloudStart + 0.25, Math.min(p.dur - 0.55, tClose - avgLastDur - p.gap2));

      const isLR = p.stereoMode === 'lr';
      const wScale = p.width;

      const events = [];
      events.push({
        kind: 'open',
        label: isAdj ? 'AI is fast' : 'AI',
        t: tOpen,
        pan: isLR ? -0.84 * wScale : 0,
        robot: p.robot,
        rate: openRate * Math.pow(2, (-1.2 * p.pitch) / 12),
        gain: 1.32,
        dur: openDur,
        combHz: 110.0,
      });

      const items = selectUniqueVoices(CONFIG.cloud, p.voices);
      const m = items.length;
      const densityScale = Math.min(1.0, Math.sqrt(9 / Math.max(9, m)));

      for (let i = 0; i < m; i++) {
        const item = items[i];
        const u = m > 1 ? i / (m - 1) : 0.5;
        const uTime = warpDistribution(u, p.dist);
        const arch = Math.sin(Math.PI * u);
        // Smooth local density concentration scales with Mid Focus (dist 0..1)!
        const centerDense = Math.pow(arch, 1.4 + 2.0 * p.dist) * (0.20 + 0.80 * p.dist);
        const side = (i % 2 === 0) ? -1 : 1;

        let pan = 0;
        if (isLR) {
          const baseLR = (-0.84 + 1.68 * uTime) * wScale;
          pan = Math.max(-0.96, Math.min(0.96, baseLR + side * 0.38 * arch * wScale));
        } else {
          pan = side * (0.12 + 0.80 * arch) * wScale;
        }

        const rob = Math.max(0, Math.pow(1 - u, 1.25) * p.robot * 0.88);

        const noteIdx = Math.min(ASCENDING_HZ.length - 1, Math.floor(u * ASCENDING_HZ.length));
        const targetHz = ASCENDING_HZ[noteIdx];
        const f0 = item.f0 || 165;
        let st = 12 * Math.log2(targetHz / Math.max(75, f0));
        while (st > 5) st -= 12;
        while (st < -5) st += 12;
        const ascentBias = -1.8 + 3.8 * u;
        const totalSt = Math.max(-5.5, Math.min(5.5, (st * 0.45 + ascentBias * 0.55) * p.pitch));
        const baseTempo = 1.02 + 0.22 * centerDense;
        const rate = Math.max(0.75, Math.min(1.48, baseTempo * Math.pow(2, totalSt / 12)));

        // Automatic dynamic leveling so even extreme 100% middle concentration stays silky & unclipped!
        const edgeGain = 0.96 - (0.34 + 0.24 * p.dist) * centerDense;
        const dynDensity = Math.pow(densityScale, 0.35 + (0.75 + 0.35 * p.dist) * centerDense);
        const gain = edgeGain * dynDensity;

        events.push({
          kind: 'cloud',
          idx: item.idx,
          cloudPos: i,
          cloudTotal: m,
          label: item.word,
          t: tCloudStart + uTime * (tCloudEnd - tCloudStart),
          pan,
          robot: rob,
          rate,
          gain,
          dur: Math.max(0.24, (item.speech_end - item.speech_start) / baseTempo),
          combHz: Math.max(105, targetHz),
          u,
        });
      }

      events.push({
        kind: 'close',
        label: isAdj ? 'Kind is Human' : 'Human',
        t: tClose,
        tHuman: tHumanOnset,
        pan: isLR ? +0.84 * wScale : 0,
        robot: 0,
        rate: isAdj ? 1.0 : 0.94,
        gain: 1.34,
        dur: isAdj ? 0.96 : 0.68,
      });

      return { events, tOpenEnd, tCloudStart, tCloudEnd, tClose };
    }

    function b64ToArrayBuffer(b64) {
      const bin = atob(b64);
      const len = bin.length;
      const bytes = new Uint8Array(len);
      for (let i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
      return bytes.buffer;
    }

    function makeRoomIR(ac, rt60 = 1.65) {
      const sr = ac.sampleRate;
      const len = Math.floor(sr * 1.85);
      const buf = ac.createBuffer(2, len, sr);
      for (let ch = 0; ch < 2; ch++) {
        const d = buf.getChannelData(ch);
        let lp = 0;
        let seed = 2027 + ch * 7919;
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
      statusEl.textContent = 'DECODING 64 UNIQUE VOICE BANK...';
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
        syncLabels();
        return decoded;
      })();
      return decodingPromise;
    }

    function scheduleDynamicUpwardBed(ac, masterDest, p, t0, collect) {
      // Exact PeriodicWave Web Audio twin of synthesize_5s_upward_bed scaled cleanly to ANY settle target (4.0..8.0s)!
      const tSettle = p.settle;
      const dur = p.dur;
      const tLock = Math.max(1.2, tSettle - 0.18);

      // Build warm harmonic wave (a_warm = 1 / k^2.05) and cold odd-harmonic robotic wave
      const H = 8;
      const real = new Float32Array(H);
      const imagWarm = new Float32Array(H);
      const imagCold = new Float32Array(H);
      for (let k = 1; k < H; k++) {
        imagWarm[k] = 1.0 / Math.pow(k, 2.05);
        imagCold[k] = ((k % 2 === 0) ? 0.08 : 1.0) / Math.pow(k, 1.08);
      }
      const warmWave = ac.createPeriodicWave(real, imagWarm);
      const coldWave = ac.createPeriodicWave(real, imagCold);

      // Shared vocal-formant shaping bus (matches Python 210Hz sub + 430Hz/1020Hz choir formants + 2.2kHz speech pocket!)
      const bus = ac.createGain();
      const subLp = ac.createBiquadFilter();
      subLp.type = 'lowpass';
      subLp.frequency.value = 210;
      const subG = ac.createGain();
      subG.gain.value = 0.72;

      const f1 = ac.createBiquadFilter();
      f1.type = 'bandpass';
      f1.frequency.value = 430;
      f1.Q.value = 2.8;
      const f1G = ac.createGain();
      f1G.gain.value = 1.05;

      const f2 = ac.createBiquadFilter();
      f2.type = 'bandpass';
      f2.frequency.value = 1020;
      f2.Q.value = 4.0;
      const f2G = ac.createGain();
      f2G.gain.value = 0.68;

      const outSum = ac.createGain();
      const pocket = ac.createBiquadFilter();
      pocket.type = 'peaking';
      pocket.frequency.value = 2200;
      pocket.Q.value = 0.75;
      pocket.gain.value = -4.5;

      // Macro gentle non-screaming envelope matched to bed_5s_up!
      const envG = ac.createGain();
      const baseVol = p.bed * 0.24;
      envG.gain.setValueAtTime(0.0001, t0);
      envG.gain.linearRampToValueAtTime(baseVol * 0.50, t0 + 0.35);
      envG.gain.linearRampToValueAtTime(baseVol * 1.00, t0 + tLock);
      envG.gain.linearRampToValueAtTime(baseVol * 0.74, t0 + tSettle + 0.12);
      envG.gain.linearRampToValueAtTime(0.0001, t0 + dur - 0.04);

      bus.connect(subLp); subLp.connect(subG); subG.connect(outSum);
      bus.connect(f1);    f1.connect(f1G);     f1G.connect(outSum);
      bus.connect(f2);    f2.connect(f2G);     f2G.connect(outSum);
      outSum.connect(pocket);
      pocket.connect(envG);
      envG.connect(masterDest);

      const d3 = 146.832;
      const tiers = [
        [d3 * 0.50, 2, 0.58],
        [d3 * 1.00, 3, 0.95],
        [d3 * 1.50, 3, 0.98],
        [d3 * 2.00, 3, 1.00],
        [d3 * 2.25, 2, 0.72],
        [d3 * 2.50, 3, 0.80],
        [d3 * 3.00, 2, 0.58],
      ];
      let seed = 141;
      const rnd = () => { seed = (seed * 16807) % 2147483647; return (seed - 1) / 2147483646; };

      const isLR = p.stereoMode === 'lr';
      const wScale = p.width;
      let vi = 0;
      for (const [fTarget, cnt, weight] of tiers) {
        for (let k = 0; k < cnt; k++) {
          const det = (k - (cnt - 1) * 0.5) * 0.0034;
          const ft = fTarget * (1 + det);
          const loF = Math.min(68.0, ft * 0.62);
          const hiF = Math.max(loF + 4.0, Math.min(138.0, ft * 0.88));
          const f0 = loF + rnd() * (hiF - loF);

          const oscW = ac.createOscillator();
          oscW.setPeriodicWave(warmWave);
          const oscC = ac.createOscillator();
          oscC.setPeriodicWave(coldWave);

          const tRiseStart = t0 + 0.35 + rnd() * 0.25;
          const tRiseEnd = t0 + Math.max(0.8, tLock - 0.16 + rnd() * 0.18);
          for (const osc of [oscW, oscC]) {
            osc.frequency.setValueAtTime(f0, t0);
            osc.frequency.setValueAtTime(f0, tRiseStart);
            osc.frequency.exponentialRampToValueAtTime(ft, tRiseEnd);
          }

          // Crossfade cold odd-harmonic wave -> warm vocal wave over ascent!
          const gC = ac.createGain();
          gC.gain.setValueAtTime(weight * 0.16, t0);
          gC.gain.linearRampToValueAtTime(0.0001, tRiseEnd);

          const gW = ac.createGain();
          gW.gain.setValueAtTime(weight * 0.04, t0);
          gW.gain.linearRampToValueAtTime(weight * 0.22, tRiseEnd);

          const pan = ac.createStereoPanner();
          const side = (vi % 2 === 0) ? -1 : 1;
          if (isLR) {
            pan.pan.setValueAtTime(-0.75 * wScale, t0);
            pan.pan.linearRampToValueAtTime(Math.max(-0.95, Math.min(0.95, (0.0 + side * 0.45) * wScale)), t0 + tSettle * 0.5);
            pan.pan.linearRampToValueAtTime(Math.max(-0.95, Math.min(0.95, (0.68 + side * 0.18) * wScale)), t0 + tLock);
          } else {
            pan.pan.setValueAtTime(side * 0.15 * wScale, t0);
            pan.pan.linearRampToValueAtTime(side * 0.78 * wScale, t0 + tSettle * 0.55);
            pan.pan.linearRampToValueAtTime(side * 0.28 * wScale, t0 + tLock);
          }

          oscC.connect(gC); gC.connect(pan);
          oscW.connect(gW); gW.connect(pan);
          pan.connect(bus);

          oscC.start(t0); oscC.stop(t0 + dur);
          oscW.start(t0); oscW.stop(t0 + dur);
          collect.nodes.push(oscC, oscW);
          vi++;
        }
      }
    }

    function scheduleGraph(ac, dest, bufs, p, t0, collect) {
      const dur = p.dur;
      const master = ac.createGain();
      master.gain.setValueAtTime(0.92, t0);
      master.gain.setValueAtTime(0.92, t0 + dur - 0.26);
      master.gain.linearRampToValueAtTime(0.0001, t0 + dur);

      const comp = ac.createDynamicsCompressor();
      comp.threshold.value = -9;
      comp.knee.value = 12;
      comp.ratio.value = 3.6;
      comp.attack.value = 0.012;
      comp.release.value = 0.16;

      master.connect(comp);
      comp.connect(dest);

      const conv = ac.createConvolver();
      conv.buffer = makeRoomIR(ac, 1.55);
      const revGain = ac.createGain();
      revGain.gain.value = 0.08 + p.space * 0.46;
      conv.connect(revGain);
      revGain.connect(master);

      if (state.mode === 'master' && !collect.forceLive) {
        const src = ac.createBufferSource();
        src.buffer = bufs.masterBuf;
        src.connect(dest);
        src.start(t0);
        src.stop(t0 + 5.0);
        collect.nodes.push(src);
        return;
      }

      if (p.bed > 0.005) {
        if (Math.abs(p.settle - 4.0) < 0.01) {
          // Exact unchanged 5.00s pre-rendered upward bed at default settle=4.0s!
          const bsrc = ac.createBufferSource();
          bsrc.buffer = bufs.bedBuf;
          const bg = ac.createGain();
          bg.gain.value = p.bed * 0.72;
          bsrc.connect(bg);
          bg.connect(master);
          bsrc.start(t0);
          bsrc.stop(t0 + dur);
          collect.nodes.push(bsrc);
        } else {
          // Smoothly scaled upward vocal-formant bed locking at ANY settle target 4.1s..8.0s!
          scheduleDynamicUpwardBed(ac, master, p, t0, collect);
        }
      }

      const { events } = computeSchedule(p);
      const crushCurves = [makeBitCrushCurve(4.6), makeBitCrushCurve(5.8), makeBitCrushCurve(7.4)];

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

        const r = ev.robot;
        const hp = ac.createBiquadFilter();
        hp.type = 'highpass';
        hp.frequency.value = (ev.kind === 'cloud' ? 115 : 82) + 290 * Math.pow(r, 1.35);

        const lp = ac.createBiquadFilter();
        lp.type = 'lowpass';
        lp.frequency.value = 14000 * Math.pow(2900 / 14000, Math.pow(r, 1.15));

        src.connect(hp);
        hp.connect(lp);

        let chainOut = lp;

        if (r > 0.06) {
          const dryG = ac.createGain();
          dryG.gain.value = 1.0 - r * 0.70;
          const wetG = ac.createGain();
          wetG.gain.value = r * 0.84;
          const sum = ac.createGain();

          const combDelay = ac.createDelay(0.05);
          combDelay.delayTime.value = 1 / Math.max(98, Math.min(370, ev.combHz || 110.0));
          const combFb = ac.createGain();
          combFb.gain.value = 0.70 * Math.pow(r, 0.85);

          const shaper = ac.createWaveShaper();
          shaper.curve = r > 0.65 ? crushCurves[0] : (r > 0.35 ? crushCurves[1] : crushCurves[2]);

          const robBp = ac.createBiquadFilter();
          robBp.type = 'bandpass';
          robBp.frequency.value = 1100;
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
        const playDur = Math.min(dur - ev.t, Math.max(0.20, (meta.speech_end - meta.speech_start + 0.16) / ev.rate));
        g.gain.setValueAtTime(0.0001, at);
        g.gain.linearRampToValueAtTime(ev.gain, at + 0.014);
        g.gain.setValueAtTime(ev.gain, at + Math.max(0.04, playDur - 0.06));
        g.gain.linearRampToValueAtTime(0.0001, at + playDur + 0.04);

        chainOut.connect(pan);
        pan.connect(g);
        g.connect(master);

        const sendG = ac.createGain();
        sendG.gain.value = ev.kind === 'open' ? 0.08 : (ev.kind === 'close' ? 0.48 : (0.14 + (1 - r) * 0.30));
        g.connect(sendG);
        sendG.connect(conv);

        const offset = Math.max(0, (meta.speech_start || 0) - 0.01);
        src.start(at, offset, playDur + 0.06);
        collect.nodes.push(src);
      }
    }

    function stopPlayback() {
      if (stopTimer) { clearTimeout(stopTimer); stopTimer = null; }
      for (const n of activeNodes) { try { n.stop(); } catch (_) {} }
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
      const playDur = (state.mode === 'master') ? 5.0 : p.dur;
      const t0 = audioCtx.currentTime + 0.04;
      const collect = { nodes: [], forceLive: false };
      scheduleGraph(audioCtx, analyser, bufs, p, t0, collect);
      activeNodes = collect.nodes;
      state.playing = true;
      state.startCtxTime = t0;
      state.curTime = 0;
      state.activeDur = playDur;
      btnPlay.textContent = 'STOP [SPACE]';
      btnPlay.classList.add('active');

      stopTimer = setTimeout(() => {
        if (state.loop) startPlayback();
        else { stopPlayback(); state.curTime = playDur; }
      }, playDur * 1000 + 80);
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
      const p = getParams();
      const outDur = (state.mode === 'master') ? 5.0 : p.dur;
      try {
        const AC = window.AudioContext || window.webkitAudioContext;
        if (!audioCtx) audioCtx = new AC();
        const bufs = await ensureDecoded(audioCtx);
        const off = new OfflineAudioContext(2, Math.floor(44100 * outDur), 44100);
        const collect = { nodes: [], forceLive: state.mode === 'live' };
        scheduleGraph(off, off.destination, bufs, p, 0.0, collect);
        const rendered = await off.startRendering();
        const blob = encodeWav(rendered);
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `human_touch_sound___NUM___${outDur.toFixed(1)}s.wav`;
        a.click();
        setTimeout(() => URL.revokeObjectURL(url), 4000);
      } finally {
        syncLabels();
      }
    }

    function switchToLive() {
      if (state.mode !== 'live') {
        state.mode = 'live';
        btnLive.classList.add('active');
        btnMaster.classList.remove('active');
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
      sl.dist.value   = CONFIG.defaults.dist;
      sl.settle.value = CONFIG.defaults.settle;
      sl.gap1.value   = CONFIG.defaults.gap1;
      sl.gap2.value   = CONFIG.defaults.gap2;
      sl.bed.value    = CONFIG.defaults.bed;
      sl.robot.value  = CONFIG.defaults.robot;
      sl.pitch.value  = CONFIG.defaults.pitch;
      sl.width.value  = CONFIG.defaults.width;
      sl.space.value  = CONFIG.defaults.space;
      state.stereoMode = 'lr';
      btnStLR.classList.add('active');
      btnStDiv.classList.remove('active');
      syncLabels();
      if (state.playing) startPlayback();
    });

    btnStLR.addEventListener('click', () => {
      state.stereoMode = 'lr';
      btnStLR.classList.add('active');
      btnStDiv.classList.remove('active');
      switchToLive();
      if (state.playing) startPlayback();
    });
    btnStDiv.addEventListener('click', () => {
      state.stereoMode = 'diverge';
      btnStDiv.classList.add('active');
      btnStLR.classList.remove('active');
      switchToLive();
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
        switchToLive();
        if (state.playing) startPlayback();
      });
    }

    for (const el of Object.values(sl)) {
      el.addEventListener('input', () => {
        syncLabels();
        switchToLive();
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
      const p = getParams();
      const dur = p.dur;
      const settleT = p.settle;
      if (state.playing && audioCtx) {
        state.curTime = Math.max(0, Math.min(state.activeDur || dur, audioCtx.currentTime - state.startCtxTime));
      }
      const cur = Math.min(dur, state.curTime);
      const prog = cur / dur;
      timeCurEl.textContent = `${cur.toFixed(2)}s`;

      ctx.clearRect(0, 0, w, h);

      const midY = h * 0.50;
      const xSettle = (settleT / dur) * w;
      const { events, tOpenEnd, tCloudStart, tCloudEnd, tClose } = computeSchedule(p);

      ctx.fillStyle = 'rgba(255,255,255,0.48)';
      ctx.font = '9.5px ui-monospace, monospace';
      ctx.fillText('L · AI', 6, 14);
      ctx.fillText('R · HUMAN', 6, h - 7);

      ctx.strokeStyle = 'rgba(255,255,255,0.14)';
      ctx.beginPath();
      ctx.moveTo(0, Math.round(midY) + 0.5);
      ctx.lineTo(w, Math.round(midY) + 0.5);
      ctx.stroke();

      if (p.gap1 < 0) {
        const x1 = (tCloudStart / dur) * w;
        const x2 = (tOpenEnd / dur) * w;
        ctx.fillStyle = 'rgba(255,255,255,0.10)';
        ctx.fillRect(x1, 0, Math.max(2, x2 - x1), h);
      }
      if (p.gap2 < 0) {
        const x1 = (tClose / dur) * w;
        const x2 = ((tCloudEnd + 0.36) / dur) * w;
        ctx.fillStyle = 'rgba(255,255,255,0.10)';
        ctx.fillRect(x1, 0, Math.max(2, x2 - x1), h);
      }

      ctx.strokeStyle = 'rgba(255,255,255,0.22)';
      ctx.lineWidth = 1;
      for (const sgn of [-1, 1]) {
        ctx.beginPath();
        for (let i = 0; i <= 72; i++) {
          const u = i / 72;
          const uT = warpDistribution(u, p.dist);
          const tx = tCloudStart + uT * (tCloudEnd - tCloudStart);
          const x = (tx / dur) * w;
          const arch = Math.sin(Math.PI * u);
          const pan = p.stereoMode === 'lr'
            ? Math.max(-0.96, Math.min(0.96, (-0.84 + 1.68 * uT + sgn * 0.38 * arch) * p.width))
            : sgn * (0.12 + 0.80 * arch) * p.width;
          const y = midY + pan * (h * 0.39);
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }

      ctx.strokeStyle = 'rgba(255,255,255,0.58)';
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(Math.round(xSettle) + 0.5, 0);
      ctx.lineTo(Math.round(xSettle) + 0.5, h);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = 'rgba(255,255,255,0.88)';
      ctx.font = '10px ui-monospace, monospace';
      ctx.fillText(`${settleT.toFixed(2)}s SETTLE ↑`, xSettle + 6, 14);

      const labelStep = p.voices > 36 ? 4 : (p.voices > 20 ? 2 : 1);
      let cloudIdx = 0;
      for (const ev of events) {
        const x = (ev.t / dur) * w;
        const bw = Math.max(5, (ev.dur / dur) * w);
        const y = midY + ev.pan * (h * 0.39);
        const active = state.playing && cur >= ev.t && cur <= ev.t + ev.dur + 0.12;
        const passed = cur >= ev.t;

        ctx.fillStyle = active
          ? '#FFFFFF'
          : (passed ? 'rgba(255,255,255,0.72)' : 'rgba(255,255,255,0.28)');
        const barH = ev.kind === 'cloud' ? (p.voices > 36 ? 2 : 3) : 6;
        ctx.fillRect(x, y - barH / 2, bw, barH);

        const isSparseEdge = ev.kind === 'cloud' && (ev.cloudPos < 3 || ev.cloudPos >= ev.cloudTotal - 3);
        const showLabel = ev.kind !== 'cloud' || isSparseEdge || active || (cloudIdx % labelStep === 0);
        if (ev.kind === 'cloud') cloudIdx++;
        if (showLabel) {
          ctx.font = ev.kind === 'cloud' ? '9px ui-monospace, monospace' : 'bold 11px ui-monospace, monospace';
          ctx.fillStyle = active ? '#FFFFFF' : (passed ? 'rgba(255,255,255,0.84)' : 'rgba(255,255,255,0.46)');
          ctx.fillText(ev.label.toUpperCase(), x, y - (ev.kind === 'cloud' ? 5 : 9));
        }
      }

      if (analyser && state.playing && freqData) {
        analyser.getByteFrequencyData(freqData);
        const bins = 48;
        const bw = w / bins;
        ctx.fillStyle = 'rgba(255,255,255,0.20)';
        for (let b = 0; b < bins; b++) {
          const bh = Math.round((freqData[b] / 255) * 22);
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


def nav_html_15(num: int) -> str:
    links = []
    for k in range(1, 16):
        cls = ' class="current"' if k == num else ""
        links.append(f'<a href="sound_{k}.html"{cls}>{k:02d}</a>')
    return "\n        ".join(links)


def patch_nav_1_to_15(root: Path) -> None:
    for k in range(1, 14):
        p = root / f"sound_{k}.html"
        if not p.exists():
            continue
        html = p.read_text(encoding="utf-8")
        html = re.sub(
            r'(<nav aria-label="Sound explorations">\s*)(.*?)(\s*</nav>)',
            lambda m: m.group(1) + nav_html_15(k) + m.group(3),
            html,
            flags=re.S,
        )
        html = html.replace("01–13 EXPLORATIONS", "01–15 EXPLORATIONS")
        p.write_text(html, encoding="utf-8")


def b64_file(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def b64_compact_mono_mp3(src_path: Path, cache_dir: Path) -> str:
    """Compact 64 kbps mono MP3 (broadcast-transparent speech!) to keep 64-voice HTML crisp & lightweight."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / (src_path.stem + ".mp3")
    if not dst.exists() or dst.stat().st_mtime < src_path.stat().st_mtime:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(src_path), "-ac", "1", "-ar", "44100", "-b:a", "64k", str(dst)],
            check=True,
        )
    return base64.b64encode(dst.read_bytes()).decode("ascii")


def build_solo_bundle(structure: str, word_bank: dict, ais: list[dict], humans: list[dict], root: Path) -> dict:
    by_book = {b["slug"]: b for b in word_bank["bookends_14"]}
    by_a = {e["name"]: e for e in ais}
    by_h = {e["name"]: e for e in humans}
    solos = {}
    for sp, b_open_slug, b_close_slug in [
        ("Lily",  "b01_lily_ai_is_fast",  "b02_lily_kind_is_human"),
        ("Sarah", "b03_sarah_ai_is_fast", "b04_sarah_kind_is_human"),
        ("Brian", "b05_brian_ai_is_fast", "b06_brian_kind_is_human"),
    ]:
        if structure == "adj_bridge":
            bo = by_book[b_open_slug]
            bc = by_book[b_close_slug]
            solos[sp] = {
                "open": {
                    "b64": b64_file(root / bo["file"]),
                    "speech_start": bo["speech_start"],
                    "speech_end": bo["speech_end"],
                },
                "close": {
                    "b64": b64_file(root / bc["file"]),
                    "speech_start": bc["speech_start"],
                    "speech_end": bc["speech_end"],
                    "t_human": bc["words"]["human"][0],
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
    word_bank = json.loads((root / "audio" / "raw" / "words" / "manifest_64_unique.json").read_text(encoding="utf-8"))
    ais = json.loads((root / "audio" / "raw" / "ai_only" / "manifest.json").read_text(encoding="utf-8"))
    humans = json.loads((root / "audio" / "raw" / "human_only" / "manifest.json").read_text(encoding="utf-8"))

    assert len(word_bank["adjectives"]) == 64 and len({e["word"].lower() for e in word_bank["adjectives"]}) == 64
    assert len(word_bank["nouns"]) == 64 and len({e["word"].lower() for e in word_bank["nouns"]}) == 64

    adj_prio = build_priority_map(word_bank["adjectives"], ADJ_CORE_FIRST)
    noun_prio = build_priority_map(word_bank["nouns"], NOUN_CORE_FIRST)

    exp_dir = root / "audio" / "explorations"
    exp_dir.mkdir(parents=True, exist_ok=True)
    web_cache = root / "audio" / "raw" / "words" / "_web64"
    ir = make_cathedral_ir(rt60=1.75, seed=149)

    bed_up = synthesize_5s_upward_bed(seed=141)
    bed_wav = exp_dir / "bed_5s_up.wav"
    bed_mp3 = exp_dir / "bed_5s_up.mp3"
    export_wav_and_mp3(bed_up, bed_wav, bed_mp3)
    bed_b64 = b64_file(bed_mp3)

    adj_cloud = [
        {
            "idx": i,
            "prio": adj_prio[it["word"]],
            "word": it["word"],
            "speaker": it["speaker"],
            "f0": it["f0_hz"],
            "speech_start": it["speech_start"],
            "speech_end": it["speech_end"],
            "b64": b64_compact_mono_mp3(root / it["file"], web_cache),
        }
        for i, it in enumerate(word_bank["adjectives"])
    ]
    noun_cloud = [
        {
            "idx": i,
            "prio": noun_prio[it["word"]],
            "word": it["word"],
            "speaker": it["speaker"],
            "f0": it["f0_hz"],
            "speech_start": it["speech_start"],
            "speech_end": it["speech_end"],
            "b64": b64_compact_mono_mp3(root / it["file"], web_cache),
        }
        for i, it in enumerate(word_bank["nouns"])
    ]
    solos_adj = build_solo_bundle("adj_bridge", word_bank, ais, humans, root)
    solos_noun = build_solo_bundle("noun_spectrum", word_bank, ais, humans, root)

    specs = [
        (
            14,
            "adj_bridge",
            adj_prio,
            "“AI is fast” → [64 Unique Adjectives] → “Kind is human” · ↑ L→R",
            "DYNAMIC 4–8s SETTLE · 64 UNIQUE ADJECTIVES · ↑ L→R",
            "Full-utterance robotic solo “AI is fast.” launches on the LEFT, distributes smoothly from fully even (0%) to extremely mid-concentrated (100%) across up to 64 unique adjectives, and resolves naturally into solo warm “Kind is human.” on the RIGHT at your target settle time (4–8s).",
            {"voices": 48, "dist": 55, "settle": 4.0, "gap1": -110, "gap2": -60, "bed": 60, "robot": 100, "pitch": 65, "width": 90, "space": 100},
        ),
        (
            15,
            "noun_spectrum",
            noun_prio,
            "“AI” → [64 Unique Nouns] → “Human” · Upward Pitch ↑ · L→R",
            "DYNAMIC 4–8s SETTLE · 64 UNIQUE NOUNS · ↑ L→R",
            "Solo robotic “AI” launches on the LEFT and sweeps across up to 64 unique non-repeating nouns (machine → circuit → silicon → … → lover → heart → soul) with controllable even-to-middle concentration and adjustable settle target (4–8s), landing on solo warm “Human” on the RIGHT.",
            {"voices": 48, "dist": 55, "settle": 4.0, "gap1": -110, "gap2": -60, "bed": 60, "robot": 100, "pitch": 65, "width": 90, "space": 100},
        ),
    ]

    for num, structure, pmap, title, tag, desc, defs in specs:
        stereo = build_5s_upward_lr(
            structure=structure,
            word_bank=word_bank,
            prio_map=pmap,
            ais=ais,
            humans=humans,
            bed_up=bed_up,
            ir=ir,
            root=root,
            solo_speaker="Lily",
            n_voices=defs["voices"],
            mid_dist=defs["dist"] / 100.0,
            gap_after_ai_ms=defs["gap1"],
            gap_before_human_ms=defs["gap2"],
            soundtrack_vol=defs["bed"] / 100.0,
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
            HTML_TEMPLATE_14_15
            .replace("__NUM__", f"{num:02d}")
            .replace("__TITLE__", title)
            .replace("__TAG__", tag)
            .replace("__DESC__", desc)
            .replace("__DEF_VOICES__", str(defs["voices"]))
            .replace("__DEF_DIST__", str(defs["dist"]))
            .replace("__DEF_SETTLE__", f"{defs['settle']:.1f}")
            .replace("__DEF_GAP1__", str(defs["gap1"]))
            .replace("__DEF_GAP2__", str(defs["gap2"]))
            .replace("__DEF_BED__", str(defs["bed"]))
            .replace("__DEF_ROBOT__", str(defs["robot"]))
            .replace("__DEF_PITCH__", str(defs["pitch"]))
            .replace("__DEF_WIDTH__", str(defs["width"]))
            .replace("__DEF_SPACE__", str(defs["space"]))
            .replace("__NAV_LINKS__", nav_html_15(num))
            .replace("__CONFIG_JSON__", json.dumps(cfg, separators=(",", ":")))
        )
        out_html = root / f"sound_{num}.html"
        out_html.write_text(html, encoding="utf-8")
        print(f"sound_{num}.html ({out_html.stat().st_size/1024:6.1f} KB) | dur={stereo.shape[1]/SR:.2f}s | {title}")
        print_rms_profile(stereo, f"sound_{num}")

    patch_nav_1_to_15(root)
    print("Updated 01..15 navigation across sound_1..15.html")


if __name__ == "__main__":
    main()
