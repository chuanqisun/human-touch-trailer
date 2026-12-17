"""
Generate the decomposed modular word bank for Sound Explorations 10, 11, 12, and 13:
  - audio/raw/words/connectors/   ("AI is." and "is human." for Sarah & Lily, cleanly decomposed)
  - audio/raw/words/adjectives/   (18 diverse voices spanning machine -> human adjectives)
  - audio/raw/words/nouns/        (18 diverse voices spanning machine -> human kinship nouns)
  - audio/raw/words/manifest.json (complete metadata: file, duration, speech_start, speech_end, f0_hz)

Uses ONLY verified premade/public ElevenLabs voices (zero cloned personal voices).
Caches every file so re-runs never waste API quota.
"""

from __future__ import annotations

import base64
import json
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy import signal

from compose_soundtrack import SR, load_audio_with_atempo


VOICES = {
    "Sarah":      ("EXAVITQu4vr4xnSDxMaL", "F / American / warm"),
    "Charlie":    ("IKne3meq5aSn9XLyUdCD", "M / Australian / energetic"),
    "Lily":       ("pFZP5JQG7iQjIQuC4Bku", "F / British / velvety"),
    "George":     ("JBFqnCBsd6RMkjVDRZzb", "M / British / warm"),
    "Bill":       ("pqHfZKP75CvOlQylNhV4", "M / American / elder"),
    "Amy":        ("bhJUNIXWQQ94l8eI2VUf", "F / Beijing Mandarin / gentle"),
    "River":      ("SAz9YHcvj6GT2YYXdXww", "N / American / relaxed"),
    "Lucky Chan": ("R5E9sH7cGUEbuu7YE7K7", "M / Hong Kong Cantonese"),
    "Ryan":       ("NOUqdwPiNzHaOPOi4vC8", "M / elder British / deep"),
    "Alice":      ("Xb7hH8MSUJpSbSDYk0k2", "F / British / crisp"),
    "Emmaline":   ("nDJIICjR9zfJExIFeSCN", "F / youth British / bright"),
    "Jane":       ("0Aj540a9UWvQPWdx9Zq4", "F / Taiwan Mandarin / calm"),
    "Ren":        ("Z7x6vTWwfdHCalSvpKNn", "M / Japanese / serene deep"),
    "Brian":      ("nPczCjzI2devNBz1zQrb", "M / American / baritone"),
    "Kanna Fuji": ("2p4TIqCFIW0l01AUiQLA", "F / Japanese / elegant"),
    "Jessica":    ("cgSgspJ2msm6clMCkdW9", "F / American / bright warm"),
}

# Ordered along Machine -> Transitional -> Deeply Human emotional arc
ADJECTIVES = [
    ("adj01_fast",       "Charlie",    "Fast."),
    ("adj02_precise",    "George",     "Precise."),
    ("adj03_logical",    "Bill",       "Logical."),
    ("adj04_vast",       "Ryan",       "Vast."),
    ("adj05_tireless",   "Alice",      "Tireless."),
    ("adj06_sharp",      "Lucky Chan", "Sharp."),
    ("adj07_endless",    "River",      "Endless."),
    ("adj08_curious",    "Sarah",      "Curious."),
    ("adj09_searching",  "Ren",        "Searching."),
    ("adj10_learning",   "Kanna Fuji", "Learning."),
    ("adj11_dreaming",   "Emmaline",   "Dreaming."),
    ("adj12_listening",  "Jane",       "Listening."),
    ("adj13_fragile",    "Amy",        "Fragile."),
    ("adj14_tender",     "Lily",       "Tender."),
    ("adj15_warm",       "Brian",      "Warm."),
    ("adj16_kind",       "Jessica",    "Kind."),
    ("adj17_alive",      "Sarah",      "Alive."),
    ("adj18_real",       "Brian",      "Real."),
]

# Ordered along Machine -> Tool -> Companion -> Intimate Human Kinship arc
NOUNS = [
    ("n01_machine",   "Charlie",    "Machine."),
    ("n02_computer",  "George",     "Computer."),
    ("n03_code",      "Bill",       "Code."),
    ("n04_signal",    "Alice",      "Signal."),
    ("n05_tool",      "Ryan",       "Tool."),
    ("n06_engine",    "Lucky Chan", "Engine."),
    ("n07_mirror",    "River",      "Mirror."),
    ("n08_voice",     "Kanna Fuji", "Voice."),
    ("n09_guide",     "Ren",        "Guide."),
    ("n10_teacher",   "Jane",       "Teacher."),
    ("n11_partner",   "Jessica",    "Partner."),
    ("n12_neighbor",  "Bill",       "Neighbor."),
    ("n13_companion", "Emmaline",   "Companion."),
    ("n14_friend",    "Amy",        "Friend."),
    ("n15_sister",    "Sarah",      "Sister."),
    ("n16_brother",   "Brian",      "Brother."),
    ("n17_lover",     "Lily",       "Lover."),
    ("n18_soul",      "George",     "Soul."),
]

# Solo connectors for crisp natural prosody ("AI is" + "is Human")
CONNECTORS = [
    ("c01_sarah_ai_is",    "Sarah", "AI is"),
    ("c02_sarah_is_human", "Sarah", "is human."),
    ("c03_lily_ai_is",     "Lily",  "AI is"),
    ("c04_lily_is_human",  "Lily",  "is human."),
    ("c05_brian_ai_is",    "Brian", "AI is"),
    ("c06_brian_is_human", "Brian", "is human."),
]


def load_api_key(root: Path) -> str:
    for line in (root / ".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            if k.strip() == "ELEVEN_LABS_API_KEY":
                return v.strip().strip('"').strip("'")
    raise RuntimeError("ELEVEN_LABS_API_KEY not found in .env")


def est_f0_and_peak(mp3_path: Path, s_start: float, s_end: float) -> tuple[float, float]:
    a = load_audio_with_atempo(mp3_path, 1.0)
    i0 = max(0, int(s_start * SR))
    i1 = min(len(a), max(i0 + int(0.08 * SR), int(s_end * SR)))
    seg = a[i0:i1]
    win = max(1, int(0.025 * SR))
    env = np.sqrt(np.convolve(seg * seg, np.ones(win) / win, mode="same"))
    pk_off = float(np.argmax(env) / SR)

    n = len(seg)
    core = seg[int(n * 0.12):max(int(n * 0.12) + 512, int(n * 0.80))]
    sos = signal.butter(4, [75.0 / (SR / 2), 380.0 / (SR / 2)], btype="bandpass", output="sos")
    y = signal.sosfiltfilt(sos, core)
    ac = signal.correlate(y, y, mode="full")[len(y) - 1:]
    min_lag, max_lag = int(SR / 340.0), min(len(ac) - 1, int(SR / 75.0))
    if max_lag <= min_lag:
        return 165.0, pk_off
    lag = min_lag + int(np.argmax(ac[min_lag:max_lag]))
    return float(SR / lag), pk_off


def find_word_bounds(align: dict, dur: float) -> tuple[float, float, dict[str, list[float]]]:
    chars = align.get("characters") or []
    starts = align.get("character_start_times_seconds") or []
    ends = align.get("character_end_times_seconds") or []
    if not chars or not starts or not ends:
        return 0.03, max(0.25, dur - 0.1), {}

    # Parse individual word timings
    words: dict[str, list[float]] = {}
    cur_w = []
    w_s = None
    w_e = None
    for ch, cs, ce in zip(chars, starts, ends):
        if ch.isalpha():
            if w_s is None:
                w_s = float(cs)
            w_e = float(ce)
            cur_w.append(ch.lower())
        else:
            if cur_w:
                words["".join(cur_w)] = [round(w_s, 3), round(w_e, 3)]
                cur_w, w_s, w_e = [], None, None
    if cur_w:
        words["".join(cur_w)] = [round(w_s, 3), round(w_e, 3)]

    # Overall alpha speech start/end
    alpha_idx = [i for i, c in enumerate(chars) if c.isalpha()]
    s0 = float(starts[alpha_idx[0]]) if alpha_idx else 0.03
    s1 = float(ends[alpha_idx[-1]]) if alpha_idx else max(0.25, dur - 0.1)
    return round(s0, 3), round(s1, 3), words


def generate_one(api_key: str, root: Path, category: str, slug: str, speaker: str, text: str) -> dict:
    vid, profile = VOICES[speaker]
    out_dir = root / "audio" / "raw" / "words" / category
    out_dir.mkdir(parents=True, exist_ok=True)
    mp3_p = out_dir / f"{slug}.mp3"
    json_p = out_dir / f"{slug}.json"

    if not mp3_p.exists() or not json_p.exists():
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{vid}/with-timestamps?output_format=mp3_44100_128"
        # Clean, crisp, natural delivery (slightly calmer for later human words)
        payload = json.dumps({
            "text": text,
            "model_id": "eleven_multilingual_v2",
            "voice_settings": {
                "stability": 0.68,
                "similarity_boost": 0.75,
                "style": 0.08,
                "use_speaker_boost": False,
            },
        }).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={
            "xi-api-key": api_key,
            "Content-Type": "application/json",
        })
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        mp3_p.write_bytes(base64.b64decode(data["audio_base64"]))
        align = data.get("alignment") or data.get("normalized_alignment") or {}
        json_p.write_text(json.dumps(align, indent=2), encoding="utf-8")
    else:
        align = json.loads(json_p.read_text(encoding="utf-8"))

    dur = float(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(mp3_p)
    ]).decode().strip())
    s0, s1, words = find_word_bounds(align, dur)
    f0, pk_off = est_f0_and_peak(mp3_p, s0, s1)
    rel = mp3_p.relative_to(root).as_posix()
    return {
        "slug": slug,
        "category": category,
        "word": text.rstrip("."),
        "speaker": speaker,
        "voice_id": vid,
        "profile": profile,
        "text": text,
        "file": rel,
        "duration": round(dur, 4),
        "speech_start": s0,
        "speech_end": s1,
        "words": words,
        "f0_hz": round(f0, 1),
        "peak_offset": round(pk_off, 3),
    }


def main():
    root = Path("/home/stack/repos/temp/fingerprint-qr")
    api_key = load_api_key(root)

    tasks = (
        [("connectors", s, sp, tx) for s, sp, tx in CONNECTORS]
        + [("adjectives", s, sp, tx) for s, sp, tx in ADJECTIVES]
        + [("nouns", s, sp, tx) for s, sp, tx in NOUNS]
    )

    results = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        fut_map = {
            ex.submit(generate_one, api_key, root, cat, slug, sp, tx): (cat, slug)
            for cat, slug, sp, tx in tasks
        }
        for fut in as_completed(fut_map):
            cat, slug = fut_map[fut]
            rec = fut.result()
            results[(cat, slug)] = rec
            print(
                f"OK [{cat:10s}] {slug:18s} {rec['word']:12s} | "
                f"{rec['speaker']:10s} | {rec['speech_start']:.2f}..{rec['speech_end']:.2f}s | f0={rec['f0_hz']:5.1f}Hz"
            )

    manifest = {
        "connectors": [results[("connectors", s)] for s, _, _ in CONNECTORS],
        "adjectives": [results[("adjectives", s)] for s, _, _ in ADJECTIVES],
        "nouns":      [results[("nouns", s)] for s, _, _ in NOUNS],
    }
    out_m = root / "audio" / "raw" / "words" / "manifest.json"
    out_m.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved {out_m} ({len(tasks)} modular voice clips ready)")


if __name__ == "__main__":
    main()
