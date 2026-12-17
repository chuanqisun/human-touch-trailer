"""
Generate 16 diverse human voice utterances for "Human Touch" using the
ElevenLabs Text-to-Speech API (`/with-timestamps` endpoint) from lines in
`what-is-human-touch.md`.

Saves untouched raw MP3 audio + exact character/word alignment metadata into
`audio/raw/` and writes a unified `audio/raw/manifest.json`.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

# Curated cast of 16 diverse premade/public professional voices from the account
# (balanced across gender, age, global accents, and vocal timbres; zero cloned voices).
CAST = [
    # (slug, voice_id, display_name, profile, line_num, stability, style)
    ("01_sarah_curiosity",       "EXAVITQu4vr4xnSDxMaL", "Sarah",      "F / young / American / warm",           1,  0.50, 0.20),
    ("02_charlie_agency",        "IKne3meq5aSn9XLyUdCD", "Charlie",    "M / young / Australian / energetic",    2,  0.48, 0.25),
    ("03_lily_empathy",          "pFZP5JQG7iQjIQuC4Bku", "Lily",       "F / middle / British / velvety",        3,  0.52, 0.22),
    ("04_george_imagination",    "JBFqnCBsd6RMkjVDRZzb", "George",     "M / middle / British / storyteller",    4,  0.55, 0.18),
    ("05_bill_mastery",          "pqHfZKP75CvOlQylNhV4", "Bill",       "M / elder / American / wise",           5,  0.60, 0.15),
    ("06_amy_connection",        "bhJUNIXWQQ94l8eI2VUf", "Amy",        "F / young / Beijing Mandarin accent",   7,  0.50, 0.20),
    ("07_river_creativity",      "SAz9YHcvj6GT2YYXdXww", "River",      "N / middle / American / relaxed",       9,  0.55, 0.15),
    ("08_lucky_discovery",       "R5E9sH7cGUEbuu7YE7K7", "Lucky Chan", "M / middle / Hong Kong Cantonese",     11,  0.52, 0.18),
    ("09_ryan_wisdom",           "NOUqdwPiNzHaOPOi4vC8", "Ryan",       "M / elder / British / deep timbre",    12,  0.58, 0.15),
    ("10_alice_craft",           "Xb7hH8MSUJpSbSDYk0k2", "Alice",      "F / middle / British / crisp",         19,  0.55, 0.18),
    ("11_emmaline_wonder",       "nDJIICjR9zfJExIFeSCN", "Emmaline",   "F / youth / British / bright",         29,  0.45, 0.25),
    ("12_jane_presence",         "0Aj540a9UWvQPWdx9Zq4", "Jane",       "F / middle / Taiwan Mandarin / calm",  24,  0.60, 0.12),
    ("13_ren_listening",         "Z7x6vTWwfdHCalSvpKNn", "Ren",        "M / young / Japanese / calm deep",     58,  0.58, 0.15),
    ("14_brian_courage",         "nPczCjzI2devNBz1zQrb", "Brian",      "M / middle / American / baritone",     70,  0.55, 0.18),
    ("15_kanna_asking_why",      "2p4TIqCFIW0l01AUiQLA", "Kanna Fuji", "F / young / Japanese / elegant",       92,  0.52, 0.20),
    ("16_jessica_staying_human", "cgSgspJ2msm6clMCkdW9", "Jessica",    "F / young / American / bright warm",  100,  0.48, 0.25),
]


def load_utterances(md_path: Path) -> dict[int, str]:
    lines = {}
    for raw in md_path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\s*(\d+)\.\s+(.+?)\s*$", raw)
        if m:
            lines[int(m.group(1))] = m.group(2)
    return lines


def parse_word_timings(alignment: dict, text: str) -> dict:
    """Extract exact start/end times for each word (especially 'is', 'human', 'touch')."""
    chars = alignment.get("characters", [])
    starts = alignment.get("character_start_times_seconds", [])
    ends = alignment.get("character_end_times_seconds", [])

    words = []
    cur_chars = []
    cur_start = None
    cur_end = None

    for ch, s, e in zip(chars, starts, ends):
        if ch.isalnum() or ch in ("'", "-"):
            if cur_start is None:
                cur_start = float(s)
            cur_chars.append(ch)
            cur_end = float(e)
        else:
            if cur_chars:
                words.append({
                    "word": "".join(cur_chars),
                    "start": cur_start,
                    "end": cur_end,
                })
                cur_chars = []
                cur_start = None
                cur_end = None
    if cur_chars:
        words.append({"word": "".join(cur_chars), "start": cur_start, "end": cur_end})

    # Locate the trailing "is", "human", "touch"
    lower_words = [w["word"].lower() for w in words]
    t_speech_start = words[0]["start"] if words else 0.0
    t_speech_end = words[-1]["end"] if words else 0.0

    t_is = t_human = t_touch = t_touch_end = None
    # Search from the end so "Staying human is human touch" finds the FINAL "human"!
    for i in range(len(words) - 1, -1, -1):
        lw = lower_words[i]
        if lw == "touch" and t_touch is None:
            t_touch = words[i]["start"]
            t_touch_end = words[i]["end"]
        elif lw == "human" and t_touch is not None and t_human is None:
            t_human = words[i]["start"]
        elif lw == "is" and t_human is not None and t_is is None:
            t_is = words[i]["start"]
            break

    return {
        "words": words,
        "speech_start": t_speech_start,
        "speech_end": t_speech_end,
        "t_is": t_is,
        "t_human": t_human,
        "t_touch": t_touch,
        "t_touch_end": t_touch_end,
        "tail_dur": (t_touch_end - t_is) if (t_touch_end is not None and t_is is not None) else None,
    }


def probe_duration(path: Path) -> float:
    r = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path),
        ],
        capture_output=True, text=True, check=True,
    )
    return float(r.stdout.strip())


def main():
    root = Path("/home/stack/repos/temp/fingerprint-qr")
    load_dotenv(root / ".env")
    api_key = os.environ.get("ELEVEN_LABS_API_KEY", "").strip()
    assert api_key, "ELEVEN_LABS_API_KEY not found in .env"

    utterances = load_utterances(root / "what-is-human-touch.md")
    raw_dir = root / "audio" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    headers = {
        "xi-api-key": api_key,
        "Content-Type": "application/json",
    }

    manifest = []
    for slug, voice_id, name, profile, line_num, stability, style in CAST:
        text = utterances[line_num]
        mp3_path = raw_dir / f"{slug}.mp3"
        meta_path = raw_dir / f"{slug}.json"

        if mp3_path.exists() and meta_path.exists():
            print(f"[cached] {slug:26s} | {text}")
            alignment = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/with-timestamps"
            payload = {
                "text": text,
                "model_id": "eleven_multilingual_v2",
                "output_format": "mp3_44100_128",
                "voice_settings": {
                    "stability": stability,
                    "similarity_boost": 0.78,
                    "style": style,
                    "use_speaker_boost": True,
                },
            }
            resp = requests.post(url, headers=headers, json=payload, timeout=45)
            if not resp.ok:
                raise RuntimeError(f"ElevenLabs error for {slug} ({voice_id}): {resp.status_code} {resp.text[:300]}")
            data = resp.json()
            audio_bytes = base64.b64decode(data["audio_base64"])
            mp3_path.write_bytes(audio_bytes)
            alignment = data.get("normalized_alignment") or data.get("alignment") or {}
            meta_path.write_text(json.dumps(alignment, indent=2), encoding="utf-8")
            print(f"[gen]    {slug:26s} | {len(audio_bytes)/1024:5.1f} KB | {text}")
            time.sleep(0.2)

        dur = probe_duration(mp3_path)
        timings = parse_word_timings(alignment, text)
        entry = {
            "slug": slug,
            "voice_id": voice_id,
            "name": name,
            "profile": profile,
            "line_num": line_num,
            "text": text,
            "file": str(mp3_path.relative_to(root)),
            "duration": round(dur, 4),
            **timings,
        }
        manifest.append(entry)

    manifest_path = raw_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved {len(manifest)} raw utterances + manifest to {manifest_path}")
    print("\nTiming summary:")
    for e in manifest:
        print(
            f"  {e['slug']:26s} | dur={e['duration']:4.2f}s | "
            f"start={e['speech_start']:4.2f}s | is={e['t_is'] or 0:4.2f}s | "
            f"human={e['t_human'] or 0:4.2f}s | touch_end={e['t_touch_end'] or 0:4.2f}s | "
            f"tail={e['tail_dur'] or 0:4.2f}s"
        )


if __name__ == "__main__":
    main()
