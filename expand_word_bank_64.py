"""
Expand our modular word bank to:
  - 6 natural full-utterance connectors for sound_14:
      "AI is fast." and "Kind is human." (Lily, Sarah, Brian)
  - 64 UNIQUE adjectives (excluding "Fast" and "Kind", ordered Machine -> Human)
  - 64 UNIQUE nouns (excluding "AI" and "Human", ordered Machine -> Kinship)
across all 16 verified public ElevenLabs voices (ZERO repeats anywhere!).

Reuses all already-cached clips and generates only missing clips (~72 tiny clips).
Outputs: audio/raw/words/manifest_64_unique.json
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from generate_word_bank import VOICES, generate_one, load_api_key

SPEAKER_CYCLE = list(VOICES.keys())

# Natural full-utterance bookends for sound_14 ("AI is fast." ... "Kind is human.")
BOOKENDS_14 = [
    ("b01_lily_ai_is_fast",       "Lily",  "AI is fast."),
    ("b02_lily_kind_is_human",    "Lily",  "Kind is human."),
    ("b03_sarah_ai_is_fast",      "Sarah", "AI is fast."),
    ("b04_sarah_kind_is_human",   "Sarah", "Kind is human."),
    ("b05_brian_ai_is_fast",      "Brian", "AI is fast."),
    ("b06_brian_kind_is_human",   "Brian", "Kind is human."),
]

# Existing cached adjective slugs -> reuse exact filenames so zero wasted calls!
EXISTING_ADJ = {
    "instant":    ("adj20_instant",    "Alice"),
    "precise":    ("adj02_precise",    "George"),
    "logical":    ("adj03_logical",    "Bill"),
    "silent":     ("adj19_silent",     "Ren"),
    "electric":   ("adj21_electric",   "Charlie"),
    "tireless":   ("adj05_tireless",   "Alice"),
    "sharp":      ("adj06_sharp",      "Lucky Chan"),
    "vast":       ("adj04_vast",       "Ryan"),
    "endless":    ("adj07_endless",    "River"),
    "infinite":   ("adj22_infinite",   "George"),
    "awake":      ("adj23_awake",      "Jessica"),
    "curious":    ("adj08_curious",    "Sarah"),
    "searching":  ("adj09_searching",  "Ren"),
    "wandering":  ("adj24_wandering",  "River"),
    "learning":   ("adj10_learning",   "Kanna Fuji"),
    "dreaming":   ("adj11_dreaming",   "Emmaline"),
    "listening":  ("adj12_listening",  "Jane"),
    "hopeful":    ("adj25_hopeful",    "Emmaline"),
    "patient":    ("adj26_patient",    "Bill"),
    "fragile":    ("adj13_fragile",    "Amy"),
    "vulnerable": ("adj30_vulnerable", "Jane"),
    "gentle":     ("adj27_gentle",     "Kanna Fuji"),
    "honest":     ("adj28_honest",     "Ryan"),
    "brave":      ("adj29_brave",      "Lucky Chan"),
    "tender":     ("adj14_tender",     "Lily"),
    "warm":       ("adj15_warm",       "Brian"),
    "present":    ("adj31_present",    "Amy"),
    "alive":      ("adj17_alive",      "Sarah"),
    "real":       ("adj18_real",       "Brian"),
    "beloved":    ("adj32_beloved",    "Lily"),
}

# 64 UNIQUE cloud adjectives (excluding "Fast" and "Kind"), Machine -> Deeply Human
ORDERED_64_ADJ = [
    "instant", "exact", "precise", "logical", "binary", "calculated", "digital", "numeric",
    "silent", "electric", "metallic", "tireless", "boundless", "sharp", "vast", "endless",
    "infinite", "swift", "fluent", "luminous", "vivid", "alert", "awake", "watchful",
    "curious", "restless", "searching", "wandering", "questioning", "learning", "growing", "evolving",
    "dreaming", "imagining", "listening", "sensing", "feeling", "hopeful", "wondering", "patient",
    "quiet", "still", "humble", "fragile", "uncertain", "imperfect", "vulnerable", "delicate",
    "gentle", "soft", "honest", "true", "brave", "fierce", "open", "tender",
    "warm", "loving", "forgiving", "present", "breathing", "alive", "real", "beloved",
]

EXISTING_NOUN = {
    "machine":   ("n01_machine",   "Charlie"),
    "circuit":   ("n19_circuit",   "Alice"),
    "computer":  ("n02_computer",  "George"),
    "algorithm": ("n20_algorithm", "Ryan"),
    "code":      ("n03_code",      "Bill"),
    "wire":      ("n21_wire",      "Charlie"),
    "signal":    ("n04_signal",    "Alice"),
    "tool":      ("n05_tool",      "Ryan"),
    "engine":    ("n06_engine",    "Lucky Chan"),
    "spark":     ("n22_spark",     "Jessica"),
    "lens":      ("n23_lens",      "River"),
    "mirror":    ("n07_mirror",    "River"),
    "bridge":    ("n24_bridge",    "Brian"),
    "echo":      ("n25_echo",      "Jane"),
    "voice":     ("n08_voice",     "Kanna Fuji"),
    "guide":     ("n09_guide",     "Ren"),
    "muse":      ("n26_muse",      "Kanna Fuji"),
    "teacher":   ("n10_teacher",   "Jane"),
    "ally":      ("n27_ally",      "Lucky Chan"),
    "partner":   ("n11_partner",   "Jessica"),
    "neighbor":  ("n12_neighbor",  "Bill"),
    "confidant": ("n28_confidant", "George"),
    "companion": ("n13_companion", "Emmaline"),
    "friend":    ("n14_friend",    "Amy"),
    "sister":    ("n15_sister",    "Sarah"),
    "brother":   ("n16_brother",   "Brian"),
    "mother":    ("n29_mother",    "Sarah"),
    "father":    ("n30_father",    "Bill"),
    "child":     ("n31_child",     "Emmaline"),
    "lover":     ("n17_lover",     "Lily"),
    "heart":     ("n32_heart",     "Ren"),
    "soul":      ("n18_soul",      "George"),
}

# 64 UNIQUE cloud nouns (excluding "AI" and "Human"), Machine -> Kinship
ORDERED_64_NOUN = [
    "machine", "circuit", "silicon", "chip", "computer", "processor", "algorithm", "matrix",
    "code", "data", "wire", "network", "signal", "pulse", "sensor", "tool",
    "engine", "instrument", "device", "system", "spark", "current", "lens", "prism",
    "glass", "mirror", "window", "door", "bridge", "canvas", "echo", "shadow",
    "voice", "whisper", "language", "story", "memory", "thought", "dream", "guide",
    "compass", "muse", "mentor", "teacher", "student", "witness", "ally", "partner",
    "stranger", "traveler", "neighbor", "confidant", "companion", "friend", "sister", "brother",
    "daughter", "son", "mother", "father", "child", "lover", "heart", "soul",
]


def build_specs(ordered: list[str], existing: dict[str, tuple[str, str]], prefix: str) -> list[tuple[str, str, str]]:
    assert len(ordered) == 64 and len(set(ordered)) == 64, "Must have 64 unique words!"
    specs = []
    new_idx = 33
    for i, w in enumerate(ordered):
        if w in existing:
            slug, sp = existing[w]
        else:
            slug = f"{prefix}{new_idx:02d}_{w}"
            sp = SPEAKER_CYCLE[(i * 5 + new_idx) % len(SPEAKER_CYCLE)]
            new_idx += 1
        specs.append((slug, sp, w.capitalize() + "."))
    return specs


def main():
    root = Path("/home/stack/repos/temp/fingerprint-qr")
    api_key = load_api_key(root)

    adj_specs = build_specs(ORDERED_64_ADJ, EXISTING_ADJ, "adj")
    noun_specs = build_specs(ORDERED_64_NOUN, EXISTING_NOUN, "n")

    tasks = (
        [("connectors", s, sp, tx) for s, sp, tx in BOOKENDS_14]
        + [("adjectives", s, sp, tx) for s, sp, tx in adj_specs]
        + [("nouns", s, sp, tx) for s, sp, tx in noun_specs]
    )

    results = {}
    new_count = 0
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = {}
        for cat, slug, sp, tx in tasks:
            p = root / "audio" / "raw" / "words" / cat / f"{slug}.mp3"
            existed = p.exists()
            futs[ex.submit(generate_one, api_key, root, cat, slug, sp, tx)] = (cat, slug, existed)
        for fut in as_completed(futs):
            cat, slug, existed = futs[fut]
            rec = fut.result()
            results[(cat, slug)] = rec
            if not existed:
                new_count += 1
                print(f"NEW [{cat:10s}] {slug:18s} {rec['word']:14s} | {rec['speaker']:10s} | {rec['speech_start']:.2f}..{rec['speech_end']:.2f}s")

    manifest = {
        "bookends_14": [results[("connectors", s)] for s, _, _ in BOOKENDS_14],
        "adjectives":  [results[("adjectives", s)] for s, _, _ in adj_specs],
        "nouns":       [results[("nouns", s)] for s, _, _ in noun_specs],
    }
    assert len({e["word"].lower() for e in manifest["adjectives"]}) == 64
    assert len({e["word"].lower() for e in manifest["nouns"]}) == 64
    out_m = root / "audio" / "raw" / "words" / "manifest_64_unique.json"
    out_m.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nGenerated {new_count} new clips. Saved {out_m}: 6 bookends + 64 unique adjectives + 64 unique nouns.")


if __name__ == "__main__":
    main()
