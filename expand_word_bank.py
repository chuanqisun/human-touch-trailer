"""
Expand our modular word bank (audio/raw/words/) from 18 -> 32 adjectives and 18 -> 32 nouns
across 16 diverse verified public ElevenLabs voices so 18-64 voice clouds in sound_14 & sound_15
have rich lexical variety without repetition fatigue.

Reuses all 42 already-cached clips and generates only the 28 new single-word clips (~170 chars).
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from generate_word_bank import (
    ADJECTIVES as BASE_ADJ,
    CONNECTORS,
    NOUNS as BASE_NOUNS,
    generate_one,
    load_api_key,
)

# 14 additional poetic adjectives spanning Machine -> Transitional -> Deeply Human
EXTRA_ADJECTIVES = [
    ("adj19_silent",     "Ren",        "Silent."),
    ("adj20_instant",    "Alice",      "Instant."),
    ("adj21_electric",   "Charlie",    "Electric."),
    ("adj22_infinite",   "George",     "Infinite."),
    ("adj23_awake",      "Jessica",    "Awake."),
    ("adj24_wandering",  "River",      "Wandering."),
    ("adj25_hopeful",    "Emmaline",   "Hopeful."),
    ("adj26_patient",    "Bill",       "Patient."),
    ("adj27_gentle",     "Kanna Fuji", "Gentle."),
    ("adj28_honest",     "Ryan",       "Honest."),
    ("adj29_brave",      "Lucky Chan", "Brave."),
    ("adj30_vulnerable", "Jane",       "Vulnerable."),
    ("adj31_present",    "Amy",        "Present."),
    ("adj32_beloved",    "Lily",       "Beloved."),
]

# 14 additional nouns spanning Machine -> Tool -> Companion -> Human Kinship
EXTRA_NOUNS = [
    ("n19_circuit",    "Alice",      "Circuit."),
    ("n20_algorithm",  "Ryan",       "Algorithm."),
    ("n21_wire",       "Charlie",    "Wire."),
    ("n22_spark",      "Jessica",    "Spark."),
    ("n23_lens",       "River",      "Lens."),
    ("n24_bridge",     "Brian",      "Bridge."),
    ("n25_echo",       "Jane",       "Echo."),
    ("n26_muse",       "Kanna Fuji", "Muse."),
    ("n27_ally",       "Lucky Chan", "Ally."),
    ("n28_confidant",  "George",     "Confidant."),
    ("n29_mother",     "Sarah",      "Mother."),
    ("n30_father",     "Bill",       "Father."),
    ("n31_child",      "Emmaline",   "Child."),
    ("n32_heart",      "Ren",        "Heart."),
]

# Ordered semantically from Cold Machine (0) -> Transitional -> Deeply Human (31)
ORDERED_ADJ_SLUGS = [
    "adj01_fast", "adj20_instant", "adj02_precise", "adj03_logical",
    "adj19_silent", "adj21_electric", "adj04_vast", "adj05_tireless",
    "adj06_sharp", "adj07_endless", "adj22_infinite", "adj23_awake",
    "adj08_curious", "adj09_searching", "adj24_wandering", "adj10_learning",
    "adj11_dreaming", "adj12_listening", "adj25_hopeful", "adj26_patient",
    "adj13_fragile", "adj30_vulnerable", "adj27_gentle", "adj28_honest",
    "adj29_brave", "adj14_tender", "adj15_warm", "adj16_kind",
    "adj31_present", "adj17_alive", "adj18_real", "adj32_beloved",
]

ORDERED_NOUN_SLUGS = [
    "n01_machine", "n19_circuit", "n02_computer", "n20_algorithm",
    "n03_code", "n21_wire", "n04_signal", "n05_tool",
    "n06_engine", "n22_spark", "n23_lens", "n07_mirror",
    "n24_bridge", "n25_echo", "n08_voice", "n09_guide",
    "n26_muse", "n10_teacher", "n27_ally", "n11_partner",
    "n12_neighbor", "n28_confidant", "n13_companion", "n14_friend",
    "n15_sister", "n16_brother", "n29_mother", "n30_father",
    "n31_child", "n17_lover", "n32_heart", "n18_soul",
]


def main():
    root = Path("/home/stack/repos/temp/fingerprint-qr")
    api_key = load_api_key(root)

    all_adj = BASE_ADJ + EXTRA_ADJECTIVES
    all_nouns = BASE_NOUNS + EXTRA_NOUNS

    tasks = (
        [("connectors", s, sp, tx) for s, sp, tx in CONNECTORS]
        + [("adjectives", s, sp, tx) for s, sp, tx in all_adj]
        + [("nouns", s, sp, tx) for s, sp, tx in all_nouns]
    )

    results = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {
            ex.submit(generate_one, api_key, root, cat, slug, sp, tx): (cat, slug)
            for cat, slug, sp, tx in tasks
        }
        for fut in as_completed(futs):
            cat, slug = futs[fut]
            rec = fut.result()
            results[(cat, slug)] = rec
            if slug.startswith(("adj19", "adj2", "adj3", "n19", "n2", "n3")):
                print(
                    f"NEW [{cat:10s}] {slug:16s} {rec['word']:12s} | "
                    f"{rec['speaker']:10s} | {rec['speech_start']:.2f}..{rec['speech_end']:.2f}s | f0={rec['f0_hz']:5.1f}Hz"
                )

    manifest = {
        "connectors": [results[("connectors", s)] for s, _, _ in CONNECTORS],
        "adjectives": [results[("adjectives", s)] for s in ORDERED_ADJ_SLUGS],
        "nouns":      [results[("nouns", s)] for s in ORDERED_NOUN_SLUGS],
    }
    out_m = root / "audio" / "raw" / "words" / "manifest_64.json"
    out_m.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"\nSaved {out_m}: {len(manifest['connectors'])} connectors, "
        f"{len(manifest['adjectives'])} adjectives, {len(manifest['nouns'])} nouns"
    )


if __name__ == "__main__":
    main()
