from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path
from typing import List, Set

STOP_WORDS: Set[str] = {
    "a", "an", "and", "as", "at", "by", "for", "from", "in", "into",
    "of", "on", "or", "the", "to", "tone", "voice", "with", "without",
    "delivery", "reading", "spoken", "speech", "manner",
}

EVENT_KEYWORDS: Set[str] = {
    "breath", "breathing", "chuckle", "chuckling", "cough", "coughing",
    "cry", "crying", "exhalation", "exhale", "exhaling", "gasp", "gasping",
    "giggle", "giggling", "groan", "groaning", "gulp", "hum", "humming",
    "inhalation", "inhale", "inhaling", "intake", "kiss", "kissing",
    "laugh", "laughing", "laughter", "moan", "moaning", "pant", "panting",
    "pause", "scream", "screaming", "shriek", "sigh", "sighing", "smack",
    "sniff", "sniffle", "sob", "sobbing", "throat", "whimper", "whimpering",
    "yawn", "yawning", "hesitation",
}

# 単一語(closed-mouth, murmur等)をDelivery側から奪わないよう、複数語タグ時のみEvent扱い
MULTI_WORD_EVENT_KEYWORDS: Set[str] = {
    "catch", "mouth", "murmur", "slurping", "smacking", "sound", "sounds",
    "squeak", "squeal", "sucking", "tongue", "vocalization", "vocalizations", "yelp",
}


def is_event_tag(tag_text: str) -> bool:
    s = tag_text.strip().lower()
    words = set(re.split(r"[\s,\-]+", s))
    if words & EVENT_KEYWORDS:
        return True
    if (" " in s or "," in s) and (words & MULTI_WORD_EVENT_KEYWORDS):
        return True
    return False


def build_tier1_lexicon(csv_path: Path, out_path: Path) -> str:
    with csv_path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        tag_col = reader.fieldnames[0]
        rows = list(reader)

    tier1_tags = [
        r[tag_col].strip().strip("[]")
        for r in rows
        if (r.get("tier") == "1" or "tier" not in r) and r[tag_col].strip()
    ]

    event_tags: List[str] = []
    delivery_phrases: List[str] = []
    atom_counter: Counter = Counter()

    for tag in tier1_tags:
        if is_event_tag(tag):
            event_tags.append(tag)
        else:
            delivery_phrases.append(tag)

        for token in re.split(r"[,\s]+", tag):
            w = token.strip().lower()
            if w and w not in STOP_WORDS and not w.isdigit():
                atom_counter[w] += 1

    single_delivery_words = sorted(
        {t.lower() for t in delivery_phrases if " " not in t and "," not in t}
    )
    all_atoms_sorted = [w for w, _ in atom_counter.most_common()]
    unique_events = list(dict.fromkeys(event_tags))

    lines = [
        f"【Irodori-TTS v5 Tier 1 完全語彙リファレンス（docs/tags.csv Tier1 {len(tier1_tags)}件から抽出・欠落なし）】",
        "※以下の基礎語彙を 2〜3語カンマ区切りで自由に組み合わせてブレンドすること（例: [flustered, tearful, breathy]）。",
        "",
        f"■ 1. Delivery 基礎語彙・形容詞・副詞（全 {len(all_atoms_sorted)}語・頻度順・間引きなし）:",
        ", ".join(all_atoms_sorted),
        "",
        f"■ 2. Delivery 単一表現タグ（全 {len(single_delivery_words)}語）:",
        ", ".join(single_delivery_words),
        "",
        f"■ 3. Sound / Event タグ（息・間・笑い・吐息・震え等、全 {len(unique_events)}種。必ず [...] で囲んで使用）:",
        ", ".join(f"[{e}]" for e in unique_events),
        "",
        "■ 4. Scoped タグ（7種のみ・必ず <tag>...</tag> で囲む）:",
        "<soft>...</soft>, <whisper>...</whisper>, <slow>...</slow>, <fast>...</fast>, <forceful>...</forceful>, <emphasis>...</emphasis>, <stress>...</stress>",
    ]
    content = "\n".join(lines) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")
    return content


if __name__ == "__main__":
    out = build_tier1_lexicon(Path("docs/tags.csv"), Path("docs/tier1_lexicon.txt"))
    print(f"OK: generated docs/tier1_lexicon.txt ({len(out)} chars)")