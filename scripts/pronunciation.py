from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from scripts.config import INPUTS_DIR

DEFAULT_DICT_PATH = INPUTS_DIR / "pronunciation_dict.json"


def load_pronunciation_dict(dict_path: Path = DEFAULT_DICT_PATH) -> List[Dict[str, str]]:
    if not dict_path.exists():
        return []
    data = json.loads(dict_path.read_text(encoding="utf-8"))
    entries: List[Dict[str, str]] = []
    for item in data:
        word = str(item.get("word", "")).strip()
        if not word:
            continue
        tts = str(item.get("tts", word))
        asr = str(item.get("asr", word))
        entries.append({"word": word, "tts": tts, "asr": asr})
    return entries


def save_pronunciation_dict(entries: List[Dict[str, str]], dict_path: Path = DEFAULT_DICT_PATH) -> None:
    dict_path.parent.mkdir(parents=True, exist_ok=True)
    dict_path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")


def apply_pronunciation_dict(plain_text: str, entries: List[Dict[str, str]]) -> Tuple[str, str]:
    """
    長い単語優先の 1パス正規表現置換で (tts_text, asr_expected_text) を生成する。
    置換後テキストへの多重置換事故を防ぐ。
    """
    if not entries or not plain_text:
        return plain_text, plain_text

    sorted_entries = sorted(entries, key=lambda e: len(e["word"]), reverse=True)
    tts_map = {e["word"]: e["tts"] for e in sorted_entries}
    asr_map = {e["word"]: e["asr"] for e in sorted_entries}
    pattern = re.compile("|".join(re.escape(e["word"]) for e in sorted_entries))

    tts_text = pattern.sub(lambda m: tts_map[m.group(0)], plain_text)
    asr_expected_text = pattern.sub(lambda m: asr_map[m.group(0)], plain_text)
    return tts_text, asr_expected_text