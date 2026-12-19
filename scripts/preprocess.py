from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Tuple

from scripts.config import LONG_CUT_WARN_WEIGHT, TARGET_MAX_WEIGHT

ALLOWED_TAG_KEYS = {"演技", "SE", "話者", "継続", "スタイル", "声質", "シチュエーション", "速度"}
SENTENCE_END_RE = re.compile(r"([^。！？\n]+[。！？]+(?:[」』）\)]+)?|[^。！？\n]+$)")


class ScriptSyntaxError(ValueError):
    """独自タグや原稿構文のエラー。"""


@dataclass
class InlineNote:
    char_offset: int
    kind: str
    value: str


@dataclass
class CutItem:
    cut_id: str
    paragraph_index: int
    plain_text: str
    char_count: int
    weighted_length: float
    estimated_seconds: float
    duration_warning: bool
    speaker: str
    continue_prev: bool
    style_hint: str
    voice_caption_hint: str
    situation_hint: str
    speed: float
    acting_notes: List[InlineNote]
    se_notes: List[str]


def calc_weighted_length(text: str) -> float:
    """
    発話時間への影響を考慮した重み付き文字数を算出する。
    ・三点リーダー/句読点 (… 。 、 ！ ？): 2.0
    ・記号/余韻 (♡ ♥ ♪ ♫): 1.5
    ・その他通常文字: 1.0
    """
    w = 0.0
    for ch in text:
        if ch in "…‥。、！？!?":
            w += 2.0
        elif ch in "♡♥♪♫☆★":
            w += 1.5
        elif ch.isspace():
            w += 0.3
        else:
            w += 1.0
    return round(w, 2)


def validate_and_parse_line(line: str, line_no: int) -> Tuple[str, List[Tuple[int, str, str]]]:
    plain_parts: List[str] = []
    tags: List[Tuple[int, str, str]] = []
    plain_len = 0
    i = 0
    n = len(line)

    while i < n:
        ch = line[i]
        if ch == "}":
            raise ScriptSyntaxError(f"Line {line_no}, col {i + 1}: 対応する '{{' がない孤立した '}}' があります。")
        if ch == "{":
            close_idx = line.find("}", i + 1)
            if close_idx == -1:
                raise ScriptSyntaxError(f"Line {line_no}, col {i + 1}: '{{' が閉じられていません。")
            inner = line[i + 1 : close_idx]
            if "{" in inner:
                raise ScriptSyntaxError(f"Line {line_no}, col {i + 1}: タグの中に '{{' をネストすることはできません。")
            inner_stripped = inner.strip()
            if not inner_stripped:
                raise ScriptSyntaxError(f"Line {line_no}, col {i + 1}: 空のタグ '{{}}' は許可されていません。")

            if ":" in inner_stripped or "：" in inner_stripped:
                sep = ":" if (":" in inner_stripped and ("：" not in inner_stripped or inner_stripped.find(":") < inner_stripped.find("："))) else "："
                key, val = inner_stripped.split(sep, 1)
                key = key.strip()
                val = val.strip()
                if key not in ALLOWED_TAG_KEYS:
                    allowed = ", ".join(sorted(ALLOWED_TAG_KEYS))
                    raise ScriptSyntaxError(
                        f"Line {line_no}, col {i + 1}: 未知のタグ種別 '{key}' です。許可: {allowed}"
                    )
                if not val:
                    raise ScriptSyntaxError(f"Line {line_no}, col {i + 1}: タグ '{key}:' の値が空です。")
                if key == "継続":
                    if val.lower() not in {"on", "off"}:
                        raise ScriptSyntaxError(
                            f"Line {line_no}, col {i + 1}: '{{継続:...}}' は 'on' または 'off' のみ指定できます（入力: '{val}'）。"
                        )
                    val = val.lower()
                if key == "速度":
                    try:
                        spd = float(val)
                    except ValueError:
                        raise ScriptSyntaxError(f"Line {line_no}, col {i + 1}: '{{速度:...}}' は数値で指定してください。")
                    if not (0.25 <= spd <= 4.0):
                        raise ScriptSyntaxError(f"Line {line_no}, col {i + 1}: '{{速度:...}}' は 0.25〜4.0 の範囲で指定してください。")
            else:
                key = "演技"
                val = inner_stripped

            tags.append((plain_len, key, val))
            i = close_idx + 1
        else:
            plain_parts.append(ch)
            plain_len += 1
            i += 1

    return "".join(plain_parts), tags


def split_sentences_preserve(text: str) -> List[str]:
    if not text:
        return []
    parts = [m.group(0) for m in SENTENCE_END_RE.finditer(text)]
    if "".join(parts) != text:
        raise AssertionError("文分割で文字列の整合性が崩れました。")
    return parts


def estimate_seconds(weighted_len: float, speed: float = 1.0) -> float:
    # 実測に基づく係数: 重み1.0あたり約0.22秒 (/ speed)
    return round((weighted_len * 0.22) / max(0.25, speed), 2)


def preprocess_script(
    script_text: str,
    default_speaker: str = "none",
    default_speed: float = 1.0,
    target_max_chars: float = TARGET_MAX_WEIGHT,
    long_warn_chars: float = LONG_CUT_WARN_WEIGHT,
    merge_consecutive_lines: bool = True,
) -> List[CutItem]:
    lines = script_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    current_speaker = default_speaker
    current_continue = False
    current_style = ""
    current_voice_caption = ""
    current_situation = ""
    current_speed = default_speed

    pending_acting: List[InlineNote] = []
    pending_se: List[str] = []

    raw_blocks: List[dict] = []
    paragraph_index = 0
    in_paragraph = False
    original_plain_concat: List[str] = []

    for idx, raw_line in enumerate(lines, start=1):
        plain_line, tags = validate_and_parse_line(raw_line, idx)
        stripped_plain = plain_line.strip()

        if not stripped_plain and not tags:
            if in_paragraph:
                paragraph_index += 1
                in_paragraph = False
            current_continue = False
            continue

        in_paragraph = True
        original_plain_concat.append(stripped_plain)

        line_acting: List[InlineNote] = []
        line_se: List[str] = []
        cut_continue = current_continue
        leading_spaces = len(plain_line) - len(plain_line.lstrip())
        settings_changed_at_head = False

        for offset, kind, val in tags:
            adj_offset = max(0, offset - leading_spaces)
            if kind == "話者":
                if val != current_speaker:
                    if adj_offset == 0:
                        settings_changed_at_head = True
                        cut_continue = False
                    current_continue = False
                current_speaker = val
            elif kind == "継続":
                new_cont = (val == "on")
                if adj_offset == 0:
                    if not new_cont:
                        settings_changed_at_head = True
                    cut_continue = new_cont
                current_continue = new_cont
            elif kind == "スタイル":
                if val != current_style and adj_offset == 0:
                    settings_changed_at_head = True
                current_style = val
            elif kind == "声質":
                if val != current_voice_caption and adj_offset == 0:
                    settings_changed_at_head = True
                current_voice_caption = val
            elif kind == "シチュエーション":
                if val != current_situation and adj_offset == 0:
                    settings_changed_at_head = True
                current_situation = val
            elif kind == "速度":
                new_spd = float(val)
                if abs(new_spd - current_speed) > 1e-4 and adj_offset == 0:
                    settings_changed_at_head = True
                current_speed = new_spd
            elif kind == "SE":
                line_se.append(val)
            elif kind == "演技":
                line_acting.append(InlineNote(char_offset=adj_offset, kind=kind, value=val))

        if not stripped_plain:
            pending_acting.extend(line_acting)
            pending_se.extend(line_se)
            continue

        merged_acting = [InlineNote(0, n.kind, n.value) for n in pending_acting] + line_acting
        merged_se = pending_se + line_se
        pending_acting.clear()
        pending_se.clear()

        can_merge = (
            merge_consecutive_lines
            and raw_blocks
            and not settings_changed_at_head
            and raw_blocks[-1]["paragraph_index"] == paragraph_index
            and raw_blocks[-1]["speaker"] == current_speaker
            and raw_blocks[-1]["style_hint"] == current_style
            and raw_blocks[-1]["voice_caption_hint"] == current_voice_caption
            and raw_blocks[-1]["situation_hint"] == current_situation
            and abs(raw_blocks[-1]["speed"] - current_speed) < 1e-4
            and calc_weighted_length(raw_blocks[-1]["text"] + stripped_plain) <= target_max_chars
        )

        if can_merge:
            prev_blk = raw_blocks[-1]
            base_offset = len(prev_blk["text"])
            prev_blk["text"] += stripped_plain
            for n in merged_acting:
                prev_blk["acting_notes"].append(InlineNote(base_offset + n.char_offset, n.kind, n.value))
            prev_blk["se_notes"].extend(merged_se)
        else:
            # 同一段落内で重み上限によりブロックが分かれた場合、テンション維持のため自動で continue_prev=True にする
            auto_cont = cut_continue
            if (
                merge_consecutive_lines
                and raw_blocks
                and not settings_changed_at_head
                and raw_blocks[-1]["paragraph_index"] == paragraph_index
                and raw_blocks[-1]["speaker"] == current_speaker
            ):
                auto_cont = True

            raw_blocks.append(
                {
                    "paragraph_index": paragraph_index,
                    "text": stripped_plain,
                    "speaker": current_speaker,
                    "continue_prev": auto_cont,
                    "style_hint": current_style,
                    "voice_caption_hint": current_voice_caption,
                    "situation_hint": current_situation,
                    "speed": current_speed,
                    "acting_notes": merged_acting,
                    "se_notes": merged_se,
                }
            )

    cuts: List[CutItem] = []
    cut_seq = 1

    for blk in raw_blocks:
        text = blk["text"]
        sentences = split_sentences_preserve(text)

        grouped_texts: List[Tuple[str, int, int]] = []
        buf = ""
        buf_start = 0
        cursor = 0

        for sent in sentences:
            if not buf:
                buf = sent
                buf_start = cursor
            elif calc_weighted_length(buf + sent) <= target_max_chars:
                buf += sent
            else:
                grouped_texts.append((buf, buf_start, buf_start + len(buf)))
                buf = sent
                buf_start = cursor
            cursor += len(sent)

        if buf:
            grouped_texts.append((buf, buf_start, buf_start + len(buf)))

        for sub_idx, (chunk_text, start_off, end_off) in enumerate(grouped_texts):
            chunk_notes: List[InlineNote] = []
            for note in blk["acting_notes"]:
                if start_off <= note.char_offset < end_off or (
                    sub_idx == len(grouped_texts) - 1 and note.char_offset == end_off
                ):
                    chunk_notes.append(
                        InlineNote(
                            char_offset=note.char_offset - start_off,
                            kind=note.kind,
                            value=note.value,
                        )
                    )

            is_cont = blk["continue_prev"] if sub_idx == 0 else True
            char_cnt = len(chunk_text)
            w_len = calc_weighted_length(chunk_text)
            est_sec = estimate_seconds(w_len, speed=blk["speed"])

            cuts.append(
                CutItem(
                    cut_id=f"{cut_seq:04d}",
                    paragraph_index=blk["paragraph_index"],
                    plain_text=chunk_text,
                    char_count=char_cnt,
                    weighted_length=w_len,
                    estimated_seconds=est_sec,
                    duration_warning=(w_len > long_warn_chars),
                    speaker=blk["speaker"],
                    continue_prev=is_cont,
                    style_hint=blk["style_hint"],
                    voice_caption_hint=blk["voice_caption_hint"],
                    situation_hint=blk["situation_hint"],
                    speed=blk["speed"],
                    acting_notes=chunk_notes,
                    se_notes=blk["se_notes"] if sub_idx == 0 else [],
                )
            )
            cut_seq += 1

    joined_cuts = "".join(c.plain_text for c in cuts)
    joined_orig = "".join(original_plain_concat)
    if joined_cuts != joined_orig:
        raise AssertionError("前処理のカット分割前後で語句の欠落・変化が発生しました。")

    return cuts


def save_cuts_json(cuts: List[CutItem], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = [asdict(c) for c in cuts]
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess script with custom {tag} validation.")
    parser.add_argument("input_file", type=Path, help="Path to input script (.txt)")
    parser.add_argument("-o", "--output", type=Path, default=Path("work/cuts.json"))
    parser.add_argument("--default-speaker", default="none")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--keep-lines", action="store_true")
    args = parser.parse_args()

    text = args.input_file.read_text(encoding="utf-8")
    result = preprocess_script(
        text,
        default_speaker=args.default_speaker,
        default_speed=args.speed,
        merge_consecutive_lines=(not args.keep_lines),
    )
    save_cuts_json(result, args.output)
    warn_count = sum(1 for c in result if c.duration_warning)
    print(f"OK: {len(result)} cuts saved to {args.output} (long-cut warnings: {warn_count})")