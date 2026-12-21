from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from scripts.config import LONG_CUT_WARN_WEIGHT, MAX_CONTINUOUS_CUTS, TARGET_MAX_WEIGHT
from scripts.pronunciation import apply_pronunciation_dict, load_pronunciation_dict

ALLOWED_TAG_KEYS = {"演技", "SE", "話者", "継続", "スタイル", "声質", "シチュエーション", "速度", "シーン転換"}
SCENE_BREAK_NAMES = {"シーン転換", "場面転換"}
SENTENCE_END_RE = re.compile(r"([^。！？\n]+[。！？]+(?:[」』）\)]+)?|[^。！？\n]+$)")
HR_LINE_RE = re.compile(r"^-{3,}$")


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
    scene_index: int
    paragraph_index: int
    plain_text: str
    tts_text: str
    asr_expected_text: str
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


def read_text_auto(path: Path) -> str:
    """UTF-8(BOMあり/なし), CP932(Shift-JIS), UTF-16 を自動判定して読み込む。"""
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp932", "utf-16"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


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
                if inner_stripped in SCENE_BREAK_NAMES:
                    key = "シーン転換"
                    val = inner_stripped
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
    return round((weighted_len * 0.22) / max(0.25, speed), 2)


def preprocess_script(
    script_text: str,
    default_speaker: str = "none",
    default_speed: float = 1.0,
    target_max_chars: float = TARGET_MAX_WEIGHT,
    long_warn_chars: float = LONG_CUT_WARN_WEIGHT,
    merge_consecutive_lines: bool = True,
    max_continuous_cuts: int = MAX_CONTINUOUS_CUTS,
    continue_across_paragraphs: bool = False,
    pronunciation_entries: Optional[List[Dict[str, str]]] = None,
) -> List[CutItem]:
    if pronunciation_entries is None:
        pronunciation_entries = load_pronunciation_dict()

    lines = script_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    current_speaker = default_speaker
    explicit_continue: Optional[bool] = None
    current_style = ""
    current_voice_caption = ""
    current_situation = ""
    current_speed = default_speed

    pending_acting: List[InlineNote] = []
    pending_se: List[str] = []

    raw_blocks: List[dict] = []
    scene_index = 0
    paragraph_index = 0
    in_paragraph = False
    has_any_block_in_scene = False
    original_plain_concat: List[str] = []

    for idx, raw_line in enumerate(lines, start=1):
        plain_line, tags = validate_and_parse_line(raw_line, idx)
        stripped_plain = plain_line.strip()

        if not stripped_plain and not tags:
            if in_paragraph:
                paragraph_index += 1
                in_paragraph = False
            continue

        if HR_LINE_RE.match(stripped_plain) and not tags:
            if has_any_block_in_scene:
                scene_index += 1
                has_any_block_in_scene = False
            if in_paragraph:
                paragraph_index += 1
                in_paragraph = False
            explicit_continue = False
            continue

        line_acting: List[InlineNote] = []
        line_se: List[str] = []
        leading_spaces = len(plain_line) - len(plain_line.lstrip())
        settings_changed_at_head = False
        speaker_changed_at_head = False
        explicit_cont_for_block: Optional[bool] = explicit_continue
        scene_broke_before_text = False

        for offset, kind, val in tags:
            adj_offset = max(0, offset - leading_spaces)
            if kind == "シーン転換":
                if has_any_block_in_scene or raw_blocks:
                    scene_index += 1
                    has_any_block_in_scene = False
                if in_paragraph:
                    paragraph_index += 1
                    in_paragraph = False
                explicit_continue = False
                explicit_cont_for_block = False
                scene_broke_before_text = True
            elif kind == "話者":
                if val != current_speaker:
                    speaker_changed_at_head = (adj_offset == 0)
                    if adj_offset == 0:
                        settings_changed_at_head = True
                        explicit_cont_for_block = False
                    explicit_continue = None
                current_speaker = val
            elif kind == "継続":
                new_cont = (val == "on")
                if adj_offset == 0:
                    settings_changed_at_head = True
                    explicit_cont_for_block = new_cont
                explicit_continue = new_cont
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

        in_paragraph = True
        has_any_block_in_scene = True
        original_plain_concat.append(stripped_plain)

        merged_acting = [InlineNote(0, n.kind, n.value) for n in pending_acting] + line_acting
        merged_se = pending_se + line_se
        pending_acting.clear()
        pending_se.clear()

        can_merge = (
            merge_consecutive_lines
            and raw_blocks
            and not scene_broke_before_text
            and not settings_changed_at_head
            and raw_blocks[-1]["scene_index"] == scene_index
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
            raw_blocks.append(
                {
                    "scene_index": scene_index,
                    "paragraph_index": paragraph_index,
                    "text": stripped_plain,
                    "speaker": current_speaker,
                    "explicit_continue": None if speaker_changed_at_head else explicit_cont_for_block,
                    "speaker_changed": speaker_changed_at_head,
                    "scene_broke": scene_broke_before_text,
                    "style_hint": current_style,
                    "voice_caption_hint": current_voice_caption,
                    "situation_hint": current_situation,
                    "speed": current_speed,
                    "acting_notes": merged_acting,
                    "se_notes": merged_se,
                }
            )
            # 先頭で消費した {継続:on|off} はこのブロック限りにし、後続段落へ漏れ残らないようにする
            if explicit_cont_for_block is not None:
                explicit_continue = None

    cuts: List[CutItem] = []
    cut_seq = 1
    prev_scene: Optional[int] = None
    prev_para: Optional[int] = None
    prev_speaker: Optional[str] = None
    chain_len = 0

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

            cur_scene = blk["scene_index"]
            cur_para = blk["paragraph_index"]
            cur_speaker = blk["speaker"]
            can_technically_continue = (
                prev_scene is not None
                and cur_scene == prev_scene
                and cur_speaker == prev_speaker
            )
            same_paragraph = (prev_para is not None and cur_para == prev_para)

            if not can_technically_continue:
                is_cont = False
                chain_len = 1
            elif sub_idx > 0:
                if chain_len < max_continuous_cuts:
                    is_cont = True
                    chain_len += 1
                else:
                    is_cont = False
                    chain_len = 1
            elif blk["explicit_continue"] is False:
                is_cont = False
                chain_len = 1
            elif blk["explicit_continue"] is True:
                is_cont = True
                chain_len += 1
            elif same_paragraph or continue_across_paragraphs:
                if chain_len < max_continuous_cuts:
                    is_cont = True
                    chain_len += 1
                else:
                    is_cont = False
                    chain_len = 1
            else:
                is_cont = False
                chain_len = 1

            prev_scene = cur_scene
            prev_para = cur_para
            prev_speaker = cur_speaker

            tts_txt, asr_exp_txt = apply_pronunciation_dict(chunk_text, pronunciation_entries)
            char_cnt = len(tts_txt)
            w_len = calc_weighted_length(tts_txt)
            est_sec = estimate_seconds(w_len, speed=blk["speed"])

            cuts.append(
                CutItem(
                    cut_id=f"{cut_seq:04d}",
                    scene_index=cur_scene,
                    paragraph_index=cur_para,
                    plain_text=chunk_text,
                    tts_text=tts_txt,
                    asr_expected_text=asr_exp_txt,
                    char_count=char_cnt,
                    weighted_length=w_len,
                    estimated_seconds=est_sec,
                    duration_warning=(w_len > long_warn_chars),
                    speaker=cur_speaker,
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
    parser.add_argument("--continue-paragraphs", action="store_true", help="Auto-continue across blank lines within the same scene.")
    args = parser.parse_args()

    text = read_text_auto(args.input_file)
    result = preprocess_script(
        text,
        default_speaker=args.default_speaker,
        default_speed=args.speed,
        merge_consecutive_lines=(not args.keep_lines),
        continue_across_paragraphs=args.continue_paragraphs,
    )
    save_cuts_json(result, args.output)
    warn_count = sum(1 for c in result if c.duration_warning)
    print(f"OK: {len(result)} cuts saved to {args.output} (long-cut warnings: {warn_count})")