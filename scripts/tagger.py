from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List

import requests

from scripts.config import LLM_BASE_URL, LLM_MODEL
from scripts.tag_validator import validate_irodori_tagging

SITUATION_GUIDES: Dict[str, str] = {
    "narration": (
        "状況: ナレーション (Narration)\n"
        "推奨Deliveryタグ: [calm narrative tone], [calm, gentle narrative tone], [calm, matter-of-fact], "
        "[calm, measured narration], [calm, reflective narration], [calm, somber narrative tone], "
        "[serious, composed], [serious, dramatic narration], [serious, hushed], [solemn, measured narration]\n"
        "推奨Soundタグ: [pause], [brief pause], [short pause], [long pause], [audible breath], [soft exhale], [soft inhalation]"
    ),
    "talk": (
        "状況: 会話・雑談 (Talk)\n"
        "推奨Deliveryタグ: [amused, smiling tone], [animated, conversational], [calm, conversational], "
        "[casual, conversational], [conversational], [earnest, conversational], [relaxed, conversational], "
        "[thoughtful, conversational], [thoughtful, hesitant]\n"
        "推奨Soundタグ: [brief pause], [pause], [audible inhalation], [breathy chuckle], [soft breathy chuckle]"
    ),
    "character": (
        "状況: キャラクター演技 (Character acting)\n"
        "推奨Deliveryタグ: [calm, composed], [calm, reassuring], [cheerful and enthusiastic], [cheerful, animated], "
        "[cheerful, energetic], [curious, animated], [flustered, breathy], [flustered, defensive], [flustered, stammering], "
        "[gentle, breathy], [playful, teasing], [shy, breathy], [startled, breathy], [surprised, breathy], "
        "[tearful, trembling], [tender, breathy], [weary, breathy], [furious, shouting], [indignant, shouting], [low, menacing]\n"
        "推奨Soundタグ: [gasp], [sharp gasp], [shaky gasp], [sharp inhale], [soft inhale], [soft breathy giggle], "
        "[breathy giggle], [soft breathy chuckle], [breathy sigh], [soft sigh], [pause], [brief pause]"
    ),
    "intimate": (
        "状況: ささやき・親密・息遣い (Intimate / Whisper)\n"
        "推奨Deliveryタグ: [affectionate, breathy], [gentle, breathy], [gentle, soothing], [playful, teasing, breathy], "
        "[shy, breathy], [sleepy, breathy], [teasing, breathy], [tender, breathy]\n"
        "推奨Soundタグ: [soft breath], [soft exhale], [soft breathy exhale], [soft inhale], [soft breathy giggle], [soft sigh], [pause]"
    ),
    "suspense": (
        "状況: サスペンス (Suspense)\n"
        "推奨Deliveryタグ: [hushed, tense], [serious, dramatic narration], [serious, tense narration], [tense, hushed], [urgent, tense]\n"
        "推奨Soundタグ: [long pause], [sharp inhale], [tense pause]"
    ),
    "comedy": (
        "状況: コメディ (Comedy)\n"
        "推奨Deliveryタグ: [calm, deadpan], [exasperated], [exasperated, incredulous], [indignant, shouting], "
        "[playfully exasperated], [wryly amused], [cheerful, animated], [playful, teasing]\n"
        "推奨Soundタグ: [brief pause], [breathy chuckle], [sharp gasp], [soft exhale]"
    ),
    "excited": (
        "状況: 興奮 (Excited)\n"
        "推奨Deliveryタグ: [excited, animated], [excited, breathless], [excited, energetic], [urgent, commanding]"
    ),
    "command": (
        "状況: 命令 (Command)\n"
        "推奨Deliveryタグ: [commanding], [low, menacing], [stern, commanding], [urgent, commanding]"
    ),
}


def build_prompt(cut: Dict[str, Any], feedback_errors: List[str] | None = None) -> List[Dict[str, str]]:
    situation = cut.get("situation_hint") or "character"
    if situation not in SITUATION_GUIDES:
        situation = "character"

    if cut.get("acting_notes"):
        lines = [f"- 文字位置 {n['char_offset']} 付近: {n['value']}" for n in cut["acting_notes"]]
        acting_notes_str = "台本からの演技メモ:\n" + "\n".join(lines)
    else:
        acting_notes_str = "台本からの演技メモ: なし（文脈から自然に判断）"

    explicit_style = (cut.get("style_hint") or "").strip()
    if explicit_style:
        style_instruction = f"台本指定スタイル（このまま使用すること）: {explicit_style}"
    else:
        style_instruction = "スタイル指定なし: 15文字以内の簡潔な日本語一言（例:「明るく弾む口調」「優しく囁く口調」）にするか、不要なら空文字 \"\" にする。"

    system_msg = (
        "あなたは Irodori-TTS v5 のタグ付け担当です。\n"
        "元の日本語（句読点・記号・♡・♪等を含む）を1文字も変更・追加・削除せず、"
        "Irodori-TTS v5 の英語タグ [...] と許可された7種のスコープタグのみを挿入してください。\n\n"
        "【絶対ルール】\n"
        "1. 元のテキストの文字・句読点・記号（特に「…」の連続個数や「♡」「♪」の位置）を1文字も変えないこと。\n"
        "2. [...] は必ず小文字の英語のみ（[笑い] 禁止）。タグと日本語の間にスペースを入れない。\n"
        "3. スコープタグは <soft>, <whisper>, <slow>, <fast>, <forceful>, <emphasis>, <stress> の7種のみ。必ず開始と閉じをペアにする。\n"
        "4. 配置順:\n"
        "   - <soft>/<whisper> が文全体を囲むなら Delivery は内側: `<soft>[gentle, breathy]…</soft>`\n"
        "   - <forceful>/<fast>/<slow> は Delivery の後ろ: `[furious, shouting]<forceful>…</forceful>`\n"
        "5. style_caption は長文の指示を書かず、15文字以内の短い一言または空文字にすること。\n"
        "6. 出力は以下の JSON オブジェクト1つのみ:\n"
        '   {"situation": "...", "style_caption": "短い一言または空文字", "tagged_text": "タグ付きテキスト"}'
    )

    user_msg = (
        f"【シチュエーション・推奨タグ】\n{SITUATION_GUIDES[situation]}\n\n"
        f"【スタイル】{style_instruction}\n"
        f"{acting_notes_str}\n\n"
        f"【元テキスト（1文字も改変厳禁）】\n{cut['plain_text']}"
    )

    if feedback_errors:
        err_text = "\n".join(f"- {e}" for e in feedback_errors)
        user_msg += (
            "\n\n【前回の出力は検証エラーでした。以下を修正して再出力してください】\n"
            + err_text
        )

    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def call_lm_studio(messages: List[Dict[str, str]], base_url: str = LLM_BASE_URL, model: str = LLM_MODEL) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 1024,
    }
    resp = requests.post(f"{base_url}/chat/completions", json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    else:
        brace_match = re.search(r"(\{.*\})", text, re.DOTALL)
        if brace_match:
            text = brace_match.group(1)
    return json.loads(text)


def tag_cut_with_retry(cut: Dict[str, Any], max_retries: int = 3) -> Dict[str, Any]:
    last_errors: List[str] = []
    explicit_style = (cut.get("style_hint") or "").strip()

    for attempt in range(1, max_retries + 1):
        messages = build_prompt(cut, feedback_errors=last_errors if last_errors else None)
        try:
            raw_reply = call_lm_studio(messages)
            parsed = extract_json_object(raw_reply)
            tagged_text = str(parsed.get("tagged_text", ""))
            raw_style = str(parsed.get("style_caption", "")).strip()
            style_caption = explicit_style if explicit_style else raw_style[:40]
            situation = str(parsed.get("situation", "")).strip() or cut.get("situation_hint", "character")
        except Exception as exc:
            last_errors = [f"JSON 出力のパースに失敗しました: {exc}"]
            time.sleep(0.5)
            continue

        # まずそのまま検証し、タグ直後の半角スペース1個だけのズレなら安全にトリムして再確認
        val = validate_irodori_tagging(tagged_text, cut["plain_text"])
        if not val.valid:
            trimmed = re.sub(r"(\]|</(?:soft|whisper|slow|fast|forceful|emphasis|stress)>)[ ]+", r"\1", tagged_text)
            val_trimmed = validate_irodori_tagging(trimmed, cut["plain_text"])
            if val_trimmed.valid:
                tagged_text = trimmed
                val = val_trimmed
        if val.valid:
            out = dict(cut)
            out["situation"] = situation
            out["style_caption"] = style_caption
            out["tagged_text"] = tagged_text
            out["tag_attempts"] = attempt
            out["tag_status"] = "ok"
            out["tag_errors"] = []
            return out

        last_errors = val.errors
        print(f"  [retry {attempt}/{max_retries}] cut {cut['cut_id']} failed validation: {last_errors[0]}")

    out = dict(cut)
    out["situation"] = cut.get("situation_hint", "character")
    out["style_caption"] = explicit_style
    out["tagged_text"] = ""
    out["tag_attempts"] = max_retries
    out["tag_status"] = "failed"
    out["tag_errors"] = last_errors
    return out


def tag_all_cuts(
    cuts_path: Path,
    out_path: Path,
    max_retries: int = 3,
    resume: bool = True,
    stop_on_fail: bool = False,
) -> List[Dict[str, Any]]:
    cuts = json.loads(cuts_path.read_text(encoding="utf-8"))
    existing_map: Dict[str, Dict[str, Any]] = {}
    if resume and out_path.exists():
        for item in json.loads(out_path.read_text(encoding="utf-8")):
            if item.get("tag_status") == "ok" and item.get("tagged_text"):
                existing_map[item["cut_id"]] = item

    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, Any]] = []

    for cut in cuts:
        cid = cut["cut_id"]
        if resume and cid in existing_map and existing_map[cid].get("plain_text") == cut["plain_text"]:
            print(f"Skip tagging cut {cid} (already tagged)")
            results.append(existing_map[cid])
            continue

        print(f"Tagging cut {cid} ({cut['char_count']} chars)...")
        tagged_cut = tag_cut_with_retry(cut, max_retries=max_retries)
        if tagged_cut["tag_status"] != "ok":
            print(f"  [WARN] cut {cid} tagging failed after {max_retries} attempts (skipped).")
            if stop_on_fail:
                raise RuntimeError(f"cut {cid} tagging failed: {tagged_cut['tag_errors']}")
        results.append(tagged_cut)
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Tag cuts for Irodori-TTS v5 and validate deterministically.")
    parser.add_argument("-i", "--input", type=Path, required=True)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--stop-on-fail", action="store_true")
    args = parser.parse_args()

    res = tag_all_cuts(args.input, args.output, max_retries=args.retries, resume=(not args.no_resume), stop_on_fail=args.stop_on_fail)
    ok_cnt = sum(1 for r in res if r.get("tag_status") == "ok")
    print(f"OK: {ok_cnt}/{len(res)} tagged cuts saved to {args.output}")