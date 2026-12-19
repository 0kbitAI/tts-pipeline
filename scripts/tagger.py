from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from scripts.config import LLM_BASE_URL, LLM_MODEL
from scripts.tag_validator import validate_irodori_tagging

LLM_IDLE_TIMEOUT_SEC = int(os.getenv("LLM_IDLE_TIMEOUT", "60"))

# 8分類フィルタを撤廃し、tags.md の全ジャンル語彙と自由記述ルールを網羅した完全リファレンス
FULL_TAG_REFERENCE = """【Irodori-TTS v5 信頼済みタグ・語彙リファレンス（ジャンル制限なし・自由選択可）】
■ Deliveryタグ（発話の冒頭や演技変化箇所に配置。下記例のほか、形容詞を2〜3語カンマ区切りで自由に組合せ可）
  ・ナレーション/落ち着き: [calm narrative tone], [calm, gentle narrative tone], [calm, matter-of-fact], [calm, measured narration], [calm, reflective narration], [calm, somber narrative tone], [serious, composed], [serious, dramatic narration], [serious, hushed], [solemn, measured narration]
  ・会話/自然: [amused, smiling tone], [animated, conversational], [calm, conversational], [casual, conversational], [conversational], [earnest, conversational], [relaxed, conversational], [thoughtful, conversational], [thoughtful, hesitant]
  ・キャラクター感情: [calm, reassuring], [cheerful and enthusiastic], [cheerful, animated], [cheerful, energetic], [curious, animated], [flustered, breathy], [flustered, defensive], [flustered, stammering], [gentle, breathy], [playful, teasing], [shy, breathy], [startled, breathy], [surprised, breathy], [tearful, trembling], [tender, breathy], [weary, breathy], [furious, shouting], [indignant, shouting], [low, menacing]
  ・親密/囁き/吐息: [affectionate, breathy], [breathless, trembling], [breathy, coy], [breathy, exhausted], [breathy, flustered], [breathy, gentle], [breathy, intimate], [breathy, pleading], [breathy, soothing], [breathy, teasing], [gentle, soothing], [playful, teasing, breathy], [shy, breathy, hesitant], [sleepy, breathy], [teasing, breathy], [teasing, intimate]
  ・サスペンス/コメディ/興奮/命令: [hushed, tense], [tense, hushed], [urgent, tense], [calm, deadpan], [exasperated], [exasperated, incredulous], [playfully exasperated], [wryly amused], [excited, animated], [excited, breathless], [commanding], [stern, commanding], [urgent, commanding]
  ・組合せ用形容詞(Descriptors): affectionate, amused, animated, breathless, breathy, calm, cheerful, coaxing, commanding, composed, concerned, confident, contemplative, coy, curious, deadpan, determined, drawn-out, earnest, energetic, enthusiastic, exasperated, excited, exhausted, fearful, flustered, frantic, gentle, hesitant, hushed, indignant, intimate, low, menacing, ominous, panicked, playful, pleading, questioning, reassuring, reflective, relaxed, serious, shy, sleepy, smiling, solemn, somber, soothing, startled, stern, strained, suspenseful, tearful, teasing, tender, tense, thoughtful, trembling, urgent, warm, weak, weary, wistful

■ Sound/Eventタグ（音の鳴る箇所・冒頭・句読点直後に配置）
  ・間/呼吸: [pause], [brief pause], [short pause], [long pause], [tense pause], [audible breath], [audible inhalation], [soft breath], [soft exhale], [soft breathy exhale], [soft inhale], [soft inhalation], [sharp inhale], [shaky inhale], [quick breath], [panting]
  ・笑い/ため息/驚き: [chuckle], [breathy chuckle], [light breathy chuckle], [soft breathy chuckle], [soft breathy giggle], [breathy giggle], [laughing], [laughing through speech], [breathy sigh], [soft sigh], [soft breathy sigh], [long breathy sigh], [gasp], [sharp gasp], [shaky gasp], [choked sob], [sniffle]

■ Scopedタグ（7種のみ・必ず開始と終了をペアにする）
  <soft>...</soft>, <whisper>...</whisper>, <slow>...</slow>, <fast>...</fast>, <forceful>...</forceful>, <emphasis>...</emphasis>, <stress>...</stress>"""


def strip_thinking_blocks(text: str) -> str:
    """思考モデルが出力に含める <think>...</think> ブロックを除去する。"""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def call_lm_studio(
    messages: List[Dict[str, str]],
    base_url: str = LLM_BASE_URL,
    model: str = LLM_MODEL,
    max_tokens: int = 1024,
    temperature: float = 0.2,
    idle_timeout: int = LLM_IDLE_TIMEOUT_SEC,
) -> str:
    """
    SSE ストリーミング (stream=True) でトークンを受信する。
    全体の経過時間ではなく「チャンク間の無通信時間 (idle_timeout)」でタイムアウト判定するため、
    低速な Dense モデルが思考・出力を継続している限り途中で切断されない。
    """
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }
    content_parts: List[str] = []
    reasoning_chars = 0
    last_dot_time = time.time()
    start_time = last_dot_time
    max_wall_sec = 1800  # 無限ハング防止の安全上限 (30分)

    printed_progress = False
    with requests.post(
        f"{base_url}/chat/completions",
        json=payload,
        stream=True,
        timeout=(15, idle_timeout),
    ) as resp:
        resp.raise_for_status()
        for raw_bytes in resp.iter_lines(decode_unicode=False):
            if time.time() - start_time > max_wall_sec:
                raise TimeoutError("LLM ストリーミングが最大許容時間(30分)を超過しました。")
            if not raw_bytes:
                continue
            line = raw_bytes.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            if delta.get("content"):
                content_parts.append(delta["content"])
            if delta.get("reasoning_content") or delta.get("reasoning"):
                r_txt = delta.get("reasoning_content") or delta.get("reasoning") or ""
                reasoning_chars += len(r_txt)

            now = time.time()
            if now - last_dot_time >= 2.0:
                cur_len = sum(len(p) for p in content_parts)
                print(
                    f"\r    ...streaming (output={cur_len} chars, thinking={reasoning_chars} chars)    ",
                    end="",
                    flush=True,
                )
                printed_progress = True
                last_dot_time = now

    if printed_progress:
        print("\r" + " " * 78 + "\r", end="", flush=True)

    return strip_thinking_blocks("".join(content_parts))


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    text = strip_thinking_blocks(raw_text)
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    else:
        brace_match = re.search(r"(\{.*\})", text, re.DOTALL)
        if brace_match:
            text = brace_match.group(1)
    return json.loads(text)


def _format_cuts_for_plan(cuts: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for c in cuts:
        notes = ", ".join(n["value"] for n in c.get("acting_notes", []))
        meta_parts = []
        if c.get("speaker") and c["speaker"] != "none":
            meta_parts.append(f"話者:{c['speaker']}")
        if c.get("style_hint"):
            meta_parts.append(f"指定スタイル:{c['style_hint']}")
        if notes:
            meta_parts.append(f"演技メモ:{notes}")
        meta_str = f" ({' / '.join(meta_parts)})" if meta_parts else ""
        lines.append(f"[{c['cut_id']}]{meta_str} {c['plain_text']}")
    return "\n".join(lines)


def parse_plan_lines(raw_text: str, valid_cut_ids: set[str]) -> Tuple[str, Dict[str, Dict[str, str]], List[str]]:
    """
    Pass 1 の軽量 1行フォーマットをパースし、構文・網羅性を検証する。
    形式:
      SUMMARY: 全体の流れ
      0001 | 前後の繋がりにおける役割・感情 | 話し方メモ
    """
    cleaned = strip_thinking_blocks(raw_text)
    summary = ""
    parsed_cuts: Dict[str, Dict[str, str]] = {}
    parse_errors: List[str] = []

    for line_no, raw_line in enumerate(cleaned.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("```"):
            continue
        if line.upper().startswith("SUMMARY:"):
            summary = line.split(":", 1)[1].strip()
            continue
        if "|" in line:
            parts = [p.strip() for p in line.split("|")]
            cid = re.sub(r"[\[\]]", "", parts[0]).strip()
            if cid not in valid_cut_ids:
                # 対象外IDやヘッダ行は無視
                if re.fullmatch(r"\d{4}", cid):
                    parse_errors.append(f"Line {line_no}: 未知の cut_id '{cid}'")
                continue
            if len(parts) < 3:
                parse_errors.append(f"Line {line_no} ({cid}): '|' 区切りは3列必要です。")
                continue
            scene_emotion = parts[1][:80]
            style_caption = parts[2][:40] if parts[2] not in {"-", "なし", "特になし"} else ""
            if not scene_emotion:
                parse_errors.append(f"Line {line_no} ({cid}): 役割・感情の説明が空です。")
                continue
            parsed_cuts[cid] = {
                "scene_emotion": scene_emotion,
                "style_caption": style_caption,
            }

    return summary, parsed_cuts, parse_errors


def _split_scene_with_overlap(scene_cuts: List[Dict[str, Any]], max_chars: int = 4500, overlap: int = 5) -> List[Tuple[List[Dict[str, Any]], set[str]]]:
    """
    通常(5,000文字以下)のシーンは1回で丸ごと処理する。
    超巨大なシーンのみ、直前 overlap カットを文脈参照用に含めつつチャンク分けする。
    """
    total_chars = sum(c.get("char_count", len(c["plain_text"])) for c in scene_cuts)
    if total_chars <= max_chars:
        return [(scene_cuts, {c["cut_id"] for c in scene_cuts})]

    batches: List[Tuple[List[Dict[str, Any]], set[str]]] = []
    start = 0
    n = len(scene_cuts)
    while start < n:
        cur = 0
        end = start
        while end < n and (end == start or cur + len(scene_cuts[end]["plain_text"]) <= max_chars):
            cur += len(scene_cuts[end]["plain_text"])
            end += 1
        ctx_start = max(0, start - overlap) if start > 0 else 0
        target_ids = {scene_cuts[i]["cut_id"] for i in range(start, end)}
        batches.append((scene_cuts[ctx_start:end], target_ids))
        start = end
    return batches


def generate_scene_plan(
    cuts: List[Dict[str, Any]],
    max_retries: int = 3,
) -> Dict[str, Any]:
    """
    Pass 1: シーンごとに全体を通読し（表現カテゴリを制限せず）、
    全体の要約と各カットが前後関係の中で果たす役割・感情のガイドを作成する。
    """
    if not cuts:
        return {"overall_summary": "", "plan_complete": True, "cuts": {}}

    # scene_index ごとにまとめる（空行では分割されず、--- や {シーン転換} のみで分かれる）
    scenes: Dict[int, List[Dict[str, Any]]] = {}
    for c in cuts:
        s_idx = int(c.get("scene_index", 0))
        scenes.setdefault(s_idx, []).append(c)

    plan_by_cut: Dict[str, Dict[str, str]] = {}
    scene_summaries: List[str] = []
    all_target_count = len(cuts)
    planned_success_count = 0

    sys_msg = (
        "あなたは音声ドラマ・朗読の演出監督です。\n"
        "台本全体を通読し、前後の繋がり・心理変化・伏線（演技と本音の切り替わり等）を踏まえて、\n"
        "各カットが前後関係の中で果たす役割と感情の流れをガイドしてください。\n"
        "※特定の感情カテゴリに制限せず、豊かなニュアンスを日本語で自由に記述してください。\n\n"
        "【厳守フォーマット（マークダウン装飾やJSONは不要）】\n"
        "SUMMARY: このシーン全体の流れ・登場人物の感情変化の要約（2〜3文）\n"
        "0001 | 前後の流れにおける役割・感情（25文字以内で具体的に） | 話し方メモ（15文字以内）\n"
        "0002 | ... | ...\n"
        "※必ず指定されたすべての cut_id を1行ずつ漏れなく出力すること。"
    )

    for s_idx in sorted(scenes.keys()):
        scene_cuts = scenes[s_idx]
        batches = _split_scene_with_overlap(scene_cuts)

        for b_idx, (batch_cuts, target_ids) in enumerate(batches, start=1):
            block = _format_cuts_for_plan(batch_cuts)
            missing_ids = sorted(target_ids)
            last_errors: List[str] = []
            scene_summary = ""

            for attempt in range(1, max_retries + 1):
                if attempt == 1:
                    user_msg = (
                        f"シーン {s_idx + 1}（対象カット: {min(target_ids)}〜{max(target_ids)} / 全{len(target_ids)}件）:\n"
                        "すべての対象カットについて、1カット1行で出力してください。\n\n"
                        + block
                    )
                else:
                    missing_str = ", ".join(missing_ids)
                    err_hint = "\n".join(last_errors)
                    user_msg = (
                        f"前回の出力で以下の cut_id が不足または書式エラーでした: {missing_str}\n"
                        f"エラー詳細: {err_hint}\n"
                        "不足している cut_id の分だけ、同じ `cut_id | 役割・感情 | 話し方メモ` 形式で補完出力してください。\n\n"
                        + block
                    )

                print(f"  Pass 1 (scene {s_idx + 1}, batch {b_idx}/{len(batches)}, attempt {attempt}/{max_retries})...")
                try:
                    raw = call_lm_studio(
                        [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                        max_tokens=2048,
                        temperature=0.2,
                    )
                except Exception as exc:
                    last_errors = [f"通信/タイムアウトエラー: {exc}"]
                    print(f"    [Pass 1 retry {attempt}/{max_retries}] {last_errors[0]}")
                    time.sleep(1.0)
                    continue

                parsed_sum, parsed_map, p_errors = parse_plan_lines(raw, target_ids)
                if parsed_sum and not scene_summary:
                    scene_summary = parsed_sum
                for cid, entry in parsed_map.items():
                    plan_by_cut[cid] = entry

                missing_ids = sorted(cid for cid in target_ids if cid not in plan_by_cut)
                if not missing_ids and not p_errors:
                    break
                last_errors = p_errors or [f"未出力の cut_id: {', '.join(missing_ids)}"]
                print(f"    [Pass 1 validation] remaining={len(missing_ids)} ({last_errors[0]})")
                if not missing_ids:
                    break

            if scene_summary:
                scene_summaries.append(scene_summary)
            planned_success_count += sum(1 for cid in target_ids if cid in plan_by_cut)

    # 人間の明示指定 ({スタイル:...}) を保護し、万一の未完了カットは安全補完
    for c in cuts:
        cid = c["cut_id"]
        entry = plan_by_cut.get(cid, {"scene_emotion": "", "style_caption": ""})
        if (c.get("style_hint") or "").strip():
            entry["style_caption"] = c["style_hint"].strip()
        plan_by_cut[cid] = entry

    return {
        "overall_summary": " / ".join(dict.fromkeys(scene_summaries)) if scene_summaries else "台本全体の流れに沿って自然に演じる。",
        "plan_complete": (planned_success_count == all_target_count),
        "planned_count": planned_success_count,
        "total_count": all_target_count,
        "cuts": plan_by_cut,
    }


def build_prompt(
    cut: Dict[str, Any],
    cut_index: int = 0,
    total_cuts: int = 1,
    prev_cuts: Optional[List[Dict[str, Any]]] = None,
    next_cut: Optional[Dict[str, Any]] = None,
    scene_plan: Optional[Dict[str, Any]] = None,
    feedback_errors: List[str] | None = None,
) -> List[Dict[str, str]]:
    cid = cut["cut_id"]
    plan_entry = (scene_plan or {}).get("cuts", {}).get(cid, {})
    overall_summary = (scene_plan or {}).get("overall_summary", "")

    if cut.get("acting_notes"):
        lines = [f"- 文字位置 {n['char_offset']} 付近: {n['value']}" for n in cut["acting_notes"]]
        acting_notes_str = "台本からの演技メモ:\n" + "\n".join(lines)
    else:
        acting_notes_str = "台本からの演技メモ: なし"

    explicit_style = (cut.get("style_hint") or "").strip()
    planned_style = (plan_entry.get("style_caption") or "").strip()
    if explicit_style:
        style_instruction = f"台本指定スタイル（このまま使用）: {explicit_style}"
    elif planned_style:
        style_instruction = f"全体演出に基づく話し方ガイド（15文字以内で踏襲または微調整）: {planned_style}"
    else:
        style_instruction = "スタイル指定なし: 15文字以内の簡潔な日本語一言、または空文字 \"\" にする。"

    # 文脈ブロック（Pass 1 ガイド + 位置 + 直前カットの実際のタグ付き結果 + 直後セリフ）
    context_lines: List[str] = []
    if overall_summary:
        context_lines.append(f"全体の流れ: {overall_summary}")
    context_lines.append(f"現在位置: 全 {total_cuts} カット中の {cut_index + 1} 番目 (Cut {cid}, シーン {int(cut.get('scene_index', 0)) + 1})")
    if plan_entry.get("scene_emotion"):
        context_lines.append(f"このカットの役割・感情ガイド: {plan_entry['scene_emotion']}")

    if prev_cuts:
        for offset_idx, pc in enumerate(prev_cuts):
            rel = len(prev_cuts) - offset_idx
            # 同一シーンの場合のみ直前を参照（特に1つ前は付けられたタグも渡して表現を繋ぐ）
            if pc.get("scene_index") == cut.get("scene_index"):
                if rel == 1 and pc.get("tagged_text"):
                    context_lines.append(f"[参考・1つ前のセリフ(付与済みタグ)]: {pc['tagged_text']}")
                else:
                    context_lines.append(f"[参考・{rel}つ前のセリフ]: {pc['plain_text']}")

    if next_cut and next_cut.get("scene_index") == cut.get("scene_index"):
        context_lines.append(f"[参考・次のセリフ]: {next_cut['plain_text']}")

    context_block = "\n".join(context_lines)

    system_msg = (
        "あなたは Irodori-TTS v5 のタグ付け担当です。\n"
        "与えられた【今回のタグ付け対象テキスト】のみに対し、元の日本語文字を1文字も変更・追加・削除せず、\n"
        "Irodori-TTS v5 の英語タグ [...] と許可された7種のスコープタグのみを挿入してください。\n\n"
        f"{FULL_TAG_REFERENCE}\n\n"
        "【絶対ルール】\n"
        "1. [参考・前のセリフ] や [参考・次のセリフ] は文脈・タグの流れを合わせるための参照専用です。絶対に出力 (tagged_text) に含めないこと。\n"
        "2. 対象テキストの文字・句読点・記号（特に「…」の連続個数や「♡」「♪」の位置）を1文字も変えないこと。\n"
        "3. [...] は必ず小文字の英語のみ（[笑い] 禁止）。タグと日本語の間にスペースを入れない。\n"
        "4. スコープタグは <soft>, <whisper>, <slow>, <fast>, <forceful>, <emphasis>, <stress> の7種のみ使用可（<chuckle> や <sigh> は禁止、音タグは必ず [...] を使うこと）。必ず開始と閉じをペアにする。\n"
        "5. 配置順:\n"
        "   - <soft>/<whisper> が文全体を囲むなら Delivery は内側: `<soft>[gentle, breathy]…</soft>`\n"
        "   - <forceful>/<fast>/<slow> は Delivery の後ろ: `[furious, shouting]<forceful>…</forceful>`\n"
        "6. style_caption は15文字以内の短い一言または空文字にすること。\n"
        "7. 出力は以下の JSON オブジェクト1つのみ:\n"
        '   {"style_caption": "短い一言または空文字", "tagged_text": "対象テキストのみのタグ付き文字列"}'
    )

    user_msg = (
        f"【文脈・位置・全体演出（※出力に含めないこと）】\n{context_block}\n\n"
        f"【スタイル】{style_instruction}\n"
        f"{acting_notes_str}\n\n"
        f"【今回のタグ付け対象テキスト（この文字列のみを1文字も改変せずタグ付けせよ）】\n{cut['plain_text']}"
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


def tag_cut_with_retry(
    cut: Dict[str, Any],
    max_retries: int = 3,
    cut_index: int = 0,
    total_cuts: int = 1,
    prev_cuts: Optional[List[Dict[str, Any]]] = None,
    next_cut: Optional[Dict[str, Any]] = None,
    scene_plan: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    last_errors: List[str] = []
    cid = cut["cut_id"]
    plan_entry = (scene_plan or {}).get("cuts", {}).get(cid, {})
    explicit_style = (cut.get("style_hint") or "").strip()
    planned_style = (plan_entry.get("style_caption") or "").strip()

    for attempt in range(1, max_retries + 1):
        messages = build_prompt(
            cut=cut,
            cut_index=cut_index,
            total_cuts=total_cuts,
            prev_cuts=prev_cuts,
            next_cut=next_cut,
            scene_plan=scene_plan,
            feedback_errors=last_errors if last_errors else None,
        )
        try:
            raw_reply = call_lm_studio(messages, max_tokens=1024)
            parsed = extract_json_object(raw_reply)
            tagged_text = str(parsed.get("tagged_text", ""))
            raw_style = str(parsed.get("style_caption", "")).strip()
            style_caption = explicit_style if explicit_style else (raw_style[:40] or planned_style[:40])
        except Exception as exc:
            last_errors = [f"JSON 出力のパースに失敗しました: {exc}"]
            time.sleep(0.5)
            continue

        val = validate_irodori_tagging(tagged_text, cut["plain_text"])
        if not val.valid:
            trimmed = re.sub(r"(\]|</(?:soft|whisper|slow|fast|forceful|emphasis|stress)>)[ ]+", r"\1", tagged_text)
            val_trimmed = validate_irodori_tagging(trimmed, cut["plain_text"])
            if val_trimmed.valid:
                tagged_text = trimmed
                val = val_trimmed

        if val.valid:
            out = dict(cut)
            out["scene_emotion"] = plan_entry.get("scene_emotion", "")
            out["style_caption"] = style_caption
            out["tagged_text"] = tagged_text
            out["tag_attempts"] = attempt
            out["tag_status"] = "ok"
            out["tag_errors"] = []
            return out

        last_errors = val.errors
        print(f"  [retry {attempt}/{max_retries}] cut {cid} failed validation: {last_errors[0]}")

    out = dict(cut)
    out["scene_emotion"] = plan_entry.get("scene_emotion", "")
    out["style_caption"] = explicit_style or planned_style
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
    scene_plan_path: Optional[Path] = None,
    use_two_pass: bool = True,
) -> List[Dict[str, Any]]:
    cuts = json.loads(cuts_path.read_text(encoding="utf-8"))
    existing_map: Dict[str, Dict[str, Any]] = {}
    if resume and out_path.exists():
        for item in json.loads(out_path.read_text(encoding="utf-8")):
            if item.get("tag_status") == "ok" and item.get("tagged_text"):
                existing_map[item["cut_id"]] = item

    scene_plan: Optional[Dict[str, Any]] = None
    if use_two_pass and cuts:
        plan_file = scene_plan_path or (out_path.parent / "scene_plan.json")
        if resume and plan_file.exists():
            print(f"Skip Pass 1 (loaded existing scene plan: {plan_file.name})")
            scene_plan = json.loads(plan_file.read_text(encoding="utf-8"))
        else:
            print(f"Pass 1: Analyzing whole script ({len(cuts)} cuts) for narrative & emotion flow...")
            scene_plan = generate_scene_plan(cuts, max_retries=max_retries)
            if scene_plan.get("plan_complete"):
                plan_file.parent.mkdir(parents=True, exist_ok=True)
                plan_file.write_text(json.dumps(scene_plan, ensure_ascii=False, indent=2), encoding="utf-8")
            else:
                print(
                    f"  [WARN] Pass 1 incomplete ({scene_plan.get('planned_count')}/{scene_plan.get('total_count')}); "
                    "not saving partial scene_plan.json so next run can retry."
                )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, Any]] = []
    total = len(cuts)

    for idx, cut in enumerate(cuts):
        cid = cut["cut_id"]
        if resume and cid in existing_map and existing_map[cid].get("plain_text") == cut["plain_text"]:
            print(f"Skip tagging cut {cid} (already tagged)")
            results.append(existing_map[cid])
            continue

        # すでに Pass 2 で生成した直前カットの tagged_text を引き継げるよう results を優先参照
        prev_cuts: List[Dict[str, Any]] = []
        for p_idx in range(max(0, idx - 2), idx):
            prev_cuts.append(results[p_idx] if p_idx < len(results) else cuts[p_idx])
        next_cut = cuts[idx + 1] if idx + 1 < total else None

        print(f"Pass 2: Tagging cut {cid}/{total:04d} ({cut['char_count']} chars)...")
        tagged_cut = tag_cut_with_retry(
            cut=cut,
            max_retries=max_retries,
            cut_index=idx,
            total_cuts=total,
            prev_cuts=prev_cuts,
            next_cut=next_cut,
            scene_plan=scene_plan,
        )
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

    parser = argparse.ArgumentParser(description="Two-pass unrestricted tagger with SSE idle-timeout monitoring.")
    parser.add_argument("-i", "--input", type=Path, required=True)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--stop-on-fail", action="store_true")
    parser.add_argument("--no-plan", action="store_true")
    args = parser.parse_args()

    res = tag_all_cuts(
        args.input,
        args.output,
        max_retries=args.retries,
        resume=(not args.no_resume),
        stop_on_fail=args.stop_on_fail,
        use_two_pass=(not args.no_plan),
    )
    ok_cnt = sum(1 for r in res if r.get("tag_status") == "ok")
    print(f"OK: {ok_cnt}/{len(res)} tagged cuts saved to {args.output}")