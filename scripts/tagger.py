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

FULL_TAG_REFERENCE = """【Irodori-TTS v5 信頼済みタグ・語彙リファレンス（フォールバック用）】
■ Delivery基礎語彙: calm, gentle, soft, breathy, breathless, trembling, shaky, strained, panting, flustered, teasing, playful, cheerful, animated, serious, hushed, tender, tearful, weary, furious, shouting, low, menacing, commanding, conversational, narrative, reflective, intimate, reassuring, hesitant, shy, startled, surprised, exasperated, deadpan, wryly, amused
■ Sound/Event: [pause], [brief pause], [long pause], [soft breath], [soft exhale], [soft inhale], [sharp inhale], [shaky inhale], [gasp], [sharp gasp], [shaky gasp], [soft breathy giggle], [breathy chuckle], [breathy sigh], [soft sigh], [panting], [choked sob], [sniffle]
■ Scoped(7種): <soft>...</soft>, <whisper>...</whisper>, <slow>...</slow>, <fast>...</fast>, <forceful>...</forceful>, <emphasis>...</emphasis>, <stress>...</stress>"""


def load_tag_reference() -> str:
    lex_path = Path(__file__).resolve().parent.parent / "docs" / "tier1_lexicon.txt"
    if lex_path.exists():
        return lex_path.read_text(encoding="utf-8").strip()
    return FULL_TAG_REFERENCE


def strip_thinking_blocks(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def call_lm_studio(
    messages: List[Dict[str, str]],
    base_url: str = LLM_BASE_URL,
    model: str = LLM_MODEL,
    max_tokens: int = 1024,
    temperature: float = 0.2,
    idle_timeout: int = LLM_IDLE_TIMEOUT_SEC,
) -> str:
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
    max_wall_sec = 1800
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
                if re.fullmatch(r"\d{4}", cid):
                    parse_errors.append(f"Line {line_no}: 未知の cut_id '{cid}'")
                continue
            if len(parts) < 3:
                parse_errors.append(f"Line {line_no} ({cid}): '|' 区切りは3〜4列必要です。")
                continue
            if len(parts) >= 4:
                surface = parts[1][:80]
                bodily = parts[2][:80]
                scene_emotion = f"表: {surface} / 裏・身体: {bodily}"
                raw_style = parts[3]
            else:
                scene_emotion = parts[1][:120]
                raw_style = parts[2]
            if not scene_emotion:
                parse_errors.append(f"Line {line_no} ({cid}): 役割・感情の説明が空です。")
                continue
            style_caption = raw_style[:50] if raw_style not in {"-", "なし", "特になし"} else ""
            parsed_cuts[cid] = {
                "scene_emotion": scene_emotion,
                "style_caption": style_caption,
            }

    return summary, parsed_cuts, parse_errors


def _split_scene_with_overlap(scene_cuts: List[Dict[str, Any]], max_chars: int = 4500, overlap: int = 5) -> List[Tuple[List[Dict[str, Any]], set[str]]]:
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
    if not cuts:
        return {"overall_summary": "", "plan_complete": True, "cuts": {}}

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
        "台本全体を通読し、前後の繋がり・心理の二面性・伏線（演技と本音の切り替わり等）を踏まえて、\n"
        "各カットの演出ガイドを作成してください。\n"
        "※感情を単純な1語に丸めず、表向きの態度だけでなく『内面の感情』や『身体的反応（息切れ・震え・声の詰まり・余裕のなさ・吐息等）』を具体的に書き出してください。\n\n"
        "【厳守フォーマット（マークダウン装飾やJSONは不要）】\n"
        "SUMMARY: このシーン全体の流れ・登場人物の感情変化の要約（2〜4文）\n"
        "0001 | 表向きの態度・文脈上の役割 | 内面の本音・身体的反応（息遣い・震え・緊張等） | 全体の距離感・テンポ感（短め）\n"
        "0002 | ... | ... | ...\n"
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
                        "不足している cut_id の分だけ、同じ `cut_id | 表向き | 裏・身体反応 | 距離感・テンポ` 形式で補完出力してください。\n\n"
                        + block
                    )

                print(f"  Pass 1 (scene {s_idx + 1}, batch {b_idx}/{len(batches)}, attempt {attempt}/{max_retries})...")
                try:
                    raw = call_lm_studio(
                        [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                        max_tokens=4096,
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
        style_instruction = f"全体演出に基づく距離感・テンポガイド: {planned_style}"
    else:
        style_instruction = "スタイル指定なし: 全体の空気感・距離感を表す短い一言（20文字以内）、または空文字 \"\" にする。"

    context_lines: List[str] = []
    if overall_summary:
        context_lines.append(f"全体の流れ: {overall_summary}")
    context_lines.append(f"現在位置: 全 {total_cuts} カット中の {cut_index + 1} 番目 (Cut {cid}, シーン {int(cut.get('scene_index', 0)) + 1})")
    if plan_entry.get("scene_emotion"):
        context_lines.append(f"このカットの役割・感情ガイド: {plan_entry['scene_emotion']}")

    if prev_cuts:
        for offset_idx, pc in enumerate(prev_cuts):
            rel = len(prev_cuts) - offset_idx
            if pc.get("scene_index") == cut.get("scene_index"):
                if rel == 1 and pc.get("tagged_text"):
                    context_lines.append(f"[参考・1つ前のセリフ(付与済みタグ)]: {pc['tagged_text']}")
                    if (pc.get("style_caption") or "").strip():
                        context_lines.append(f"[参考・1つ前の距離感/テンポ]: {pc['style_caption'].strip()}")
                else:
                    context_lines.append(f"[参考・{rel}つ前のセリフ]: {pc['plain_text']}")

    if next_cut and next_cut.get("scene_index") == cut.get("scene_index"):
        context_lines.append(f"[参考・次のセリフ]: {next_cut['plain_text']}")

    context_block = "\n".join(context_lines)
    tag_reference = load_tag_reference()

    system_msg = (
        "あなたは Irodori-TTS v5 のタグ付け担当です。\n"
        "与えられた【今回のタグ付け対象テキスト】のみに対し、元の日本語文字を1文字も変更・追加・削除せず、\n"
        "Irodori-TTS v5 の英語タグ [...] と許可された7種のスコープタグのみを挿入してください。\n\n"
        f"{tag_reference}\n\n"
        "【絶対ルール（グラデーション遷移・感情ブレンド・音タグ配置）】\n"
        "1. [参考・前のセリフ] や [参考・次のセリフ] は文脈・タグの流れを合わせるための参照専用です。絶対に出力 (tagged_text) に含めないこと。\n"
        "2. **感情のグラデーション遷移（ブツ切り防止）**: 原稿の感情の揺れに合わせて、カット内の適切な位置で何度でもタグを更新・再指定してよい。\n"
        "   ただし、全く別系統のタグへ唐突にジャンプすると音声がブツ切りになるため、直前のデリバリータグ（および前カット末尾のタグ）から形容詞を 1〜2語引き継ぎつつ少しずつ入れ替え・追加して滑らかに繋ぐこと。\n"
        "   例: `[flustered] 〜 [flustered, tearful] 〜 [flustered, tearful, breathless]` や `[A, B, C] 〜 [A, B, D]`、音タグの後の再指定 `[A, B]…[coughing]…[A, B]`。\n"
        "   ※【感情の持続補強】長い文や [breathy sigh] / [pause] 等の音タグ・</soft> 等の後ろは感情が薄れて棒読みになりやすいため、元のベース感情 `[A, B]` を再指定して感情を維持・強化してよい。\n"
        "3. **1つの角括弧内に2〜3語を混ぜてブレンド**: 複雑な感情や二面性は `[tagA][tagB]` と並べず、1つの `[...]` の中にカンマ区切りで 2〜3語混ぜて表現すること（例: `[playful, flustered, breathy]`）。\n"
        "   ※ `[A][B]` と2つ並べてよいのは `[音/息タグ][デリバリータグ]` の組合せ時のみ（例: `[soft breathy exhale][teasing, breathy]`）。\n"
        "4. **身体的反応・音タグ配置・本文擬音との併用**:\n"
        "   - 感情だけでなく、息切れ・震え・かすれ・涙声・吐息・緊張などの身体的反応を `breathy`, `breathless`, `trembling`, `shaky`, `strained`, `panting`, `soft gasp`, `shaky inhale` 等の語彙で積極的に表現すること。\n"
        "   - Sound / Event タグは **文頭・文末・`、`や`……`などのフレーズ境界** にのみ置き、**語中（単語や文節の途中）には置かないこと**。\n"
        "   - 本文にすでにある短い感嘆・擬音（`あっ` `んっ` `ふふっ` `ちゅっ` `れろ` 等）は1文字も改変せず、その前後に対応する音タグ（`[sharp gasp]`, `[breathy moan]`, `[soft breathy giggle]`, `[wet mouth sounds]` 等）を添えて併用すること。\n"
        "   - 親密・吐息・成人向けシーンでは、`gasp`, `sigh`, `breath`, `panting` をベースに高密度配置しないと普通の囁きに聞こえるため、積極的に挟むこと（目安: 8秒未満で10秒あたり7〜10個、8〜15秒で4〜7個、長尺で3〜5個程度。喘ぎ声・うめき声・口音はアクセントとして配置。通常の会話/朗読は過剰に入れず文脈に合わせる）。\n"
        "   - 「舐める」表現に単体の `[licking]` は避け、`[wet mouth sounds]` / `[wet mouth and tongue sounds]` / `[wet sucking and slurping sounds]` を使うこと。\n"
        "5. **サンプルのタグに引っ張られないこと**: リファレンス内の定番例に安易に偏らず、このカットの感情・身体反応に最適な形容詞を Tier 1 全語彙から柔軟に選んで組み合わせること。\n"
        "6. **原稿厳守**: 対象テキストの文字・句読点・記号（特に「…」の連続個数や「♡」「♪」の位置）を1文字も変えないこと。\n"
        "7. [...] は必ず小文字の英語のみ（[笑い] 禁止）。タグと日本語の間にスペースを入れない。\n"
        "8. スコープタグは <soft>, <whisper>, <slow>, <fast>, <forceful>, <emphasis>, <stress> の7種のみ使用可（<chuckle> や <sigh> は禁止、音タグは必ず [...] を使うこと）。必ず開始と閉じをペアにする。ささやき系は <soft> ではなく <whisper> を優先し、強調は希少な <stress> より <emphasis> を基本とする。\n"
        "9. 配置順: <soft>/<whisper> が文全体を囲むなら **Delivery は内側、冒頭の音タグは外側**（例: `[wet mouth sound]<soft>[breathy, teasing]…</soft>`）。<forceful>/<fast>/<slow> は **Delivery の後ろ**（例: `[furious, shouting]<forceful>…</forceful>`）。<forceful> はピークのフレーズへ部分適用する。\n"
        "10. 台本が求める演技の強さを勝手に弱めてただの吐息に置き換えないこと。style_caption は全体の空気感・距離感・テンポ感を表す短い一言（20文字以内）または空文字とし、「成人の声」などの不要な年齢説明は入れないこと。\n"
        "11. 出力は以下の JSON オブジェクト1つのみ:\n"
        '   {"style_caption": "短い一言または空文字", "tagged_text": "対象テキストのみのタグ付き文字列"}'
    )

    target_text = cut.get("tts_text") or cut["plain_text"]
    orig_note = (
        f"\n（※元台本の漢字/英語表記: {cut['plain_text']} / ただしタグ付けは上の対象テキストの表記を変えずに行うこと）"
        if target_text != cut["plain_text"]
        else ""
    )

    user_msg = (
        f"【文脈・位置・全体演出（※出力に含めないこと）】\n{context_block}\n\n"
        f"【スタイル】{style_instruction}\n"
        f"{acting_notes_str}\n\n"
        f"【今回のタグ付け対象テキスト（この文字列のみを1文字も改変せずタグ付けせよ）】\n{target_text}{orig_note}"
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
    target_tts = cut.get("tts_text") or cut["plain_text"]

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
            raw_reply = call_lm_studio(messages, max_tokens=1536)
            parsed = extract_json_object(raw_reply)
            tagged_text = str(parsed.get("tagged_text", ""))
            raw_style = str(parsed.get("style_caption", "")).strip()
            if raw_style in {"-", "なし", "特になし"}:
                raw_style = ""
            style_caption = explicit_style if explicit_style else (raw_style[:50] or planned_style[:50])
        except Exception as exc:
            last_errors = [f"JSON 出力のパースに失敗しました: {exc}"]
            time.sleep(0.5)
            continue

        val = validate_irodori_tagging(tagged_text, target_tts)
        if not val.valid:
            trimmed = re.sub(r"(\]|</(?:soft|whisper|slow|fast|forceful|emphasis|stress)>)[ ]+", r"\1", tagged_text)
            val_trimmed = validate_irodori_tagging(trimmed, target_tts)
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
        cur_tts = cut.get("tts_text") or cut["plain_text"]
        ex = existing_map.get(cid)
        ex_tts = (ex.get("tts_text") or ex.get("plain_text")) if ex else None
        if resume and ex and (ex.get("manual_edited") or (ex.get("plain_text") == cut["plain_text"] and ex_tts == cur_tts)):
            print(f"Skip tagging cut {cid} (already tagged)")
            results.append(ex)
            continue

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