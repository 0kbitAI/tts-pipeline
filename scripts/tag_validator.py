from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

ALLOWED_SCOPED_TAGS = {"soft", "whisper", "slow", "fast", "forceful", "emphasis", "stress"}

# 絵文字やサロゲート記号などの検出用 (Irodori v4 絵文字や装飾記号の混入防止)
EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
# 日本語文字・全角文字の検出用（英語タグ内に紛れ込んだ場合を弾く）
NON_ASCII_RE = re.compile(r"[^\x20-\x7E]")
# ステージディレクション等の誤記検出
STAGE_DIR_RE = re.compile(r"\((?:laughs|sigh|gasp|whisper|crying)\)|\*[^*]+\*", re.IGNORECASE)
# 許可済みスコープタグ全体
SCOPED_TAG_RE = re.compile(r"<(/?)([a-zA-Z0-9_-]+)>")


@dataclass
class ValidationResult:
    valid: bool
    errors: List[str]
    stripped_text: str


def strip_irodori_tags(tagged_text: str) -> str:
    """Irodori-TTS v5 のインラインタグ [...] と許可スコープタグ <tag>...</tag> を除去する。"""
    # [...] を除去
    no_brackets = re.sub(r"\[[^\]]*\]", "", tagged_text)
    # 許可されたスコープタグ <tag> と </tag> を除去
    allowed_pattern = "|".join(sorted(ALLOWED_SCOPED_TAGS))
    no_scoped = re.sub(rf"</?(?:{allowed_pattern})>", "", no_brackets)
    return no_scoped


def validate_irodori_tagging(tagged_text: str, original_plain_text: str) -> ValidationResult:
    errors: List[str] = []

    if not tagged_text or not tagged_text.strip():
        return ValidationResult(False, ["タグ付け後のテキストが空です。"], "")

    # 1. 独自タグ {...} が残っていないか
    if "{" in tagged_text or "}" in tagged_text:
        errors.append("独自タグ '{...}' が除去されずに残っています。")

    # 2. v4 絵文字やト書き (*sigh* 等) が含まれていないか
    orig_emojis = set(EMOJI_RE.findall(original_plain_text))
    added_emojis = [e for e in EMOJI_RE.findall(tagged_text) if e not in orig_emojis]
    if added_emojis:
        errors.append("v4用の絵文字が含まれています。v5では英語タグ [...] を使用してください。")
    if STAGE_DIR_RE.search(tagged_text):
        errors.append("ト書き記法 (*sigh* や (laughs) 等) が含まれています。[...] タグに変換してください。")

    # 3. [...] インラインタグの括弧整合と英語チェック
    i = 0
    n = len(tagged_text)
    bracket_count = 0
    while i < n:
        ch = tagged_text[i]
        if ch == "]":
            errors.append(f"位置 {i}: 対応する '[' がない孤立した ']' があります。")
            i += 1
        elif ch == "[":
            close_idx = tagged_text.find("]", i + 1)
            if close_idx == -1:
                errors.append(f"位置 {i}: '[' が閉じられていません。")
                break
            inner = tagged_text[i + 1 : close_idx]
            if "[" in inner:
                errors.append(f"位置 {i}: '[...]' の中に '[' をネストできません。")
            if not inner.strip():
                errors.append(f"位置 {i}: 空のタグ '[]' は使用できません。")
            elif NON_ASCII_RE.search(inner):
                errors.append(f"タグ '[{inner}]' に日本語または非ASCII文字が含まれています。英語タグにしてください。")
            bracket_count += 1
            i = close_idx + 1
        else:
            i += 1

    # 4. <...> スコープタグの許可名・開閉・ネストチェック
    stack: List[str] = []
    for m in SCOPED_TAG_RE.finditer(tagged_text):
        is_close = (m.group(1) == "/")
        tag_name = m.group(2)
        if tag_name not in ALLOWED_SCOPED_TAGS:
            errors.append(
                f"許可されていないタグ '<{m.group(1)}{tag_name}>' が使われています。"
                f"許可: {', '.join(sorted(ALLOWED_SCOPED_TAGS))}"
            )
            continue
        if not is_close:
            stack.append(tag_name)
        else:
            if not stack:
                errors.append(f"対応する開始タグがない '</{tag_name}>' があります。")
            elif stack[-1] != tag_name:
                errors.append(
                    f"閉じタグ '</{tag_name}>' の順序が不正です（期待: '</{stack[-1]}>'）。"
                )
            else:
                stack.pop()

    if stack:
        errors.append(f"閉じられていないスコープタグが残っています: {', '.join(f'<{t}>' for t in stack)}")

    # 孤立した '<' や '>' の検出（許可済みタグを消した後に '<' '>' が残るか。ただし原文に含まれていた場合は除く）
    cleaned_for_angle = SCOPED_TAG_RE.sub("", tagged_text)
    if ("<" in cleaned_for_angle and "<" not in original_plain_text) or (
        ">" in cleaned_for_angle and ">" not in original_plain_text
    ):
        errors.append("不正な '<' または '>' が含まれています。")

    # 5. タグ除去後のプレーンテキスト完全一致チェック
    stripped = strip_irodori_tags(tagged_text)
    if stripped != original_plain_text:
        errors.append(
            "タグを除去したテキストが元の原稿と一致しません。\n"
            f"  元原稿: {original_plain_text!r}\n"
            f"  除去後: {stripped!r}"
        )

    return ValidationResult(valid=(len(errors) == 0), errors=errors, stripped_text=stripped)