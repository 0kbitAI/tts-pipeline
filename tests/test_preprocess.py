import pytest

from scripts.preprocess import ScriptSyntaxError, preprocess_script


def test_basic_custom_tags_and_preservation():
    script = (
        "{話者:speaker_a}{スタイル:明るく親しみやすい}\n"
        "{SE:ドアが開く}\n"
        "{コミカルに}ただいまー！{驚く}あれ、部屋が真っ暗だぞ？\n"
    )
    cuts = preprocess_script(script)
    assert len(cuts) == 1
    c = cuts[0]
    assert c.cut_id == "0001"
    assert c.speaker == "speaker_a"
    assert c.style_hint == "明るく親しみやすい"
    assert c.se_notes == ["ドアが開く"]
    assert c.plain_text == "ただいまー！あれ、部屋が真っ暗だぞ？"
    assert len(c.acting_notes) == 2
    assert c.acting_notes[0].value == "コミカルに"
    assert c.acting_notes[0].char_offset == 0
    assert c.acting_notes[1].value == "驚く"
    assert c.acting_notes[1].char_offset == len("ただいまー！")


def test_speaker_change_and_blank_line_resets_continuation():
    script = (
        "{話者:speaker_a}{継続:on}一文目です。\n"
        "二文目も継続します。\n"
        "{話者:speaker_b}話者が変わったら継続は自動で切れます。\n"
        "{継続:on}続けて話します。\n\n"
        "空行を挟んだら場面転換で継続は切れます。\n"
    )
    # 1. デフォルト（連続行まとめON）: 3カットに集約され、話者切替と空行で継続リセット
    cuts_merged = preprocess_script(script, target_max_chars=200, merge_consecutive_lines=True)
    assert len(cuts_merged) == 3
    assert cuts_merged[0].continue_prev is True
    assert cuts_merged[1].speaker == "speaker_b"
    assert cuts_merged[1].continue_prev is False
    assert cuts_merged[2].continue_prev is False

    # 2. --keep-lines 相当（まとめOFF）: 5カットになり4行目だけ継続ON
    cuts = preprocess_script(script, target_max_chars=200, merge_consecutive_lines=False)
    assert len(cuts) == 5
    assert cuts[0].continue_prev is True
    assert cuts[1].continue_prev is True
    assert cuts[2].speaker == "speaker_b"
    assert cuts[2].continue_prev is False
    assert cuts[3].continue_prev is True
    assert cuts[4].continue_prev is False


def test_split_by_sentence_without_breaking_long_single_sentence():
    # 1文30文字×4文 = 120文字 → target_max_chars=80 なら文境界で2カットに分割される
    s1 = "これは最初の文で、長さを調整するためのテスト文章です。"  # 28文字
    s2 = "続いて二番目の文で、ここで自然な分割が行われる予定です。"  # 29文字
    s3 = "さらに三番目の文ですが、八十文字を超えるため次へ回ります。"  # 30文字
    # 一方で1文だけで150文字の長いセリフは無理に切らない
    long_single = "あ" * 150 + "。"

    script = f"{s1}{s2}{s3}\n{long_single}"
    cuts = preprocess_script(script, target_max_chars=80, long_warn_chars=140)

    assert len(cuts) == 3
    assert cuts[0].plain_text == s1 + s2
    assert cuts[1].plain_text == s3
    assert cuts[2].plain_text == long_single
    assert cuts[2].duration_warning is True
    # 語句が1文字も欠けていないこと
    assert "".join(c.plain_text for c in cuts) == s1 + s2 + s3 + long_single


@pytest.mark.parametrize(
    "bad_script",
    [
        "{閉じ忘れテスト",
        "孤立した閉じ括弧}テスト",
        "空タグ{}テスト",
        "{ネスト{タグ}}テスト",
        "{未知のキー:テスト}本文",
        "{継続:maybe}本文",
        "{話者:}本文",
    ],
)
def test_syntax_errors_fail_deterministically(bad_script: str):
    with pytest.raises(ScriptSyntaxError):
        preprocess_script(bad_script)

def test_fullwidth_colon_speaker():
    cuts = preprocess_script("{話者：ref41_01}テストです。")
    assert cuts[0].speaker == "ref41_01"

def test_merge_consecutive_lines_up_to_target():
    script = (
        "{話者：ref41_01}\n"
        "一行目のセリフです。\n"
        "二行目のセリフです。\n"
        "三行目のセリフです。\n\n"
        "空行のあとは別カットです。\n"
    )
    cuts = preprocess_script(script, target_max_chars=105)
    assert len(cuts) == 2
    assert cuts[0].plain_text == "一行目のセリフです。二行目のセリフです。三行目のセリフです。"
    assert cuts[1].plain_text == "空行のあとは別カットです。"

def test_weighted_length_splits_breath_lines_with_auto_continue():
    # 「…」と「♡」が多い行（重み付き約25ずつ）が3行続いた場合、重み72上限で行境界で分割され自動継続ONになる
    line = "…ひあッ…♡！…んっ…♡…"  # 13文字だが重みは 2*6 + 1.5*2 + 1*5 = 20.0
    script = f"{{話者:ref41_01}}\n{line}\n{line}\n{line}\n{line}\n"
    cuts = preprocess_script(script, target_max_chars=50.0)
    assert len(cuts) == 2
    assert cuts[0].plain_text == line + line
    assert cuts[0].continue_prev is False
    assert cuts[1].plain_text == line + line
    assert cuts[1].continue_prev is True