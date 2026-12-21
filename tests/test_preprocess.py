from pathlib import Path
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
    assert c.scene_index == 0
    assert c.speaker == "speaker_a"
    assert c.style_hint == "明るく親しみやすい"
    assert c.se_notes == ["ドアが開く"]
    assert c.plain_text == "ただいまー！あれ、部屋が真っ暗だぞ？"
    assert len(c.acting_notes) == 2
    assert c.acting_notes[0].value == "コミカルに"
    assert c.acting_notes[0].char_offset == 0
    assert c.acting_notes[1].value == "驚く"
    assert c.acting_notes[1].char_offset == len("ただいまー！")


def test_blank_line_does_not_split_scene_and_resets_auto_continue_by_default():
    script = (
        "{話者:ref01}\n"
        "一段落目です。\n\n"
        "空行1行ではシーンは切れません。\n\n\n"
        "空行2行でもシーンは切れません。\n"
        "---\n"
        "区切り線でシーン1になります。\n"
        "{シーン転換}\n"
        "明示タグでシーン2になります。\n"
    )
    cuts = preprocess_script(script, max_continuous_cuts=3)
    assert len(cuts) == 5
    assert [c.scene_index for c in cuts] == [0, 0, 0, 1, 2]
    assert all("---" not in c.plain_text for c in cuts)
    # 案A: 空行を挟む別段落はデフォルトで継続リセット
    assert [c.continue_prev for c in cuts] == [False, False, False, False, False]

    # オプションで旧挙動（同一シーン内の段落跨ぎ継続）へ切替可能
    cuts_legacy = preprocess_script(script, max_continuous_cuts=3, continue_across_paragraphs=True)
    assert [c.continue_prev for c in cuts_legacy] == [False, True, True, False, False]


def test_speaker_change_keeps_scene_but_resets_audio_continue_and_same_speaker_keeps_continue():
    script = (
        "{話者:ref_a}\n"
        "Aさんのセリフ1。\n"
        "{話者:ref_a}同じ話者の再指定なので継続します。\n"
        "{話者:ref_b}Bさんに変わっても同じシーンですが継続は切れます。\n"
        "Bさんの次のセリフは継続します。\n"
    )
    cuts = preprocess_script(script, max_continuous_cuts=3, merge_consecutive_lines=False)
    assert len(cuts) == 4
    assert [c.scene_index for c in cuts] == [0, 0, 0, 0]
    assert [c.continue_prev for c in cuts] == [False, True, False, True]


def test_explicit_continue_on_applies_only_to_next_block():
    script = (
        "{話者:ref01}\n"
        "一段落目です。\n\n"
        "{継続:on}明示継続した二段落目です。\n\n"
        "三段落目は継続が漏れずリセットされます。\n"
    )
    cuts = preprocess_script(script, max_continuous_cuts=3)
    assert [c.continue_prev for c in cuts] == [False, True, False]


def test_plan_a_refreshes_every_3_cuts():
    script = (
        "{話者:ref01}\n"
        "一。\n二。\n三。\n四。\n五。\n"
    )
    cuts = preprocess_script(script, max_continuous_cuts=3, merge_consecutive_lines=False)
    assert [c.continue_prev for c in cuts] == [False, True, True, False, True]


def test_split_by_sentence_without_breaking_long_single_sentence():
    s1 = "これは最初の文で、長さを調整するためのテスト文章です。"
    s2 = "続いて二番目の文で、ここで自然な分割が行われる予定です。"
    s3 = "さらに三番目の文ですが、上限を超えるため次へ回ります。"
    long_single = "あ" * 150 + "。"

    script = f"{s1}{s2}{s3}\n{long_single}"
    cuts = preprocess_script(script, target_max_chars=80, long_warn_chars=140)

    assert len(cuts) == 3
    assert cuts[0].plain_text == s1 + s2
    assert cuts[1].plain_text == s3
    assert cuts[2].plain_text == long_single
    assert cuts[2].duration_warning is True
    assert "".join(c.plain_text for c in cuts) == s1 + s2 + s3 + long_single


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
    line = "…ひあッ…♡！…んっ…♡…"
    script = f"{{話者:ref41_01}}\n{line}\n{line}\n{line}\n{line}\n"
    cuts = preprocess_script(script, target_max_chars=50.0)
    assert len(cuts) == 2
    assert cuts[0].plain_text == line + line
    assert cuts[0].continue_prev is False
    assert cuts[1].plain_text == line + line
    assert cuts[1].continue_prev is True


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


def test_read_text_auto_encodings(tmp_path: Path):
    from scripts.preprocess import read_text_auto

    sample = "{話者:ref01}\r\nテスト原稿…♡\r\n"
    p_bom = tmp_path / "bom.txt"
    p_bom.write_bytes(b"\xef\xbb\xbf" + sample.encode("utf-8"))
    assert read_text_auto(p_bom) == sample

    p_sjis = tmp_path / "sjis.txt"
    p_sjis.write_bytes("{話者:ref01}\n日本語テスト。\n".encode("cp932"))
    assert read_text_auto(p_sjis) == "{話者:ref01}\n日本語テスト。\n"