import pytest

from scripts.tag_validator import strip_irodori_tags, validate_irodori_tagging


def test_valid_tagged_sentences():
    orig = "その夜、町には雪が降りはじめた。誰も、まだ気づいていなかった。"
    tagged = "[calm, measured narration]その夜、町には雪が降りはじめた。[pause]誰も、まだ気づいていなかった。"
    res = validate_irodori_tagging(tagged, orig)
    assert res.valid is True
    assert res.errors == []
    assert res.stripped_text == orig


def test_valid_scoped_tags_and_nesting():
    orig = "ここだけの話なんだけど、あの二人、付き合ってるらしいよ。"
    tagged = "<whisper>[hushed, breathy]ここだけの話なんだけど、[soft inhale]<slow>あの二人、付き合ってるらしいよ。</slow></whisper>"
    res = validate_irodori_tagging(tagged, orig)
    assert res.valid is True
    assert strip_irodori_tags(tagged) == orig


@pytest.mark.parametrize(
    "bad_tagged, orig",
    [
        ("[笑い]こんにちは。", "こんにちは。"),  # 日本語タグNG
        ("<angry>ふざけるな！</angry>", "ふざけるな！"),  # 未知のスコープタグNG
        ("<whisper>内緒だよ。", "内緒だよ。"),  # 閉じタグ漏れNG
        ("<soft><slow>テスト</soft></slow>", "テスト"),  # ネスト順不正NG
        ("[calm]こんにちは！", "こんにちは。"),  # 句読点・語句改変NG
        ("[calm] こんにちは。", "こんにちは。"),  # タグ直後の不要スペース混入NG
        ("[calm]こんにちは。🤭", "こんにちは。"),  # 絵文字NG
        ("{演技:驚く}えっ！", "えっ！"),  # 独自タグ残存NG
    ],
)
def test_invalid_tagging_rejected(bad_tagged: str, orig: str):
    res = validate_irodori_tagging(bad_tagged, orig)
    assert res.valid is False
    assert len(res.errors) >= 1

def test_original_heart_and_note_allowed():
    orig = "…ひあッ…♡！…たのしい♪"
    tagged = "[soft breathy giggle]…ひあッ…♡！…たのしい♪"
    res = validate_irodori_tagging(tagged, orig)
    assert res.valid is True