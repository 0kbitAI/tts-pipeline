from pathlib import Path

from scripts.build_tag_lexicon import build_tier1_lexicon
from scripts.tagger import load_tag_reference


def test_tier1_lexicon_keeps_nuance_pairs_without_dropping(tmp_path: Path):
    csv_path = Path("docs/tags.csv")
    if not csv_path.exists():
        return
    out = tmp_path / "lex.txt"
    txt = build_tier1_lexicon(csv_path, out)
    # 類似度間引きで消されがちな重要ペアや身体反応語がすべて含まれていること
    for word in ["soft", "gentle", "breathy", "breathless", "trembling", "panting", "whimper", "moan", "flustered", "teasing", "accusatory"]:
        assert word in txt
    assert "[soft breathy giggle]" in txt or "[airy giggle]" in txt


def test_tagger_loads_tier1_lexicon():
    ref = load_tag_reference()
    assert "Tier 1" in ref
    assert "gentle" in ref
    assert "soft" in ref