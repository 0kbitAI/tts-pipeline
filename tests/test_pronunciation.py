import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from scripts.evaluator import evaluate_cut_takes
from scripts.preprocess import preprocess_script
from scripts.pronunciation import apply_pronunciation_dict
from scripts.synthesizer import load_progress, synthesize_all_cuts
from scripts.tagger import tag_all_cuts
from tests.test_synthesizer import make_test_wav_bytes


def test_pronunciation_dict_longest_match_and_three_layers():
    entries = [
        {"word": "zip", "tts": "実符", "asr": "ジップ"},
        {"word": "zipファイル", "tts": "実符ふぁいる", "asr": "ジップファイル"},
        {"word": "伊織", "tts": "井織", "asr": "いおり"},
    ]
    tts, asr = apply_pronunciation_dict("伊織さん、zipファイルとzipを送るね。", entries)
    assert tts == "井織さん、実符ふぁいると実符を送るね。"
    assert asr == "いおりさん、ジップファイルとジップを送るね。"

    cuts = preprocess_script("{話者:ref01}伊織さんのzipだよ。", pronunciation_entries=entries)
    assert cuts[0].plain_text == "伊織さんのzipだよ。"
    assert cuts[0].tts_text == "井織さんの実符だよ。"
    assert cuts[0].asr_expected_text == "いおりさんのジップだよ。"


def test_tagger_validates_against_tts_text_and_protects_manual_edited(tmp_path: Path):
    cuts_data = [
        {
            "cut_id": "0001",
            "scene_index": 0,
            "plain_text": "伊織さん、zipを送るよ。",
            "tts_text": "井織さん、実符を送るよ。",
            "asr_expected_text": "いおりさん、ジップを送るよ。",
            "char_count": 12,
            "speaker": "ref01",
            "style_hint": "",
            "acting_notes": [],
        }
    ]
    cuts_path = tmp_path / "cuts.json"
    out_path = tmp_path / "tagged_cuts.json"
    cuts_path.write_text(json.dumps(cuts_data, ensure_ascii=False), encoding="utf-8")

    plan_reply = "SUMMARY: テスト\n0001 | 案内 | 落ち着いて | 普通\n"
    # tts_text（井織/実符）でタグ付けされた出力が正しく通ること
    tag_reply = json.dumps(
        {"style_caption": "普通に", "tagged_text": "[calm, conversational]井織さん、実符を送るよ。"},
        ensure_ascii=False,
    )
    with patch("scripts.tagger.call_lm_studio", side_effect=[plan_reply, tag_reply]):
        res = tag_all_cuts(cuts_path, out_path, max_retries=2, resume=False)
    assert res[0]["tag_status"] == "ok"

    # 手動編集フラグを付けて再実行しても上書きされないこと
    res[0]["manual_edited"] = True
    res[0]["tagged_text"] = "[warm, gentle]井織さん、実符を送るよ。"
    out_path.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")

    with patch("scripts.tagger.call_lm_studio") as mock_llm:
        res2 = tag_all_cuts(cuts_path, out_path, max_retries=2, resume=True)
        assert mock_llm.call_count == 0
    assert res2[0]["tagged_text"] == "[warm, gentle]井織さん、実符を送るよ。"


def test_hash_diff_resynthesis_and_asr_expected_text(tmp_path: Path):
    tagged_cuts = [
        {
            "cut_id": "0001",
            "plain_text": "伊織のzip。",
            "tts_text": "井織の実符。",
            "asr_expected_text": "いおりのジップ。",
            "char_count": 6,
            "tagged_text": "[calm]井織の実符。",
            "speaker": "ref01",
            "style_caption": "落ち着いて",
            "voice_caption_hint": "",
            "continue_prev": False,
            "speed": 1.0,
        },
        {
            "cut_id": "0002",
            "plain_text": "次のセリフ。",
            "tts_text": "次のセリフ。",
            "asr_expected_text": "次のセリフ。",
            "char_count": 6,
            "tagged_text": "[calm]次のセリフ。",
            "speaker": "ref01",
            "style_caption": "落ち着いて",
            "voice_caption_hint": "",
            "continue_prev": True,
            "speed": 1.0,
        },
    ]
    cuts_file = tmp_path / "tagged_cuts.json"
    cuts_file.write_text(json.dumps(tagged_cuts, ensure_ascii=False), encoding="utf-8")
    job_dir = tmp_path / "job"

    wav1 = make_test_wav_bytes(1.5, amplitude=4000)
    wav2 = make_test_wav_bytes(1.6, amplitude=4000)
    wav1_new = make_test_wav_bytes(1.7, amplitude=4500)
    wav2_new = make_test_wav_bytes(1.8, amplitude=4500)

    def make_resp(b):
        return MagicMock(status_code=200, content=b, headers={"X-Speech-Stop": "complete", "X-Speech-Seed": "1000"})

    # 1回目生成: 2カット両方生成
    with patch("scripts.synthesizer.requests.post", side_effect=[make_resp(wav1), make_resp(wav2)]) as mp1:
        synthesize_all_cuts(cuts_file, job_dir, patterns=1, max_retries=2)
        assert mp1.call_count == 2
        # 2カット目に送られた original_text がタグ付き tts_text ("[calm]井織の実符。") であること
        assert mp1.call_args_list[1].kwargs["json"]["original_text"] == "[calm]井織の実符。"

    # 変更なし再実行: スキップ (0回)
    with patch("scripts.synthesizer.requests.post") as mp_skip:
        synthesize_all_cuts(cuts_file, job_dir, patterns=1, max_retries=2)
        assert mp_skip.call_count == 0

    # 0001 のタグだけ変更 → 0001 と継続している 0002 の両方が自動再生成されること
    tagged_cuts[0]["tagged_text"] = "[warm]井織の実符。"
    cuts_file.write_text(json.dumps(tagged_cuts, ensure_ascii=False), encoding="utf-8")
    with patch("scripts.synthesizer.requests.post", side_effect=[make_resp(wav1_new), make_resp(wav2_new)]) as mp2:
        synthesize_all_cuts(cuts_file, job_dir, patterns=1, max_retries=2)
        assert mp2.call_count == 2

    # evaluator が asr_expected_text ("いおりのジップ。") を使って採点できること
    prog_path = job_dir / "progress.json"
    prog = load_progress(prog_path)
    takes_1 = [prog["cuts"]["0001"]["takes"]["0"]]
    with patch("scripts.evaluator.transcribe_wav", return_value=("伊織のジップ", "complete")):
        ev = evaluate_cut_takes(tagged_cuts[0], takes_1, job_dir / "selected", prog, prog_path)
    assert ev["passed"] is True
    assert ev["best_cer"] == 0.0