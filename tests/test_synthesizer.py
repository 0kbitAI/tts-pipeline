import array
import io
import json
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from scripts.synthesizer import (
    SynthesisFailureError,
    build_speech_payload,
    inspect_wav_bytes,
    synthesize_all_cuts,
    validate_generated_audio,
)


def make_test_wav_bytes(duration_sec: float = 2.0, rate: int = 48000, amplitude: int = 5000) -> bytes:
    buf = io.BytesIO()
    n_frames = int(duration_sec * rate)
    # 交互波形で無音ではないPCMを作成
    samples = array.array("h", [amplitude if (i % 20) < 10 else -amplitude for i in range(n_frames)])
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.tobytes())
    return buf.getvalue()


def test_inspect_and_validate_audio():
    wav_ok = make_test_wav_bytes(duration_sec=3.0, amplitude=4000)
    m = inspect_wav_bytes(wav_ok)
    assert m.duration_sec == 3.0
    assert validate_generated_audio(m, char_count=20, stop_reason="complete") is None

    # 無音判定
    wav_silent = make_test_wav_bytes(duration_sec=3.0, amplitude=0)
    m_silent = inspect_wav_bytes(wav_silent)
    assert "無音" in (validate_generated_audio(m_silent, char_count=20, stop_reason="complete") or "")

    # 短すぎ判定 (50文字なのに0.5秒)
    wav_short = make_test_wav_bytes(duration_sec=0.5, amplitude=4000)
    m_short = inspect_wav_bytes(wav_short)
    assert "短すぎます" in (validate_generated_audio(m_short, char_count=50, stop_reason="complete") or "")

    # 打ち切り判定
    assert "打ち切り" in (validate_generated_audio(m, char_count=20, stop_reason="max_seconds") or "")


def test_build_payload_excludes_voice_caption_when_speaker_set(tmp_path: Path):
    cut = {
        "cut_id": "0001",
        "tagged_text": "[calm]こんにちは。",
        "plain_text": "こんにちは。",
        "speaker": "speaker_a",
        "style_caption": "穏やかに",
        "voice_caption_hint": "若い女性の声",
        "continue_prev": False,
    }
    p = build_speech_payload(cut, seed=123)
    assert "voice_caption" not in p  # speaker != none なので除外されるべき
    assert p["voice"] == "speaker_a"


def test_retry_on_short_audio_then_succeed_and_resume(tmp_path: Path):
    tagged_cuts = [
        {
            "cut_id": "0001",
            "plain_text": "これはテスト用の読み上げ文章です。長さの確認をしています。",
            "char_count": 28,
            "tagged_text": "[calm]これはテスト用の読み上げ文章です。長さの確認をしています。",
            "speaker": "none",
            "style_caption": "落ち着いた口調",
            "voice_caption_hint": "",
            "continue_prev": False,
        }
    ]
    cuts_file = tmp_path / "tagged_cuts.json"
    cuts_file.write_text(json.dumps(tagged_cuts, ensure_ascii=False), encoding="utf-8")
    job_dir = tmp_path / "job"

    bad_resp = MagicMock(status_code=200, content=make_test_wav_bytes(0.2, amplitude=4000), headers={"X-Speech-Stop": "complete"})
    ok_resp = MagicMock(status_code=200, content=make_test_wav_bytes(4.5, amplitude=4000), headers={"X-Speech-Stop": "complete", "X-Speech-Seed": "999"})

    # パターン0は1回目短すぎ→2回目成功、パターン1は1回目成功
    with patch("scripts.synthesizer.requests.post", side_effect=[bad_resp, ok_resp, ok_resp]) as mock_post:
        prog = synthesize_all_cuts(cuts_file, job_dir, patterns=2, max_retries=3)
        assert mock_post.call_count == 3
        assert prog["cuts"]["0001"]["takes"]["0"]["attempts"] == 2
        assert (job_dir / "takes" / "0001_p0.wav").exists()
        assert (job_dir / "takes" / "0001_p1.wav").exists()

    # レジューム実行時はHTTP呼び出し0回でスキップされること
    with patch("scripts.synthesizer.requests.post") as mock_post2:
        synthesize_all_cuts(cuts_file, job_dir, patterns=2, max_retries=3)
        assert mock_post2.call_count == 0


def test_stop_after_max_retries(tmp_path: Path):
    tagged_cuts = [
        {
            "cut_id": "0001",
            "plain_text": "失敗テストです。",
            "char_count": 8,
            "tagged_text": "[calm]失敗テストです。",
            "speaker": "none",
            "style_caption": "",
            "voice_caption_hint": "",
            "continue_prev": False,
        }
    ]
    cuts_file = tmp_path / "tagged_cuts.json"
    cuts_file.write_text(json.dumps(tagged_cuts, ensure_ascii=False), encoding="utf-8")

    err_resp = MagicMock(status_code=500, text="Internal error")
    with patch("scripts.synthesizer.requests.post", return_value=err_resp):
        with pytest.raises(SynthesisFailureError):
            synthesize_all_cuts(cuts_file, tmp_path / "job", patterns=1, max_retries=2)

def test_out_of_range_400_retries_with_relaxed_params(tmp_path: Path):
    cut = {
        "cut_id": "0056",
        "plain_text": "私の演技、なかなかだったでしょ？",
        "char_count": 16,
        "tagged_text": "[playful, teasing]私の演技、なかなかだったでしょ？",
        "speaker": "ref41_01",
        "style_caption": "長すぎるスタイル指示",
        "voice_caption_hint": "",
        "continue_prev": False,
        "speed": 0.92,
    }
    bad_400 = MagicMock(
        status_code=400,
        text='{"error":{"message":"the predicted length of 0.44 s is outside the 0.5 to 59 s","code":"unsupported_value"}}',
    )
    ok_resp = MagicMock(
        status_code=200,
        content=make_test_wav_bytes(2.8, amplitude=4000),
        headers={"X-Speech-Stop": "complete", "X-Speech-Seed": "1001"},
    )
    from scripts.synthesizer import load_progress, synthesize_cut_patterns

    prog_path = tmp_path / "progress.json"
    prog = load_progress(prog_path)
    with patch("scripts.synthesizer.requests.post", side_effect=[bad_400, ok_resp]) as mp:
        takes = synthesize_cut_patterns(cut, tmp_path / "takes", prog, prog_path, patterns=1, max_retries=3)
        assert len(takes) == 1
        assert mp.call_count == 2
        second_payload = mp.call_args_list[1].kwargs["json"]
        assert "instructions" not in second_payload