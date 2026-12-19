from pathlib import Path
import array
import wave

from scripts.evaluator import (
    AudioNoiseMetrics,
    analyze_wav_quality,
    detect_repetition,
    detect_tail_missing,
    normalize_to_kana,
    score_take_deterministically,
)


def write_wav(path: Path, samples_list: list[int], rate: int = 48000) -> None:
    arr = array.array("h", samples_list)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(arr.tobytes())


def test_kana_normalization_absorbs_kanji_variants():
    assert normalize_to_kana("東京の天気は晴れです。") == normalize_to_kana("とうきょうのてんきははれです")


def test_detect_tail_missing_and_repetition():
    exp = normalize_to_kana("その夜、古い図書館の奥で、小さな音が響いた。")
    act_trunc = normalize_to_kana("その夜、古い図書館の奥で")
    assert detect_tail_missing(act_trunc, exp) is True
    assert detect_tail_missing(exp, exp) is False
    assert detect_repetition(exp + exp, exp) is True


def test_score_prefers_clean_match(tmp_path: Path):
    noise_ok = AudioNoiseMetrics(duration_sec=3.5, clipping_ratio=0.0, trailing_silence_sec=0.2, has_clipping=False)
    noise_clip = AudioNoiseMetrics(duration_sec=3.5, clipping_ratio=0.05, trailing_silence_sec=0.2, has_clipping=True)

    ev_good = score_take_deterministically(0, tmp_path / "0.wav", "東京はいい天気ですね。", "とうきょうはいい天気ですね", "complete", noise_ok)
    ev_bad_tail = score_take_deterministically(1, tmp_path / "1.wav", "東京はいい天気ですね。", "とうきょうはいい", "complete", noise_ok)
    ev_clip = score_take_deterministically(2, tmp_path / "2.wav", "東京はいい天気ですね。", "東京はいい天気ですね。", "complete", noise_clip)

    assert ev_good.passed is True
    assert ev_good.cer == 0.0
    assert ev_bad_tail.passed is False
    assert ev_bad_tail.tail_missing is True
    assert ev_clip.passed is False
    assert ev_good.score > ev_bad_tail.score


def test_analyze_wav_clipping_detection(tmp_path: Path):
    p = tmp_path / "clip.wav"
    write_wav(p, [32760 if i % 2 == 0 else 1000 for i in range(4800)], rate=48000)
    m = analyze_wav_quality(p)
    assert m.has_clipping is True

def test_trailing_artifact_detection(tmp_path: Path):
    rate = 48000
    # 1.5秒の本編音 + 0.5秒の無音 + 0.2秒の孤立音(「ぽっ」相当) + 0.2秒無音
    samples = (
        [3000] * int(rate * 1.5)
        + [0] * int(rate * 0.5)
        + [2500] * int(rate * 0.2)
        + [0] * int(rate * 0.2)
    )
    p = tmp_path / "artifact.wav"
    write_wav(p, samples, rate=rate)
    m = analyze_wav_quality(p)
    assert m.trailing_artifact is True