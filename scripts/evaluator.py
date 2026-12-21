from __future__ import annotations

import array
import hashlib
import json
import re
import shutil
import wave
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pykakasi
import requests

from scripts.config import ASR_MODEL_ID, SPEECH_BASE_URL
from scripts.synthesizer import load_progress, save_progress

_KKS = pykakasi.kakasi()
PUNCT_RE = re.compile(r"[。、！？!?,.\s「」『』（）\(\)\[\]…・―〜~\-ー\"'`♡♥♪♫☆★]+")


@dataclass
class AudioNoiseMetrics:
    duration_sec: float
    clipping_ratio: float
    trailing_silence_sec: float
    has_clipping: bool
    trailing_artifact: bool = False


@dataclass
class TakeEvaluation:
    pattern_index: int
    wav_path: str
    asr_text: str
    asr_stop_reason: str
    expected_kana: str
    actual_kana: str
    cer: float
    tail_missing: bool
    repetition_detected: bool
    clipping_ratio: float
    trailing_artifact: bool
    duration_sec: float
    score: float
    passed: bool
    issues: List[str]


def strip_punct(text: str) -> str:
    return PUNCT_RE.sub("", text or "").lower()


def normalize_to_kana(text: str) -> str:
    if not text:
        return ""
    items = _KKS.convert(text)
    kana = "".join(item.get("kana", "") for item in items)
    return PUNCT_RE.sub("", kana).lower()


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def detect_repetition(actual_kana: str, expected_kana: str) -> bool:
    if not expected_kana:
        return False
    if len(actual_kana) > max(len(expected_kana) * 1.28, len(expected_kana) + 12):
        return True
    if re.search(r"(.{5,})\1\1", actual_kana):
        return True
    return False


def detect_tail_missing(actual_kana: str, expected_kana: str) -> bool:
    if len(expected_kana) < 6:
        return False
    tail = expected_kana[-4:]
    search_window = actual_kana[max(0, len(actual_kana) // 2 - 4) :]
    if tail in search_window:
        return False
    if len(search_window) >= 4:
        for i in range(len(search_window) - 3):
            if levenshtein_distance(tail, search_window[i : i + 4]) <= 1:
                return False
    return True


def detect_trailing_artifact(samples: array.array, rate: int) -> bool:
    if rate <= 0 or not samples:
        return False
    win = max(1, int(rate * 0.05))
    active_flags: List[bool] = []
    for idx in range(0, len(samples), win):
        seg = samples[idx : idx + win]
        if not seg:
            break
        avg_abs = sum(abs(x) for x in seg) / len(seg)
        active_flags.append(avg_abs >= 120)

    end = len(active_flags) - 1
    while end >= 0 and not active_flags[end]:
        end -= 1
    if end < 0:
        return False

    sound_len = 0
    i = end
    while i >= 0 and active_flags[i]:
        sound_len += 1
        i -= 1

    silence_len = 0
    while i >= 0 and not active_flags[i]:
        silence_len += 1
        i -= 1

    if i >= 20 and silence_len >= 7 and 1 <= sound_len <= 13:
        return True
    return False


def analyze_wav_quality(wav_path: Path) -> AudioNoiseMetrics:
    with wave.open(str(wav_path), "rb") as w:
        rate = w.getframerate()
        frames = w.getnframes()
        raw = w.readframes(frames)

    samples = array.array("h")
    samples.frombytes(raw)
    total = len(samples)
    duration_sec = round(frames / float(rate), 3) if rate > 0 else 0.0

    clipped = sum(1 for s in samples if abs(s) >= 32600)
    clipping_ratio = round(clipped / total, 5) if total > 0 else 0.0

    win = max(1, int(rate * 0.05))
    trailing_windows = 0
    for idx in range(total, 0, -win):
        seg = samples[max(0, idx - win) : idx]
        if not seg:
            break
        avg_abs = sum(abs(x) for x in seg) / len(seg)
        if avg_abs < 80:
            trailing_windows += 1
        else:
            break
    trailing_silence_sec = round(trailing_windows * 0.05, 2)
    trailing_artifact = detect_trailing_artifact(samples, rate)

    return AudioNoiseMetrics(
        duration_sec=duration_sec,
        clipping_ratio=clipping_ratio,
        trailing_silence_sec=trailing_silence_sec,
        has_clipping=(clipping_ratio > 0.005),
        trailing_artifact=trailing_artifact,
    )


def transcribe_wav(wav_path: Path, base_url: str = SPEECH_BASE_URL, model: str = ASR_MODEL_ID) -> Tuple[str, str]:
    with wav_path.open("rb") as f:
        resp = requests.post(
            f"{base_url}/v1/audio/transcriptions",
            files={"file": (wav_path.name, f, "audio/wav")},
            data={"model": model, "language": "ja", "response_format": "json"},
            timeout=120,
        )
    resp.raise_for_status()
    text = resp.json().get("text", "")
    stop_reason = resp.headers.get("X-Speech-Stop", "complete")
    return text, stop_reason


def is_breath_heavy_text(text: str) -> bool:
    if not text:
        return False
    sym = sum(1 for ch in text if ch in "…‥♡♥♪♫ッっ")
    return (sym >= 3) and (sym / max(1, len(text)) >= 0.25)


def score_take_deterministically(
    pattern_index: int,
    wav_path: Path,
    expected_plain_text: str,
    asr_text: str,
    asr_stop_reason: str,
    noise: AudioNoiseMetrics,
    cer_threshold: float = 0.15,
) -> TakeEvaluation:
    breath_heavy = is_breath_heavy_text(expected_plain_text)
    eff_threshold = max(cer_threshold, 0.30) if breath_heavy else cer_threshold

    exp_raw = strip_punct(expected_plain_text)
    act_raw = strip_punct(asr_text)
    raw_cer = levenshtein_distance(exp_raw, act_raw) / max(1, len(exp_raw))

    exp_kana = normalize_to_kana(expected_plain_text)
    act_kana = normalize_to_kana(asr_text)
    kana_cer = levenshtein_distance(exp_kana, act_kana) / max(1, len(exp_kana))

    cer = round(min(raw_cer, kana_cer), 4)

    tail_missing = (not breath_heavy) and detect_tail_missing(act_kana, exp_kana) and detect_tail_missing(act_raw, exp_raw)
    repetition = detect_repetition(act_kana, exp_kana) or (asr_stop_reason == "model_limit")

    issues: List[str] = []
    score = 100.0
    score -= cer * 100.0
    if cer > eff_threshold:
        issues.append(f"文字誤り率(CER)が高すぎます: {cer:.1%}")
    if tail_missing:
        score -= 25.0
        issues.append("後半の読み欠落の可能性")
    if repetition:
        score -= 30.0
        issues.append("意図しない繰り返し・ASRループ検知")
    if noise.has_clipping:
        score -= 20.0
        issues.append(f"クリッピング(音割れ/雑音)検知: {noise.clipping_ratio:.2%}")
    if noise.trailing_artifact:
        score -= 15.0
        issues.append("末尾無音後の孤立音/ノイズの可能性")
    if noise.trailing_silence_sec > 2.5:
        score -= 5.0
        issues.append(f"末尾無音が長い ({noise.trailing_silence_sec}s)")

    score = round(max(0.0, score), 2)
    passed = (cer <= eff_threshold) and (not tail_missing) and (not repetition) and (not noise.has_clipping)

    return TakeEvaluation(
        pattern_index=pattern_index,
        wav_path=str(wav_path),
        asr_text=asr_text,
        asr_stop_reason=asr_stop_reason,
        expected_kana=exp_kana,
        actual_kana=act_kana,
        cer=cer,
        tail_missing=tail_missing,
        repetition_detected=repetition,
        clipping_ratio=noise.clipping_ratio,
        trailing_artifact=noise.trailing_artifact,
        duration_sec=noise.duration_sec,
        score=score,
        passed=passed,
        issues=issues,
    )


def get_asr_expected_text(cut: Dict[str, Any]) -> str:
    return cut.get("asr_expected_text") or cut["plain_text"]


def compute_eval_hash(cut: Dict[str, Any], takes: List[Dict[str, Any]]) -> str:
    take_sigs = []
    for t in takes:
        if t.get("status") != "ok":
            continue
        wp = Path(t["wav_path"])
        w_hash = hashlib.sha256(wp.read_bytes()).hexdigest()[:16] if wp.exists() else ""
        take_sigs.append({"p": t["pattern_index"], "h": w_hash})
    meta = {
        "expected": get_asr_expected_text(cut),
        "takes": take_sigs,
    }
    return hashlib.sha256(json.dumps(meta, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def evaluate_cut_takes(
    cut: Dict[str, Any],
    takes: List[Dict[str, Any]],
    selected_dir: Path,
    progress: Dict[str, Any],
    progress_path: Path,
    base_url: str = SPEECH_BASE_URL,
    cer_threshold: float = 0.15,
) -> Dict[str, Any]:
    cid = cut["cut_id"]
    cut_prog = progress["cuts"].setdefault(cid, {"takes": {}})

    current_eval_hash = compute_eval_hash(cut, takes)
    existing_ev = cut_prog.get("evaluation")
    if (
        existing_ev
        and existing_ev.get("eval_hash") == current_eval_hash
        and existing_ev.get("selected_wav")
        and Path(existing_ev["selected_wav"]).exists()
    ):
        print(f"  Skip evaluation {cid} (unchanged: score={existing_ev['best_score']})")
        return existing_ev

    expected_txt = get_asr_expected_text(cut)
    evals: List[TakeEvaluation] = []
    for t in takes:
        if t.get("status") != "ok":
            continue
        wav_path = Path(t["wav_path"])
        asr_text, asr_stop = transcribe_wav(wav_path, base_url=base_url)
        noise = analyze_wav_quality(wav_path)
        ev = score_take_deterministically(
            pattern_index=t["pattern_index"],
            wav_path=wav_path,
            expected_plain_text=expected_txt,
            asr_text=asr_text,
            asr_stop_reason=asr_stop,
            noise=noise,
            cer_threshold=cer_threshold,
        )
        evals.append(ev)
        art_flag = " [trailing-artifact!]" if ev.trailing_artifact else ""
        print(
            f"  Eval {cid}_p{ev.pattern_index}: score={ev.score:.1f}, CER={ev.cer:.1%}, "
            f"pass={ev.passed}{art_flag}, ASR='{ev.asr_text}'"
        )

    if not evals:
        raise RuntimeError(f"カット {cid} に評価可能な音声がありません。")

    best = max(evals, key=lambda e: (1 if e.passed else 0, e.score))

    selected_dir.mkdir(parents=True, exist_ok=True)
    for old_f in selected_dir.glob(f"{cid}_p*.wav"):
        old_f.unlink()
    selected_wav = selected_dir / Path(best.wav_path).name
    shutil.copy2(best.wav_path, selected_wav)

    summary = {
        "cut_id": cid,
        "best_pattern": best.pattern_index,
        "best_score": best.score,
        "best_cer": best.cer,
        "passed": best.passed,
        "selected_wav": str(selected_wav),
        "needs_review": (not best.passed),
        "eval_hash": current_eval_hash,
        "candidates": [asdict(e) for e in evals],
    }
    cut_prog["evaluation"] = summary
    save_progress(progress_path, progress)
    return summary


def write_evaluation_reports(cuts: List[Dict[str, Any]], progress: Dict[str, Any], job_dir: Path) -> None:
    review_needed: List[Dict[str, Any]] = []
    lines = [
        f"# 音声生成・ASR決定論的採点レポート ({job_dir.name})",
        "",
        "| Cut | 採用 | スコア | CER | 判定 | 期待秒/実秒 | ASR文字起こし | 問題点 |",
        "|---|---|---|---|---|---|---|---|",
    ]

    for cut in cuts:
        cid = cut["cut_id"]
        cut_entry = progress["cuts"].get(cid, {})
        ev = cut_entry.get("evaluation")
        if not ev:
            reason = cut_entry.get("skipped_reason") or ("tagging_failed" if cut.get("tag_status") == "failed" else "not_evaluated")
            lines.append(f"| {cid} | - | 0.0 | - | スキップ | {cut['estimated_seconds']}s / - | - | {reason} |")
            review_needed.append(
                {
                    "cut_id": cid,
                    "plain_text": cut["plain_text"],
                    "best_score": 0.0,
                    "best_cer": 1.0,
                    "issues": [reason],
                    "asr_text": "",
                }
            )
            continue

        best_cand = next(c for c in ev["candidates"] if c["pattern_index"] == ev["best_pattern"])
        status_str = "OK" if ev["passed"] else "要確認"
        issues_str = ", ".join(best_cand["issues"]) if best_cand["issues"] else "-"
        asr_escaped = best_cand["asr_text"].replace("|", "｜")
        lines.append(
            f"| {cid} | p{ev['best_pattern']} | {ev['best_score']:.1f} | {ev['best_cer']:.1%} | "
            f"{status_str} | {cut['estimated_seconds']}s / {best_cand['duration_sec']}s | "
            f"{asr_escaped} | {issues_str} |"
        )
        if ev["needs_review"]:
            review_needed.append(
                {
                    "cut_id": cid,
                    "plain_text": cut["plain_text"],
                    "best_score": ev["best_score"],
                    "best_cer": ev["best_cer"],
                    "issues": best_cand["issues"],
                    "asr_text": best_cand["asr_text"],
                }
            )

    (job_dir / "review_needed.json").write_text(
        json.dumps(review_needed, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (job_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate_existing_job(tagged_cuts_path: Path, job_dir: Path, base_url: str = SPEECH_BASE_URL) -> None:
    cuts = json.loads(tagged_cuts_path.read_text(encoding="utf-8"))
    progress_path = job_dir / "progress.json"
    progress = load_progress(progress_path)
    selected_dir = job_dir / "selected"

    for cut in cuts:
        cid = cut["cut_id"]
        print(f"Evaluating cut {cid}...")
        takes_dict = progress["cuts"].get(cid, {}).get("takes", {})
        takes = [takes_dict[k] for k in sorted(takes_dict.keys())]
        evaluate_cut_takes(cut, takes, selected_dir, progress, progress_path, base_url=base_url)

    write_evaluation_reports(cuts, progress, job_dir)
    print(f"OK: report saved to {job_dir / 'report.md'}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate generated WAVs via ASR deterministically.")
    parser.add_argument("-i", "--input", type=Path, required=True, help="Path to tagged_cuts.json")
    parser.add_argument("-j", "--job-dir", type=Path, required=True)
    args = parser.parse_args()

    evaluate_existing_job(args.input, args.job_dir)