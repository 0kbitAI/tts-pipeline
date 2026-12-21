from __future__ import annotations

import array
import base64
import hashlib
import json
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from scripts.config import CODEC_DECODER, SPEECH_BASE_URL, TTS_MODEL_ID


class SynthesisFailureError(RuntimeError):
    """リトライ上限に達した生成失敗。"""


@dataclass
class WavMetrics:
    duration_sec: float
    sample_rate: int
    num_frames: int
    max_amplitude: int
    rms: float


def inspect_wav_bytes(wav_bytes: bytes) -> WavMetrics:
    import io

    if len(wav_bytes) < 44:
        raise ValueError(f"WAV データが小さすぎます ({len(wav_bytes)} bytes)")

    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        sampwidth = w.getsampwidth()
        rate = w.getframerate()
        frames = w.getnframes()
        if frames <= 0 or rate <= 0:
            raise ValueError("WAV に音声フレームが含まれていません。")
        raw = w.readframes(frames)

    if sampwidth != 2:
        raise ValueError(f"想定外のサンプル幅です: {sampwidth} bytes")

    samples = array.array("h")
    samples.frombytes(raw)
    if not samples:
        raise ValueError("音声サンプルが空です。")

    max_amp = max(abs(s) for s in samples)
    sq_sum = sum(s * s for s in samples)
    rms = (sq_sum / len(samples)) ** 0.5
    duration_sec = round(frames / float(rate), 3)

    return WavMetrics(
        duration_sec=duration_sec,
        sample_rate=rate,
        num_frames=frames,
        max_amplitude=max_amp,
        rms=round(rms, 2),
    )


def validate_generated_audio(metrics: WavMetrics, char_count: int, stop_reason: str, speed: float = 1.0) -> Optional[str]:
    if metrics.max_amplitude < 120 or metrics.rms < 10.0:
        return f"出力音声が実質無音です (max_amp={metrics.max_amplitude}, rms={metrics.rms})"

    speed_factor = 1.0 / max(0.25, speed)
    min_expected = max(0.35, char_count * 0.055 * min(speed_factor, 1.0))
    max_expected = max(12.0, (char_count * 0.45 + 6.0) * max(speed_factor, 1.0))

    if metrics.duration_sec < min_expected:
        return (
            f"原稿文字数({char_count}字)に対して音声が短すぎます "
            f"({metrics.duration_sec:.2f}s < {min_expected:.2f}s)"
        )
    if metrics.duration_sec > max_expected:
        return (
            f"原稿文字数({char_count}字)に対して音声が長すぎます "
            f"({metrics.duration_sec:.2f}s > {max_expected:.2f}s)"
        )

    if stop_reason and stop_reason not in {"complete", "complete_with_tail"}:
        return f"音声生成が途中打ち切りになりました (X-Speech-Stop={stop_reason})"

    return None


def build_speech_payload(
    cut: Dict[str, Any],
    seed: int,
    prev_wav_path: Optional[Path] = None,
    prev_plain_text: Optional[str] = None,
    codec_decoder: str = CODEC_DECODER,
    speed_override: Optional[float] = None,
    omit_instructions: bool = False,
    seconds_override: Optional[float] = None,
) -> Dict[str, Any]:
    voice = cut.get("speaker") or "none"
    payload: Dict[str, Any] = {
        "model": TTS_MODEL_ID,
        "input": cut["tagged_text"],
        "voice": voice,
        "response_format": "wav",
        "seed": seed,
    }
    if codec_decoder:
        payload["codec_decoder"] = codec_decoder

    if seconds_override is not None:
        payload["seconds"] = round(max(0.6, min(58.0, seconds_override)), 2)
    else:
        spd = speed_override if speed_override is not None else float(cut.get("speed", 1.0))
        if abs(spd - 1.0) > 1e-4:
            payload["speed"] = round(spd, 3)

    if not omit_instructions:
        instructions = (cut.get("style_caption") or "").strip()
        if instructions:
            payload["instructions"] = instructions

    voice_cap = (cut.get("voice_caption_hint") or "").strip()
    if voice == "none" and voice_cap:
        payload["voice_caption"] = voice_cap

    if cut.get("continue_prev") and prev_wav_path and prev_wav_path.exists() and prev_plain_text:
        b64 = base64.b64encode(prev_wav_path.read_bytes()).decode("ascii")
        payload["original_audio"] = b64
        payload["original_text"] = prev_plain_text

    return payload


def compute_file_hash(path: Optional[Path]) -> str:
    if not path or not path.exists():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def compute_synth_hash(
    cut: Dict[str, Any],
    prev_wav_path: Optional[Path] = None,
    prev_tts_text: Optional[str] = None,
    codec_decoder: str = CODEC_DECODER,
    speed_override: Optional[float] = None,
) -> str:
    eff_speed = speed_override if speed_override is not None else float(cut.get("speed", 1.0))
    use_cont = bool(cut.get("continue_prev") and prev_wav_path and prev_wav_path.exists() and prev_tts_text)
    meta = {
        "tagged_text": cut.get("tagged_text", ""),
        "style_caption": (cut.get("style_caption") or "").strip(),
        "voice_caption_hint": (cut.get("voice_caption_hint") or "").strip(),
        "speaker": cut.get("speaker") or "none",
        "speed": round(eff_speed, 3),
        "codec_decoder": codec_decoder or "",
        "continue_prev": use_cont,
        "prev_wav_hash": compute_file_hash(prev_wav_path) if use_cont else "",
        "prev_text": prev_tts_text if use_cont else "",
    }
    raw = json.dumps(meta, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def load_progress(progress_path: Path) -> Dict[str, Any]:
    if progress_path.exists():
        return json.loads(progress_path.read_text(encoding="utf-8"))
    return {"cuts": {}}


def save_progress(progress_path: Path, progress: Dict[str, Any]) -> None:
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")


def is_recoverable_400(status_code: int, text: str) -> bool:
    if status_code != 400:
        return False
    return ("outside the 0.5 to 59 s" in text) or ("out_of_range" in text)


def synthesize_cut_patterns(
    cut: Dict[str, Any],
    takes_dir: Path,
    progress: Dict[str, Any],
    progress_path: Path,
    patterns: int = 3,
    max_retries: int = 3,
    timeout_sec: int = 120,
    base_url: str = SPEECH_BASE_URL,
    prev_wav_path: Optional[Path] = None,
    prev_plain_text: Optional[str] = None,
    speed_override: Optional[float] = None,
    raise_on_fail: bool = True,
) -> List[Dict[str, Any]]:
    cid = cut["cut_id"]
    cut_prog = progress["cuts"].setdefault(cid, {"takes": {}})
    takes_info: List[Dict[str, Any]] = []
    eff_speed = speed_override if speed_override is not None else float(cut.get("speed", 1.0))

    current_input_hash = compute_synth_hash(
        cut=cut,
        prev_wav_path=prev_wav_path,
        prev_tts_text=prev_plain_text,
        speed_override=speed_override,
    )

    for p_idx in range(patterns):
        p_key = str(p_idx)
        out_wav = takes_dir / f"{cid}_p{p_idx}.wav"

        existing = cut_prog["takes"].get(p_key)
        if (
            existing
            and existing.get("status") == "ok"
            and existing.get("input_hash") == current_input_hash
            and out_wav.exists()
            and out_wav.stat().st_size > 44
        ):
            print(f"  Skip {cid}_p{p_idx} (unchanged: {existing['duration_sec']}s)")
            takes_info.append(existing)
            continue

        last_error = ""
        success = False
        omit_inst = False
        sec_override: Optional[float] = None

        for attempt in range(1, max_retries + 1):
            seed = (p_idx + 1) * 1000 + (attempt - 1)
            payload = build_speech_payload(
                cut=cut,
                seed=seed,
                prev_wav_path=prev_wav_path,
                prev_plain_text=prev_plain_text,
                speed_override=speed_override,
                omit_instructions=omit_inst,
                seconds_override=sec_override,
            )

            try:
                resp = requests.post(f"{base_url}/v1/audio/speech", json=payload, timeout=timeout_sec)
                if 400 <= resp.status_code < 500:
                    if is_recoverable_400(resp.status_code, resp.text):
                        if not omit_inst:
                            omit_inst = True
                        else:
                            sec_override = max(1.2, cut["char_count"] * 0.22 / max(0.5, eff_speed))
                        raise RuntimeError(f"Duration予測範囲外のため条件を緩めてリトライします: {resp.text[:200]}")
                    raise SynthesisFailureError(
                        f"サーバーがリクエストを拒否しました (HTTP {resp.status_code})。"
                        f"話者名やパラメータを確認してください: {resp.text[:300]}"
                    )
                if resp.status_code != 200:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")

                wav_bytes = resp.content
                metrics = inspect_wav_bytes(wav_bytes)
                stop_reason = resp.headers.get("X-Speech-Stop", "complete")
                returned_seed = resp.headers.get("X-Speech-Seed", str(seed))

                anomaly = validate_generated_audio(metrics, cut["char_count"], stop_reason, speed=eff_speed)
                if anomaly:
                    raise ValueError(anomaly)

                out_wav.parent.mkdir(parents=True, exist_ok=True)
                out_wav.write_bytes(wav_bytes)

                take_record = {
                    "pattern_index": p_idx,
                    "wav_path": str(out_wav),
                    "seed": int(returned_seed) if str(returned_seed).isdigit() else seed,
                    "duration_sec": metrics.duration_sec,
                    "sample_rate": metrics.sample_rate,
                    "max_amplitude": metrics.max_amplitude,
                    "rms": metrics.rms,
                    "stop_reason": stop_reason,
                    "attempts": attempt,
                    "input_hash": current_input_hash,
                    "status": "ok",
                }
                cut_prog["takes"][p_key] = take_record
                save_progress(progress_path, progress)
                takes_info.append(take_record)
                print(
                    f"  OK {cid}_p{p_idx}: {metrics.duration_sec:.2f}s "
                    f"(seed={take_record['seed']}, stop={stop_reason}, attempt={attempt})"
                )
                success = True
                break

            except SynthesisFailureError:
                raise
            except Exception as exc:
                last_error = str(exc)
                print(f"  [retry {attempt}/{max_retries}] {cid}_p{p_idx} failed: {last_error}")
                time.sleep(min(1.5 * attempt, 4.0))

        if not success:
            cut_prog["takes"][p_key] = {"status": "failed", "error": last_error}
            save_progress(progress_path, progress)
            if raise_on_fail:
                raise SynthesisFailureError(
                    f"カット {cid} パターン {p_idx} が {max_retries} 回連続で失敗したため処理を停止します: {last_error}"
                )
            print(f"  [WARN] {cid}_p{p_idx} skipped after {max_retries} failures.")

    return takes_info


def synthesize_all_cuts(
    tagged_cuts_path: Path,
    job_dir: Path,
    patterns: int = 3,
    max_retries: int = 3,
    base_url: str = SPEECH_BASE_URL,
    speed_override: Optional[float] = None,
) -> Dict[str, Any]:
    cuts = json.loads(tagged_cuts_path.read_text(encoding="utf-8"))
    takes_dir = job_dir / "takes"
    progress_path = job_dir / "progress.json"
    progress = load_progress(progress_path)

    prev_wav: Optional[Path] = None
    prev_text: Optional[str] = None
    prev_speaker: Optional[str] = None

    for cut in cuts:
        if cut.get("tag_status") == "failed" or not cut.get("tagged_text"):
            prev_wav = None
            continue
        cid = cut["cut_id"]
        cur_speaker = cut.get("speaker") or "none"
        print(f"Synthesizing cut {cid} (speaker={cur_speaker}, continue={cut.get('continue_prev')})...")

        use_prev_wav = prev_wav if (cut.get("continue_prev") and prev_speaker == cur_speaker) else None
        use_prev_text = prev_text if use_prev_wav else None

        takes = synthesize_cut_patterns(
            cut=cut,
            takes_dir=takes_dir,
            progress=progress,
            progress_path=progress_path,
            patterns=patterns,
            max_retries=max_retries,
            base_url=base_url,
            prev_wav_path=use_prev_wav,
            prev_plain_text=use_prev_text,
            speed_override=speed_override,
        )

        prev_wav = Path(takes[0]["wav_path"]) if takes else None
        prev_text = cut.get("tagged_text") or cut.get("tts_text") or cut["plain_text"]
        prev_speaker = cur_speaker

    return progress


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Synthesize tagged cuts via speech.cpp HTTP API.")
    parser.add_argument("-i", "--input", type=Path, required=True)
    parser.add_argument("-j", "--job-dir", type=Path, required=True)
    parser.add_argument("--patterns", type=int, default=3)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--speed", type=float, default=None)
    args = parser.parse_args()

    synthesize_all_cuts(args.input, args.job_dir, patterns=args.patterns, max_retries=args.retries, speed_override=args.speed)
    print(f"OK: synthesis completed in {args.job_dir}")