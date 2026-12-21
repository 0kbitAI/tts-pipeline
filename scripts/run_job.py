from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from scripts.config import LLM_BASE_URL, OUTPUTS_DIR, SPEECH_BASE_URL
from scripts.evaluator import evaluate_cut_takes, write_evaluation_reports
from scripts.preprocess import preprocess_script, read_text_auto, save_cuts_json
from scripts.synthesizer import SynthesisFailureError, load_progress, save_progress, synthesize_cut_patterns
from scripts.tagger import tag_all_cuts


def wait_for_servers(timeout_sec: int = 180, require_llm: bool = True) -> None:
    deadline = time.time() + timeout_sec
    while True:
        try:
            r_speech = requests.get(f"{SPEECH_BASE_URL}/health", timeout=5)
            speech_ok = (r_speech.status_code == 200)
            llm_ok = True
            if require_llm:
                r_llm = requests.get(f"{LLM_BASE_URL}/models", timeout=5)
                llm_ok = (r_llm.status_code == 200)
            if speech_ok and llm_ok:
                return
        except Exception:
            pass
        if time.time() > deadline:
            raise TimeoutError("LM Studio または speech.cpp サーバーが応答しませんでした。")
        print("Waiting for servers...")
        time.sleep(5)


def run_synthesis_and_eval_loop(
    tagged_cuts: List[Dict[str, Any]],
    job_dir: Path,
    patterns: int = 3,
    max_retries: int = 3,
    target_cut_ids: Optional[set[str]] = None,
) -> Dict[str, Any]:
    progress_path = job_dir / "progress.json"
    takes_dir = job_dir / "takes"
    selected_dir = job_dir / "selected"
    progress = load_progress(progress_path)

    prev_best_wav: Optional[Path] = None
    prev_orig_text: Optional[str] = None
    prev_speaker: Optional[str] = None
    consecutive_cut_failures = 0

    for cut in tagged_cuts:
        cid = cut["cut_id"]
        if cut.get("tag_status") == "failed" or not cut.get("tagged_text"):
            print(f"--- Cut {cid}/{len(tagged_cuts):04d} SKIPPED (tagging failed; rerun later to retry) ---")
            progress["cuts"].setdefault(cid, {"takes": {}})["skipped_reason"] = "tagging_failed"
            save_progress(progress_path, progress)
            prev_best_wav = None
            continue

        cur_speaker = cut.get("speaker") or "none"

        # target_cut_ids が指定された場合、対象外は既存選択音声を継続チェーン用に保持してスキップ
        if target_cut_ids is not None and cid not in target_cut_ids:
            existing_ev = progress["cuts"].get(cid, {}).get("evaluation")
            if existing_ev and existing_ev.get("selected_wav") and Path(existing_ev["selected_wav"]).exists():
                prev_best_wav = Path(existing_ev["selected_wav"])
                prev_orig_text = cut.get("tagged_text") or cut.get("tts_text") or cut["plain_text"]
                prev_speaker = cur_speaker
            else:
                prev_best_wav = None
            continue

        print(f"--- Cut {cid}/{len(tagged_cuts):04d} (speaker={cur_speaker}, continue={cut.get('continue_prev')}) ---")

        use_prev_wav = prev_best_wav if (cut.get("continue_prev") and prev_speaker == cur_speaker) else None
        use_prev_text = prev_orig_text if use_prev_wav else None

        try:
            takes = synthesize_cut_patterns(
                cut=cut,
                takes_dir=takes_dir,
                progress=progress,
                progress_path=progress_path,
                patterns=patterns,
                max_retries=max_retries,
                prev_wav_path=use_prev_wav,
                prev_plain_text=use_prev_text,
                raise_on_fail=False,
            )
        except SynthesisFailureError:
            raise

        if not takes:
            print(f"  [WARN] Cut {cid} produced no valid takes (skipped; rerun later to retry).")
            progress["cuts"].setdefault(cid, {"takes": {}})["skipped_reason"] = "synthesis_failed"
            save_progress(progress_path, progress)
            prev_best_wav = None
            consecutive_cut_failures += 1
            if consecutive_cut_failures >= 3:
                raise RuntimeError("3カット連続で音声生成に失敗したため、安全のため処理を停止します。")
            continue

        consecutive_cut_failures = 0
        progress["cuts"].get(cid, {}).pop("skipped_reason", None)
        eval_summary = evaluate_cut_takes(
            cut=cut,
            takes=takes,
            selected_dir=selected_dir,
            progress=progress,
            progress_path=progress_path,
        )

        prev_best_wav = Path(eval_summary["selected_wav"])
        prev_orig_text = cut.get("tagged_text") or cut.get("tts_text") or cut["plain_text"]
        prev_speaker = cur_speaker

    write_evaluation_reports(tagged_cuts, progress, job_dir)
    total_cnt = len(tagged_cuts)
    skip_tag_cnt = sum(1 for c in tagged_cuts if c.get("tag_status") == "failed" or not c.get("tagged_text"))
    skip_synth_cnt = sum(
        1 for c in tagged_cuts
        if progress["cuts"].get(c["cut_id"], {}).get("skipped_reason") == "synthesis_failed"
    )
    eval_review_cnt = sum(
        1 for c in tagged_cuts
        if progress["cuts"].get(c["cut_id"], {}).get("evaluation", {}).get("needs_review")
    )
    ok_cnt = total_cnt - skip_tag_cnt - skip_synth_cnt - eval_review_cnt
    print(
        f"DONE: {job_dir} "
        f"(ok: {ok_cnt}/{total_cnt}, needs_review: {eval_review_cnt}, "
        f"skipped_tag: {skip_tag_cnt}, skipped_synth: {skip_synth_cnt})"
    )
    return progress


def resynthesize_job(
    job_dir: Path,
    patterns: int = 3,
    max_retries: int = 3,
    target_cut_ids: Optional[set[str]] = None,
) -> Path:
    """既存の tagged_cuts.json を元に、変更ハッシュ差分のあるカット（または指定カット）のみ再生成・再採点する。"""
    tagged_path = job_dir / "tagged_cuts.json"
    if not tagged_path.exists():
        raise FileNotFoundError(f"tagged_cuts.json が見つかりません: {tagged_path}")
    wait_for_servers(require_llm=False)
    tagged_cuts = json.loads(tagged_path.read_text(encoding="utf-8"))
    run_synthesis_and_eval_loop(
        tagged_cuts=tagged_cuts,
        job_dir=job_dir,
        patterns=patterns,
        max_retries=max_retries,
        target_cut_ids=target_cut_ids,
    )
    return job_dir


def run_pipeline(
    input_file: Path,
    job_name: Optional[str] = None,
    patterns: int = 3,
    max_retries: int = 3,
    default_speaker: str = "none",
    speed: float = 1.0,
    force: bool = False,
    from_tagged: bool = False,
) -> Path:
    name = job_name or input_file.stem
    job_dir = OUTPUTS_DIR / name

    if from_tagged:
        return resynthesize_job(job_dir=job_dir, patterns=patterns, max_retries=max_retries)

    if not input_file.exists():
        raise FileNotFoundError(f"入力原稿が見つかりません: {input_file}")

    wait_for_servers(require_llm=True)

    if force and job_dir.exists():
        print(f"[force] Resetting progress and outputs in: {job_dir}")
        for fname in ("cuts.json", "scene_plan.json", "tagged_cuts.json", "progress.json", "review_needed.json", "report.md"):
            fp = job_dir / fname
            if fp.exists():
                fp.unlink()
        for sub in ("takes", "selected"):
            sub_dir = job_dir / sub
            if sub_dir.exists():
                for wf in sub_dir.glob("*.wav"):
                    try:
                        wf.unlink()
                    except PermissionError:
                        pass

    job_dir.mkdir(parents=True, exist_ok=True)
    cuts_path = job_dir / "cuts.json"
    tagged_path = job_dir / "tagged_cuts.json"

    print(f"[1/3] Preprocessing {input_file.name} -> {cuts_path}")
    raw_text = read_text_auto(input_file)
    cuts = preprocess_script(raw_text, default_speaker=default_speaker, default_speed=speed)
    save_cuts_json(cuts, cuts_path)

    print(f"[2/3] Tagging {len(cuts)} cuts...")
    tagged_cuts = tag_all_cuts(cuts_path, tagged_path, max_retries=max_retries, resume=(not force), stop_on_fail=False)

    print(f"[3/3] Synthesizing & Evaluating {len(tagged_cuts)} cuts (patterns={patterns})...")
    run_synthesis_and_eval_loop(tagged_cuts=tagged_cuts, job_dir=job_dir, patterns=patterns, max_retries=max_retries)
    return job_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full TTS tagging, synthesis, and ASR evaluation pipeline.")
    parser.add_argument("input_file", type=Path, help="Input script file in inputs/ (or job folder name with --from-tagged)")
    parser.add_argument("--job-name", default=None)
    parser.add_argument("--patterns", type=int, default=3)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--default-speaker", default="none")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--from-tagged", action="store_true", help="Skip preprocess/tagging and resynthesize diffs from tagged_cuts.json")
    args = parser.parse_args()

    try:
        run_pipeline(
            input_file=args.input_file,
            job_name=args.job_name,
            patterns=args.patterns,
            max_retries=args.retries,
            default_speaker=args.default_speaker,
            speed=args.speed,
            force=args.force,
            from_tagged=args.from_tagged,
        )
    except Exception as exc:
        print(f"FATAL: {exc}", file=sys.stderr)
        sys.exit(1)