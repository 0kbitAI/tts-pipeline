import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import requests

from scripts.cut_editor_server import CutEditorHandler
from tests.test_synthesizer import make_test_wav_bytes


def test_cut_editor_api_save_validation_and_take_select(tmp_path: Path):
    outputs = tmp_path / "outputs"
    job_dir = outputs / "demo_job"
    takes_dir = job_dir / "takes"
    sel_dir = job_dir / "selected"
    takes_dir.mkdir(parents=True)
    sel_dir.mkdir(parents=True)

    w0 = takes_dir / "0001_p0.wav"
    w1 = takes_dir / "0001_p1.wav"
    w0.write_bytes(make_test_wav_bytes(1.5, amplitude=4000))
    w1.write_bytes(make_test_wav_bytes(1.6, amplitude=4200))
    sel_w = sel_dir / "0001_p0.wav"
    sel_w.write_bytes(w0.read_bytes())

    tagged_cuts = [
        {
            "cut_id": "0001",
            "plain_text": "伊織のzip。",
            "tts_text": "井織の実符。",
            "asr_expected_text": "いおりのジップ。",
            "char_count": 6,
            "estimated_seconds": 1.5,
            "tagged_text": "[calm]井織の実符。",
            "style_caption": "落ち着いて",
            "speaker": "ref01",
            "continue_prev": False,
            "speed": 0.92,
            "tag_status": "ok",
        }
    ]
    (job_dir / "tagged_cuts.json").write_text(json.dumps(tagged_cuts, ensure_ascii=False), encoding="utf-8")

    progress = {
        "cuts": {
            "0001": {
                "takes": {
                    "0": {"pattern_index": 0, "wav_path": str(w0), "duration_sec": 1.5, "status": "ok"},
                    "1": {"pattern_index": 1, "wav_path": str(w1), "duration_sec": 1.6, "status": "ok"},
                },
                "evaluation": {
                    "cut_id": "0001",
                    "best_pattern": 0,
                    "best_score": 90.0,
                    "best_cer": 0.1,
                    "passed": True,
                    "needs_review": False,
                    "selected_wav": str(sel_w),
                    "candidates": [
                        {"pattern_index": 0, "score": 90.0, "cer": 0.1, "asr_text": "いおりのジップ", "duration_sec": 1.5, "issues": []},
                        {"pattern_index": 1, "score": 88.0, "cer": 0.12, "asr_text": "いおりのジップ", "duration_sec": 1.6, "issues": []},
                    ],
                },
            }
        }
    }
    (job_dir / "progress.json").write_text(json.dumps(progress, ensure_ascii=False), encoding="utf-8")

    with patch("scripts.cut_editor_server.OUTPUTS_DIR", outputs):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), CutEditorHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        base = f"http://127.0.0.1:{port}"
        try:
            # 1. ジョブ一覧とロード
            jobs = requests.get(f"{base}/api/jobs").json()["jobs"]
            assert jobs == ["demo_job"]
            job_data = requests.get(f"{base}/api/job?name=demo_job").json()
            assert len(job_data["cuts"]) == 1

            # 2. 不正タグ(文字削除)での保存は 400 でブロックされること
            bad_save = requests.post(
                f"{base}/api/cut/save?job=demo_job",
                json={
                    "cut_id": "0001",
                    "tts_text": "井織の実符。",
                    "asr_expected_text": "いおりのジップ。",
                    "tagged_text": "[calm]井織の。",  # 文字欠落
                    "style_caption": "落ち着いて",
                    "speaker": "ref01",
                    "speed": 0.92,
                    "continue_prev": False,
                },
            )
            assert bad_save.status_code == 400

            # 3. 正常なタグ修正の保存 → manual_edited=True が付くこと
            ok_save = requests.post(
                f"{base}/api/cut/save?job=demo_job",
                json={
                    "cut_id": "0001",
                    "tts_text": "井織の実符。",
                    "asr_expected_text": "いおりのジップ。",
                    "tagged_text": "<soft>[gentle, breathy]井織の実符。</soft>",
                    "style_caption": "優しく",
                    "speaker": "ref01",
                    "speed": 0.92,
                    "continue_prev": False,
                },
            )
            assert ok_save.status_code == 200
            saved = json.loads((job_dir / "tagged_cuts.json").read_text(encoding="utf-8"))
            assert saved[0]["manual_edited"] is True
            assert saved[0]["tagged_text"] == "<soft>[gentle, breathy]井織の実符。</soft>"

            # 4. テイク手動切替 (p0 -> p1)
            sel_res = requests.post(
                f"{base}/api/cut/select_take?job=demo_job",
                json={"cut_id": "0001", "pattern_index": 1},
            )
            assert sel_res.status_code == 200
            assert (sel_dir / "0001_p1.wav").exists()
            assert not (sel_dir / "0001_p0.wav").exists()

            # 5. パストラバーサル防止
            trav = requests.get(f"{base}/api/job?name=../secrets")
            assert trav.status_code == 400
        finally:
            srv.shutdown()
            srv.server_close()

def test_lexicon_api_returns_japanese_labels():
    from scripts.cut_editor_server import parse_tier1_lexicon_for_ui
    lex = parse_tier1_lexicon_for_ui()
    assert len(lex["atoms"]) > 100
    breathy = next((a for a in lex["atoms"] if a["id"] == "breathy"), None)
    assert breathy is not None and "息" in breathy["ja"]
    assert any(s["id"] == "whisper" and "ささやき" in s["ja"] for s in lex["scoped"])