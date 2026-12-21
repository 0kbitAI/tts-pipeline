from __future__ import annotations

import argparse
import json
import re
import mimetypes
import socket
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, unquote, urlparse

from scripts.config import INPUTS_DIR, OUTPUTS_DIR
from scripts.evaluator import write_evaluation_reports
from scripts.pronunciation import load_pronunciation_dict, save_pronunciation_dict
from scripts.run_job import resynthesize_job
from scripts.synthesizer import load_progress, save_progress
from scripts.tag_validator import validate_irodori_tagging

LEXICON_PATH = Path(__file__).resolve().parent.parent / "docs" / "tier1_lexicon.txt"
JA_MAP_PATH = Path(__file__).resolve().parent.parent / "docs" / "tier1_ja_map.json"


def load_ja_map() -> Dict[str, str]:
    if JA_MAP_PATH.exists():
        return json.loads(JA_MAP_PATH.read_text(encoding="utf-8"))
    return {}


def translate_tag_to_ja(tag_str: str, ja_map: Dict[str, str]) -> str:
    clean = tag_str.strip().strip("[]").lower()
    if clean in ja_map:
        return ja_map[clean]
    words = [w for w in re.split(r"[\s,]+", clean) if w and w not in {"and", "of", "the", "a", "with", "in", "to", "tone"}]
    parts = [ja_map[w] for w in words if w in ja_map]
    # 重複を除去しつつ順番維持
    seen = []
    for p in parts:
        if p not in seen:
            seen.append(p)
    return "・".join(seen[:4])


def parse_tier1_lexicon_for_ui() -> Dict[str, Any]:
    ja_map = load_ja_map()
    scoped_list = [
        {"id": "soft", "ja": "柔らかい小声"},
        {"id": "whisper", "ja": "ささやき"},
        {"id": "slow", "ja": "ゆっくり"},
        {"id": "fast", "ja": "早口"},
        {"id": "forceful", "ja": "力強く・叫び"},
        {"id": "emphasis", "ja": "単語強調"},
        {"id": "stress", "ja": "強いアクセント"},
    ]
    if not LEXICON_PATH.exists():
        return {"atoms": [], "events": [], "scoped": scoped_list}

    txt = LEXICON_PATH.read_text(encoding="utf-8")
    atoms: List[Dict[str, str]] = []
    events: List[Dict[str, str]] = []
    mode = ""
    for line in txt.splitlines():
        s = line.strip()
        if s.startswith("■ 1."):
            mode = "atoms"
            continue
        elif s.startswith("■ 2."):
            mode = "singles"
            continue
        elif s.startswith("■ 3."):
            mode = "events"
            continue
        elif s.startswith("■ 4."):
            mode = "scoped"
            continue
        if not s or s.startswith("【") or s.startswith("※"):
            continue
        if mode == "atoms":
            for x in s.split(","):
                w = x.strip()
                if w:
                    atoms.append({"id": w, "ja": translate_tag_to_ja(w, ja_map)})
        elif mode == "events":
            for x in s.split(","):
                ev = x.strip()
                if ev:
                    events.append({"id": ev, "ja": translate_tag_to_ja(ev, ja_map)})
    return {"atoms": atoms, "events": events, "scoped": scoped_list}


def list_jobs() -> List[str]:
    if not OUTPUTS_DIR.exists():
        return []
    jobs = []
    for p in sorted(OUTPUTS_DIR.iterdir()):
        if p.is_dir() and (p / "tagged_cuts.json").exists():
            jobs.append(p.name)
    return jobs


def safe_job_dir(job_name: str) -> Path:
    if not job_name or "/" in job_name or "\\" in job_name or ".." in job_name:
        raise ValueError("不正なジョブ名です。")
    job_dir = (OUTPUTS_DIR / job_name).resolve()
    if job_dir.parent != OUTPUTS_DIR.resolve() or not job_dir.exists():
        raise FileNotFoundError(f"ジョブが見つかりません: {job_name}")
    return job_dir


def load_job_payload(job_name: str) -> Dict[str, Any]:
    job_dir = safe_job_dir(job_name)
    tagged_path = job_dir / "tagged_cuts.json"
    tagged_cuts = json.loads(tagged_path.read_text(encoding="utf-8"))
    progress = load_progress(job_dir / "progress.json")
    scene_plan = {}
    sp_path = job_dir / "scene_plan.json"
    if sp_path.exists():
        scene_plan = json.loads(sp_path.read_text(encoding="utf-8"))

    enriched = []
    for cut in tagged_cuts:
        cid = cut["cut_id"]
        c_prog = progress.get("cuts", {}).get(cid, {})
        takes_map = c_prog.get("takes", {})
        takes_list = []
        for k in sorted(takes_map.keys()):
            t = dict(takes_map[k])
            wp = t.get("wav_path")
            if wp and Path(wp).exists():
                t["audio_url"] = f"/audio/{job_name}/takes/{Path(wp).name}?v={int(Path(wp).stat().st_mtime)}"
            takes_list.append(t)

        ev = c_prog.get("evaluation") or {}
        sel_url = ""
        if ev.get("selected_wav") and Path(ev["selected_wav"]).exists():
            sp = Path(ev["selected_wav"])
            sel_url = f"/audio/{job_name}/selected/{sp.name}?v={int(sp.stat().st_mtime)}"

        enriched.append(
            {
                "cut": cut,
                "takes": takes_list,
                "evaluation": ev,
                "selected_url": sel_url,
                "skipped_reason": c_prog.get("skipped_reason", ""),
            }
        )

    return {
        "job_name": job_name,
        "overall_summary": scene_plan.get("overall_summary", ""),
        "cuts": enriched,
        "pronunciation_dict": load_pronunciation_dict(),
    }


def save_cut_edit(job_name: str, body: Dict[str, Any]) -> Dict[str, Any]:
    job_dir = safe_job_dir(job_name)
    tagged_path = job_dir / "tagged_cuts.json"
    cuts = json.loads(tagged_path.read_text(encoding="utf-8"))

    cid = str(body.get("cut_id", "")).strip()
    target_idx = next((i for i, c in enumerate(cuts) if c["cut_id"] == cid), None)
    if target_idx is None:
        raise KeyError(f"cut_id '{cid}' が見つかりません。")

    cut = dict(cuts[target_idx])
    plain_text = cut["plain_text"]
    tts_text = str(body.get("tts_text", "")).strip() or plain_text
    asr_expected_text = str(body.get("asr_expected_text", "")).strip() or plain_text
    tagged_text = str(body.get("tagged_text", ""))
    style_caption = str(body.get("style_caption", "")).strip()
    speaker = str(body.get("speaker", cut.get("speaker", "none"))).strip() or "none"
    continue_prev = bool(body.get("continue_prev", cut.get("continue_prev", False)))
    try:
        speed = float(body.get("speed", cut.get("speed", 1.0)))
    except (TypeError, ValueError):
        raise ValueError("speed は数値で指定してください。")
    if not (0.25 <= speed <= 4.0):
        raise ValueError("speed は 0.25〜4.0 の範囲で指定してください。")

    # 決定論的タグ検証: タグを剥がした文字が tts_text と1文字もズレないことを保証
    val = validate_irodori_tagging(tagged_text, tts_text)
    if not val.valid:
        raise ValueError("タグ検証エラー:\n" + "\n".join(val.errors))

    cut["tts_text"] = tts_text
    cut["asr_expected_text"] = asr_expected_text
    cut["char_count"] = len(tts_text)
    cut["tagged_text"] = tagged_text
    cut["style_caption"] = style_caption
    cut["speaker"] = speaker
    cut["continue_prev"] = continue_prev
    cut["speed"] = speed
    cut["tag_status"] = "ok"
    cut["tag_errors"] = []
    cut["manual_edited"] = True

    cuts[target_idx] = cut
    tagged_path.write_text(json.dumps(cuts, ensure_ascii=False, indent=2), encoding="utf-8")
    return cut


def select_take_manually(job_name: str, cut_id: str, pattern_index: int) -> Dict[str, Any]:
    import shutil

    job_dir = safe_job_dir(job_name)
    tagged_cuts = json.loads((job_dir / "tagged_cuts.json").read_text(encoding="utf-8"))
    cut_obj = next((c for c in tagged_cuts if c["cut_id"] == cut_id), None)
    if not cut_obj:
        raise KeyError(f"cut_id '{cut_id}' が見つかりません。")

    progress_path = job_dir / "progress.json"
    progress = load_progress(progress_path)
    cut_prog = progress.get("cuts", {}).get(cut_id)
    if not cut_prog:
        raise KeyError(f"progress に cut '{cut_id}' がありません。")

    take = cut_prog.get("takes", {}).get(str(pattern_index))
    if not take or take.get("status") != "ok" or not Path(take["wav_path"]).exists():
        raise FileNotFoundError(f"テイク p{pattern_index} が見つかりません。")

    selected_dir = job_dir / "selected"
    selected_dir.mkdir(parents=True, exist_ok=True)
    for old_f in selected_dir.glob(f"{cut_id}_p*.wav"):
        old_f.unlink()

    src_wav = Path(take["wav_path"])
    dst_wav = selected_dir / src_wav.name
    shutil.copy2(src_wav, dst_wav)

    ev = cut_prog.setdefault("evaluation", {"cut_id": cut_id, "candidates": []})
    ev["best_pattern"] = pattern_index
    ev["selected_wav"] = str(dst_wav)
    ev["manual_selected"] = True
    ev["needs_review"] = False
    ev["passed"] = True
    cand = next((c for c in ev.get("candidates", []) if c["pattern_index"] == pattern_index), None)
    if cand:
        ev["best_score"] = cand.get("score", ev.get("best_score", 100.0))
        ev["best_cer"] = cand.get("cer", ev.get("best_cer", 0.0))

    save_progress(progress_path, progress)
    write_evaluation_reports(tagged_cuts, progress, job_dir)
    return ev


class TaskManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.running = False
        self.job_name = ""
        self.message = "待機中"
        self.last_error = ""
        self.updated_at = 0.0

    def start_resynthesis(self, job_name: str, target_cut_id: Optional[str] = None) -> bool:
        with self._lock:
            if self.running:
                return False
            self.running = True
            self.job_name = job_name
            self.last_error = ""
            self.message = f"{job_name}: 再生成を実行中..."
            self.updated_at = time.time()

        def _worker() -> None:
            try:
                job_dir = safe_job_dir(job_name)
                # target_cut_id を起点に継続チェーンも含めて再判定するため、対象カット以降はハッシュ任せで全走査(target_cut_ids=None)する方が継続整合が完全
                resynthesize_job(job_dir=job_dir, patterns=3, max_retries=3, target_cut_ids=None)
                with self._lock:
                    self.message = f"{job_name}: 差分再生成が完了しました！"
                    self.running = False
                    self.updated_at = time.time()
            except Exception as exc:
                with self._lock:
                    self.last_error = str(exc)
                    self.message = f"エラー停止: {exc}"
                    self.running = False
                    self.updated_at = time.time()

        threading.Thread(target=_worker, daemon=True).start()
        return True

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "running": self.running,
                "job_name": self.job_name,
                "message": self.message,
                "last_error": self.last_error,
                "updated_at": self.updated_at,
            }


TASKS = TaskManager()

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Irodori-TTS カット編集エディタ</title>
<style>
  :root { --bg: #0f172a; --card: #1e293b; --border: #334155; --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8; --ok: #22c55e; --warn: #f59e0b; --err: #ef4444; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); padding-bottom: 80px; }
  header { position: sticky; top: 0; z-index: 20; background: #0b1120; border-bottom: 1px solid var(--border); padding: 10px 14px; }
  .row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  select, input[type="text"], input[type="number"], textarea {
    background: #0f172a; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 8px; font-size: 14px;
  }
  textarea { width: 100%; min-height: 76px; line-height: 1.5; font-family: inherit; }
  button {
    background: #334155; color: var(--text); border: 1px solid #475569; border-radius: 6px;
    padding: 7px 11px; font-size: 13px; cursor: pointer; touch-action: manipulation;
  }
  button:active { opacity: 0.75; }
  button.primary { background: #0284c7; border-color: #38bdf8; font-weight: 600; }
  button.success { background: #15803d; border-color: #22c55e; font-weight: 600; }
  button.warn { background: #b45309; border-color: #f59e0b; }
  button.small { padding: 4px 8px; font-size: 12px; }
  .container { max-width: 960px; margin: 12px auto; padding: 0 10px; }
  .summary-box { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; margin-bottom: 12px; font-size: 13px; color: var(--muted); }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px; margin-bottom: 14px; }
  .card.needs-review { border-left: 4px solid var(--warn); }
  .card.failed { border-left: 4px solid var(--err); }
  .card-head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }
  .badge { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; }
  .badge.ok { background: #14532d; color: #86efac; }
  .badge.warn { background: #78350f; color: #fde68a; }
  .badge.err { background: #7f1d1d; color: #fecaca; }
  .badge.edited { background: #1e3a8a; color: #93c5fd; }
  .label { font-size: 12px; color: var(--muted); margin: 8px 0 4px; display: block; }
  .plain-box { background: #0b1120; padding: 8px 10px; border-radius: 6px; font-size: 14px; border: 1px solid #1e293b; }
  .toolbar { display: flex; flex-wrap: wrap; gap: 5px; margin: 6px 0; }
  .audio-row { display: flex; flex-direction: column; gap: 6px; margin: 8px 0; background: #0b1120; padding: 8px; border-radius: 6px; }
  .take-item { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  audio { height: 34px; max-width: 100%; flex: 1; min-width: 200px; }
  .status-bar { font-size: 12px; color: var(--accent); margin-top: 6px; }
  .validation-msg { font-size: 12px; margin-top: 4px; white-space: pre-wrap; }
  .validation-msg.ok { color: var(--ok); }
  .validation-msg.err { color: var(--err); }
  details { margin-top: 8px; background: #0b1120; padding: 8px; border-radius: 6px; border: 1px solid var(--border); }
  summary { cursor: pointer; font-size: 13px; color: var(--accent); }
  .lex-grid { display: flex; flex-wrap: wrap; gap: 5px; max-height: 180px; overflow-y: auto; margin-top: 8px; }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  @media (max-width: 640px) { .grid-2 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header>
  <div class="row">
    <strong>Irodori カット編集</strong>
    <select id="jobSelect" style="flex:1; min-width: 160px;"></select>
    <label style="font-size:12px;"><input type="checkbox" id="filterReview"> 要確認のみ</label>
    <button class="primary" id="regenAllBtn" onclick="triggerResynth()">差分を再生成</button>
  </div>
  <div id="taskStatus" class="status-bar">待機中</div>
</header>

<div class="container">
  <div id="summaryBox" class="summary-box" style="display:none;"></div>

  <details id="dictDetails">
    <summary>発音・当て字辞書 (pronunciation_dict.json) を開く / 単語追加</summary>
    <div style="margin-top:8px;">
      <div class="row">
        <input type="text" id="dictWord" placeholder="元の表記 (例: zip / 伊織)" style="flex:1;">
        <input type="text" id="dictTts" placeholder="TTS当て字 (例: 実符 / 井織)" style="flex:1;">
        <input type="text" id="dictAsr" placeholder="ASR正解読み (例: ジップ / いおり)" style="flex:1;">
        <button class="primary" onclick="addDictEntry()">辞書追加</button>
      </div>
      <div id="dictList" style="margin-top:8px; font-size:12px; color:var(--muted);"></div>
    </div>
  </details>

  <details id="lexDetails" style="margin-bottom:12px;">
    <summary>Tier 1 タグ・音表現ピッカー（クリックで直前に触った入力欄へ挿入）</summary>
    <div style="margin-top:8px;">
      <input type="text" id="lexSearch" placeholder="英語または日本語で検索 (例: 息 / 震え / 涙 / 怒り / breathy / giggle)" style="width:100%;" oninput="renderLexicon()">
      <div class="label">Sound / Event タグ（[...] そのまま挿入）</div>
      <div id="lexEvents" class="lex-grid"></div>
      <div class="label">Tier 1 基礎語彙（[...] 内または新規 [...] として挿入）</div>
      <div id="lexAtoms" class="lex-grid"></div>
    </div>
  </details>

  <div id="cutsContainer"></div>
</div>

<script>
let currentJob = null;
let lexicon = { atoms: [], events: [], scoped: [] };
let activeTextareaId = null;

async function api(url, method="GET", body=null) {
  const opts = { method, headers: {} };
  if (body !== null) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const r = await fetch(url, opts);
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || ("HTTP " + r.status));
  return data;
}

async function init() {
  const [jobsRes, lexRes] = await Promise.all([api("/api/jobs"), api("/api/lexicon")]);
  lexicon = lexRes;
  renderLexicon();

  const sel = document.getElementById("jobSelect");
  sel.innerHTML = "";
  for (const j of jobsRes.jobs) {
    const opt = document.createElement("option");
    opt.value = j;
    opt.textContent = j;
    sel.appendChild(opt);
  }
  sel.onchange = () => loadJob(sel.value);
  document.getElementById("filterReview").onchange = () => { if (currentJob) renderCuts(); };

  if (jobsRes.jobs.length > 0) {
    await loadJob(jobsRes.jobs[0]);
  } else {
    document.getElementById("cutsContainer").innerHTML = "<p>outputs/ 内にジョブが見つかりません。</p>";
  }
  pollStatus();
}

async function loadJob(jobName) {
  currentJob = await api("/api/job?name=" + encodeURIComponent(jobName));
  const sb = document.getElementById("summaryBox");
  if (currentJob.overall_summary) {
    sb.style.display = "block";
    sb.textContent = "全体要約: " + currentJob.overall_summary;
  } else {
    sb.style.display = "none";
  }
  renderDict();
  renderCuts();
}

function renderDict() {
  const el = document.getElementById("dictList");
  const d = currentJob.pronunciation_dict || [];
  if (!d.length) { el.textContent = "登録なし"; return; }
  el.innerHTML = d.map((item, idx) =>
    `<span class="badge edited" style="margin:2px;">${esc(item.word)} → TTS:${esc(item.tts)} / ASR:${esc(item.asr)} ` +
    `<a href="#" style="color:#fecaca;text-decoration:none;" onclick="delDict(${idx});return false;">×</a></span>`
  ).join(" ");
}

async function addDictEntry() {
  const word = document.getElementById("dictWord").value.trim();
  const tts = document.getElementById("dictTts").value.trim();
  const asr = document.getElementById("dictAsr").value.trim();
  if (!word) return alert("元の表記を入力してください");
  const next = [...(currentJob.pronunciation_dict || []), { word, tts: tts || word, asr: asr || word }];
  await api("/api/dict", "POST", { entries: next });
  document.getElementById("dictWord").value = "";
  document.getElementById("dictTts").value = "";
  document.getElementById("dictAsr").value = "";
  currentJob.pronunciation_dict = next;
  renderDict();
}

async function delDict(idx) {
  const next = (currentJob.pronunciation_dict || []).filter((_, i) => i !== idx);
  await api("/api/dict", "POST", { entries: next });
  currentJob.pronunciation_dict = next;
  renderDict();
}

function renderLexicon() {
  const q = (document.getElementById("lexSearch").value || "").toLowerCase();
  const evEl = document.getElementById("lexEvents");
  const atEl = document.getElementById("lexAtoms");
  const matchFn = item => !q || item.id.toLowerCase().includes(q) || (item.ja && item.ja.toLowerCase().includes(q));
  const evFiltered = lexicon.events.filter(matchFn).slice(0, 80);
  const atFiltered = lexicon.atoms.filter(matchFn).slice(0, 120);

  evEl.innerHTML = evFiltered.map(item => {
    const jaHtml = item.ja ? `<span style="font-size:10px;color:#94a3b8;margin-left:4px;">(${esc(item.ja)})</span>` : "";
    return `<button class="small" onclick="insertAtCursor(${escAttr(JSON.stringify(item.id))})">${esc(item.id)}${jaHtml}</button>`;
  }).join("");
  atEl.innerHTML = atFiltered.map(item => {
    const jaHtml = item.ja ? `<span style="font-size:10px;color:#94a3b8;margin-left:4px;">(${esc(item.ja)})</span>` : "";
    return `<button class="small" onclick="insertAtom(${escAttr(JSON.stringify(item.id))})">${esc(item.id)}${jaHtml}</button>`;
  }).join("");
}

function insertAtCursor(str) {
  const ta = activeTextareaId ? document.getElementById(activeTextareaId) : null;
  if (!ta) return alert("先に編集したいタグ欄をタップしてください");
  const start = ta.selectionStart ?? ta.value.length;
  const end = ta.selectionEnd ?? start;
  ta.value = ta.value.slice(0, start) + str + ta.value.slice(end);
  ta.focus();
  ta.selectionStart = ta.selectionEnd = start + str.length;
  ta.dispatchEvent(new Event("input"));
}

function insertAtom(word) {
  const ta = activeTextareaId ? document.getElementById(activeTextareaId) : null;
  if (!ta) return alert("先に編集したいタグ欄をタップしてください");
  const pos = ta.selectionStart ?? ta.value.length;
  const before = ta.value.slice(0, pos);
  const after = ta.value.slice(pos);
  // 既に [...] の内側にカーソルがある場合はカンマ結合、そうでなければ [word] として挿入
  const openIdx = before.lastIndexOf("[");
  const closeIdx = before.lastIndexOf("]");
  let ins = `[${word}]`;
  if (openIdx > closeIdx) {
    const inside = before.slice(openIdx + 1).trim();
    ins = inside ? `, ${word}` : word;
  }
  insertAtCursor(ins);
}

function wrapScoped(tag) {
  const ta = activeTextareaId ? document.getElementById(activeTextareaId) : null;
  if (!ta) return alert("先に編集したいタグ欄をタップしてください");
  const start = ta.selectionStart ?? 0;
  const end = ta.selectionEnd ?? start;
  const sel = ta.value.slice(start, end);
  const wrapped = `<${tag}>${sel}</${tag}>`;
  ta.value = ta.value.slice(0, start) + wrapped + ta.value.slice(end);
  ta.focus();
  const cursor = sel ? start + wrapped.length : start + tag.length + 2;
  ta.selectionStart = ta.selectionEnd = cursor;
  ta.dispatchEvent(new Event("input"));
}

function stripTagsClient(s) {
  return s.replace(/\[[^\]]*\]/g, "").replace(/<\/?(soft|whisper|slow|fast|forceful|emphasis|stress)>/g, "");
}

function checkTagMatch(cid) {
  const ta = document.getElementById("tagged_" + cid);
  const ttsEl = document.getElementById("tts_" + cid);
  const msgEl = document.getElementById("vmsg_" + cid);
  if (!ta || !ttsEl || !msgEl) return;
  const stripped = stripTagsClient(ta.value);
  if (stripped === ttsEl.value) {
    msgEl.className = "validation-msg ok";
    msgEl.textContent = "OK: タグ除去後の文字列が tts_text と完全一致しています。";
  } else {
    msgEl.className = "validation-msg err";
    msgEl.textContent = "注意: タグ以外の文字が tts_text と一致していません（このままでは保存できません）。";
  }
}

function renderCuts() {
  const onlyReview = document.getElementById("filterReview").checked;
  const container = document.getElementById("cutsContainer");
  container.innerHTML = "";

  for (const item of currentJob.cuts) {
    const c = item.cut;
    const ev = item.evaluation || {};
    const isProblem = ev.needs_review || item.skipped_reason || c.tag_status === "failed";
    if (onlyReview && !isProblem) continue;

    const card = document.createElement("div");
    card.className = "card" + (c.tag_status === "failed" || item.skipped_reason ? " failed" : (ev.needs_review ? " needs-review" : ""));
    const cid = c.cut_id;

    let badge = `<span class="badge ok">OK (${ev.best_score ?? "-"})</span>`;
    if (c.tag_status === "failed") badge = `<span class="badge err">タグ失敗</span>`;
    else if (item.skipped_reason) badge = `<span class="badge err">スキップ: ${esc(item.skipped_reason)}</span>`;
    else if (ev.needs_review) badge = `<span class="badge warn">要確認 (${ev.best_score ?? "-"})</span>`;

    const editedBadge = c.manual_edited ? `<span class="badge edited">手動編集済</span>` : "";
    const curTts = c.tts_text || c.plain_text;
    const curAsr = c.asr_expected_text || c.plain_text;

    let takesHtml = "";
    if (item.selected_url) {
      takesHtml += `<div class="take-item"><strong>採用 (p${ev.best_pattern}):</strong><audio controls preload="none" src="${item.selected_url}"></audio></div>`;
    }
    for (const t of item.takes) {
      if (!t.audio_url) continue;
      const cand = (ev.candidates || []).find(x => x.pattern_index === t.pattern_index);
      const candInfo = cand ? `score=${cand.score} CER=${(cand.cer*100).toFixed(1)}%` : `${t.duration_sec}s`;
      takesHtml += `
        <div class="take-item">
          <span style="font-size:12px;color:var(--muted);">p${t.pattern_index} (${candInfo})</span>
          <audio controls preload="none" src="${t.audio_url}"></audio>
          <button class="small" onclick="selectTake('${cid}', ${t.pattern_index})">採用にする</button>
        </div>`;
    }

    const scopedBtns = lexicon.scoped.map(s => `<button class="small" onclick="wrapScoped('${s.id}')">&lt;${s.id}&gt;<span style="font-size:10px;color:#94a3b8;margin-left:2px;">(${esc(s.ja)})</span></button>`).join("");

    card.innerHTML = `
      <div class="card-head">
        <div><strong>Cut ${cid}</strong> <span style="font-size:12px;color:var(--muted);">話者:${esc(c.speaker)} / 継続:${c.continue_prev ? "ON" : "OFF"} / ASR:${esc(ev.candidates ? (ev.candidates.find(x=>x.pattern_index===ev.best_pattern)||{}).asr_text || "" : "")}</span></div>
        <div>${editedBadge} ${badge}</div>
      </div>
      <div class="label">元の台本 (plain_text)</div>
      <div class="plain-box">${esc(c.plain_text)}</div>
      ${c.scene_emotion ? `<div style="font-size:12px;color:var(--muted);margin-top:4px;">演出メモ: ${esc(c.scene_emotion)}</div>` : ""}
      <div class="audio-row">${takesHtml || "<span style='font-size:12px;color:var(--muted);'>生成済み音声なし</span>"}</div>

      <div class="grid-2">
        <div>
          <label class="label">読み・当て字テキスト (tts_text)</label>
          <input type="text" id="tts_${cid}" value="${escAttr(curTts)}" style="width:100%;" oninput="checkTagMatch('${cid}')">
        </div>
        <div>
          <label class="label">ASR採点用テキスト (asr_expected_text)</label>
          <input type="text" id="asr_${cid}" value="${escAttr(curAsr)}" style="width:100%;">
        </div>
      </div>

      <label class="label">Irodori タグ付きテキスト (tagged_text)</label>
      <div class="toolbar">
        ${scopedBtns}
        <button class="small warn" onclick="resetToTtsText('${cid}')">素テキストに戻す</button>
      </div>
      <textarea id="tagged_${cid}" onfocus="activeTextareaId='tagged_${cid}'" oninput="checkTagMatch('${cid}')">${esc(c.tagged_text || curTts)}</textarea>
      <div id="vmsg_${cid}" class="validation-msg"></div>

      <div class="grid-2">
        <div>
          <label class="label">話し方指定 (style_caption)</label>
          <input type="text" id="style_${cid}" value="${escAttr(c.style_caption || "")}" style="width:100%;">
        </div>
        <div class="row" style="margin-top:22px;">
          <label style="font-size:12px;">話者: <input type="text" id="spk_${cid}" value="${escAttr(c.speaker || "none")}" style="width:95px;"></label>
          <label style="font-size:12px;">速度: <input type="number" step="0.02" min="0.25" max="4.0" id="spd_${cid}" value="${c.speed ?? 1.0}" style="width:72px;"></label>
          <label style="font-size:12px;"><input type="checkbox" id="cont_${cid}" ${c.continue_prev ? "checked" : ""}> 継続</label>
        </div>
      </div>

      <div class="row" style="margin-top:10px; justify-content:flex-end;">
        <button class="primary" onclick="saveCut('${cid}', false)">保存</button>
        <button class="success" onclick="saveCut('${cid}', true)">保存して差分再生成</button>
      </div>
    `;
    container.appendChild(card);
    checkTagMatch(cid);
  }
}

function resetToTtsText(cid) {
  const tts = document.getElementById("tts_" + cid).value;
  const ta = document.getElementById("tagged_" + cid);
  ta.value = tts;
  checkTagMatch(cid);
}

async function saveCut(cid, alsoRegen) {
  const payload = {
    cut_id: cid,
    tts_text: document.getElementById("tts_" + cid).value,
    asr_expected_text: document.getElementById("asr_" + cid).value,
    tagged_text: document.getElementById("tagged_" + cid).value,
    style_caption: document.getElementById("style_" + cid).value,
    speaker: document.getElementById("spk_" + cid).value,
    speed: parseFloat(document.getElementById("spd_" + cid).value),
    continue_prev: document.getElementById("cont_" + cid).checked,
  };
  try {
    await api("/api/cut/save?job=" + encodeURIComponent(currentJob.job_name), "POST", payload);
    if (alsoRegen) {
      await triggerResynth();
    } else {
      await loadJob(currentJob.job_name);
    }
  } catch (e) {
    alert("保存失敗: " + e.message);
  }
}

async function selectTake(cid, pIdx) {
  try {
    await api("/api/cut/select_take?job=" + encodeURIComponent(currentJob.job_name), "POST", { cut_id: cid, pattern_index: pIdx });
    await loadJob(currentJob.job_name);
  } catch (e) {
    alert("切替失敗: " + e.message);
  }
}

async function triggerResynth() {
  if (!currentJob) return;
  try {
    await api("/api/resynthesize?job=" + encodeURIComponent(currentJob.job_name), "POST", {});
  } catch (e) {
    alert("再生成開始エラー: " + e.message);
  }
}

let wasRunning = false;
async function pollStatus() {
  try {
    const st = await api("/api/status");
    const el = document.getElementById("taskStatus");
    el.textContent = st.running ? ("実行中: " + st.message) : st.message;
    document.getElementById("regenAllBtn").disabled = st.running;
    if (wasRunning && !st.running && currentJob) {
      await loadJob(currentJob.job_name);
    }
    wasRunning = st.running;
  } catch (e) {}
  setTimeout(pollStatus, 2000);
}

function esc(s) {
  return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}
function escAttr(s) { return esc(s).replace(/'/g,"&#39;"); }

init();
</script>
</body>
</html>
"""


class CutEditorHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        # 音声リクエスト等のノイズログを抑え、必要時のみ出す
        pass

    def _send_json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        try:
            if path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/jobs":
                self._send_json({"jobs": list_jobs()})
            elif path == "/api/lexicon":
                self._send_json(parse_tier1_lexicon_for_ui())
            elif path == "/api/status":
                self._send_json(TASKS.status())
            elif path == "/api/job":
                job_name = qs.get("name", [""])[0]
                self._send_json(load_job_payload(job_name))
            elif path.startswith("/audio/"):
                rel = unquote(path[len("/audio/") :])
                parts = rel.split("/")
                if len(parts) != 3 or parts[1] not in {"takes", "selected"} or ".." in parts[2]:
                    self.send_error(404)
                    return
                job_dir = safe_job_dir(parts[0])
                audio_file = (job_dir / parts[1] / parts[2]).resolve()
                if audio_file.parent != (job_dir / parts[1]).resolve() or not audio_file.exists():
                    self.send_error(404)
                    return
                data = audio_file.read_bytes()
                ctype = mimetypes.guess_type(str(audio_file))[0] or "audio/wav"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_error(404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=400)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)
        try:
            body = self._read_json()
            if path == "/api/cut/save":
                job_name = qs.get("job", [""])[0]
                updated = save_cut_edit(job_name, body)
                self._send_json({"ok": True, "cut": updated})
            elif path == "/api/cut/select_take":
                job_name = qs.get("job", [""])[0]
                ev = select_take_manually(job_name, str(body["cut_id"]), int(body["pattern_index"]))
                self._send_json({"ok": True, "evaluation": ev})
            elif path == "/api/resynthesize":
                job_name = qs.get("job", [""])[0]
                started = TASKS.start_resynthesis(job_name)
                if not started:
                    self._send_json({"error": "別の再生成タスクが実行中です。"}, status=409)
                    return
                self._send_json({"ok": True})
            elif path == "/api/dict":
                entries = body.get("entries", [])
                clean = [
                    {
                        "word": str(e["word"]).strip(),
                        "tts": str(e.get("tts", e["word"])).strip(),
                        "asr": str(e.get("asr", e["word"])).strip(),
                    }
                    for e in entries
                    if str(e.get("word", "")).strip()
                ]
                save_pronunciation_dict(clean)
                self._send_json({"ok": True, "entries": clean})
            else:
                self.send_error(404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=400)


def get_local_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def main() -> None:
    parser = argparse.ArgumentParser(description="Irodori-TTS Cut Editor WebUI Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8090)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), CutEditorHandler)
    lan_ip = get_local_lan_ip()
    print(f"Cut Editor WebUI listening:")
    print(f"  PC    : http://127.0.0.1:{args.port}/")
    print(f"  Phone : http://{lan_ip}:{args.port}/")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Cut Editor WebUI...")
        server.shutdown()


if __name__ == "__main__":
    main()