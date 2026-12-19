# AGENTS.md - Irodori-TTS 自動音声生成パイプライン

## 必須参照ドキュメント（実装前に必ず読むこと）
- `.agents/skills/irodori-tts/SKILL.md`
- `.agents/skills/irodori-tts/references/tags.md`
- `.agents/skills/irodori-tts/references/captions.md`
- `docs/speech_server.md`
- `docs/irodori_tts_model.md`

## 環境・実行ルール
- Python の実行とテストは必ず `uv run python ...` および `uv run pytest` を使用すること。
- すべてのテキスト/JSON ファイルの読み書きは `encoding="utf-8"` を明示すること。
- 接続先設定（環境変数または `config.py` で上書き可能にすること）:
  - LLM API: `http://127.0.0.1:1234/v1`（モデル: `qwen4-35b-a3b-enpitsu-ja`）
  - 音声サーバー (speech.cpp): `http://192.168.1.26:8080`
  - TTSモデル: `irodori-tts-v5-pdd4`（`docs/speech_server.md` 記載の `/v1/models` ID と整合させること）
  - ASRモデル: `qwen3-asr-1.7b`

## 独自タグ仕様（入力原稿用）
- 独自タグは `{{種別:値}}` のみを使用する（Irodori の `[...]` との衝突を防ぐため `[]` は禁止）。
- 許可する種別:
  - `{{演技:...}}` : 演技指導・感情メモ（タグ付け時の参考にし、TTS 送信テキストからは除去する）
  - `{{SE:...}}` : SE・演出メモ（TTS 送信テキストからは除去し、メタデータにのみ残す）
  - `{{話者:...}}` : 参照音声名（例: `speaker_a`, `none`）
  - `{{継続:on}}` / `{{継続:off}}` : 直前カットからの音声継続フラグ
  - `{{スタイル:...}}` : `instructions` 用の全体話し方指示
- 文法エラー（未閉じの `{{` / `}}` や未知の種別）は前処理で必ず検知して停止すること。

## Irodori-TTS v5 タグ付け・分割ルール
- 1カットは **80〜110文字（最大18秒目安）** に収める。20秒超の劣化を防ぐため、句点（。）だけでなく読点（、）で分割すること。
- インラインタグ `[...]` は **英語の記述のみ** とし、日本語 `[...]` や v4 の絵文字は絶対に出力しない。
- スコープタグは許可された 7種（`<whisper>`, `<emphasis>`, `<soft>`, `<fast>`, `<slow>`, `<stress>`, `<forceful>`）のみ使用し、必ず閉じタグを付ける。
- **決定論的検証（必須）**: タグ付け後のテキストから Irodori タグ（`[...]` および上記7種の `<tag>` / `</tag>`）を正規表現で除去した文字列が、元カットのプレーンテキストと（空白・改行差を除き）完全一致すること。不一致の場合は指定回数リトライする。

## 夜間運用・安全設計
- 夜間バッチ本体は決定論的な Python スクリプトで制御し、カットごとの状態を `work/progress.json` に保存して途中再開（レジューム）可能にする。
- 3パターン生成時は `seed` を変えて生成し、すべて ASR 文字起こし＋読み仮名正規化（`pykakasi`）による決定論的採点で評価してベストな 1本を選定する。