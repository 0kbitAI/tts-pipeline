# AGENTS.md - Irodori-TTS 自動音声生成パイプライン

## 必須参照ドキュメント（開発・保守・タグ仕様確認時に参照すること）
- `.agents/skills/irodori-tts/SKILL.md`
- `.agents/skills/irodori-tts/references/tags.md`
- `.agents/skills/irodori-tts/references/captions.md`
- `.agents/skills/irodori-tts/references/adult.md`
- `.agents/skills/irodori-tts/references/voice.md`
- `.agents/skills/irodori-tts/references/running.md`
- `docs/irodori_inference.md`
- `docs/irodori_tag_examples.md`
- `docs/irodori_upstream_AGENTS.md`
- `docs/tier1_lexicon.txt`
- `docs/tier1_ja_map.json`
- `docs/speech_server.md`
- `docs/irodori_tts_model.md`
- `docs/DESIGN.md`

## 環境・実行ルール
- Python の実行とテストは必ず `uv run python ...` および `uv run pytest` を使用すること。
- すべてのテキスト/JSON ファイルの読み書きは `encoding="utf-8"`（原稿読み込み時は `read_text_auto`）を使用すること。
- 接続先設定（環境変数または `scripts/config.py` で上書き可能）:
  - LLM API: `http://127.0.0.1:1234/v1`（モデル: `qwen4-35b-a3b-enpitsu-ja`, SSE `stream=True` 無通信監視）
  - 音声サーバー (speech.cpp): `http://192.168.1.26:8080`
  - TTSモデル: `Irodori-TTS-v5-Small-PDD-4step` (`irodori-tts-v5-pdd4`, `codec_decoder="w768-48k"`)
  - ASRモデル: `Qwen3-ASR-1.7B`

## 独自タグ・シーン境界・3層テキスト仕様
- 独自タグは `{種別:値}`（半角 `:` / 全角 `：` 両対応）を使用する（`[]` は禁止）。
  - `{話者:...}`, `{スタイル:...}`, `{速度:...}`, `{継続:on|off}`, `{シーン転換}`, `{声質:...}`, `{SE:...}`, `{演技メモ}` (コロンなし)
- 空行は段落・間の区切りとし、シーン転換にはしない。Markdown 区切り線 `---` 単独行と `{シーン転換}` / `{場面転換}` のみをシーン境界とする。
- 話者変更時はテキスト演出シーンは維持したまま、音声継続 (`original_audio`) のみをリセットする（同一話者の連続指定時は維持）。
- 発音辞書 (`inputs/pronunciation_dict.json`) により、`plain_text`（正規表記）/ `tts_text`（当て字後）/ `asr_expected_text`（ASR正解読み）を分離管理する。

## Irodori-TTS v5 タグ付け・検証・感情ブレンドルール
- タグ付けは `tts_text` に対して行い、決定論的バリデータで以下を検証する:
  - タグ除去後の文字列が `tts_text` と 1文字も違わず一致すること。
  - インラインタグ `[...]` は小文字の英語のみ（元原稿に無かった新規絵文字の追加禁止）。
  - スコープタグは許可された 7種（`<soft>`, `<whisper>`, `<slow>`, `<fast>`, `<forceful>`, `<emphasis>`, `<stress>`）のみ、開閉・ネストが整合していること。
- **グラデーション遷移・感情ブレンド**:
  - 感情の揺れに合わせてタグ更新回数は制限しないが、直前タグの形容詞を 1〜2語引き継ぎつつ少しずつ入れ替えて滑らかに繋ぐ。
  - 複合感情は `[tagA][tagB]` と並べず、1つの `[...]` の中にカンマ区切りで 2〜3語混ぜて表現する（`[A][B]` は `[音/息タグ][デリバリータグ]` 時のみ）。
  - Event タグや閉じタグの後ろで感情が薄れるのを防ぐため、ベース感情の再指定を許容・推奨する。
  - 身体的反応（息切れ・震え・かすれ・涙声・吐息・緊張）を `docs/tier1_lexicon.txt` 全語彙から柔軟に選ぶ。

## 夜間・事後修正・差分再生成ルール
- 事後修正 WebUI (`scripts/cut_editor_server.py` / `start_cut_editor_webui.bat`) で手動編集されたカットは `manual_edited: true` を付与し、通常再実行時に上書き保護する。
- `progress.json` に生成時入力ハッシュを記録し、変更カットと継続連鎖カットのみを差分自動再生成する。