# tts_pipeline (Irodori-TTS v5 自動タグ付け・音声生成・ASR採点・事後編集システム)

ローカル LLM（`LM Studio` + `Qwen4-35B-A3B` 等）で日本語台本へ Irodori-TTS v5 用の演技タグを自動付与し、LAN 上の `speech.cpp` サーバー（`irodori-tts-v5-pdd4` + `qwen3-asr-1.7b`）で音声生成・文字起こし・決定論的採点・ベストテイク選定を行い、PC／スマホの WebUI で確認・修正・差分再生成まで完結させるパイプラインです。

## システム構成（2台構成の例）

* **AIエージェント機**: Windows 11 Home / RTX 3060 12GB / RAM 96GB
  * `LM Studio` (`qwen4-35b-a3b-enpitsu-ja`) / `Python 3.13` (`uv`) / `Open Interpreter 0.0.71`
  * Cut Editor WebUI（標準 `ThreadingHTTPServer`, ポート `8090`）
* **音声サーバー機 (LAN内固定IP: 例 `192.168.1.26:8080`)**: Windows 11 Home / Radeon RX 6600 XT 8GB
  * `speech.cpp` (`Vulkan0` バックエンド) で `irodori-tts-v5-pdd4` と `qwen3-asr-1.7b` を同時サーブ

## フォルダ構成

~~~text
tts_pipeline/
├── inputs/                       # 読み上げ原稿 (.txt) を置く場所 (UTF-8 / Shift-JIS 自動判定)
│   ├── pronunciation_dict.json   # 任意: 発音辞書 (当て字 / ASR正解読み, Git除外推奨)
│   └── test/sample_script.txt    # 動作確認用サンプル
├── outputs/<原稿名>/             # 原稿ごとの出力先（自動生成・Git除外）
│   ├── cuts.json                 # 前処理・カット分割結果 (plain / tts / asr_expected 3層)
│   ├── scene_plan.json           # Pass 1: 全体流れ要約と各カットの4列演出ガイド
│   ├── tagged_cuts.json          # Pass 2: タグ付け済みデータ (manual_edited 保護対応)
│   ├── progress.json             # レジューム＆入力/採点ハッシュ管理用チェックポイント
│   ├── takes/                    # 全生成パターン (0001_p0.wav 等)
│   ├── selected/                 # 採用音声 (0001_p1.wav 等、元テイク名維持)
│   ├── review_needed.json        # 要確認/スキップカット一覧
│   └── report.md                 # 採点レポート
├── scripts/                      # パイプライン本体
│   ├── build_tag_lexicon.py      # docs/tags.csv から Tier 1 完全語彙リファレンス生成
│   ├── pronunciation.py          # 発音辞書 最長一致1パス置換 (3層テキスト生成)
│   ├── preprocess.py             # 独自タグ検証・重み付きカット分割・継続制御
│   ├── tag_validator.py          # タグ除去完全一致・英語/スコープ7種・絵文字検証
│   ├── tagger.py                 # 2パス演出 (SSE無通信監視・グラデーション遷移)
│   ├── synthesizer.py            # TTS生成・ハッシュ差分スキップ・400フォールバック
│   ├── evaluator.py              # ASR採点 (raw/kana最小CER・末尾孤立音検知)
│   ├── run_job.py                # 1ジョブ実行・--from-tagged 差分再生成
│   └── cut_editor_server.py      # PC/スマホ対応 事後編集 WebUI サーバー
├── tests/                        # 決定論的テスト (pytest: 50 passed)
├── speech_server/                # 音声サーバー機側バッチの控え
├── docs/                         # 設計書・外部仕様・Tier 1 辞書＆日本語マップ (551件)
├── start_ai_standby.bat          # AI機を一発待機状態にするバッチ
├── run_all_inputs.bat            # inputs/ 内の全 .txt を順番に処理するバッチ
└── start_cut_editor_webui.bat    # Cut Editor WebUI (ポート 8090) 起動バッチ
~~~

## 日常の実行手順

1. **参照音声の登録（初回・追加時のみ／音声機）**:
   * `.wav` ファイルを音声機の `make_voice_gguf.bat` にドラッグ＆ドロップすると、`voices\<名前>.voice.gguf` が生成されます。
2. **音声サーバーの起動（音声機）**:
   * `start_speech_server.bat` を実行すると、`voices\*.voice.gguf` を自動スキャンして `--add-voice` 登録（`.voice` 自動除去）した状態で待機します。
3. **原稿の投入（AI機）**:
   * `inputs\` フォルダに `.txt` 原稿を入れます（UTF-8 BOM有無・Shift-JIS・UTF-16・LF/CRLF 自動対応）。
   * 読み間違い対策が必要な固有名詞や英単語は、任意で `inputs/pronunciation_dict.json`（または WebUI）に登録します。
4. **一括実行（AI機）**:
   * `run_all_inputs.bat` をダブルクリック（事前待機したい場合は `start_ai_standby.bat`）。
   * 完了後、`UNLOAD_ON_FINISH=1` なら自動で `lms unload --all` を実行してメモリを解放します。
   * 途中停止や失敗カットがあっても、再実行すれば完了済みカットをスキップして続き・失敗カットから再開します（`manual_edited: true` のカットは上書きされません）。
5. **試聴・修正・差分再生成（PC／スマホ WebUI）**:
   * `start_cut_editor_webui.bat` を起動し、ブラウザで `http://<AI機IP>:8090` にアクセスします。
   * ジョブ切替、要確認フィルタ、全テイク試聴・手動採用切替、`tagged_text` / 当て字 (`tts_text`) / ASR正解読み (`asr_expected_text`) / `style_caption` / `continue_prev` 等の編集・検証付き保存、発音辞書登録ができます。
   * Tier 1 タグ・Sound/Event ボタン（391種）はすべて日本語併記・日本語検索に対応しています（`docs/tier1_ja_map.json` 551件・未訳ゼロ）。
   * 「差分を再生成」を押すと、**変更ハッシュに差分があるカット（およびその音声を継続参照している後続カット）のみ** バックグラウンドで再生成・再採点されます。

### 単体スクリプト実行例

~~~powershell
# 特定の原稿だけ実行（最初からやり直す場合は --force を付与）
uv run python -m scripts.run_job "inputs\test\sample_script.txt" --speed 0.92 --patterns 3 --force

# 既存の tagged_cuts.json からハッシュ差分のあるカットだけ再生成・再採点
uv run python -m scripts.run_job "sample_script" --from-tagged --patterns 3

# docs/tags.csv から Tier 1 完全語彙リファレンスを再生成
uv run python -m scripts.build_tag_lexicon

# 決定論的テストの実行
uv run pytest -v
~~~

## 原稿内の独自タグ・区切り・3層テキスト仕様

Irodori-TTS v5 の `[...]` や `<...>` と衝突しないよう、独自タグは波括弧 `{...}` を使用します（コロンは半角 `:` / 全角 `：` 両対応）。

| 記法 | 効き方 | 例・説明 |
|---|---|---|
| `{話者:名前}` | 次の変更まで継続 | `{話者:ref41_01}`（`.voice.gguf` の名前。同一話者の再指定では継続を切らない） |
| `{スタイル:指示}` | 次の変更まで継続 | `{スタイル:落ち着いた、静かな語り口}`（`instructions` に送信） |
| `{速度:数値}` | 次の変更まで継続 | `{速度:0.92}`（0.25〜4.0） |
| `{継続:on}` / `{継続:off}` | 直後1ブロックのみ明示制御 | 直前ベスト音声を引き継ぐか指定（後続段落へは漏れない） |
| `{シーン転換}` / `---` | シーン境界の明示 | 独立行の `---` または `{シーン転換}` / `{場面転換}` でシーン番号を進め継続をリセット |
| `{声質:指示}` | `話者:none` 時のみ | `{声質:低い落ち着いた男性の声}`（参照音声あり時は無効） |
| `{SE:内容}` | 直後のカットに記録 | `{SE:ドアが開く音}`（TTS には送らずメタデータにのみ残す） |
| `{演技メモ}` (コロンなし) | 直後の文字位置に紐付け | `{驚く}`, `{コミカルに}` 等（タグ付け時のヒントになり本文から除去される） |

**空行とカット分割・継続のルール（案A）**:
* **空行** は段落の区切りとして扱い、**シーン転換にはしません**（演出文脈は繋がります）。
* 棒読み連鎖を抑えるため、デフォルトでは **同一段落内**（空行なしの連続行や上限超過による長文分割）のみ最大 3カットまで自動継続し、**空行を挟んだ別段落では音響継続 (`continue_prev`) をリセット** します（別段落で繋ぎたい箇所は原稿に `{継続:on}` または WebUI で切替可能。`preprocess.py` 単体では `--continue-paragraphs` で旧挙動も指定可）。
* 連続行は重み付き文字数上限（72.0 ≒ 実測 15〜18秒目安）まで 1カットにまとめられます。
* **3層テキスト分離**：元台本表記 `plain_text`、発音辞書で当て字化した TTS/タグ付け対象 `tts_text`、ASR 採点基準 `asr_expected_text` を分離して扱います。