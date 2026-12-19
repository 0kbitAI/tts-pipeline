# tts_pipeline (Irodori-TTS v5 自動タグ付け・音声生成・ASR採点システム)

ローカル LLM（`LM Studio` + `Qwen4-35B-A3B`）で日本語台本へ Irodori-TTS v5 用の演技タグを自動付与し、LAN 上の `speech.cpp` サーバー（`irodori-tts-v5-pdd4` + `qwen3-asr-1.7b`）で音声生成・文字起こし・決定論的採点・ベストテイク選定までを一括で行うパイプラインです。

## システム構成（2台構成の例）

* **AIエージェント機**: Windows 11 Home / RTX 3060 12GB / RAM 96GB
  * `LM Studio` (`qwen4-35b-a3b-enpitsu-ja`) / `Python 3.13` (`uv`) / `Open Interpreter 0.0.71`
* **音声サーバー機 (LAN内固定IP: 例 `192.168.1.26:8080`)**: Windows 11 Home / Radeon RX 6600 XT 8GB
  * `speech.cpp` (`Vulkan0` バックエンド) で `irodori-tts-v5-pdd4` と `qwen3-asr-1.7b` を同時サーブ

## フォルダ構成

~~~text
tts_pipeline/
├── inputs/                     # 読み上げ原稿 (.txt) を置く場所
│   └── test/sample_script.txt  # 動作確認用サンプル
├── outputs/<原稿名>/           # 原稿ごとの出力先（自動生成・Git除外）
│   ├── cuts.json               # 前処理・カット分割結果
│   ├── tagged_cuts.json        # タグ付け済みデータ
│   ├── progress.json           # レジューム用チェックポイント
│   ├── takes/                  # 全生成パターン (0001_p0.wav 等)
│   ├── selected/               # ASR採点で選ばれたベスト音声 (0001_p1.wav 等)
│   ├── review_needed.json      # 要確認/スキップカット一覧
│   └── report.md               # 採点レポート
├── scripts/                    # パイプライン本体
├── tests/                      # 決定論的テスト (pytest)
├── speech_server/              # 音声サーバー機側バッチの控え
├── docs/                       # 設計書・外部API仕様ドキュメント
├── start_ai_standby.bat        # AI機を一発待機状態にするバッチ
└── run_all_inputs.bat          # inputs/ 内の全 .txt を順番に処理するバッチ
~~~

## 日常の実行手順

1. **参照音声の登録（初回・追加時のみ／音声機）**:
   * `.wav` ファイルを音声機の `make_voice_gguf.bat` にドラッグ＆ドロップすると、`voices\<名前>.voice.gguf` が生成されます。
2. **音声サーバーの起動（音声機）**:
   * `start_speech_server.bat` を実行すると、`voices\*.voice.gguf` を自動スキャンして `--add-voice` 登録した状態で待機します。
3. **原稿の投入（AI機）**:
   * `inputs\` フォルダに `.txt` 原稿（UTF-8）を入れます。
4. **一括実行（AI機）**:
   * `run_all_inputs.bat` をダブルクリック（事前待機したい場合は `start_ai_standby.bat`）。
   * 処理完了後、設定が `UNLOAD_ON_FINISH=1` の場合は自動で LLM をメモリ解放（`lms unload --all`）します。
   * 途中で停止・中断した場合は、そのまま再実行すれば完了済みカットをスキップして再開します。

### 単体スクリプト実行例

~~~powershell
# 特定の原稿だけ実行（最初からやり直す場合は --force を付与）
uv run python -m scripts.run_job "inputs\test\sample_script.txt" --speed 0.92 --patterns 3 --force

# 決定論的テストの実行
uv run pytest -v
~~~

## 原稿内の独自タグ仕様 (`{...}`)

Irodori-TTS v5 の `[...]` や `<...>` と衝突しないよう、独自タグは波括弧 `{...}` を使用します（コロンは半角 `:` / 全角 `：` 両対応）。

| タグ | 効き方 | 例・説明 |
|---|---|---|
| `{話者:名前}` | 次の指定まで継続 | `{話者:ref41_01}`（`.voice.gguf` の拡張子除き名、または `none`） |
| `{スタイル:指示}` | 次の指定まで継続 | `{スタイル:落ち着いた、静かな語り口}`（`instructions` に送信） |
| `{速度:数値}` | 次の指定まで継続 | `{速度:0.92}`（0.25〜4.0） |
| `{継続:on}` / `{継続:off}` | 次カットに継続 | 直前カットのベスト音声を引き継ぐ（話者変更・空行で自動リセット） |
| `{シチュエーション:種別}` | 次の指定まで継続 | `narration`, `talk`, `character`, `intimate`, `suspense`, `comedy`, `excited`, `command` |
| `{声質:指示}` | `話者:none` 時のみ | `{声質:低い落ち着いた男性の声}`（参照音声あり時は無効） |
| `{SE:内容}` | 直後のカットに記録 | `{SE:ドアが開く音}`（TTS には送らずメタデータにのみ残す） |
| `{演技メモ}` (コロンなし) | 直後の文字位置に紐付け | `{驚く}`, `{コミカルに}` 等（タグ付け時のヒントになり本文から除去される） |

**区切りのルール**:
* **空行（1行以上の空白行）** を入れると場面転換としてカットが区切られ、`継続` フラグがリセットされます。
* 連続する行は重み付き文字数上限（約15〜18秒目安）まで 1カットにまとめられ、上限で自然分割された後半カットには自動で `継続:on` が付きます。