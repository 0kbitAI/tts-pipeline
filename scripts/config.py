from pathlib import Path
import os

ROOT_DIR = Path(__file__).resolve().parent.parent
INPUTS_DIR = ROOT_DIR / "inputs"
WORK_DIR = ROOT_DIR / "work"
OUTPUTS_DIR = ROOT_DIR / "outputs"
SELECTED_DIR = OUTPUTS_DIR / "selected"

# LLM (LM Studio)
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://127.0.0.1:1234/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen4-35b-a3b-enpitsu-ja")

# Speech Server (speech.cpp on RX6600XT machine)
SPEECH_BASE_URL = os.getenv("SPEECH_BASE_URL", "http://192.168.1.26:8080")
TTS_MODEL_ID = os.getenv("TTS_MODEL_ID", "Irodori-TTS-v5-Small-PDD-4step")
ASR_MODEL_ID = os.getenv("ASR_MODEL_ID", "Qwen3-ASR-1.7B")
DEFAULT_VOICE = os.getenv("DEFAULT_VOICE", "none")
CODEC_DECODER = os.getenv("CODEC_DECODER", "w768-48k")

# カット分割設定（重み付き文字数ベース: 実測 15〜18秒前後が黄金ゾーン）
TARGET_MAX_WEIGHT = 72.0
LONG_CUT_WARN_WEIGHT = 105.0
# 同一シーン内の original_audio 最大連続引継ぎ数（劣化防止のため4カット目で基準音声へリフレッシュ）
MAX_CONTINUOUS_CUTS = 3
