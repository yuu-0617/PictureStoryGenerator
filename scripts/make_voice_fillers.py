"""待ち時間に流す、キャラクターの短い声（あいづち）を作って static/voice/ に保存する。

AIの返事を待つあいだに、すぐ流せる声を前もって用意しておく。
人と話すときの「うんうん」と同じ間になり、画面が固まったように感じない。

使い方: GEMINI_API_KEY を設定して `python scripts/make_voice_fillers.py`
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.services.tts_service import GeminiTTSService  # noqa: E402

FILLERS = {
    # 子どもが答えたすぐあと（本物の返事を作っているあいだ）
    "ack-1": "うんうん！",
    "ack-2": "なるほど〜。",
    "ack-3": "わあ、いいね！",
    "ack-4": "そっかあ！",
    # 写真を選んだすぐあと（絵を見ているあいだ）
    "look": "わあ、すてきな え！ よーく みてみるね。",
    # お話を作り始めたとき
    "make": "よーし、えほんに するね。 ちょっと まっててね。",
    # 声が聞き取れなかったとき（サーバーを通さずに流す）
    "again": "もういっかい、おしえて くれる？",
}


def main() -> None:
    out_dir = PROJECT_ROOT / "static" / "voice"
    out_dir.mkdir(parents=True, exist_ok=True)
    tts = GeminiTTSService()
    for key, text in FILLERS.items():
        path = out_dir / f"{key}.wav"
        tts.generate_audio(text, path, "character")
        print("made", path.name, text)
    (out_dir / "fillers.json").write_text(
        json.dumps(FILLERS, ensure_ascii=False, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
