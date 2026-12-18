"""待ち時間に流す、キャラクターの短い声（あいづち）を作って static/voice/ に保存する。

AIの返事を待つあいだに、すぐ流せる声を前もって用意しておく。
人と話すときの「うんうん」と同じ間になり、画面が固まったように感じない。

使い方: GEMINI_API_KEY を設定して `python scripts/make_voice_fillers.py [作る声の名前...]`
（名前を省くと全部作り直す）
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
    # 声が聞き取れなかったとき・聞き取りがちがったとき
    "again": "もういっかい、おしえて くれる？",
    # 聞き取った言葉の確認
    "kakunin": "これで いいかな？",
    # ボタンをすぐ離してしまったとき
    "nagaku": "ボタンを おしたまま、はなしてね。",
    # 紙芝居
    "hajimari": "はじまり、はじまり〜。",
    "oshimai": "おしまい。",
    "tsuzuki": "どうなるかな？ ちょっと まっててね。",
}


def make_hyoshigi(path: Path) -> None:
    """拍子木の「カチ、カチ」を作る（録音ではなく、木を打つ音を計算で作る）。"""
    import math
    import struct
    import wave

    rate = 24000
    frames = []
    for start in (0.0, 0.42):
        while len(frames) < int(start * rate):
            frames.append(0.0)
        for i in range(int(0.12 * rate)):
            t = i / rate
            env = math.exp(-t * 55)
            tone = (
                math.sin(2 * math.pi * 1950 * t) * 0.6
                + math.sin(2 * math.pi * 3150 * t) * 0.3
                + math.sin(2 * math.pi * 820 * t) * 0.25
            )
            frames.append(tone * env * 0.8)
    frames += [0.0] * int(0.25 * rate)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"".join(struct.pack("<h", int(max(-1, min(1, v)) * 32000)) for v in frames))


def main() -> None:
    out_dir = PROJECT_ROOT / "static" / "voice"
    out_dir.mkdir(parents=True, exist_ok=True)
    make_hyoshigi(out_dir / "hyoshigi.wav")
    tts = GeminiTTSService()
    only = set(sys.argv[1:])
    for key, text in FILLERS.items():
        if only and key not in only:
            continue
        path = out_dir / f"{key}.wav"
        tts.generate_audio(text, path, "character")
        print("made", path.name, text)
    (out_dir / "fillers.json").write_text(
        json.dumps(FILLERS, ensure_ascii=False, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
