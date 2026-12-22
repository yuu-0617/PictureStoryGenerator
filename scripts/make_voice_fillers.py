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
    "ack-3": "へえ〜。",
    "ack-4": "そっかあ！",
    # 写真を選んだすぐあと（絵を見ているあいだ）
    "look": "どれどれ。よーく見せてね。",
    # お話を作り始めたとき
    "make": "よし、絵本にしちゃおう。ちょっと待っててね。",
    # 声が聞き取れなかったとき・聞き取りがちがったとき
    "again": "もう一回、教えてくれる？",
    # 聞き取った言葉の確認
    "kakunin": "これでいいかな？",
    # ボタンをすぐ離してしまったとき
    "nagaku": "ボタンを押したまま、お話ししてね。",
    # 紙芝居
    "hajimari": "始まり、始まり〜。",
    "oshimai": "おしまい。",
    "tsuzuki": "どうなるかな？ちょっと待っててね。",
    # 結末の声がまだできていないとき、「どうなるかな？」の次に1回だけ流す
    "mousugu": "もうすぐ始まるよ。今、めくる準備をしてるんだ。",
    # 聞き取りがちがったとき（「✖ ちがうよ」を押した）
    "gomen": "ごめんね、もう一回教えてくれる？",
    # うまくいかなかったとき（もう一度できる）・おうちの人の手が必要なとき
    "mou-ikkai": "あれれ、ちょっとお休みしてたみたい。もう一回やってみよう？",
    # 寝る前の1冊を作り終えたとき（昔話のたなへ）
    "yoru": "お絵かきのお話は、また明日。昔話を聞こうか。",
    "yobu": "おうちの人を呼んできてね。",
    # 保護者が声を選ぶときの見本
    "sample": "やあ、こんにちは。きょうは、どんな絵を描いたの？",
}

# 保護者が選べるキャラクターの声。声ごとにフォルダを分ける（static/voice/<声>/）
VOICES = ("Puck", "Achernar")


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
    jobs = []
    for voice in VOICES:
        (out_dir / voice).mkdir(exist_ok=True)
        for key, text in FILLERS.items():
            path = out_dir / voice / f"{key}.wav"
            if (only and key not in only) or (not only and path.exists()):
                continue  # 名前を指定したら作り直す。指定しなければ、ないものだけ作る
            jobs.append((voice, key, text, path))

    def make(job):
        voice, key, text, path = job
        tts.generate_audio(text, path, "character", voice=voice)
        return f"made {voice} {path.name} {text}"

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=6) as pool:
        for line in pool.map(make, jobs):
            print(line, flush=True)
    (out_dir / "fillers.json").write_text(
        json.dumps(FILLERS, ensure_ascii=False, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
