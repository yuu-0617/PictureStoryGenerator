"""おはなしの たな（static/tales/tales.json）の絵と声を作って static/tales/<id>/ に置く。

- 絵: Gemini の画像モデルで、まず登場人物の設定画（_sheet.webp）を描き、それを見本にして
  場面ごとに1枚描く（人物と絵のタッチがそろう）。WebP（1024x768）で保存。
- 声: 語り（場面・結末・題名）は語り手の声、問いかけはキャラクターの声（保護者が選べる2つとも）。
  AAC（.m4a）にして小さくする（WAV のままだと1話で数MB になる）。

一度作れば、家庭が使うたびに AI を呼ばない（費用も待ち時間もかからない）。

使い方:
  GEMINI_API_KEY を設定して
  python scripts/make_tale_assets.py                 # 全部（あるものは作らない）
  python scripts/make_tale_assets.py momotaro --force # 1話だけ作り直す
  python scripts/make_tale_assets.py --audio-only
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.services.tts_service import GeminiTTSService  # noqa: E402

TALES_DIR = PROJECT_ROOT / "static" / "tales"
IMAGE_MODEL = os.getenv("GEMINI_IMAGE_MODEL", "gemini-3.1-flash-image")
VOICES = GeminiTTSService.CHARACTER_VOICES


def load_tales() -> dict:
    return json.loads((TALES_DIR / "tales.json").read_text(encoding="utf-8"))

AUDIO_GAP_SECONDS = 7


def to_m4a(wav_path: Path, out_path: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_path),
         "-ac", "1", "-c:a", "aac", "-b:a", "64k", str(out_path)],
        check=True,
    )


def speak(tts: GeminiTTSService, text: str, out: Path, role: str, voice: str | None, force: bool) -> None:
    if out.exists() and not force:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "a.wav"
        for attempt in range(3):
            try:
                tts.generate_audio(text, wav, role, voice=voice)
                break
            except Exception as exc:
                # 1分10回の上限（Tier 1）に当たったら、1分待ってやり直す（2026-12-19）
                if attempt == 2 or "429" not in str(exc):
                    raise
                time.sleep(60)
        time.sleep(AUDIO_GAP_SECONDS)
        to_m4a(wav, out)
    print("voice", out.relative_to(TALES_DIR))


def make_audio(tale: dict, force: bool) -> None:
    tts = GeminiTTSService()
    folder = TALES_DIR / tale["id"]
    speak(tts, tale["title_speech"], folder / "title.m4a", "narrator", None, force)
    for i, scene in enumerate(tale["scenes"]):
        speak(tts, scene["speech"], folder / f"s{i}.m4a", "narrator", None, force)
    for i, scene in enumerate(tale["ending"]):
        speak(tts, scene["speech"], folder / f"e{i}.m4a", "narrator", None, force)
    for voice in VOICES:
        for i, scene in enumerate(tale["scenes"]):
            if "ask" in scene:
                speak(tts, scene["ask"]["speech"], folder / voice / f"ask{i}.m4a", "character", voice, force)
        speak(tts, tale["finale"]["speech"], folder / voice / "finale.m4a", "character", voice, force)


def make_images(tale: dict, style: str, force: bool) -> None:
    from google import genai
    from google.genai import types
    from PIL import Image

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    folder = TALES_DIR / tale["id"]
    folder.mkdir(parents=True, exist_ok=True)
    pictures = [(f"s{i}", s["image"]) for i, s in enumerate(tale["scenes"])]
    pictures += [(f"e{i}", s["image"]) for i, s in enumerate(tale["ending"])]
    def draw(contents: list):
        for _ in range(3):
            response = client.models.generate_content(
                model=IMAGE_MODEL,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_modalities=["IMAGE"],
                    image_config=types.ImageConfig(aspect_ratio="4:3"),
                ),
            )
            parts = [p for p in response.candidates[0].content.parts if p.inline_data]
            if parts:
                return parts[0].inline_data.data
        raise RuntimeError(f"no image for {tale['id']}")

    # 1) 登場人物の設定画（アプリには出さない）。これを見本にして、場面ごとの絵をそろえる。
    #    場面の絵を見本にすると、構図まで写してしまい、まだ出ない人物まで描いた（2026-12-19）。
    sheet = folder / "_sheet.webp"
    if force or not sheet.exists():
        data = draw([
            f"{style}\nA character design sheet on a plain white background: each of these characters "
            f"standing side by side, full body, no scenery: {tale['cast']}"
        ])
        Image.open(io.BytesIO(data)).convert("RGB").save(sheet, "WEBP", quality=80)
        print("sheet", sheet.relative_to(TALES_DIR))
    reference = sheet.read_bytes()
    for name, scene in pictures:
        out = folder / f"{name}.webp"
        if out.exists() and not force:
            continue
        data = draw([
            types.Part.from_bytes(data=reference, mime_type="image/webp"),
            "The picture above is only a character design sheet. Use the same character designs, "
            "colors and drawing style, but draw a brand-new picture with its own composition. "
            "Draw ONLY the characters that the scene below mentions; do not add anyone else.\n"
            f"{style}\nScene: {scene}",
        ])
        image = Image.open(io.BytesIO(data)).convert("RGB")
        image = image.resize((1024, 768), Image.LANCZOS)
        image.save(out, "WEBP", quality=80, method=6)
        print("image", out.relative_to(TALES_DIR))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("ids", nargs="*")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--audio-only", action="store_true")
    parser.add_argument("--images-only", action="store_true")
    args = parser.parse_args()
    data = load_tales()
    tales = [t for t in data["tales"] if not args.ids or t["id"] in args.ids]

    def run(tale: dict) -> None:
        if not args.audio_only:
            make_images(tale, data["style"], args.force)
        if not args.images_only:
            make_audio(tale, args.force)

    # 声は1分10回までなので、1話ずつ順に作る。絵は並列のまま。
    workers = 1 if args.audio_only else (len(tales) or 1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in [pool.submit(run, tale) for tale in tales]:
            future.result()


if __name__ == "__main__":
    main()
