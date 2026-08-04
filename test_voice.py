"""Generate two presentation-ready WAV files with local AivisSpeech."""

from pathlib import Path

from app.services.tts_service import AivisSpeechService


def main() -> None:
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)
    tts = AivisSpeechService()

    print(f"AivisSpeech Engine: {tts.get_version()}")
    for voice in tts.available_voices():
        print(
            f"- {voice['speaker']} / {voice['style']} "
            f"(style_id={voice['style_id']})"
        )

    test_texts = [
        (
            "narrator",
            "これは、あなたが描いた絵から始まる、世界に一つだけの物語です。",
        ),
        (
            "character",
            "わあ！ 僕に魔法をかけてくれてありがとう！ 一緒に冒険へ出発しよう！",
        ),
    ]
    for role, text in test_texts:
        output_file = output_dir / f"aivis_{role}.wav"
        result = tts.generate_audio(text=text, output_path=output_file, role=role)
        print(f"生成完了: {result}")


if __name__ == "__main__":
    main()
