import wave
from pathlib import Path

import app.main as main


def write_wav(path: Path, frames: bytes) -> None:
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(24000)
        output.writeframes(frames)


def test_story_audio_is_combined_into_one_track(
    tmp_path: Path, monkeypatch
) -> None:
    first = tmp_path / "first.wav"
    second = tmp_path / "second.wav"
    combined = tmp_path / "combined.wav"
    write_wav(first, b"\x01\x00" * 20)
    write_wav(second, b"\x02\x00" * 30)
    monkeypatch.setattr(main, "AUDIO_DIR", tmp_path)

    main._combine_wav_files(
        ["/static/audio/first.wav", "/static/audio/second.wav"],
        combined,
    )

    with wave.open(str(combined), "rb") as audio:
        assert audio.getnframes() == 50
        assert audio.getframerate() == 24000
