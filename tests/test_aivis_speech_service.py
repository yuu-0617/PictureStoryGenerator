from io import BytesIO
import base64
from pathlib import Path
from types import SimpleNamespace
import wave

import pytest

from app.services.tts_service import AivisSpeechError, AivisSpeechService, GeminiTTSService


class FakeResponse:
    def __init__(self, payload=None, content=b"", text=""):
        self.payload = payload
        self.content = content
        self.text = text
        self.headers = {"content-type": "application/json"}

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self):
        self.posts = []

    def get(self, url, timeout):
        if url.endswith("/version"):
            return FakeResponse(payload="1.2.0")
        return FakeResponse(
            payload=[
                {
                    "name": "まお",
                    "speaker_uuid": "narrator-uuid",
                    "styles": [
                        {"name": "おちつき", "id": 99},
                    ],
                },
                {
                    "name": "コハク",
                    "speaker_uuid": "test-uuid",
                    "styles": [
                        {"name": "ノーマル", "id": 100},
                        {"name": "あまあま", "id": 101},
                    ],
                }
            ]
        )

    def post(self, url, params, timeout, json=None):
        self.posts.append((url, params, json))
        if url.endswith("/audio_query"):
            return FakeResponse(payload={"speedScale": 1.0})
        return FakeResponse(content=b"RIFF" + bytes(40))


def test_resolves_roles_by_speaker_and_style_name():
    service = AivisSpeechService(session=FakeSession())

    assert service.resolve_style_id("narrator") == 99
    assert service.resolve_style_id("character") == 101


def test_generates_wav_file(tmp_path: Path):
    session = FakeSession()
    service = AivisSpeechService(session=session)
    destination = tmp_path / "audio" / "sample.wav"

    result = service.generate_audio("こんにちは", destination, "character")

    assert Path(result) == destination
    assert destination.read_bytes().startswith(b"RIFF")
    assert session.posts[0][1]["speaker"] == 101
    assert session.posts[1][1]["speaker"] == 101
    synthesis_query = session.posts[1][2]
    assert synthesis_query["speedScale"] == 1.0
    assert synthesis_query["pitchScale"] == 0.02
    assert synthesis_query["intonationScale"] == 1.15
    assert synthesis_query["tempoDynamicsScale"] == 1.10
    assert synthesis_query["pauseLengthScale"] == 1.05
    assert synthesis_query["postPhonemeLength"] == 0.20


def test_narrator_uses_calm_reading_profile(tmp_path: Path):
    session = FakeSession()
    service = AivisSpeechService(session=session)

    service.generate_audio("はじまりです。\nゆっくり聞いてね。", tmp_path / "narrator.wav", "narrator")

    assert session.posts[0][1]["text"] == "はじまりです。ゆっくり聞いてね。"
    synthesis_query = session.posts[1][2]
    assert synthesis_query["speedScale"] == 0.92
    assert synthesis_query["pitchScale"] == -0.02
    assert synthesis_query["intonationScale"] == 0.95
    assert synthesis_query["tempoDynamicsScale"] == 0.90
    assert synthesis_query["pauseLengthScale"] == 1.20


def test_prosody_can_be_overridden_from_environment(monkeypatch):
    monkeypatch.setenv("AIVIS_NARRATOR_SPEED_SCALE", "0.86")
    monkeypatch.setenv("AIVIS_NARRATOR_PAUSE_LENGTH_SCALE", "1.35")

    service = AivisSpeechService(session=FakeSession())

    assert service.role_prosody["narrator"]["speedScale"] == 0.86
    assert service.role_prosody["narrator"]["pauseLengthScale"] == 1.35


def test_gemini_tts_writes_pcm_as_wav(tmp_path: Path):
    class FakeInteractions:
        def __init__(self):
            self.calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            pcm = b"\x01\x00" * 240
            return SimpleNamespace(
                output_audio=SimpleNamespace(
                    data=base64.b64encode(pcm).decode("ascii")
                )
            )

    interactions = FakeInteractions()
    client = SimpleNamespace(interactions=interactions)
    service = GeminiTTSService(client=client)
    destination = tmp_path / "gemini.wav"

    result = service.generate_audio(
        "やさしく読んでね。", destination, "narrator"
    )

    assert Path(result) == destination
    with wave.open(str(destination), "rb") as audio:
        assert audio.getnchannels() == 1
        assert audio.getsampwidth() == 2
        assert audio.getframerate() == 24000
        assert audio.getnframes() == 240
    call = interactions.calls[0]
    assert call["model"] == "gemini-3.8-flash-tts"
    assert call["generation_config"]["speech_config"][0]["voice"] == "Sulafat"
    # 指示文は混ぜず、読む言葉だけを渡す
    assert call["input"] == "やさしく読んでね。"


def _wav_bytes(frames: int, rate: int = 24000) -> bytes:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"\x01\x00" * frames)
    return buffer.getvalue()


def test_gemini_tts_accepts_complete_wav_without_double_header(tmp_path: Path):
    wav = _wav_bytes(2400, rate=24000)
    client = SimpleNamespace(interactions=SimpleNamespace(
        create=lambda **kw: SimpleNamespace(output_audio=SimpleNamespace(
            data=base64.b64encode(wav).decode("ascii"), mime_type="audio/wav"))))
    service = GeminiTTSService(client=client)
    destination = tmp_path / "wav.wav"

    service.generate_audio("こんにちは。", destination, "character")

    with wave.open(str(destination), "rb") as audio:
        assert audio.getnframes() == 2400  # 見出し44バイトが音に混ざらない
        assert audio.readframes(1) == b"\x01\x00"


def test_gemini_tts_retries_when_audio_is_suspiciously_long(tmp_path: Path):
    calls = []
    too_long = _wav_bytes(24000 * 30)  # 30秒（指示文まで読んだ想定）
    normal = _wav_bytes(24000 * 2)

    def create(**kw):
        calls.append(kw)
        data = too_long if len(calls) == 1 else normal
        return SimpleNamespace(output_audio=SimpleNamespace(
            data=base64.b64encode(data).decode("ascii")))

    service = GeminiTTSService(client=SimpleNamespace(
        interactions=SimpleNamespace(create=create)))
    destination = tmp_path / "retry.wav"

    service.generate_audio("やあ、こんにちは。", destination, "character")

    assert len(calls) == 2
    with wave.open(str(destination), "rb") as audio:
        assert audio.getnframes() == 24000 * 2


def test_parent_can_choose_character_voice_only(tmp_path: Path):
    used: list[str] = []
    wav = _wav_bytes(2400, rate=24000)

    def create(**kw):
        used.append(kw["generation_config"]["speech_config"][0]["voice"])
        return SimpleNamespace(output_audio=SimpleNamespace(
            data=base64.b64encode(wav).decode("ascii"), mime_type="audio/wav"))

    service = GeminiTTSService(client=SimpleNamespace(interactions=SimpleNamespace(create=create)))

    service.generate_audio("いこう！", tmp_path / "a.wav", "character", voice="Achernar")
    service.generate_audio("むかしむかし。", tmp_path / "b.wav", "narrator", voice="Achernar")
    service.generate_audio("いこう！", tmp_path / "c.wav", "character", voice="Unknown")

    # 選べるのはキャラクターの声だけ。語りの声と、知らない名前は変えない
    assert used == ["Achernar", "Sulafat", "Puck"]


def test_gemini_tts_uses_backup_model_when_daily_limit_is_reached(tmp_path: Path, monkeypatch):
    """本命の「1日100回」に達したら、待ち続けずに予備のモデルで読む（2026-12-19）。"""
    monkeypatch.setattr("time.sleep", lambda s: None)
    primary_calls, backup_calls = [], []

    def create(**kw):
        primary_calls.append(kw)
        raise RuntimeError("429 Rate limit exceeded (limit: 100 requests per day). Please retry in 13h6m25s")

    def generate_content(**kw):
        backup_calls.append(kw)
        if len(backup_calls) == 1:  # 1分あたりの上限 → 数秒待ってやり直す
            raise RuntimeError("429 RESOURCE_EXHAUSTED. Please retry in 3.5s.")
        part = SimpleNamespace(inline_data=SimpleNamespace(
            data=b"\x01\x00" * 4800, mime_type="audio/L16;codec=pcm;rate=24000"))
        return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])

    service = GeminiTTSService(client=SimpleNamespace(
        interactions=SimpleNamespace(create=create),
        models=SimpleNamespace(generate_content=generate_content)))

    service.generate_audio("おしまい。", tmp_path / "a.wav", "character", voice="Achernar")
    service.generate_audio("またね。", tmp_path / "b.wav", "character", voice="Achernar")

    assert len(primary_calls) == 1  # 上限と分かったら、しばらく本命には送らない
    assert len(backup_calls) == 3
    assert backup_calls[-1]["model"] == "gemini-2.5-flash-preview-tts"
    assert backup_calls[-1]["contents"].endswith("\nまたね。")
    with wave.open(str(tmp_path / "b.wav"), "rb") as audio:
        assert audio.getnframes() == 4800


def test_gemini_tts_returns_to_primary_after_per_minute_limit() -> None:
    """「1分に10回」の上限で、1時間も声が変わったままにしない（2026-12-22）。"""
    seconds = GeminiTTSService._block_seconds
    assert seconds(RuntimeError("429. Please retry in 42.5s.")) == 43.5
    assert seconds(RuntimeError("429. Please retry in 1m5s")) == 66
    assert seconds(RuntimeError("429. Please retry in 13h6m25s")) == 3600
    assert seconds(RuntimeError("429 RESOURCE_EXHAUSTED")) == 3600


def test_gemini_tts_gives_up_after_two_timeouts(tmp_path: Path, monkeypatch) -> None:
    calls = []

    def timed_out(self, text, voice):
        calls.append(text)
        raise TimeoutError("no answer")

    monkeypatch.setattr(GeminiTTSService, "_call", timed_out)
    with pytest.raises(AivisSpeechError):
        GeminiTTSService(client=object()).generate_audio("おしまい。", tmp_path / "a.wav")
    assert len(calls) == 2


def test_gemini_tts_waits_for_minute_limit_but_does_not_hammer(tmp_path: Path, monkeypatch) -> None:
    """2家庭が重なって上限に当たっても、待てば作れる。待ちきれないときは送り続けない。"""
    slept: list[float] = []
    monkeypatch.setattr("time.sleep", slept.append)
    calls = []

    def limited(message, fail_times):
        calls.clear()

        def call(self, text, voice):
            calls.append(text)
            if len(calls) <= fail_times:
                raise RuntimeError(message)
            return b"\x00\x00" * 2400, 24000

        monkeypatch.setattr(GeminiTTSService, "_call", call)
        return GeminiTTSService(client=object())

    limited("429 Please retry in 38s", 1).generate_audio("おしまい。", tmp_path / "a.wav")
    assert len(calls) == 2 and 39 <= slept[0] < 42
    with pytest.raises(AivisSpeechError):
        limited("429 Please retry in 13h6m25s", 9).generate_audio("おしまい。", tmp_path / "b.wav")
    assert len(calls) == 1
    assert GeminiTTSService._block_seconds(RuntimeError("Please retry in 512.3ms")) == 1.0
