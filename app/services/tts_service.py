"""AivisSpeech (VOICEVOX-compatible) text-to-speech client."""

from __future__ import annotations

import base64
import io
import os
import re
from pathlib import Path
from typing import Any
import wave

import requests


class AivisSpeechError(RuntimeError):
    """Raised when the local AivisSpeech Engine cannot synthesize audio."""


class AivisSpeechService:
    """Generate Japanese speech through a local AivisSpeech Engine."""

    engine_name = "AivisSpeech"

    def __init__(
        self,
        base_url: str | None = None,
        timeout_seconds: float = 30.0,
        synthesis_timeout_seconds: float = 180.0,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = (
            base_url
            or os.getenv("AIVIS_BASE_URL")
            or "http://127.0.0.1:10101"
        ).rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.synthesis_timeout_seconds = synthesis_timeout_seconds
        self.session = session or requests.Session()
        self._speakers_cache: list[dict[str, Any]] | None = None

        # The current default AivisSpeech model is "コハク" (ACML 1.0).
        # Explicit IDs always take precedence, but names keep the setup portable.
        self.role_voices = {
            "narrator": (
                os.getenv("AIVIS_NARRATOR_SPEAKER", "まお"),
                os.getenv("AIVIS_NARRATOR_STYLE", "おちつき"),
            ),
            "character": (
                os.getenv("AIVIS_CHARACTER_SPEAKER", "コハク"),
                os.getenv("AIVIS_CHARACTER_STYLE", "あまあま"),
            ),
            "default": (
                os.getenv("AIVIS_DEFAULT_SPEAKER", "コハク"),
                os.getenv("AIVIS_DEFAULT_STYLE", "ノーマル"),
            ),
        }
        self.role_style_ids = {
            "narrator": self._optional_int("AIVIS_NARRATOR_STYLE_ID"),
            "character": self._optional_int("AIVIS_CHARACTER_STYLE_ID"),
            "default": self._optional_int("AIVIS_DEFAULT_STYLE_ID"),
        }
        self.role_prosody = {
            "narrator": {
                "speedScale": self._env_float(
                    "AIVIS_NARRATOR_SPEED_SCALE", 0.92, 0.5, 2.0
                ),
                "pitchScale": self._env_float(
                    "AIVIS_NARRATOR_PITCH_SCALE", -0.02, -0.15, 0.15
                ),
                "intonationScale": self._env_float(
                    "AIVIS_NARRATOR_INTONATION_SCALE", 0.95, 0.0, 2.0
                ),
                "tempoDynamicsScale": self._env_float(
                    "AIVIS_NARRATOR_TEMPO_DYNAMICS_SCALE", 0.90, 0.0, 2.0
                ),
                "pauseLengthScale": self._env_float(
                    "AIVIS_NARRATOR_PAUSE_LENGTH_SCALE", 1.20, 0.0, 2.0
                ),
                "prePhonemeLength": self._env_float(
                    "AIVIS_NARRATOR_PRE_PHONEME_LENGTH", 0.15, 0.0, 1.5
                ),
                "postPhonemeLength": self._env_float(
                    "AIVIS_NARRATOR_POST_PHONEME_LENGTH", 0.25, 0.0, 1.5
                ),
            },
            "character": {
                "speedScale": self._env_float(
                    "AIVIS_CHARACTER_SPEED_SCALE", 1.00, 0.5, 2.0
                ),
                "pitchScale": self._env_float(
                    "AIVIS_CHARACTER_PITCH_SCALE", 0.02, -0.15, 0.15
                ),
                "intonationScale": self._env_float(
                    "AIVIS_CHARACTER_INTONATION_SCALE", 1.15, 0.0, 2.0
                ),
                "tempoDynamicsScale": self._env_float(
                    "AIVIS_CHARACTER_TEMPO_DYNAMICS_SCALE", 1.10, 0.0, 2.0
                ),
                "pauseLengthScale": self._env_float(
                    "AIVIS_CHARACTER_PAUSE_LENGTH_SCALE", 1.05, 0.0, 2.0
                ),
                "prePhonemeLength": self._env_float(
                    "AIVIS_CHARACTER_PRE_PHONEME_LENGTH", 0.10, 0.0, 1.5
                ),
                "postPhonemeLength": self._env_float(
                    "AIVIS_CHARACTER_POST_PHONEME_LENGTH", 0.20, 0.0, 1.5
                ),
            },
            "default": {
                "speedScale": self._env_float(
                    "AIVIS_DEFAULT_SPEED_SCALE", 0.96, 0.5, 2.0
                ),
                "pitchScale": self._env_float(
                    "AIVIS_DEFAULT_PITCH_SCALE", 0.0, -0.15, 0.15
                ),
                "intonationScale": self._env_float(
                    "AIVIS_DEFAULT_INTONATION_SCALE", 1.0, 0.0, 2.0
                ),
                "tempoDynamicsScale": self._env_float(
                    "AIVIS_DEFAULT_TEMPO_DYNAMICS_SCALE", 1.0, 0.0, 2.0
                ),
                "pauseLengthScale": self._env_float(
                    "AIVIS_DEFAULT_PAUSE_LENGTH_SCALE", 1.10, 0.0, 2.0
                ),
                "prePhonemeLength": self._env_float(
                    "AIVIS_DEFAULT_PRE_PHONEME_LENGTH", 0.10, 0.0, 1.5
                ),
                "postPhonemeLength": self._env_float(
                    "AIVIS_DEFAULT_POST_PHONEME_LENGTH", 0.20, 0.0, 1.5
                ),
            },
        }

    @staticmethod
    def _optional_int(name: str) -> int | None:
        value = os.getenv(name)
        if value in (None, ""):
            return None
        try:
            return int(value)
        except ValueError as exc:
            raise ValueError(f"{name} must be an integer, got {value!r}") from exc

    @staticmethod
    def _env_float(
        name: str,
        default: float,
        minimum: float,
        maximum: float,
    ) -> float:
        value = os.getenv(name)
        if value in (None, ""):
            return default
        try:
            parsed = float(value)
        except ValueError as exc:
            raise ValueError(f"{name} must be a number, got {value!r}") from exc
        if not minimum <= parsed <= maximum:
            raise ValueError(
                f"{name} must be between {minimum} and {maximum}, got {parsed}"
            )
        return parsed

    @staticmethod
    def _normalize_for_speech(text: str) -> str:
        """Remove layout-only whitespace while preserving expressive punctuation."""
        lines = [re.sub(r"[ \t\u3000]+", " ", line).strip() for line in text.splitlines()]
        normalized = ""
        for line in (line for line in lines if line):
            if normalized and normalized[-1] not in "。！？!?、,.":
                normalized += "、"
            normalized += line
        return re.sub(r"、{2,}", "、", normalized).strip()

    def _apply_prosody(
        self,
        audio_query: dict[str, Any],
        role: str,
    ) -> dict[str, Any]:
        selected_role = role if role in self.role_prosody else "default"
        audio_query.update(self.role_prosody[selected_role])
        return audio_query

    def get_version(self) -> str:
        try:
            response = self.session.get(
                f"{self.base_url}/version", timeout=self.timeout_seconds
            )
            response.raise_for_status()
            return response.json() if response.headers.get(
                "content-type", ""
            ).startswith("application/json") else response.text.strip('"')
        except requests.RequestException as exc:
            raise AivisSpeechError(
                f"AivisSpeech Engineに接続できません: {self.base_url} ({exc})"
            ) from exc

    def list_speakers(self, refresh: bool = False) -> list[dict[str, Any]]:
        if self._speakers_cache is not None and not refresh:
            return self._speakers_cache
        try:
            response = self.session.get(
                f"{self.base_url}/speakers", timeout=self.timeout_seconds
            )
            response.raise_for_status()
            speakers = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise AivisSpeechError(
                f"AivisSpeechの話者一覧を取得できません: {self.base_url} ({exc})"
            ) from exc
        if not isinstance(speakers, list) or not speakers:
            raise AivisSpeechError(
                "利用可能なAivisSpeechモデルがありません。"
                "商用利用可能なモデルをインストールしてEngineを再起動してください。"
            )
        self._speakers_cache = speakers
        return speakers

    def available_voices(self, refresh: bool = False) -> list[dict[str, Any]]:
        voices: list[dict[str, Any]] = []
        for speaker in self.list_speakers(refresh=refresh):
            for style in speaker.get("styles", []):
                voices.append(
                    {
                        "speaker": speaker.get("name"),
                        "speaker_uuid": speaker.get("speaker_uuid"),
                        "style": style.get("name"),
                        "style_id": style.get("id"),
                    }
                )
        return voices

    def resolve_style_id(self, role: str = "default") -> int:
        selected_role = role if role in self.role_voices else "default"
        explicit_id = self.role_style_ids.get(selected_role)
        if explicit_id is not None:
            return explicit_id

        speaker_name, style_name = self.role_voices[selected_role]
        for speaker in self.list_speakers():
            if speaker.get("name") != speaker_name:
                continue
            for style in speaker.get("styles", []):
                if style.get("name") == style_name:
                    return int(style["id"])

        choices = ", ".join(
            f"{voice['speaker']}/{voice['style']} (ID={voice['style_id']})"
            for voice in self.available_voices()
        )
        raise AivisSpeechError(
            f"設定した音声 {speaker_name}/{style_name} が見つかりません。"
            f" 利用可能: {choices}"
        )

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "engine": "AivisSpeech",
            "version": self.get_version(),
            "base_url": self.base_url,
            "voices": self.available_voices(),
        }

    def generate_audio(
        self,
        text: str,
        output_path: str | Path,
        role: str = "default",
    ) -> str:
        normalized_text = self._normalize_for_speech(text)
        if not normalized_text:
            raise ValueError("text must not be empty")

        style_id = self.resolve_style_id(role)
        try:
            query_response = self.session.post(
                f"{self.base_url}/audio_query",
                params={"text": normalized_text, "speaker": style_id},
                timeout=self.timeout_seconds,
            )
            query_response.raise_for_status()
            audio_query = query_response.json()
            if not isinstance(audio_query, dict):
                raise ValueError("AivisSpeech returned an invalid audio query")
            audio_query = self._apply_prosody(audio_query, role)

            synthesis_response = self.session.post(
                f"{self.base_url}/synthesis",
                params={"speaker": style_id},
                json=audio_query,
                timeout=self.synthesis_timeout_seconds,
            )
            synthesis_response.raise_for_status()
        except (requests.RequestException, ValueError) as exc:
            raise AivisSpeechError(
                f"AivisSpeechで音声を生成できませんでした "
                f"(role={role}, style_id={style_id}): {exc}"
            ) from exc

        audio = synthesis_response.content
        if len(audio) < 44 or not audio.startswith(b"RIFF"):
            raise AivisSpeechError("AivisSpeechから有効なWAVデータが返されませんでした")

        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(audio)
        return str(destination)


class GeminiTTSService:
    """Generate expressive Japanese WAV audio with the Gemini TTS API."""

    engine_name = "Gemini TTS"

    def __init__(self, client: Any | None = None) -> None:
        self.model = os.getenv(
            "GEMINI_TTS_MODEL", "gemini-3.8-flash-tts"
        )
        self.sample_rate = int(os.getenv("GEMINI_TTS_SAMPLE_RATE", "24000"))
        narrator_voice = os.getenv("GEMINI_TTS_NARRATOR_VOICE", "Sulafat")
        character_voice = os.getenv("GEMINI_TTS_CHARACTER_VOICE", "Puck")
        self.role_voices = {
            "narrator": (narrator_voice, "warm storyteller"),
            "character": (character_voice, "lively character"),
            "default": (narrator_voice, "natural"),
        }
        self.client = client
        self.api_key_configured = bool(os.getenv("GEMINI_API_KEY"))
        if self.client is None and self.api_key_configured:
            from google import genai
            from google.genai import types

            # 声の指定（speech_config）は v1beta でしか受け付けない。
            # SDK の既定が v1 になったため、明示する（2026-12 に確認）。
            self.client = genai.Client(
                api_key=os.environ["GEMINI_API_KEY"],
                http_options=types.HttpOptions(api_version="v1beta"),
            )

    def health(self) -> dict[str, Any]:
        if self.client is None:
            raise AivisSpeechError(
                "Gemini TTS requires GEMINI_API_KEY"
            )
        return {
            "status": "ok",
            "engine": self.engine_name,
            "version": self.model,
            "model": self.model,
            "voices": [
                {
                    "role": role,
                    "speaker": voice,
                    "style": style,
                }
                for role, (voice, style) in self.role_voices.items()
                if role != "default"
            ],
        }

    # 声の長さの上限（秒）＝ 文字数 × 0.3 ＋ 3。
    # これより長いときは、読む言葉以外（指示文など）を声にしている疑いがあるので作り直す。
    SECONDS_PER_CHAR_LIMIT = 0.3
    SECONDS_MARGIN = 3.0

    def _decode_audio(self, audio_content: Any) -> tuple[bytes, int]:
        """AIが返した音声を (PCMの中身, サンプルレート) にする。

        gemini-3.8 系は完成した WAV（先頭が RIFF）を返し、3.1 系は PCM だけを返す。
        WAV をそのまま PCM として包み直すと、見出しが雑音になり長さもずれる。
        """
        encoded = audio_content.data
        raw = base64.b64decode(encoded) if isinstance(encoded, str) else bytes(encoded)
        if raw[:4] == b"RIFF":
            with wave.open(io.BytesIO(raw), "rb") as source:
                if source.getnchannels() != 1 or source.getsampwidth() != 2:
                    raise ValueError("Gemini TTS returned unexpected WAV format")
                return source.readframes(source.getnframes()), source.getframerate()
        rate = getattr(audio_content, "sample_rate", None)
        if not rate:
            match = re.search(r"rate=(\d+)", str(getattr(audio_content, "mime_type", "")))
            rate = int(match.group(1)) if match else self.sample_rate
        return raw, int(rate)

    def generate_audio(
        self,
        text: str,
        output_path: str | Path,
        role: str = "default",
    ) -> str:
        normalized_text = AivisSpeechService._normalize_for_speech(text)
        if not normalized_text:
            raise ValueError("text must not be empty")
        if self.client is None:
            raise AivisSpeechError(
                "Gemini TTS requires GEMINI_API_KEY"
            )
        selected_role = role if role in self.role_voices else "default"
        voice, _ = self.role_voices[selected_role]
        # 読む言葉だけを渡す。指示文を混ぜると、新しいモデルは指示まで読み上げる
        # （2026-12-17 に確認）。雰囲気は声の種類で出す。
        max_seconds = (
            len(normalized_text) * self.SECONDS_PER_CHAR_LIMIT + self.SECONDS_MARGIN
        )

        last_error: Exception | None = None
        for _ in range(3):
            try:
                response = self.client.interactions.create(
                    model=self.model,
                    input=normalized_text,
                    response_format={"type": "audio"},
                    generation_config={
                        "speech_config": [{"voice": voice}]
                    },
                )
                pcm, rate = self._decode_audio(response.output_audio)
                if len(pcm) < 2:
                    raise ValueError("Gemini TTS returned empty audio")
                seconds = len(pcm) / 2 / rate
                if seconds > max_seconds:
                    raise ValueError(
                        f"Gemini TTS audio too long ({seconds:.1f}s > {max_seconds:.1f}s)"
                    )
                destination = Path(output_path)
                destination.parent.mkdir(parents=True, exist_ok=True)
                with wave.open(str(destination), "wb") as output:
                    output.setnchannels(1)
                    output.setsampwidth(2)
                    output.setframerate(rate)
                    output.writeframes(pcm)
                return str(destination)
            except Exception as exc:  # SDK error types vary by release.
                last_error = exc
        raise AivisSpeechError(
            f"Gemini TTS audio generation failed: {last_error}"
        ) from last_error


def create_tts_service(provider: str | None = None) -> Any:
    selected = (provider or os.getenv("TTS_PROVIDER") or "aivis").strip().lower()
    if selected == "aivis":
        return AivisSpeechService()
    if selected == "gemini":
        return GeminiTTSService()
    raise ValueError(f"Unsupported TTS_PROVIDER: {selected}")


# Existing imports keep working while the project migrates from VOICEVOX.
VoicevoxService = AivisSpeechService


__all__ = [
    "AivisSpeechError",
    "AivisSpeechService",
    "GeminiTTSService",
    "VoicevoxService",
    "create_tts_service",
]
