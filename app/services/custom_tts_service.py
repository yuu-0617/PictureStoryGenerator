"""Local from-scratch TTS adapter used by the application layer."""

from tts_from_scratch.service import (
    CustomTTSService,
    FromScratchTTSService,
    LocalTTSService,
)


__all__ = [
    "CustomTTSService",
    "FromScratchTTSService",
    "LocalTTSService",
]
