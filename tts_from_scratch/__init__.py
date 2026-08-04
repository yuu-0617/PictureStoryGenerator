"""Readable, dependency-light Japanese text-to-speech building blocks.

The package implements the educational acoustic-model path itself.  OpenJTalk
is used only as the Japanese linguistic frontend; torch supplies tensor/STFT
operations; PCM16 WAV I/O uses Python's standard library.
"""

from .audio import (
    AudioError,
    WavInfo,
    inspect_wav,
    load_wav,
    mel_spectrogram,
    mel_to_wav,
    save_wav,
    wav_to_mel,
)
from .config import (
    AudioConfig,
    Config,
    ConfigError,
    DataConfig,
    ModelConfig,
    TTSConfig,
    TrainConfig,
    TrainingConfig,
    load_config,
    save_config,
    write_default_config,
)
from .dataset import (
    DatasetError,
    MetadataRecord,
    TTSCollate,
    TTSDataset,
    collate_tts,
    read_metadata,
    write_metadata,
)
from .frontend import (
    FrontendError,
    JapaneseFrontend,
    Vocabulary,
    normalize_text,
    phonemize,
    text_to_phonemes,
)


__version__ = "0.1.0"


__all__ = [
    "AudioConfig",
    "AudioError",
    "Config",
    "ConfigError",
    "DataConfig",
    "DatasetError",
    "FrontendError",
    "JapaneseFrontend",
    "MetadataRecord",
    "ModelConfig",
    "TTSConfig",
    "TTSCollate",
    "TTSDataset",
    "TrainConfig",
    "TrainingConfig",
    "Vocabulary",
    "WavInfo",
    "collate_tts",
    "inspect_wav",
    "load_config",
    "load_wav",
    "mel_spectrogram",
    "mel_to_wav",
    "normalize_text",
    "phonemize",
    "read_metadata",
    "save_config",
    "save_wav",
    "text_to_phonemes",
    "wav_to_mel",
    "write_default_config",
    "write_metadata",
]
