"""Configuration objects for the from-scratch Japanese TTS example.

The project deliberately uses JSON and dataclasses instead of a configuration
framework.  This keeps the training and inference examples easy to inspect and
makes malformed configuration files fail early with useful messages.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path
from typing import Any, Mapping, TypeVar


class ConfigError(ValueError):
    """Raised when a configuration file contains an invalid value."""


def _require_int(name: str, value: object, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ConfigError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_number(
    name: str,
    value: object,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    inclusive_minimum: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be a number, got {value!r}")
    result = float(value)
    if minimum is not None:
        invalid = result < minimum if inclusive_minimum else result <= minimum
        if invalid:
            operator = ">=" if inclusive_minimum else ">"
            raise ConfigError(f"{name} must be {operator} {minimum}, got {result}")
    if maximum is not None and result > maximum:
        raise ConfigError(f"{name} must be <= {maximum}, got {result}")
    return result


def _require_nonempty_string(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{name} must be a non-empty string")
    if "\x00" in value:
        raise ConfigError(f"{name} must not contain NUL characters")
    return value


@dataclass(slots=True)
class AudioConfig:
    """Waveform and spectrogram parameters.

    The mel representation is natural-log magnitude.  ``mel_floor`` is applied
    before taking the logarithm.
    """

    sample_rate: int = 24_000
    n_fft: int = 1_024
    win_length: int = 1_024
    hop_length: int = 256
    n_mels: int = 80
    f_min: float = 0.0
    f_max: float = 12_000.0
    mel_floor: float = 1.0e-5
    griffin_lim_iters: int = 60

    def validate(self) -> None:
        _require_int("audio.sample_rate", self.sample_rate, minimum=1)
        _require_int("audio.n_fft", self.n_fft, minimum=2)
        _require_int("audio.win_length", self.win_length, minimum=1)
        _require_int("audio.hop_length", self.hop_length, minimum=1)
        _require_int("audio.n_mels", self.n_mels, minimum=1)
        _require_int("audio.griffin_lim_iters", self.griffin_lim_iters, minimum=1)
        _require_number("audio.f_min", self.f_min, minimum=0.0)
        _require_number("audio.f_max", self.f_max, minimum=0.0, inclusive_minimum=False)
        _require_number("audio.mel_floor", self.mel_floor, minimum=0.0, inclusive_minimum=False)
        if self.win_length > self.n_fft:
            raise ConfigError("audio.win_length must not exceed audio.n_fft")
        if self.hop_length > self.win_length:
            raise ConfigError("audio.hop_length must not exceed audio.win_length")
        if self.f_min >= self.f_max:
            raise ConfigError("audio.f_min must be smaller than audio.f_max")
        if self.f_max > self.sample_rate / 2:
            raise ConfigError(
                "audio.f_max must not exceed the Nyquist frequency "
                f"({self.sample_rate / 2:g} Hz)"
            )

    @property
    def griffin_lim_iterations(self) -> int:
        return self.griffin_lim_iters


@dataclass(slots=True)
class DataConfig:
    """Input metadata and prepared-data locations."""

    metadata_path: str = "data/metadata.txt"
    prepared_dir: str = "data/prepared"
    frontend: str = "openjtalk"
    val_ratio: float = 0.05
    seed: int = 42
    min_seconds: float = 0.5
    max_seconds: float = 12.0

    def validate(self) -> None:
        _require_nonempty_string("data.metadata_path", self.metadata_path)
        _require_nonempty_string("data.prepared_dir", self.prepared_dir)
        _require_nonempty_string("data.frontend", self.frontend)
        if self.frontend.lower() not in {"openjtalk", "pyopenjtalk"}:
            raise ConfigError("data.frontend must be 'openjtalk' (pyopenjtalk)")
        _require_number("data.val_ratio", self.val_ratio, minimum=0.0, maximum=1.0)
        if self.val_ratio >= 1.0:
            raise ConfigError("data.val_ratio must be smaller than 1.0")
        _require_int("data.seed", self.seed, minimum=0)
        _require_number("data.min_seconds", self.min_seconds, minimum=0.0)
        _require_number(
            "data.max_seconds", self.max_seconds, minimum=0.0, inclusive_minimum=False
        )
        if self.min_seconds >= self.max_seconds:
            raise ConfigError("data.min_seconds must be smaller than data.max_seconds")

    @property
    def validation_ratio(self) -> float:
        return self.val_ratio


@dataclass(slots=True)
class ModelConfig:
    """A compact Tacotron-style acoustic model configuration."""

    vocab_size: int = 0
    embedding_dim: int = 256
    encoder_channels: int = 256
    encoder_kernel: int = 5
    encoder_layers: int = 3
    encoder_lstm: int = 128
    prenet_dim: int = 256
    attention_rnn: int = 512
    decoder_rnn: int = 512
    attention_dim: int = 128
    location_channels: int = 32
    location_kernel: int = 31
    postnet_channels: int = 256
    postnet_kernel: int = 5
    postnet_layers: int = 5
    dropout: float = 0.5
    frames_per_step: int = 2
    max_decoder_steps: int = 1_000
    gate_threshold: float = 0.5

    def validate(self) -> None:
        _require_int("model.vocab_size", self.vocab_size, minimum=0)
        for name in (
            "embedding_dim",
            "encoder_channels",
            "encoder_kernel",
            "encoder_layers",
            "encoder_lstm",
            "prenet_dim",
            "attention_rnn",
            "decoder_rnn",
            "attention_dim",
            "location_channels",
            "location_kernel",
            "postnet_channels",
            "postnet_kernel",
            "postnet_layers",
            "frames_per_step",
            "max_decoder_steps",
        ):
            _require_int(f"model.{name}", getattr(self, name), minimum=1)
        _require_number("model.dropout", self.dropout, minimum=0.0, maximum=1.0)
        if self.dropout >= 1.0:
            raise ConfigError("model.dropout must be smaller than 1.0")
        _require_number("model.gate_threshold", self.gate_threshold, minimum=0.0, maximum=1.0)
        for name in ("encoder_kernel", "location_kernel", "postnet_kernel"):
            if getattr(self, name) % 2 == 0:
                raise ConfigError(f"model.{name} must be odd so convolution length is preserved")

    # Compatibility names used by a few textbook Tacotron implementations.
    @property
    def encoder_hidden(self) -> int:
        return self.encoder_channels

    @property
    def decoder_hidden(self) -> int:
        return self.decoder_rnn

    @property
    def encoder_conv_layers(self) -> int:
        return self.encoder_layers

    @property
    def encoder_conv_kernel(self) -> int:
        return self.encoder_kernel

    @property
    def attention_location_filters(self) -> int:
        return self.location_channels

    @property
    def attention_location_kernel(self) -> int:
        return self.location_kernel

    @property
    def encoder_kernel_size(self) -> int:
        return self.encoder_kernel

    @property
    def encoder_lstm_dim(self) -> int:
        return self.encoder_lstm

    @property
    def attention_rnn_dim(self) -> int:
        return self.attention_rnn

    @property
    def decoder_rnn_dim(self) -> int:
        return self.decoder_rnn

    @property
    def location_kernel_size(self) -> int:
        return self.location_kernel

    @property
    def postnet_kernel_size(self) -> int:
        return self.postnet_kernel


@dataclass(slots=True)
class TrainingConfig:
    """Training-loop settings with conservative defaults for a 6 GB GPU."""

    output_dir: str = "runs/tts"
    batch_size: int = 4
    epochs: int = 200
    lr: float = 1.0e-3
    weight_decay: float = 1.0e-6
    grad_clip: float = 1.0
    num_workers: int = 0
    amp: bool = True
    gate_weight: float = 0.5
    guided_attention_weight: float = 0.1
    guided_attention_sigma: float = 0.2
    log_every: int = 10
    seed: int = 42
    gradient_accumulation_steps: int = 4

    def validate(self) -> None:
        _require_nonempty_string("training.output_dir", self.output_dir)
        for name, minimum in (
            ("batch_size", 1),
            ("epochs", 1),
            ("num_workers", 0),
            ("log_every", 1),
            ("seed", 0),
            ("gradient_accumulation_steps", 1),
        ):
            _require_int(f"training.{name}", getattr(self, name), minimum=minimum)
        for name in (
            "lr",
            "grad_clip",
            "guided_attention_sigma",
        ):
            _require_number(
                f"training.{name}", getattr(self, name), minimum=0.0, inclusive_minimum=False
            )
        for name in ("weight_decay", "gate_weight", "guided_attention_weight"):
            _require_number(f"training.{name}", getattr(self, name), minimum=0.0)
        if not isinstance(self.amp, bool):
            raise ConfigError(f"training.amp must be a boolean, got {self.amp!r}")

    @property
    def learning_rate(self) -> float:
        """Alias for code which spells out ``lr``."""

        return self.lr

    @property
    def gradient_clip_norm(self) -> float:
        return self.grad_clip

    @property
    def use_amp(self) -> bool:
        return self.amp

    @property
    def gate_loss_weight(self) -> float:
        return self.gate_weight

    @property
    def log_every_steps(self) -> int:
        return self.log_every


@dataclass(slots=True)
class TTSConfig:
    """Top-level project configuration."""

    audio: AudioConfig | None = None
    data: DataConfig | None = None
    model: ModelConfig | None = None
    training: TrainingConfig | None = None

    def __post_init__(self) -> None:
        # ``default_factory`` would be the conventional spelling, but explicit
        # construction also accepts ``None`` from callers without leaking it.
        if self.audio is None:
            self.audio = AudioConfig()
        if self.data is None:
            self.data = DataConfig()
        if self.model is None:
            self.model = ModelConfig()
        if self.training is None:
            self.training = TrainingConfig()

    def validate(self) -> None:
        assert self.audio is not None
        assert self.data is not None
        assert self.model is not None
        assert self.training is not None
        self.audio.validate()
        self.data.validate()
        self.model.validate()
        self.training.validate()

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "TTSConfig":
        if not isinstance(raw, Mapping):
            raise ConfigError("configuration root must be a JSON object")
        normalized = dict(raw)
        if "train" in normalized:
            if "training" in normalized:
                raise ConfigError("use only one of 'training' and its alias 'train'")
            normalized["training"] = normalized.pop("train")
        expected = {"audio", "data", "model", "training"}
        unknown = sorted(set(normalized) - expected)
        if unknown:
            raise ConfigError(f"unknown top-level configuration keys: {', '.join(unknown)}")

        audio_raw = _mapping_section(normalized.get("audio", {}), "audio")
        data_raw = _mapping_section(normalized.get("data", {}), "data")
        model_raw = _mapping_section(normalized.get("model", {}), "model")
        training_raw = _mapping_section(normalized.get("training", {}), "training")

        audio_raw = _apply_aliases(
            audio_raw,
            {
                "win": "win_length",
                "hop": "hop_length",
                "griffin_lim_iterations": "griffin_lim_iters",
            },
            "audio",
        )
        data_raw = _apply_aliases(
            data_raw, {"validation_ratio": "val_ratio"}, "data"
        )
        model_raw = _apply_aliases(
            model_raw,
            {
                "embedding": "embedding_dim",
                "encoder_kernel_size": "encoder_kernel",
                "encoder_lstm_dim": "encoder_lstm",
                "attention_rnn_dim": "attention_rnn",
                "decoder_rnn_dim": "decoder_rnn",
                "location_kernel_size": "location_kernel",
                "postnet_kernel_size": "postnet_kernel",
            },
            "model",
        )
        training_raw = _apply_aliases(
            training_raw,
            {
                "learning_rate": "lr",
                "gradient_clip_norm": "grad_clip",
                "use_amp": "amp",
                "gate_loss_weight": "gate_weight",
                "log_every_steps": "log_every",
            },
            "training",
        )

        config = cls(
            audio=_construct(AudioConfig, audio_raw, "audio"),
            data=_construct(DataConfig, data_raw, "data"),
            model=_construct(ModelConfig, model_raw, "model"),
            training=_construct(TrainingConfig, training_raw, "training"),
        )
        config.validate()
        return config


# Short aliases keep command examples pleasant and preserve compatibility with
# early iterations of this educational project.
Config = TTSConfig
TrainConfig = TrainingConfig


_ConfigType = TypeVar("_ConfigType")


def _mapping_section(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"'{name}' must be a JSON object")
    return dict(value)


def _apply_aliases(
    raw: dict[str, Any], aliases: Mapping[str, str], section: str
) -> dict[str, Any]:
    result = dict(raw)
    for alias, canonical in aliases.items():
        if alias not in result:
            continue
        if canonical in result:
            raise ConfigError(
                f"{section}: use only one of '{canonical}' and its alias '{alias}'"
            )
        result[canonical] = result.pop(alias)
    return result


def _construct(cls: type[_ConfigType], raw: Mapping[str, Any], section: str) -> _ConfigType:
    expected = {field.name for field in fields(cls)}
    unknown = sorted(set(raw) - expected)
    if unknown:
        raise ConfigError(f"unknown {section} keys: {', '.join(unknown)}")
    try:
        return cls(**dict(raw))
    except TypeError as exc:
        raise ConfigError(f"invalid {section} configuration: {exc}") from exc


def load_config(path: str | Path) -> TTSConfig:
    """Load and validate a UTF-8 JSON configuration file."""

    config_path = Path(path)
    try:
        with config_path.open("r", encoding="utf-8-sig") as handle:
            raw = json.load(handle)
    except FileNotFoundError as exc:
        raise ConfigError(f"configuration file does not exist: {config_path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(
            f"invalid JSON in {config_path} at line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc
    except OSError as exc:
        raise ConfigError(f"could not read configuration file {config_path}: {exc}") from exc
    return TTSConfig.from_dict(raw)


def save_config(config: TTSConfig, path: str | Path) -> None:
    """Validate and atomically write ``config`` as human-readable UTF-8 JSON."""

    config.validate()
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(config.to_dict(), handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        temporary.replace(output)
    except OSError as exc:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise ConfigError(f"could not write configuration file {output}: {exc}") from exc


def write_default_config(path: str | Path, *, overwrite: bool = False) -> TTSConfig:
    """Create a validated default configuration and return it."""

    output = Path(path)
    if output.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing configuration: {output}")
    config = TTSConfig()
    save_config(config, output)
    return config


__all__ = [
    "AudioConfig",
    "Config",
    "ConfigError",
    "DataConfig",
    "ModelConfig",
    "TTSConfig",
    "TrainConfig",
    "TrainingConfig",
    "load_config",
    "save_config",
    "write_default_config",
]
