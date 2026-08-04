"""Application-facing service for the locally trained TTS model."""

from __future__ import annotations

import logging
from pathlib import Path
import threading
from typing import Mapping
from uuid import uuid4

from .synthesize import DEFAULT_MAX_TEXT_LENGTH, Synthesizer


LOGGER = logging.getLogger(__name__)


class CustomTTSService:
    """Drop-in local alternative to ``VoicevoxService``.

    ``generate_audio(text, output_path, role)`` intentionally matches the
    existing service contract.  A role can select a separate checkpoint, while
    unspecified roles fall back to the default model.

    Output files are confined to ``output_dir``.  Both ``..`` traversal and an
    existing symlink that resolves outside that directory are rejected.
    """

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        *,
        output_dir: str | Path = "static/audio",
        role_checkpoints: Mapping[str, str | Path] | None = None,
        device: str = "auto",
        max_text_length: int = DEFAULT_MAX_TEXT_LENGTH,
        max_decoder_steps: int | None = None,
        gate_threshold: float | None = None,
        griffin_lim_iters: int | None = None,
        raise_on_error: bool = False,
    ) -> None:
        if isinstance(max_text_length, bool) or not isinstance(max_text_length, int):
            raise TypeError("max_text_length must be an integer")
        if max_text_length < 1:
            raise ValueError("max_text_length must be positive")
        if checkpoint_path is None and not role_checkpoints:
            raise ValueError("checkpoint_path or role_checkpoints is required")

        self.output_dir = Path(output_dir).expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.max_text_length = max_text_length
        self.max_decoder_steps = max_decoder_steps
        self.gate_threshold = gate_threshold
        self.griffin_lim_iters = griffin_lim_iters
        self.raise_on_error = bool(raise_on_error)

        checkpoints: dict[str, Path] = {}
        if checkpoint_path is not None:
            checkpoints["default"] = Path(checkpoint_path).expanduser()
        if role_checkpoints:
            for role, path in role_checkpoints.items():
                if not isinstance(role, str) or not role:
                    raise ValueError("checkpoint role names must be non-empty strings")
                checkpoints[role] = Path(path).expanduser()
        if "default" not in checkpoints:
            # A mapping with only narrator/character is still convenient: use
            # its first model for unknown roles, matching VoicevoxService's
            # default-role behavior.
            checkpoints["default"] = next(iter(checkpoints.values()))
        self.checkpoints = checkpoints

        self._engines: dict[Path, Synthesizer] = {}
        self._engine_lock = threading.Lock()
        # Tacotron decoding mutates no parameters, but serializing calls avoids
        # GPU memory spikes and protects third-party CUDA kernels that are not
        # guaranteed to be re-entrant.
        self._inference_lock = threading.Lock()

    @staticmethod
    def _is_relative_to(path: Path, root: Path) -> bool:
        try:
            path.relative_to(root)
        except ValueError:
            return False
        return True

    def _safe_output_path(self, output_path: str | Path) -> Path:
        if not isinstance(output_path, (str, Path)):
            raise TypeError("output_path must be a string or Path")
        if isinstance(output_path, str) and "\x00" in output_path:
            raise ValueError("output_path must not contain NUL characters")
        raw = Path(output_path).expanduser()

        if raw.is_absolute():
            candidate = raw.resolve()
        else:
            # Accept either a filename relative to output_dir or a project-
            # relative spelling such as static/audio/line.wav.
            cwd_candidate = (Path.cwd() / raw).resolve()
            if self._is_relative_to(cwd_candidate, self.output_dir):
                candidate = cwd_candidate
            else:
                candidate = (self.output_dir / raw).resolve()

        if not self._is_relative_to(candidate, self.output_dir):
            raise ValueError(
                f"output_path escapes the configured audio directory: {output_path}"
            )
        if candidate == self.output_dir or candidate.suffix.lower() != ".wav":
            raise ValueError("output_path must name a .wav file")
        return candidate

    def _validate_text(self, text: str) -> None:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if "\x00" in text:
            raise ValueError("text must not contain NUL characters")
        if not text.strip():
            raise ValueError("text must not be empty")
        if len(text) > self.max_text_length:
            raise ValueError(
                f"text is too long ({len(text)} characters; "
                f"maximum {self.max_text_length})"
            )

    def _checkpoint_for_role(self, role: str) -> Path:
        if not isinstance(role, str):
            raise TypeError("role must be a string")
        return self.checkpoints.get(role, self.checkpoints["default"])

    def _engine_for_role(self, role: str) -> Synthesizer:
        checkpoint = self._checkpoint_for_role(role)
        # Resolve for cache identity, but do not require existence here; the
        # Synthesizer provides the more useful missing-checkpoint error.
        cache_key = checkpoint.resolve()
        with self._engine_lock:
            engine = self._engines.get(cache_key)
            if engine is None:
                engine = Synthesizer(
                    checkpoint,
                    device=self.device,
                    max_text_length=self.max_text_length,
                )
                self._engines[cache_key] = engine
        return engine

    def generate_audio(
        self,
        text: str,
        output_path: str | Path,
        role: str = "default",
    ) -> str | None:
        """Generate audio using the same contract as ``VoicevoxService``.

        Invalid input and unsafe paths raise immediately.  Model/runtime errors
        are logged and return ``None`` by default, just like the existing
        VOICEVOX adapter; set ``raise_on_error=True`` during development to
        receive the original exception.
        """

        self._validate_text(text)
        target = self._safe_output_path(output_path)
        checkpoint = self._checkpoint_for_role(role)
        del checkpoint  # validates role before entering the error-handling path
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.stem}.{uuid4().hex}.tmp.wav")

        try:
            with self._inference_lock:
                engine = self._engine_for_role(role)
                engine.synthesize(
                    text,
                    temporary,
                    max_decoder_steps=self.max_decoder_steps,
                    gate_threshold=self.gate_threshold,
                    griffin_lim_iters=self.griffin_lim_iters,
                )
                temporary.replace(target)
            return str(target)
        except Exception:
            temporary.unlink(missing_ok=True)
            if self.raise_on_error:
                raise
            LOGGER.exception("custom TTS synthesis failed for role %r", role)
            return None


# Descriptive aliases used in integrations and earlier examples.
FromScratchTTSService = CustomTTSService
LocalTTSService = CustomTTSService


__all__ = [
    "CustomTTSService",
    "FromScratchTTSService",
    "LocalTTSService",
]
