"""Synthesize Japanese speech from a state-dict checkpoint.

This baseline predicts a log-mel spectrogram with ``TacotronLite`` and turns it
back into a waveform with the project's torch-only Griffin-Lim implementation.
The result is always written as an uncompressed PCM16 WAV.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping, Sequence

# Import NumPy before PyTorch on Windows.  Some conda distributions otherwise
# load a second Intel OpenMP runtime when ``audio`` imports NumPy afterwards.
import numpy as np  # noqa: F401
import torch
from torch import Tensor

from .audio import mel_to_wav, save_wav
from .config import TTSConfig
from .frontend import JapaneseFrontend, Vocabulary, normalize_text
from .model import TacotronLite


DEFAULT_MAX_TEXT_LENGTH = 500


def resolve_device(requested: str | torch.device | None = "auto") -> torch.device:
    if isinstance(requested, torch.device):
        result = requested
    else:
        name = (requested or "auto").strip().lower()
        if name == "auto":
            if torch.cuda.is_available():
                name = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                name = "mps"
            else:
                name = "cpu"
        result = torch.device(name)
    if result.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but this PyTorch build cannot use CUDA")
    if result.type == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS was requested, but it is not available")
    return result


def load_inference_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> Mapping[str, Any]:
    """Load a checkpoint through the restricted weights-only unpickler."""

    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {checkpoint_path}")
    checkpoint = torch.load(
        checkpoint_path,
        map_location=map_location,
        weights_only=True,
    )
    if not isinstance(checkpoint, Mapping):
        raise TypeError("checkpoint root must be a mapping")
    missing = [
        key
        for key in ("model_state_dict", "config", "vocab")
        if key not in checkpoint
    ]
    if missing:
        raise KeyError(f"checkpoint is missing: {', '.join(missing)}")
    return checkpoint


def vocabulary_from_checkpoint(raw: Any) -> Vocabulary:
    """Rebuild :class:`Vocabulary` from primitive checkpoint values."""

    if isinstance(raw, (list, tuple)) and all(isinstance(item, str) for item in raw):
        return Vocabulary(list(raw))
    if not isinstance(raw, Mapping):
        raise TypeError("checkpoint vocab must be a mapping or a token list")

    tokens = raw.get("id_to_token", raw.get("tokens"))
    if isinstance(tokens, (list, tuple)) and all(
        isinstance(item, str) for item in tokens
    ):
        return Vocabulary(list(tokens))

    token_to_id = raw.get("token_to_id")
    if not isinstance(token_to_id, Mapping):
        raise TypeError(
            "checkpoint vocab must contain id_to_token, tokens, or token_to_id"
        )
    normalized: list[tuple[str, int]] = []
    for token, index in token_to_id.items():
        if not isinstance(token, str) or isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("checkpoint token_to_id contains an invalid entry")
        normalized.append((token, index))
    normalized.sort(key=lambda pair: pair[1])
    expected_ids = list(range(len(normalized)))
    actual_ids = [index for _, index in normalized]
    if actual_ids != expected_ids:
        raise ValueError("checkpoint token ids must be contiguous and start at zero")
    return Vocabulary([token for token, _ in normalized])


def _output_value(outputs: Any, *names: str) -> Any:
    if isinstance(outputs, Mapping):
        for name in names:
            if name in outputs:
                return outputs[name]
    for name in names:
        if hasattr(outputs, name):
            return getattr(outputs, name)
    return None


def _validate_text(text: str, max_text_length: int) -> str:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if isinstance(max_text_length, bool) or not isinstance(max_text_length, int):
        raise TypeError("max_text_length must be an integer")
    if max_text_length < 1:
        raise ValueError("max_text_length must be positive")
    if "\x00" in text:
        raise ValueError("text must not contain NUL characters")
    if len(text) > max_text_length:
        raise ValueError(
            f"text is too long ({len(text)} characters; maximum {max_text_length})"
        )
    return normalize_text(text)


class Synthesizer:
    """A loaded checkpoint ready for repeated, single-utterance inference."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        device: str | torch.device | None = "auto",
        max_text_length: int = DEFAULT_MAX_TEXT_LENGTH,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.device = resolve_device(device)
        if isinstance(max_text_length, bool) or not isinstance(max_text_length, int):
            raise TypeError("max_text_length must be an integer")
        if max_text_length < 1:
            raise ValueError("max_text_length must be positive")
        self.max_text_length = max_text_length

        checkpoint = load_inference_checkpoint(
            self.checkpoint_path,
            map_location="cpu",
        )
        raw_config = checkpoint["config"]
        if not isinstance(raw_config, Mapping):
            raise TypeError("checkpoint config must be a mapping")
        self.config = TTSConfig.from_dict(raw_config)
        self.vocabulary = vocabulary_from_checkpoint(checkpoint["vocab"])
        self.frontend = JapaneseFrontend(self.vocabulary)
        assert self.config.audio is not None
        assert self.config.model is not None
        self.config.model.vocab_size = len(self.vocabulary)

        self.model = TacotronLite(
            vocab_size=len(self.vocabulary),
            n_mels=self.config.audio.n_mels,
            config=self.config.model,
            padding_idx=self.vocabulary.pad_id,
        )
        state_dict = checkpoint["model_state_dict"]
        if not isinstance(state_dict, Mapping):
            raise TypeError("checkpoint model_state_dict must be a mapping")
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()

    def text_to_mel(
        self,
        text: str,
        *,
        max_decoder_steps: int | None = None,
        gate_threshold: float | None = None,
        min_decoder_steps: int = 1,
    ) -> Tensor:
        """Autoregressively predict one ``[n_mels, frames]`` spectrogram."""

        normalized = _validate_text(text, self.max_text_length)
        token_ids = self.frontend.encode(normalized)
        if not token_ids:
            raise ValueError("the frontend produced no token ids")
        text_tensor = torch.tensor(
            token_ids,
            dtype=torch.long,
            device=self.device,
        ).unsqueeze(0)
        text_lengths = torch.tensor(
            [len(token_ids)],
            dtype=torch.long,
            device=self.device,
        )

        self.model.eval()
        with torch.inference_mode():
            outputs = self.model.inference(
                text_tensor,
                text_lengths,
                max_decoder_steps=max_decoder_steps,
                gate_threshold=gate_threshold,
                min_decoder_steps=min_decoder_steps,
            )
            mel = _output_value(
                outputs,
                "mel_after",
                "mel_outputs_postnet",
                "mel_postnet",
                "mel_before",
            )
            if not isinstance(mel, Tensor):
                raise TypeError("model inference output does not contain a mel Tensor")
            if mel.ndim != 3 or mel.size(0) != 1:
                raise ValueError(
                    f"expected inference mel shape [1, n_mels, T], got {tuple(mel.shape)}"
                )
            lengths = _output_value(outputs, "output_lengths", "mel_lengths")
            frame_count = mel.size(2)
            if isinstance(lengths, Tensor) and lengths.numel() >= 1:
                frame_count = int(lengths.reshape(-1)[0].item())
                frame_count = max(1, min(frame_count, mel.size(2)))
            result = mel[0, :, :frame_count].float().cpu().contiguous()
        return result

    def synthesize(
        self,
        text: str,
        output_path: str | Path,
        *,
        max_decoder_steps: int | None = None,
        gate_threshold: float | None = None,
        min_decoder_steps: int = 1,
        griffin_lim_iters: int | None = None,
        griffin_lim_seed: int = 0,
    ) -> Path:
        """Generate and save a mono PCM16 WAV, returning its path."""

        output = Path(output_path)
        if output.suffix.lower() != ".wav":
            raise ValueError("output_path must end in .wav")
        mel = self.text_to_mel(
            text,
            max_decoder_steps=max_decoder_steps,
            gate_threshold=gate_threshold,
            min_decoder_steps=min_decoder_steps,
        )
        assert self.config.audio is not None
        # Griffin-Lim is deliberately kept inside inference_mode: this path is
        # synthesis-only and must never retain an autograd graph.
        with torch.inference_mode():
            waveform = mel_to_wav(
                mel,
                self.config.audio,
                iterations=griffin_lim_iters,
                seed=griffin_lim_seed,
                peak_normalize=True,
            )
        save_wav(output, waveform, self.config.audio.sample_rate)
        return output


def synthesize(
    checkpoint_path: str | Path,
    text: str,
    output_path: str | Path,
    *,
    device: str | torch.device | None = "auto",
    max_text_length: int = DEFAULT_MAX_TEXT_LENGTH,
    max_decoder_steps: int | None = None,
    gate_threshold: float | None = None,
    griffin_lim_iters: int | None = None,
) -> Path:
    """One-shot convenience wrapper around :class:`Synthesizer`."""

    engine = Synthesizer(
        checkpoint_path,
        device=device,
        max_text_length=max_text_length,
    )
    return engine.synthesize(
        text,
        output_path,
        max_decoder_steps=max_decoder_steps,
        gate_threshold=gate_threshold,
        griffin_lim_iters=griffin_lim_iters,
    )


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Synthesize a PCM16 WAV with a trained from-scratch TTS model"
    )
    parser.add_argument("--checkpoint", required=True, help="best.pt or latest.pt")
    text_group = parser.add_mutually_exclusive_group(required=True)
    text_group.add_argument("--text", help="Japanese text to read")
    text_group.add_argument("--text-file", help="UTF-8 file containing text to read")
    parser.add_argument("--output", required=True, help="output .wav path")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, or mps")
    parser.add_argument(
        "--max-text-length",
        type=int,
        default=DEFAULT_MAX_TEXT_LENGTH,
        help=f"input character limit (default: {DEFAULT_MAX_TEXT_LENGTH})",
    )
    parser.add_argument("--max-decoder-steps", type=int)
    parser.add_argument("--gate-threshold", type=float)
    parser.add_argument("--griffin-lim-iters", type=int)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)
    text = args.text
    if args.text_file is not None:
        text = Path(args.text_file).read_text(encoding="utf-8-sig")
    assert text is not None
    output = synthesize(
        args.checkpoint,
        text,
        args.output,
        device=args.device,
        max_text_length=args.max_text_length,
        max_decoder_steps=args.max_decoder_steps,
        gate_threshold=args.gate_threshold,
        griffin_lim_iters=args.griffin_lim_iters,
    )
    print(f"audio written: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_MAX_TEXT_LENGTH",
    "Synthesizer",
    "load_inference_checkpoint",
    "resolve_device",
    "synthesize",
    "vocabulary_from_checkpoint",
]
