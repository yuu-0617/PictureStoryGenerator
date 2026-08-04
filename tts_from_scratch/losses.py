"""Masked training objectives for :mod:`tts_from_scratch.model`."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Dict

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .model import sequence_mask


def _value(config: Any, name: str, default: Any) -> Any:
    if config is None:
        return default
    if isinstance(config, Mapping) and name in config:
        return config[name]
    return getattr(config, name, default)


def _check_lengths(lengths: Tensor, batch_size: int, maximum: int, name: str) -> Tensor:
    if lengths.ndim != 1 or lengths.numel() != batch_size:
        raise ValueError(f"{name} must have shape [{batch_size}], got {tuple(lengths.shape)}")
    lengths = lengths.to(dtype=torch.long)
    if torch.any(lengths <= 0):
        raise ValueError(f"every value in {name} must be positive")
    if torch.any(lengths > maximum):
        raise ValueError(f"{name} contains a value greater than {maximum}")
    return lengths


def _match_target_time(target: Tensor, output_time: int) -> Tensor:
    if target.size(2) < output_time:
        return F.pad(target, (0, output_time - target.size(2)))
    return target[:, :, :output_time]


def masked_l1_loss(prediction: Tensor, target: Tensor, lengths: Tensor) -> Tensor:
    """Mean absolute error over valid mel bins and frames only."""

    if prediction.ndim != 3 or target.ndim != 3:
        raise ValueError("prediction and target must both have shape [B, n_mels, T]")
    if prediction.shape[:2] != target.shape[:2]:
        raise ValueError(
            "prediction and target must have identical batch and mel dimensions, "
            f"got {tuple(prediction.shape)} and {tuple(target.shape)}"
        )
    batch_size, channels, output_time = prediction.shape
    lengths = _check_lengths(
        lengths.to(device=prediction.device), batch_size, output_time, "mel_lengths"
    )
    target = _match_target_time(
        target.to(device=prediction.device, dtype=prediction.dtype), output_time
    )
    valid = sequence_mask(lengths, output_time).unsqueeze(1).to(dtype=prediction.dtype)
    absolute_error = torch.abs(prediction - target) * valid
    denominator = valid.sum() * channels
    return absolute_error.sum() / denominator.clamp_min(1.0)


def guided_attention_loss(
    alignments: Tensor,
    text_lengths: Tensor,
    decoder_lengths: Tensor,
    sigma: float = 0.2,
) -> Tensor:
    """Penalize attention mass far from the normalized text/mel diagonal.

    ``alignments`` must use ``[B, decoder_steps, text_time]`` ordering.  Both
    axes are masked, so padding has no influence on the objective.
    """

    if alignments.ndim != 3:
        raise ValueError("alignments must have shape [B, decoder_steps, text_time]")
    if sigma <= 0.0:
        raise ValueError("guided attention sigma must be positive")
    batch_size, decoder_steps, text_time = alignments.shape
    text_lengths = _check_lengths(
        text_lengths.to(device=alignments.device), batch_size, text_time, "text_lengths"
    )
    decoder_lengths = _check_lengths(
        decoder_lengths.to(device=alignments.device),
        batch_size,
        decoder_steps,
        "decoder_lengths",
    )

    dtype = alignments.dtype
    decoder_position = torch.arange(
        decoder_steps, device=alignments.device, dtype=dtype
    ).view(1, decoder_steps, 1)
    text_position = torch.arange(
        text_time, device=alignments.device, dtype=dtype
    ).view(1, 1, text_time)
    normalized_decoder = decoder_position / decoder_lengths.to(dtype=dtype).view(-1, 1, 1)
    normalized_text = text_position / text_lengths.to(dtype=dtype).view(-1, 1, 1)
    distance = normalized_decoder - normalized_text
    penalty = 1.0 - torch.exp(-(distance.square()) / (2.0 * sigma * sigma))

    valid_decoder = sequence_mask(decoder_lengths, decoder_steps).unsqueeze(2)
    valid_text = sequence_mask(text_lengths, text_time).unsqueeze(1)
    valid = (valid_decoder & valid_text).to(dtype=dtype)
    return (alignments * penalty * valid).sum() / valid.sum().clamp_min(1.0)


class TacotronLoss(nn.Module):
    """Masked mel, gate and guided-attention losses.

    ``config`` is optional and may be a model/train dataclass or mapping.  Every
    value can also be supplied explicitly, making the class convenient in small
    standalone examples and tests.
    """

    def __init__(
        self,
        config: Any = None,
        *,
        frames_per_step: int | None = None,
        mel_before_weight: float | None = None,
        mel_after_weight: float | None = None,
        gate_weight: float | None = None,
        guided_attention_weight: float | None = None,
        guided_attention_sigma: float | None = None,
    ) -> None:
        super().__init__()
        self.frames_per_step = int(
            _value(config, "frames_per_step", 1)
            if frames_per_step is None
            else frames_per_step
        )
        self.mel_before_weight = float(
            _value(config, "mel_before_weight", 1.0)
            if mel_before_weight is None
            else mel_before_weight
        )
        self.mel_after_weight = float(
            _value(config, "mel_after_weight", 1.0)
            if mel_after_weight is None
            else mel_after_weight
        )
        self.gate_weight = float(
            _value(config, "gate_weight", 1.0) if gate_weight is None else gate_weight
        )
        self.guided_attention_weight = float(
            _value(config, "guided_attention_weight", 1.0)
            if guided_attention_weight is None
            else guided_attention_weight
        )
        self.guided_attention_sigma = float(
            _value(config, "guided_attention_sigma", 0.2)
            if guided_attention_sigma is None
            else guided_attention_sigma
        )
        if self.frames_per_step <= 0:
            raise ValueError("frames_per_step must be positive")
        if self.guided_attention_sigma <= 0.0:
            raise ValueError("guided_attention_sigma must be positive")

    def forward(
        self,
        outputs: Mapping[str, Tensor],
        targets: Tensor,
        mel_lengths: Tensor,
        text_lengths: Tensor,
    ) -> Dict[str, Tensor]:
        required = {"mel_before", "mel_after", "gate_logits", "alignments"}
        missing = required.difference(outputs)
        if missing:
            raise KeyError(f"model outputs are missing keys: {sorted(missing)}")
        mel_before = outputs["mel_before"]
        mel_after = outputs["mel_after"]
        gate_logits = outputs["gate_logits"]
        alignments = outputs["alignments"]
        if mel_before.shape != mel_after.shape:
            raise ValueError("mel_before and mel_after must have the same shape")
        if gate_logits.ndim == 3 and gate_logits.size(-1) == 1:
            gate_logits = gate_logits.squeeze(-1)
        if gate_logits.ndim != 2:
            raise ValueError("gate_logits must have shape [B, decoder_steps]")
        batch_size, _, output_time = mel_before.shape
        if gate_logits.size(0) != batch_size or alignments.size(0) != batch_size:
            raise ValueError("every output must have the same batch size")
        if alignments.ndim != 3 or alignments.size(1) != gate_logits.size(1):
            raise ValueError(
                "alignments must have shape [B, decoder_steps, text_time] and "
                "use the same decoder_steps as gate_logits"
            )
        if targets.ndim != 3 or targets.size(0) != batch_size:
            raise ValueError("targets must have shape [B, n_mels, T]")
        # Validate against the unpadded target first; the prediction may have up
        # to frames_per_step-1 extra frames.
        mel_lengths = _check_lengths(
            mel_lengths.to(device=mel_before.device),
            batch_size,
            targets.size(2),
            "mel_lengths",
        )
        if torch.any(mel_lengths > output_time):
            raise ValueError("mel_lengths cannot exceed the model output time")

        before_loss = masked_l1_loss(mel_before, targets, mel_lengths)
        after_loss = masked_l1_loss(mel_after, targets, mel_lengths)

        decoder_steps = gate_logits.size(1)
        if decoder_steps <= 0 or output_time % decoder_steps != 0:
            raise ValueError("mel output time must be divisible by the number of gate steps")
        inferred_frames_per_step = output_time // decoder_steps
        # The output shape is authoritative.  This also makes a default loss
        # instance work with a model configured for r > 1.
        frames_per_step = inferred_frames_per_step
        decoder_lengths = torch.div(
            mel_lengths + frames_per_step - 1,
            frames_per_step,
            rounding_mode="floor",
        )
        if torch.any(decoder_lengths > decoder_steps):
            raise ValueError("mel_lengths require more decoder steps than gate_logits contain")
        gate_positions = torch.arange(decoder_steps, device=gate_logits.device).unsqueeze(0)
        # The stop target is one at the final valid group and at every padded
        # group after it, as in the original Tacotron 2 training objective.
        gate_targets = gate_positions >= (decoder_lengths.to(gate_logits.device).unsqueeze(1) - 1)
        gate_loss = F.binary_cross_entropy_with_logits(
            gate_logits, gate_targets.to(dtype=gate_logits.dtype)
        )

        attention_loss = guided_attention_loss(
            alignments,
            text_lengths,
            decoder_lengths.to(device=alignments.device),
            sigma=self.guided_attention_sigma,
        )
        total = (
            self.mel_before_weight * before_loss
            + self.mel_after_weight * after_loss
            + self.gate_weight * gate_loss
            + self.guided_attention_weight * attention_loss
        )
        return {
            "loss": total,
            "total_loss": total,
            "mel_before_loss": before_loss,
            "mel_after_loss": after_loss,
            "gate_loss": gate_loss,
            "guided_attention_loss": attention_loss,
        }


def tacotron_loss(
    outputs: Mapping[str, Tensor],
    targets: Tensor,
    mel_lengths: Tensor,
    text_lengths: Tensor,
    **loss_options: Any,
) -> Dict[str, Tensor]:
    """Functional convenience wrapper around :class:`TacotronLoss`."""

    return TacotronLoss(**loss_options)(outputs, targets, mel_lengths, text_lengths)


__all__ = [
    "TacotronLoss",
    "tacotron_loss",
    "masked_l1_loss",
    "guided_attention_loss",
]
