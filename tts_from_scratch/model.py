"""A compact Tacotron-style acoustic model built only with PyTorch.

The implementation is intentionally self contained: it accepts any dataclass,
``SimpleNamespace`` or mapping which exposes the attributes used by
``TacotronLite``.  This keeps the model independent from the configuration
loader while still allowing ``config.ModelConfig`` to be passed directly.

Tensor conventions
------------------
``text_ids`` is ``[batch, text_time]`` and mel tensors are
``[batch, n_mels, mel_time]``.  Decoder alignments are returned as
``[batch, decoder_steps, text_time]``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Dict, Optional, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _config_value(config: Any, names: Sequence[str], default: Any) -> Any:
    """Read the first available configuration name from an object or mapping."""

    if config is None:
        return default
    for name in names:
        if isinstance(config, Mapping) and name in config:
            return config[name]
        if hasattr(config, name):
            return getattr(config, name)
    return default


def sequence_mask(lengths: Tensor, max_length: Optional[int] = None) -> Tensor:
    """Return a boolean ``[B, T]`` mask whose valid (non-padding) values are true."""

    if lengths.ndim != 1:
        raise ValueError(f"lengths must be one-dimensional, got {tuple(lengths.shape)}")
    if max_length is None:
        if lengths.numel() == 0:
            max_length = 0
        else:
            max_length = int(lengths.max().item())
    positions = torch.arange(max_length, device=lengths.device)
    return positions.unsqueeze(0) < lengths.unsqueeze(1)


def padding_mask(lengths: Tensor, max_length: Optional[int] = None) -> Tensor:
    """Return a boolean ``[B, T]`` mask whose padding values are true."""

    return ~sequence_mask(lengths, max_length)


def _validate_lengths(lengths: Tensor, batch_size: int, max_length: int, name: str) -> Tensor:
    if lengths.ndim != 1 or lengths.numel() != batch_size:
        raise ValueError(f"{name} must have shape [{batch_size}], got {tuple(lengths.shape)}")
    lengths = lengths.to(dtype=torch.long)
    if torch.any(lengths <= 0):
        raise ValueError(f"every value in {name} must be positive")
    if torch.any(lengths > max_length):
        raise ValueError(f"{name} contains a value larger than the padded time dimension {max_length}")
    return lengths


class Encoder(nn.Module):
    """Embedding, convolution bank and bidirectional LSTM text encoder."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        channels: int,
        kernel_size: int,
        convolution_layers: int,
        lstm_dim: int,
        dropout: float,
        padding_idx: int,
    ) -> None:
        super().__init__()
        if vocab_size <= 1:
            raise ValueError("vocab_size must be greater than one")
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("encoder kernel size must be a positive odd integer")
        if convolution_layers <= 0:
            raise ValueError("encoder must contain at least one convolution")

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=math.sqrt(2.0 / (vocab_size + embedding_dim)))
        if padding_idx is not None:
            with torch.no_grad():
                self.embedding.weight[padding_idx].zero_()

        convolutions = []
        in_channels = embedding_dim
        for _ in range(convolution_layers):
            convolution = nn.Conv1d(
                in_channels,
                channels,
                kernel_size=kernel_size,
                padding=(kernel_size - 1) // 2,
                bias=False,
            )
            convolutions.append(nn.Sequential(convolution, nn.BatchNorm1d(channels)))
            in_channels = channels
        self.convolutions = nn.ModuleList(convolutions)
        self.dropout = float(dropout)
        self.lstm = nn.LSTM(
            input_size=channels,
            hidden_size=lstm_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.output_dim = lstm_dim * 2

    def forward(self, text_ids: Tensor, text_lengths: Tensor) -> Tensor:
        if text_ids.ndim != 2:
            raise ValueError(f"text_ids must have shape [B, T], got {tuple(text_ids.shape)}")
        batch_size, text_time = text_ids.shape
        text_lengths = _validate_lengths(text_lengths, batch_size, text_time, "text_lengths")
        valid = sequence_mask(text_lengths, text_time)

        # Explicit masking makes arbitrary values in the padded portion harmless;
        # callers are not required to overwrite every padded id with padding_idx.
        x = self.embedding(text_ids)
        x = x * valid.unsqueeze(-1).to(dtype=x.dtype)
        x = x.transpose(1, 2)
        convolution_mask = valid.unsqueeze(1).to(dtype=x.dtype)
        for convolution in self.convolutions:
            x = F.relu(convolution(x))
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = x * convolution_mask

        x = x.transpose(1, 2)
        packed = nn.utils.rnn.pack_padded_sequence(
            x,
            text_lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_output, _ = self.lstm(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=text_time,
        )
        return output * valid.unsqueeze(-1).to(dtype=output.dtype)


class LocationLayer(nn.Module):
    def __init__(self, location_channels: int, kernel_size: int, attention_dim: int) -> None:
        super().__init__()
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("location attention kernel size must be a positive odd integer")
        self.convolution = nn.Conv1d(
            2,
            location_channels,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            bias=False,
        )
        self.projection = nn.Linear(location_channels, attention_dim, bias=False)

    def forward(self, attention_history: Tensor) -> Tensor:
        processed = self.convolution(attention_history)
        return self.projection(processed.transpose(1, 2))


class LocationSensitiveAttention(nn.Module):
    """Additive attention augmented with previous and cumulative alignments."""

    def __init__(
        self,
        query_dim: int,
        memory_dim: int,
        attention_dim: int,
        location_channels: int,
        location_kernel_size: int,
    ) -> None:
        super().__init__()
        self.query_layer = nn.Linear(query_dim, attention_dim, bias=False)
        self.memory_layer = nn.Linear(memory_dim, attention_dim, bias=False)
        self.location_layer = LocationLayer(location_channels, location_kernel_size, attention_dim)
        self.energy_layer = nn.Linear(attention_dim, 1, bias=False)

    def process_memory(self, memory: Tensor) -> Tensor:
        return self.memory_layer(memory)

    def forward(
        self,
        query: Tensor,
        memory: Tensor,
        processed_memory: Tensor,
        previous_weights: Tensor,
        cumulative_weights: Tensor,
        memory_padding_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        history = torch.stack((previous_weights, cumulative_weights), dim=1)
        processed_location = self.location_layer(history)
        processed_query = self.query_layer(query).unsqueeze(1)
        energies = self.energy_layer(
            torch.tanh(processed_query + processed_location + processed_memory)
        ).squeeze(-1)
        # -inf yields exactly zero probability at padded text positions.  Length
        # validation in the encoder guarantees that no row is entirely masked.
        energies = energies.masked_fill(memory_padding_mask, -torch.inf)
        weights = F.softmax(energies, dim=1)
        context = torch.bmm(weights.unsqueeze(1), memory).squeeze(1)
        return context, weights


class Prenet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            (nn.Linear(input_dim, hidden_dim), nn.Linear(hidden_dim, hidden_dim))
        )
        self.dropout = float(dropout)

    def forward(self, inputs: Tensor) -> Tensor:
        x = inputs
        for layer in self.layers:
            x = F.relu(layer(x))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class Decoder(nn.Module):
    """Teacher-forced and autoregressive location-attention decoder."""

    def __init__(
        self,
        n_mels: int,
        frames_per_step: int,
        encoder_dim: int,
        prenet_dim: int,
        attention_rnn_dim: int,
        decoder_rnn_dim: int,
        attention_dim: int,
        location_channels: int,
        location_kernel_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.n_mels = n_mels
        self.frames_per_step = frames_per_step
        self.grouped_mel_dim = n_mels * frames_per_step
        self.encoder_dim = encoder_dim
        self.attention_rnn_dim = attention_rnn_dim
        self.decoder_rnn_dim = decoder_rnn_dim
        self.dropout = float(dropout)

        self.prenet = Prenet(self.grouped_mel_dim, prenet_dim, dropout)
        self.attention_rnn = nn.LSTMCell(prenet_dim + encoder_dim, attention_rnn_dim)
        self.attention = LocationSensitiveAttention(
            query_dim=attention_rnn_dim,
            memory_dim=encoder_dim,
            attention_dim=attention_dim,
            location_channels=location_channels,
            location_kernel_size=location_kernel_size,
        )
        self.decoder_rnn = nn.LSTMCell(attention_rnn_dim + encoder_dim, decoder_rnn_dim)
        projection_dim = decoder_rnn_dim + encoder_dim
        self.mel_projection = nn.Linear(projection_dim, self.grouped_mel_dim)
        self.gate_projection = nn.Linear(projection_dim, 1)

    def _initial_state(self, memory: Tensor, memory_padding_mask: Tensor) -> Dict[str, Tensor]:
        batch_size, text_time, _ = memory.shape
        zeros = memory.new_zeros
        return {
            "attention_hidden": zeros(batch_size, self.attention_rnn_dim),
            "attention_cell": zeros(batch_size, self.attention_rnn_dim),
            "decoder_hidden": zeros(batch_size, self.decoder_rnn_dim),
            "decoder_cell": zeros(batch_size, self.decoder_rnn_dim),
            "attention_context": zeros(batch_size, self.encoder_dim),
            "attention_weights": zeros(batch_size, text_time),
            "attention_weights_cumulative": zeros(batch_size, text_time),
            "processed_memory": self.attention.process_memory(memory),
            "memory_padding_mask": memory_padding_mask,
        }

    def _decode_step(
        self,
        decoder_input: Tensor,
        memory: Tensor,
        state: Dict[str, Tensor],
    ) -> tuple[Tensor, Tensor, Tensor, Dict[str, Tensor]]:
        prenet_output = self.prenet(decoder_input)
        attention_rnn_input = torch.cat((prenet_output, state["attention_context"]), dim=-1)
        attention_hidden, attention_cell = self.attention_rnn(
            attention_rnn_input,
            (state["attention_hidden"], state["attention_cell"]),
        )
        attention_hidden = F.dropout(
            attention_hidden, p=self.dropout, training=self.training
        )
        attention_context, attention_weights = self.attention(
            attention_hidden,
            memory,
            state["processed_memory"],
            state["attention_weights"],
            state["attention_weights_cumulative"],
            state["memory_padding_mask"].to(dtype=torch.bool),
        )

        decoder_rnn_input = torch.cat((attention_hidden, attention_context), dim=-1)
        decoder_hidden, decoder_cell = self.decoder_rnn(
            decoder_rnn_input,
            (state["decoder_hidden"], state["decoder_cell"]),
        )
        decoder_hidden = F.dropout(decoder_hidden, p=self.dropout, training=self.training)
        projection_input = torch.cat((decoder_hidden, attention_context), dim=-1)
        mel_output = self.mel_projection(projection_input)
        gate_logit = self.gate_projection(projection_input).squeeze(-1)

        next_state = {
            **state,
            "attention_hidden": attention_hidden,
            "attention_cell": attention_cell,
            "decoder_hidden": decoder_hidden,
            "decoder_cell": decoder_cell,
            "attention_context": attention_context,
            "attention_weights": attention_weights,
            "attention_weights_cumulative": (
                state["attention_weights_cumulative"] + attention_weights
            ),
        }
        return mel_output, gate_logit, attention_weights, next_state

    def _parse_outputs(
        self,
        mel_outputs: list[Tensor],
        gate_outputs: list[Tensor],
        alignments: list[Tensor],
    ) -> tuple[Tensor, Tensor, Tensor]:
        if not mel_outputs:
            raise RuntimeError("decoder produced no frames")
        grouped = torch.stack(mel_outputs, dim=1)
        batch_size, steps, _ = grouped.shape
        mel = grouped.reshape(batch_size, steps * self.frames_per_step, self.n_mels)
        mel = mel.transpose(1, 2).contiguous()
        gate = torch.stack(gate_outputs, dim=1)
        alignment = torch.stack(alignments, dim=1)
        return mel, gate, alignment

    def forward(
        self,
        memory: Tensor,
        memory_padding_mask: Tensor,
        target_mels: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        batch_size, n_mels, mel_time = target_mels.shape
        if n_mels != self.n_mels:
            raise ValueError(f"expected {self.n_mels} mel channels, got {n_mels}")
        if mel_time % self.frames_per_step != 0:
            raise ValueError("target_mels time must be padded to a multiple of frames_per_step")

        decoder_targets = target_mels.transpose(1, 2).contiguous().reshape(
            batch_size, mel_time // self.frames_per_step, self.grouped_mel_dim
        )
        go_frame = target_mels.new_zeros(batch_size, self.grouped_mel_dim)
        decoder_inputs = torch.cat((go_frame.unsqueeze(1), decoder_targets[:, :-1]), dim=1)
        state = self._initial_state(memory, memory_padding_mask)
        mel_outputs: list[Tensor] = []
        gate_outputs: list[Tensor] = []
        alignments: list[Tensor] = []
        for step in range(decoder_inputs.size(1)):
            mel, gate, alignment, state = self._decode_step(
                decoder_inputs[:, step], memory, state
            )
            mel_outputs.append(mel)
            gate_outputs.append(gate)
            alignments.append(alignment)
        return self._parse_outputs(mel_outputs, gate_outputs, alignments)

    def inference(
        self,
        memory: Tensor,
        memory_padding_mask: Tensor,
        max_decoder_steps: int,
        gate_threshold: float,
        min_decoder_steps: int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if max_decoder_steps <= 0:
            raise ValueError("max_decoder_steps must be positive")
        if min_decoder_steps <= 0 or min_decoder_steps > max_decoder_steps:
            raise ValueError("min_decoder_steps must be in [1, max_decoder_steps]")
        batch_size = memory.size(0)
        decoder_input = memory.new_zeros(batch_size, self.grouped_mel_dim)
        state = self._initial_state(memory, memory_padding_mask)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=memory.device)
        output_lengths = torch.zeros(batch_size, dtype=torch.long, device=memory.device)
        mel_outputs: list[Tensor] = []
        gate_outputs: list[Tensor] = []
        alignments: list[Tensor] = []

        for step in range(max_decoder_steps):
            mel, gate, alignment, state = self._decode_step(decoder_input, memory, state)
            mel_outputs.append(mel)
            gate_outputs.append(gate)
            alignments.append(alignment)

            can_stop = step + 1 >= min_decoder_steps
            predicted_finished = torch.sigmoid(gate) >= gate_threshold
            if not can_stop:
                predicted_finished = torch.zeros_like(predicted_finished)
            newly_finished = (~finished) & predicted_finished
            output_lengths = torch.where(
                newly_finished,
                torch.full_like(output_lengths, (step + 1) * self.frames_per_step),
                output_lengths,
            )
            finished = finished | predicted_finished
            if bool(torch.all(finished)):
                break
            # Feeding the whole projected group preserves the same frame order as
            # teacher forcing. Finished examples receive zeros while the remaining
            # batch members continue decoding.
            decoder_input = torch.where(finished.unsqueeze(1), torch.zeros_like(mel), mel)

        mel, gate, alignment = self._parse_outputs(mel_outputs, gate_outputs, alignments)
        generated_length = mel.size(2)
        output_lengths = torch.where(
            output_lengths == 0,
            torch.full_like(output_lengths, generated_length),
            output_lengths,
        )
        return mel, gate, alignment, output_lengths


class Postnet(nn.Module):
    """Convolutional residual predictor operating on the initial mel output."""

    def __init__(
        self,
        n_mels: int,
        channels: int,
        kernel_size: int,
        layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if layers < 2:
            raise ValueError("postnet_layers must be at least two")
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("postnet kernel size must be a positive odd integer")
        modules = []
        for index in range(layers):
            input_channels = n_mels if index == 0 else channels
            output_channels = n_mels if index == layers - 1 else channels
            convolution = nn.Conv1d(
                input_channels,
                output_channels,
                kernel_size=kernel_size,
                padding=(kernel_size - 1) // 2,
                bias=False,
            )
            modules.append(nn.Sequential(convolution, nn.BatchNorm1d(output_channels)))
        self.layers = nn.ModuleList(modules)
        self.dropout = float(dropout)

    def forward(self, mel: Tensor) -> Tensor:
        x = mel
        final_index = len(self.layers) - 1
        for index, layer in enumerate(self.layers):
            x = layer(x)
            if index != final_index:
                x = torch.tanh(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class TacotronLite(nn.Module):
    """A small, readable Tacotron-like acoustic model.

    Args:
        vocab_size: Number of frontend token ids including padding.
        n_mels: Number of mel-spectrogram frequency bins.
        config: A ``ModelConfig``-like object or mapping.  Attribute aliases are
            accepted for the ``*_dim``/short names used by early configs.
        padding_idx: Text token id reserved for padding.
    """

    def __init__(
        self,
        vocab_size: int,
        n_mels: int,
        config: Any = None,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()
        if n_mels <= 0:
            raise ValueError("n_mels must be positive")
        self.n_mels = int(n_mels)
        self.padding_idx = int(padding_idx)

        embedding_dim = int(_config_value(config, ("embedding_dim",), 256))
        encoder_channels = int(_config_value(config, ("encoder_channels",), 256))
        encoder_kernel = int(
            _config_value(config, ("encoder_kernel_size", "encoder_kernel"), 5)
        )
        encoder_layers = int(_config_value(config, ("encoder_layers",), 3))
        encoder_lstm = int(
            _config_value(config, ("encoder_lstm_dim", "encoder_lstm"), 128)
        )
        prenet_dim = int(_config_value(config, ("prenet_dim",), 256))
        attention_rnn = int(
            _config_value(config, ("attention_rnn_dim", "attention_rnn"), 512)
        )
        decoder_rnn = int(
            _config_value(config, ("decoder_rnn_dim", "decoder_rnn"), 512)
        )
        attention_dim = int(_config_value(config, ("attention_dim",), 128))
        location_channels = int(_config_value(config, ("location_channels",), 32))
        location_kernel = int(
            _config_value(config, ("location_kernel_size", "location_kernel"), 31)
        )
        postnet_channels = int(_config_value(config, ("postnet_channels",), 256))
        postnet_kernel = int(
            _config_value(config, ("postnet_kernel_size", "postnet_kernel"), 5)
        )
        postnet_layers = int(_config_value(config, ("postnet_layers",), 5))
        dropout = float(_config_value(config, ("dropout",), 0.5))
        self.frames_per_step = int(_config_value(config, ("frames_per_step",), 1))
        self.max_decoder_steps = int(_config_value(config, ("max_decoder_steps",), 1000))
        self.gate_threshold = float(_config_value(config, ("gate_threshold",), 0.5))
        self.min_decoder_steps = int(_config_value(config, ("min_decoder_steps",), 1))
        if self.frames_per_step <= 0:
            raise ValueError("frames_per_step must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.encoder = Encoder(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            channels=encoder_channels,
            kernel_size=encoder_kernel,
            convolution_layers=encoder_layers,
            lstm_dim=encoder_lstm,
            dropout=dropout,
            padding_idx=padding_idx,
        )
        self.decoder = Decoder(
            n_mels=n_mels,
            frames_per_step=self.frames_per_step,
            encoder_dim=self.encoder.output_dim,
            prenet_dim=prenet_dim,
            attention_rnn_dim=attention_rnn,
            decoder_rnn_dim=decoder_rnn,
            attention_dim=attention_dim,
            location_channels=location_channels,
            location_kernel_size=location_kernel,
            dropout=dropout,
        )
        self.postnet = Postnet(
            n_mels=n_mels,
            channels=postnet_channels,
            kernel_size=postnet_kernel,
            layers=postnet_layers,
            dropout=dropout,
        )

    def _pad_and_mask_targets(self, mels: Tensor, mel_lengths: Tensor) -> Tensor:
        batch_size, _, mel_time = mels.shape
        valid = sequence_mask(mel_lengths, mel_time).unsqueeze(1).to(dtype=mels.dtype)
        mels = mels * valid
        remainder = mel_time % self.frames_per_step
        if remainder:
            mels = F.pad(mels, (0, self.frames_per_step - remainder))
        return mels

    @staticmethod
    def _mask_mel(mel: Tensor, lengths: Tensor) -> Tensor:
        valid = sequence_mask(lengths, mel.size(2)).unsqueeze(1).to(dtype=mel.dtype)
        return mel * valid

    def forward(
        self,
        text_ids: Tensor,
        text_lengths: Tensor,
        mels: Tensor,
        mel_lengths: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        if mels.ndim != 3:
            raise ValueError(f"mels must have shape [B, n_mels, T], got {tuple(mels.shape)}")
        batch_size, n_mels, mel_time = mels.shape
        if text_ids.size(0) != batch_size:
            raise ValueError("text_ids and mels must have the same batch size")
        if n_mels != self.n_mels:
            raise ValueError(f"expected {self.n_mels} mel channels, got {n_mels}")
        text_lengths = _validate_lengths(
            text_lengths.to(device=text_ids.device), batch_size, text_ids.size(1), "text_lengths"
        )
        if mel_lengths is None:
            mel_lengths = torch.full(
                (batch_size,), mel_time, dtype=torch.long, device=mels.device
            )
        else:
            mel_lengths = _validate_lengths(
                mel_lengths.to(device=mels.device), batch_size, mel_time, "mel_lengths"
            )

        memory = self.encoder(text_ids, text_lengths)
        memory_pad = padding_mask(text_lengths, text_ids.size(1))
        decoder_targets = self._pad_and_mask_targets(mels, mel_lengths)
        mel_before, gate_logits, alignments = self.decoder(
            memory, memory_pad, decoder_targets
        )
        mel_before = self._mask_mel(mel_before, mel_lengths)
        mel_after = self._mask_mel(mel_before + self.postnet(mel_before), mel_lengths)
        return {
            "mel_before": mel_before,
            "mel_after": mel_after,
            "gate_logits": gate_logits,
            "alignments": alignments,
            "output_lengths": mel_lengths,
        }

    @torch.no_grad()
    def inference(
        self,
        text_ids: Tensor,
        text_lengths: Tensor,
        max_decoder_steps: Optional[int] = None,
        gate_threshold: Optional[float] = None,
        min_decoder_steps: Optional[int] = None,
    ) -> Dict[str, Tensor]:
        """Generate mel frames until every item emits its stop gate or the limit."""

        if text_ids.ndim != 2:
            raise ValueError(f"text_ids must have shape [B, T], got {tuple(text_ids.shape)}")
        batch_size, text_time = text_ids.shape
        text_lengths = _validate_lengths(
            text_lengths.to(device=text_ids.device), batch_size, text_time, "text_lengths"
        )
        maximum = self.max_decoder_steps if max_decoder_steps is None else int(max_decoder_steps)
        threshold = self.gate_threshold if gate_threshold is None else float(gate_threshold)
        minimum = self.min_decoder_steps if min_decoder_steps is None else int(min_decoder_steps)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("gate_threshold must be in [0, 1]")

        memory = self.encoder(text_ids, text_lengths)
        memory_pad = padding_mask(text_lengths, text_time)
        mel_before, gate_logits, alignments, output_lengths = self.decoder.inference(
            memory,
            memory_pad,
            max_decoder_steps=maximum,
            gate_threshold=threshold,
            min_decoder_steps=minimum,
        )
        mel_before = self._mask_mel(mel_before, output_lengths)
        mel_after = self._mask_mel(
            mel_before + self.postnet(mel_before), output_lengths
        )
        return {
            "mel_before": mel_before,
            "mel_after": mel_after,
            "gate_logits": gate_logits,
            "alignments": alignments,
            "output_lengths": output_lengths,
        }


__all__ = [
    "TacotronLite",
    "Encoder",
    "Decoder",
    "Postnet",
    "LocationSensitiveAttention",
    "sequence_mask",
    "padding_mask",
]
