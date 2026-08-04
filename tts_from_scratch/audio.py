"""PCM16 WAV I/O and torch-only mel-spectrogram utilities."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import wave

import numpy as np
import torch
from torch import Tensor

from .config import AudioConfig


class AudioError(ValueError):
    """Raised when an audio file or tensor violates the expected format."""


@dataclass(frozen=True, slots=True)
class WavInfo:
    sample_rate: int
    num_frames: int
    num_channels: int
    sample_width: int

    @property
    def duration_seconds(self) -> float:
        return self.num_frames / self.sample_rate


def inspect_wav(path: str | Path) -> WavInfo:
    """Read a WAV header without decoding sample data."""

    wav_path = Path(path)
    try:
        with wave.open(str(wav_path), "rb") as handle:
            if handle.getcomptype() != "NONE":
                raise AudioError(
                    f"compressed WAV is unsupported ({handle.getcomptype()}): {wav_path}"
                )
            info = WavInfo(
                sample_rate=handle.getframerate(),
                num_frames=handle.getnframes(),
                num_channels=handle.getnchannels(),
                sample_width=handle.getsampwidth(),
            )
    except FileNotFoundError as exc:
        raise AudioError(f"WAV file does not exist: {wav_path}") from exc
    except (OSError, EOFError, wave.Error) as exc:
        raise AudioError(f"could not read WAV header {wav_path}: {exc}") from exc
    if info.sample_rate <= 0 or info.num_frames <= 0 or info.num_channels <= 0:
        raise AudioError(f"WAV has an invalid or empty header: {wav_path}")
    if info.sample_width != 2:
        raise AudioError(
            f"WAV must contain 16-bit PCM (sample width 2), got {info.sample_width}: {wav_path}"
        )
    return info


def load_wav(
    path: str | Path,
    target_sample_rate: int | None = None,
    *,
    mono: bool = True,
) -> tuple[Tensor, int]:
    """Decode an uncompressed PCM16 WAV into a float32 torch tensor.

    Args:
        path: Input WAV path.
        target_sample_rate: When supplied, linearly resample to this rate.
        mono: Average all channels.  With ``False``, return ``[channels, time]``.

    Returns:
        ``(waveform, sample_rate)`` where samples are in ``[-1, 1]``.
    """

    wav_path = Path(path)
    info = inspect_wav(wav_path)
    try:
        with wave.open(str(wav_path), "rb") as handle:
            raw = handle.readframes(info.num_frames)
    except (OSError, EOFError, wave.Error) as exc:
        raise AudioError(f"could not decode WAV {wav_path}: {exc}") from exc

    expected_bytes = info.num_frames * info.num_channels * info.sample_width
    if len(raw) != expected_bytes:
        raise AudioError(
            f"truncated WAV data in {wav_path}: expected {expected_bytes} bytes, got {len(raw)}"
        )
    # Copy because torch warns about the read-only view returned by frombuffer.
    pcm = np.frombuffer(raw, dtype="<i2").copy().reshape(info.num_frames, info.num_channels)
    waveform = torch.from_numpy(pcm.astype(np.float32)).transpose(0, 1).div_(32768.0)
    if mono:
        waveform = waveform.mean(dim=0)
    if target_sample_rate is not None:
        if isinstance(target_sample_rate, bool) or not isinstance(target_sample_rate, int):
            raise AudioError("target_sample_rate must be an integer")
        if target_sample_rate <= 0:
            raise AudioError("target_sample_rate must be positive")
        if target_sample_rate != info.sample_rate:
            waveform = resample(waveform, info.sample_rate, target_sample_rate)
        return waveform.contiguous(), target_sample_rate
    return waveform.contiguous(), info.sample_rate


def save_wav(path: str | Path, waveform: Tensor | np.ndarray, sample_rate: int) -> None:
    """Atomically write mono or multi-channel float samples as PCM16 WAV."""

    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise AudioError(f"sample_rate must be a positive integer, got {sample_rate!r}")
    samples = torch.as_tensor(waveform, dtype=torch.float32).detach().cpu()
    if samples.ndim == 1:
        samples = samples.unsqueeze(0)
    elif samples.ndim != 2:
        raise AudioError("waveform must have shape [time] or [channels, time]")
    if samples.shape[0] < 1 or samples.shape[1] < 1:
        raise AudioError("waveform must not be empty")
    if not torch.isfinite(samples).all():
        raise AudioError("waveform contains NaN or infinity")

    # Match common PCM conversion: +1 maps to 32767 and -1 maps to -32768.
    samples = samples.clamp(-1.0, 1.0)
    pcm = torch.where(samples >= 0, samples * 32767.0, samples * 32768.0)
    interleaved = pcm.round().to(torch.int16).transpose(0, 1).contiguous().numpy()

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    try:
        with wave.open(str(temporary), "wb") as handle:
            handle.setnchannels(samples.shape[0])
            handle.setsampwidth(2)
            handle.setframerate(sample_rate)
            handle.writeframes(interleaved.astype("<i2", copy=False).tobytes())
        temporary.replace(output)
    except (OSError, wave.Error) as exc:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise AudioError(f"could not write WAV {output}: {exc}") from exc


def resample(waveform: Tensor, original_rate: int, target_rate: int) -> Tensor:
    """Linearly resample ``[time]`` or ``[channels, time]`` audio using torch."""

    for name, rate in (("original_rate", original_rate), ("target_rate", target_rate)):
        if isinstance(rate, bool) or not isinstance(rate, int) or rate <= 0:
            raise AudioError(f"{name} must be a positive integer")
    samples = torch.as_tensor(waveform)
    if samples.ndim not in (1, 2) or samples.shape[-1] == 0:
        raise AudioError("waveform must have shape [time] or [channels, time] and be non-empty")
    if original_rate == target_rate:
        return samples.clone()
    new_length = max(1, int(round(samples.shape[-1] * target_rate / original_rate)))
    leading_shape = samples.shape[:-1]
    flattened = samples.reshape(-1, 1, samples.shape[-1]).to(torch.float32)
    result = torch.nn.functional.interpolate(
        flattened, size=new_length, mode="linear", align_corners=False
    )
    return result.reshape(*leading_shape, new_length).to(samples.dtype)


def hz_to_mel(frequency: Tensor | float) -> Tensor:
    """Convert Hz to the HTK mel scale."""

    value = torch.as_tensor(frequency)
    return 2595.0 * torch.log10(1.0 + value / 700.0)


def mel_to_hz(mel: Tensor | float) -> Tensor:
    """Convert HTK mel values to Hz."""

    value = torch.as_tensor(mel)
    return 700.0 * (torch.pow(10.0, value / 2595.0) - 1.0)


def mel_filterbank(
    config: AudioConfig,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Build a triangular matrix with shape ``[n_mels, n_fft // 2 + 1]``."""

    config.validate()
    if not dtype.is_floating_point:
        raise AudioError("mel filterbank dtype must be floating point")
    frequencies = torch.linspace(
        0.0,
        config.sample_rate / 2,
        config.n_fft // 2 + 1,
        device=device,
        dtype=dtype,
    )
    mel_edges = torch.linspace(
        hz_to_mel(float(config.f_min)).item(),
        hz_to_mel(float(config.f_max)).item(),
        config.n_mels + 2,
        device=device,
        dtype=dtype,
    )
    hz_edges = mel_to_hz(mel_edges)
    lower = hz_edges[:-2, None]
    center = hz_edges[1:-1, None]
    upper = hz_edges[2:, None]
    tiny = torch.finfo(dtype).eps
    rising = (frequencies[None, :] - lower) / (center - lower).clamp_min(tiny)
    falling = (upper - frequencies[None, :]) / (upper - center).clamp_min(tiny)
    filters = torch.minimum(rising, falling).clamp_min(0.0)
    if torch.any(filters.sum(dim=1) <= 0):
        raise AudioError(
            "one or more mel filters are empty; reduce n_mels or increase n_fft/sample_rate"
        )
    return filters


def stft_magnitude(waveform: Tensor | np.ndarray, config: AudioConfig) -> Tensor:
    """Compute a magnitude STFT with shape ``[frequency, frame]``."""

    config.validate()
    samples = torch.as_tensor(waveform, dtype=torch.float32)
    if samples.ndim == 2:
        samples = samples.mean(dim=0)
    if samples.ndim != 1 or samples.numel() == 0:
        raise AudioError("waveform must be non-empty with shape [time] or [channels, time]")
    if not torch.isfinite(samples).all():
        raise AudioError("waveform contains NaN or infinity")
    window = torch.hann_window(config.win_length, device=samples.device, dtype=samples.dtype)
    spectrum = torch.stft(
        samples,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.win_length,
        window=window,
        center=True,
        pad_mode="constant",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    return spectrum.abs()


def mel_spectrogram(waveform: Tensor | np.ndarray, config: AudioConfig) -> Tensor:
    """Return a natural-log magnitude mel spectrogram ``[n_mels, frames]``."""

    magnitude = stft_magnitude(waveform, config)
    filters = mel_filterbank(config, device=magnitude.device, dtype=magnitude.dtype)
    mel = filters @ magnitude
    return torch.log(mel.clamp_min(config.mel_floor))


def wav_to_mel(waveform: Tensor | np.ndarray, config: AudioConfig) -> Tensor:
    """Alias for :func:`mel_spectrogram`."""

    return mel_spectrogram(waveform, config)


def griffin_lim(
    magnitude: Tensor,
    config: AudioConfig,
    *,
    length: int | None = None,
    iterations: int | None = None,
    seed: int = 0,
) -> Tensor:
    """Estimate a waveform from a linear-frequency magnitude spectrogram."""

    config.validate()
    magnitude = torch.as_tensor(magnitude, dtype=torch.float32)
    expected_bins = config.n_fft // 2 + 1
    if magnitude.ndim != 2 or magnitude.shape[0] != expected_bins or magnitude.shape[1] < 1:
        raise AudioError(
            f"magnitude must have shape [{expected_bins}, frames], got {tuple(magnitude.shape)}"
        )
    if not torch.isfinite(magnitude).all() or torch.any(magnitude < 0):
        raise AudioError("magnitude must contain finite non-negative values")
    num_iterations = config.griffin_lim_iters if iterations is None else iterations
    if isinstance(num_iterations, bool) or not isinstance(num_iterations, int) or num_iterations < 1:
        raise AudioError("iterations must be a positive integer")
    if length is None:
        length = max(1, (magnitude.shape[1] - 1) * config.hop_length)
    if isinstance(length, bool) or not isinstance(length, int) or length < 1:
        raise AudioError("length must be a positive integer")

    generator = torch.Generator(device=magnitude.device)
    generator.manual_seed(seed)
    angle = torch.rand(
        magnitude.shape,
        generator=generator,
        device=magnitude.device,
        dtype=magnitude.dtype,
    ) * (2.0 * math.pi)
    phase = torch.polar(torch.ones_like(angle), angle)
    complex_spectrum = magnitude * phase
    window = torch.hann_window(
        config.win_length, device=magnitude.device, dtype=magnitude.dtype
    )
    for _ in range(num_iterations):
        waveform = torch.istft(
            complex_spectrum,
            n_fft=config.n_fft,
            hop_length=config.hop_length,
            win_length=config.win_length,
            window=window,
            center=True,
            normalized=False,
            onesided=True,
            length=length,
        )
        rebuilt = torch.stft(
            waveform,
            n_fft=config.n_fft,
            hop_length=config.hop_length,
            win_length=config.win_length,
            window=window,
            center=True,
            pad_mode="constant",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        # Rounding in explicit ``length`` can create one extra frame.
        common_frames = min(rebuilt.shape[1], magnitude.shape[1])
        rebuilt = rebuilt[:, :common_frames]
        target = magnitude[:, :common_frames]
        rebuilt_phase = rebuilt / rebuilt.abs().clamp_min(torch.finfo(rebuilt.real.dtype).eps)
        complex_spectrum = target * rebuilt_phase
        if common_frames < magnitude.shape[1]:
            complex_spectrum = torch.cat(
                [complex_spectrum, magnitude[:, common_frames:] * phase[:, common_frames:]], dim=1
            )
    return waveform


def mel_to_wav(
    log_mel: Tensor | np.ndarray,
    config: AudioConfig,
    *,
    length: int | None = None,
    iterations: int | None = None,
    seed: int = 0,
    peak_normalize: bool = True,
) -> Tensor:
    """Invert a log-mel spectrogram with a pseudo-inverse and Griffin-Lim."""

    config.validate()
    mel = torch.as_tensor(log_mel, dtype=torch.float32)
    if mel.ndim != 2 or mel.shape[0] != config.n_mels or mel.shape[1] < 1:
        raise AudioError(
            f"log_mel must have shape [{config.n_mels}, frames], got {tuple(mel.shape)}"
        )
    if not torch.isfinite(mel).all():
        raise AudioError("log_mel contains NaN or infinity")
    filters = mel_filterbank(config, device=mel.device, dtype=mel.dtype)
    # A malformed or not-yet-trained model can predict very large finite log
    # magnitudes. Clamp before exp so inference fails predictably instead of
    # overflowing to infinity inside Griffin-Lim.
    minimum_log = math.log(config.mel_floor)
    maximum_log = -minimum_log
    linear = torch.linalg.pinv(filters) @ torch.exp(
        mel.clamp(min=minimum_log, max=maximum_log)
    )
    waveform = griffin_lim(
        linear.clamp_min(0.0),
        config,
        length=length,
        iterations=iterations,
        seed=seed,
    )
    if peak_normalize:
        peak = waveform.abs().max()
        if peak > 0:
            waveform = waveform * (0.99 / peak.clamp_min(0.99))
    return waveform


__all__ = [
    "AudioError",
    "WavInfo",
    "griffin_lim",
    "hz_to_mel",
    "inspect_wav",
    "load_wav",
    "mel_filterbank",
    "mel_spectrogram",
    "mel_to_hz",
    "mel_to_wav",
    "resample",
    "save_wav",
    "stft_magnitude",
    "wav_to_mel",
]
