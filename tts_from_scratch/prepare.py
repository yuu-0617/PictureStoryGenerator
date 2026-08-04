"""Prepare Japanese TTS metadata, vocabulary, manifests, and mel caches.

Example::

    python -m tts_from_scratch.prepare --config configs/tts_baseline.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from typing import Any, Iterable, Mapping, Sequence

import torch

from .audio import AudioError, inspect_wav, load_wav, mel_spectrogram
from .config import ConfigError, TTSConfig, load_config, save_config
from .dataset import DatasetError, MetadataRecord, read_metadata
from .frontend import FrontendError, Vocabulary, normalize_text, phonemize


class PreparationError(RuntimeError):
    """Raised when source data cannot be prepared safely."""


@dataclass(frozen=True, slots=True)
class PreparationSummary:
    metadata_records: int
    accepted_records: int
    filtered_records: int
    train_records: int
    validation_records: int
    vocabulary_size: int
    speakers: int
    styles: int
    total_duration_seconds: float
    prepared_dir: str
    warnings: tuple[str, ...] = ()


@dataclass(slots=True)
class _PreparedRecord:
    source_index: int
    metadata: MetadataRecord
    wav_path: Path
    normalized_text: str
    phonemes: list[str]
    duration_seconds: float
    sample_rate: int
    num_channels: int


def _relative_path(path: Path, base: Path) -> str:
    try:
        relative = os.path.relpath(path.resolve(), start=base.resolve())
    except (OSError, ValueError):
        return str(path.resolve())
    return Path(relative).as_posix()


def _cache_filename(source_index: int, identifier: str) -> str:
    digest = hashlib.sha1(identifier.encode("utf-8")).hexdigest()[:12]
    return f"{source_index:06d}_{digest}.pt"


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        temporary.replace(path)
    except OSError as exc:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise PreparationError(f"could not write {path}: {exc}") from exc


def _atomic_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                json.dump(record, handle, ensure_ascii=False, separators=(",", ":"))
                handle.write("\n")
        temporary.replace(path)
    except OSError as exc:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise PreparationError(f"could not write manifest {path}: {exc}") from exc


def _atomic_torch_save(tensor: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        torch.save(tensor.detach().to(dtype=torch.float32, device="cpu").contiguous(), temporary)
        temporary.replace(path)
    except (OSError, RuntimeError) as exc:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise PreparationError(f"could not save mel cache {path}: {exc}") from exc


def _check_output_targets(prepared_dir: Path, *, overwrite: bool, cache_mels: bool) -> None:
    targets = [
        prepared_dir / "manifest_train.jsonl",
        prepared_dir / "manifest_val.jsonl",
        prepared_dir / "manifest_all.jsonl",
        prepared_dir / "vocab.json",
        prepared_dir / "speakers.json",
        prepared_dir / "styles.json",
        prepared_dir / "config.resolved.json",
        prepared_dir / "prepare_summary.json",
    ]
    if cache_mels:
        targets.append(prepared_dir / "mels")
    existing = [path for path in targets if path.exists()]
    if existing and not overwrite:
        preview = ", ".join(str(path) for path in existing[:4])
        if len(existing) > 4:
            preview += ", ..."
        raise PreparationError(
            f"prepared outputs already exist ({preview}); pass --overwrite to replace managed files"
        )


def _inspect_records(
    records: Sequence[MetadataRecord],
    metadata_path: Path,
    config: TTSConfig,
) -> tuple[list[_PreparedRecord], list[str]]:
    assert config.audio is not None
    assert config.data is not None
    accepted: list[_PreparedRecord] = []
    filtered: list[str] = []
    for source_index, record in enumerate(records):
        wav_path = Path(record.wav).expanduser()
        if not wav_path.is_absolute():
            wav_path = metadata_path.parent / wav_path
        wav_path = wav_path.resolve()
        try:
            info = inspect_wav(wav_path)
        except AudioError as exc:
            raise PreparationError(f"metadata id {record.id!r}: {exc}") from exc
        if info.num_channels != 1:
            raise PreparationError(
                f"metadata id {record.id!r}: WAV must already be mono, "
                f"but has {info.num_channels} channels. Convert it before preparation."
            )
        if info.sample_rate != config.audio.sample_rate:
            raise PreparationError(
                f"metadata id {record.id!r}: WAV sample rate is {info.sample_rate} Hz; "
                f"expected {config.audio.sample_rate} Hz. Resample it with a high-quality "
                "audio tool before preparation."
            )
        duration = info.duration_seconds
        if duration < config.data.min_seconds or duration > config.data.max_seconds:
            filtered.append(
                f"{record.id}: duration {duration:.3f}s is outside "
                f"[{config.data.min_seconds:.3f}, {config.data.max_seconds:.3f}]s"
            )
            continue
        try:
            normalized = normalize_text(record.text)
            tokens = phonemize(normalized)
        except (FrontendError, RuntimeError) as exc:
            raise PreparationError(
                f"metadata id {record.id!r}: Japanese frontend failed: {exc}"
            ) from exc
        accepted.append(
            _PreparedRecord(
                source_index=source_index,
                metadata=record,
                wav_path=wav_path,
                normalized_text=normalized,
                phonemes=tokens,
                duration_seconds=duration,
                sample_rate=info.sample_rate,
                num_channels=info.num_channels,
            )
        )
    if not accepted:
        detail = f" ({'; '.join(filtered[:3])})" if filtered else ""
        raise PreparationError(f"no utterances passed data validation{detail}")
    return accepted, filtered


def _split_indices(count: int, validation_ratio: float, seed: int) -> tuple[set[int], set[int]]:
    indices = list(range(count))
    random.Random(seed).shuffle(indices)
    if validation_ratio <= 0.0:
        validation_count = 0
    else:
        if count < 2:
            raise PreparationError(
                "a non-zero validation ratio requires at least two accepted utterances"
            )
        validation_count = max(1, int(round(count * validation_ratio)))
        validation_count = min(validation_count, count - 1)
    validation = set(indices[:validation_count])
    training = set(indices[validation_count:])
    if not training:
        raise PreparationError("the split produced no training utterances")
    return training, validation


def prepare_dataset(
    config: TTSConfig | str | Path,
    *,
    metadata_path: str | Path | None = None,
    prepared_dir: str | Path | None = None,
    overwrite: bool = False,
    cache_mels: bool = True,
    fail_on_filtered: bool = False,
) -> PreparationSummary:
    """Run the complete deterministic preparation pipeline.

    Paths stored in manifests are relative to the prepared directory whenever
    the platform permits it.  WAVs are always decoded with the standard-library
    ``wave`` module and must be uncompressed PCM16.
    """

    if not isinstance(config, TTSConfig):
        config = load_config(config)
    config.validate()
    assert config.audio is not None
    assert config.data is not None
    assert config.model is not None
    if not isinstance(overwrite, bool) or not isinstance(cache_mels, bool):
        raise PreparationError("overwrite and cache_mels must be booleans")
    if not isinstance(fail_on_filtered, bool):
        raise PreparationError("fail_on_filtered must be a boolean")

    source = Path(metadata_path or config.data.metadata_path).expanduser().resolve()
    destination = Path(prepared_dir or config.data.prepared_dir).expanduser().resolve()
    _check_output_targets(destination, overwrite=overwrite, cache_mels=cache_mels)
    try:
        metadata_records = read_metadata(source)
    except DatasetError as exc:
        raise PreparationError(str(exc)) from exc
    accepted, filtered = _inspect_records(metadata_records, source, config)
    if filtered and fail_on_filtered:
        preview = "; ".join(filtered[:5])
        raise PreparationError(
            f"{len(filtered)} utterance(s) failed duration limits: {preview}"
        )

    speaker_names = sorted({record.metadata.speaker for record in accepted})
    if len(speaker_names) != 1:
        listed = ", ".join(repr(name) for name in speaker_names)
        raise PreparationError(
            "this baseline acoustic model does not condition on speaker_id and therefore "
            f"requires exactly one speaker, but found {len(speaker_names)}: {listed}. "
            "Create separate metadata, prepared directories, and checkpoints for each role/speaker."
        )
    style_names = sorted({record.metadata.style for record in accepted})
    preparation_warnings: list[str] = []
    if len(style_names) > 1:
        preparation_warnings.append(
            "multiple style labels were preserved in the manifest, but this baseline model "
            "does not condition on style_id; labels do not control the synthesized style"
        )

    vocabulary = Vocabulary.build(record.phonemes for record in accepted)
    config.model.vocab_size = len(vocabulary)
    speakers = {
        speaker: index
        for index, speaker in enumerate(speaker_names)
    }
    styles = {
        style: index
        for index, style in enumerate(style_names)
    }
    training_indices, validation_indices = _split_indices(
        len(accepted), config.data.val_ratio, config.data.seed
    )

    destination.mkdir(parents=True, exist_ok=True)
    if cache_mels:
        (destination / "mels").mkdir(parents=True, exist_ok=True)
    manifest_records: list[dict[str, Any]] = []
    for prepared_index, record in enumerate(accepted):
        manifest: dict[str, Any] = {
            "id": record.metadata.id,
            "wav": _relative_path(record.wav_path, destination),
            "text": record.normalized_text,
            "phonemes": record.phonemes,
            "text_ids": vocabulary.encode(record.phonemes),
            "speaker": record.metadata.speaker,
            "speaker_id": speakers[record.metadata.speaker],
            "style": record.metadata.style,
            "style_id": styles[record.metadata.style],
            "duration_seconds": record.duration_seconds,
            "source_sample_rate": record.sample_rate,
            "source_channels": record.num_channels,
        }
        if cache_mels:
            cache_relative = Path("mels") / _cache_filename(
                record.source_index, record.metadata.id
            )
            cache_path = destination / cache_relative
            try:
                waveform, _ = load_wav(
                    record.wav_path, target_sample_rate=None, mono=True
                )
                mel = mel_spectrogram(waveform, config.audio)
            except AudioError as exc:
                raise PreparationError(
                    f"metadata id {record.metadata.id!r}: mel extraction failed: {exc}"
                ) from exc
            _atomic_torch_save(mel, cache_path)
            manifest["mel"] = cache_relative.as_posix()
            manifest["mel_frames"] = int(mel.shape[1])
        manifest_records.append(manifest)

    train_manifest = [
        record for index, record in enumerate(manifest_records) if index in training_indices
    ]
    validation_manifest = [
        record for index, record in enumerate(manifest_records) if index in validation_indices
    ]
    _atomic_jsonl(destination / "manifest_all.jsonl", manifest_records)
    _atomic_jsonl(destination / "manifest_train.jsonl", train_manifest)
    _atomic_jsonl(destination / "manifest_val.jsonl", validation_manifest)
    vocabulary.save(destination / "vocab.json")
    _atomic_json(destination / "speakers.json", speakers)
    _atomic_json(destination / "styles.json", styles)

    # Preserve the source paths chosen by the caller in this reproducibility copy.
    original_metadata_path = config.data.metadata_path
    original_prepared_dir = config.data.prepared_dir
    config.data.metadata_path = str(source)
    config.data.prepared_dir = str(destination)
    try:
        save_config(config, destination / "config.resolved.json")
    finally:
        config.data.metadata_path = original_metadata_path
        config.data.prepared_dir = original_prepared_dir

    summary = PreparationSummary(
        metadata_records=len(metadata_records),
        accepted_records=len(accepted),
        filtered_records=len(filtered),
        train_records=len(train_manifest),
        validation_records=len(validation_manifest),
        vocabulary_size=len(vocabulary),
        speakers=len(speakers),
        styles=len(styles),
        total_duration_seconds=sum(record.duration_seconds for record in accepted),
        prepared_dir=str(destination),
        warnings=tuple(preparation_warnings),
    )
    summary_data = asdict(summary)
    summary_data["filtered"] = filtered
    _atomic_json(destination / "prepare_summary.json", summary_data)
    return summary


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate PCM16 WAV metadata, phonemize Japanese, and create "
            "reproducible TTS manifests/mel caches"
        )
    )
    parser.add_argument("--config", required=True, help="UTF-8 JSON TTS configuration")
    parser.add_argument(
        "--metadata",
        help="override data.metadata_path (pipe-delimited UTF-8 metadata)",
    )
    parser.add_argument(
        "--prepared-dir",
        "--output-dir",
        dest="prepared_dir",
        help="override data.prepared_dir",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace preparation-owned outputs if they already exist",
    )
    parser.add_argument(
        "--no-mel-cache",
        action="store_true",
        help="write manifests without precomputing mel tensors",
    )
    parser.add_argument(
        "--fail-on-filtered",
        action="store_true",
        help="fail instead of skipping WAVs outside min/max duration",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    try:
        summary = prepare_dataset(
            args.config,
            metadata_path=args.metadata,
            prepared_dir=args.prepared_dir,
            overwrite=args.overwrite,
            cache_mels=not args.no_mel_cache,
            fail_on_filtered=args.fail_on_filtered,
        )
    except (ConfigError, PreparationError, FrontendError, DatasetError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(
        "prepared "
        f"{summary.accepted_records}/{summary.metadata_records} utterances "
        f"({summary.total_duration_seconds:.1f}s), "
        f"train={summary.train_records}, val={summary.validation_records}, "
        f"vocab={summary.vocabulary_size} -> {summary.prepared_dir}"
    )
    if summary.filtered_records:
        print(
            f"warning: skipped {summary.filtered_records} utterance(s) outside duration limits",
            file=sys.stderr,
        )
    for warning in summary.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "PreparationError",
    "PreparationSummary",
    "build_argument_parser",
    "main",
    "prepare_dataset",
]
