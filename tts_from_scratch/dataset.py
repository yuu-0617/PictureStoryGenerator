"""Metadata parsing, prepared-manifest loading, and padded TTS batches."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .audio import AudioError, load_wav, mel_spectrogram
from .config import AudioConfig
from .frontend import FrontendError, Vocabulary, phonemize


METADATA_HEADER: tuple[str, ...] = ("id", "wav", "text", "speaker", "style")


class DatasetError(ValueError):
    """Raised for malformed metadata, manifests, or samples."""


@dataclass(frozen=True, slots=True)
class MetadataRecord:
    """One row in ``id|wav|text|speaker|style`` metadata."""

    id: str
    wav: str
    text: str
    speaker: str = "default"
    style: str = "neutral"

    @property
    def utterance_id(self) -> str:
        return self.id

    @property
    def wav_path(self) -> str:
        return self.wav


def _validate_metadata_record(record: MetadataRecord, *, location: str) -> None:
    for name, value in (("id", record.id), ("wav", record.wav), ("text", record.text)):
        if not value or not value.strip():
            raise DatasetError(f"{location}: '{name}' must not be empty")
        if "\x00" in value:
            raise DatasetError(f"{location}: '{name}' must not contain NUL characters")
    if not record.speaker or not record.style:
        raise DatasetError(f"{location}: speaker and style must not be empty")


def read_metadata(path: str | Path) -> list[MetadataRecord]:
    """Read strict, quoted pipe-delimited UTF-8 metadata.

    The first row must be exactly ``id|wav|text|speaker|style``.  Standard CSV
    quoting is supported, so a literal ``|`` or newline can safely appear in text.
    Empty speaker/style cells are normalized to ``default``/``neutral``.
    """

    source = Path(path)
    try:
        handle = source.open("r", encoding="utf-8-sig", newline="")
    except FileNotFoundError as exc:
        raise DatasetError(f"metadata file does not exist: {source}") from exc
    except OSError as exc:
        raise DatasetError(f"could not open metadata file {source}: {exc}") from exc

    records: list[MetadataRecord] = []
    seen_ids: set[str] = set()
    try:
        with handle:
            reader = csv.reader(handle, delimiter="|", quotechar='"', strict=True)
            try:
                header = next(reader)
            except StopIteration as exc:
                raise DatasetError(f"metadata file is empty: {source}") from exc
            except csv.Error as exc:
                raise DatasetError(f"{source}: malformed header: {exc}") from exc
            normalized_header = tuple(cell.strip() for cell in header)
            if normalized_header != METADATA_HEADER:
                raise DatasetError(
                    f"{source}: header must be {'|'.join(METADATA_HEADER)!r}, "
                    f"got {'|'.join(normalized_header)!r}"
                )
            try:
                for row in reader:
                    if not row or (len(row) == 1 and not row[0].strip()):
                        continue
                    location = f"{source}: row ending at line {reader.line_num}"
                    if len(row) != len(METADATA_HEADER):
                        raise DatasetError(
                            f"{location}: expected {len(METADATA_HEADER)} columns, got {len(row)}; "
                            "quote text containing '|'"
                        )
                    identifier, wav, text, speaker, style = row
                    record = MetadataRecord(
                        id=identifier.strip(),
                        wav=wav.strip(),
                        text=text.strip(),
                        speaker=speaker.strip() or "default",
                        style=style.strip() or "neutral",
                    )
                    _validate_metadata_record(record, location=location)
                    if record.id in seen_ids:
                        raise DatasetError(f"{location}: duplicate id {record.id!r}")
                    seen_ids.add(record.id)
                    records.append(record)
            except csv.Error as exc:
                raise DatasetError(
                    f"{source}: malformed CSV near physical line {reader.line_num}: {exc}"
                ) from exc
    except UnicodeDecodeError as exc:
        raise DatasetError(f"metadata must be UTF-8: {source}: {exc}") from exc
    if not records:
        raise DatasetError(f"metadata contains no data rows: {source}")
    return records


def write_metadata(
    records: Iterable[MetadataRecord],
    path: str | Path,
    *,
    overwrite: bool = False,
) -> None:
    """Write metadata with the required header and safe CSV quoting."""

    output = Path(path)
    if output.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing metadata: {output}")
    validated: list[MetadataRecord] = []
    seen_ids: set[str] = set()
    for index, record in enumerate(records, start=1):
        if not isinstance(record, MetadataRecord):
            raise DatasetError(f"record {index} is not a MetadataRecord")
        _validate_metadata_record(record, location=f"record {index}")
        if record.id in seen_ids:
            raise DatasetError(f"record {index}: duplicate id {record.id!r}")
        seen_ids.add(record.id)
        validated.append(record)
    if not validated:
        raise DatasetError("cannot write empty metadata")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="|", quotechar='"', lineterminator="\n")
            writer.writerow(METADATA_HEADER)
            for record in validated:
                writer.writerow(
                    (record.id, record.wav, record.text, record.speaker, record.style)
                )
        temporary.replace(output)
    except OSError as exc:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise DatasetError(f"could not write metadata {output}: {exc}") from exc


def read_manifest(path: str | Path) -> list[dict[str, Any]]:
    """Read and minimally validate a UTF-8 JSON-lines manifest."""

    source = Path(path)
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    try:
        with source.open("r", encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    raw = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DatasetError(
                        f"{source}:{line_number}: invalid JSON at column {exc.colno}: {exc.msg}"
                    ) from exc
                if not isinstance(raw, dict):
                    raise DatasetError(f"{source}:{line_number}: each line must be a JSON object")
                record = dict(raw)
                identifier = record.get("id")
                text = record.get("text")
                wav = record.get("wav", record.get("wav_path"))
                if not isinstance(identifier, str) or not identifier.strip():
                    raise DatasetError(f"{source}:{line_number}: 'id' must be a non-empty string")
                if identifier in seen_ids:
                    raise DatasetError(f"{source}:{line_number}: duplicate id {identifier!r}")
                if not isinstance(text, str) or not text.strip():
                    raise DatasetError(f"{source}:{line_number}: 'text' must be a non-empty string")
                if not isinstance(wav, str) or not wav.strip():
                    raise DatasetError(f"{source}:{line_number}: 'wav' must be a non-empty string")
                text_ids = record.get("text_ids")
                if text_ids is not None:
                    if not isinstance(text_ids, list) or not text_ids:
                        raise DatasetError(f"{source}:{line_number}: text_ids must be a non-empty array")
                    if any(
                        isinstance(value, bool) or not isinstance(value, int) or value < 0
                        for value in text_ids
                    ):
                        raise DatasetError(
                            f"{source}:{line_number}: text_ids must contain non-negative integers"
                        )
                phonemes = record.get("phonemes")
                if phonemes is not None and (
                    not isinstance(phonemes, list)
                    or not phonemes
                    or any(not isinstance(value, str) or not value for value in phonemes)
                ):
                    raise DatasetError(
                        f"{source}:{line_number}: phonemes must be a non-empty string array"
                    )
                seen_ids.add(identifier)
                records.append(record)
    except FileNotFoundError as exc:
        raise DatasetError(f"manifest file does not exist: {source}") from exc
    except UnicodeDecodeError as exc:
        raise DatasetError(f"manifest must be UTF-8: {source}: {exc}") from exc
    except OSError as exc:
        raise DatasetError(f"could not read manifest {source}: {exc}") from exc
    if not records:
        raise DatasetError(f"manifest contains no records: {source}")
    return records


def _resolve_manifest_path(manifest_path: Path, value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = manifest_path.parent / path
    return path.resolve()


def _safe_torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise DatasetError(
            "this project requires a PyTorch version that supports "
            "torch.load(..., weights_only=True)"
        ) from exc
    except (OSError, RuntimeError, EOFError) as exc:
        raise DatasetError(f"could not load mel cache {path}: {exc}") from exc


class TTSDataset(Dataset[dict[str, Any]]):
    """Dataset backed by a prepared JSONL manifest.

    Cached mel tensors are preferred.  If a record has no ``mel`` path, the WAV
    is decoded/resampled and transformed on demand using ``audio_config``.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        vocabulary: Vocabulary | str | Path | None = None,
        audio_config: AudioConfig | None = None,
        *,
        cache_mels: bool = True,
        vocab: Vocabulary | str | Path | None = None,
    ) -> None:
        if vocabulary is not None and vocab is not None:
            raise DatasetError("pass only one of 'vocabulary' and its alias 'vocab'")
        vocabulary = vocabulary if vocabulary is not None else vocab
        if vocabulary is None:
            raise DatasetError("a Vocabulary or vocabulary path is required")
        if isinstance(vocabulary, (str, Path)):
            vocabulary = Vocabulary.load(vocabulary)
        if not isinstance(vocabulary, Vocabulary):
            raise DatasetError("vocabulary must be a Vocabulary or path")
        if audio_config is not None:
            audio_config.validate()
        if not isinstance(cache_mels, bool):
            raise DatasetError("cache_mels must be a boolean")

        self.manifest_path = Path(manifest_path).resolve()
        self.records = read_manifest(self.manifest_path)
        self.vocabulary = vocabulary
        self.vocab = vocabulary
        self.audio_config = audio_config
        self.cache_mels = cache_mels
        self._mel_cache: dict[int, Tensor] = {}

        for index, record in enumerate(self.records):
            text_ids = record.get("text_ids")
            if isinstance(text_ids, list) and text_ids and max(text_ids) >= len(vocabulary):
                raise DatasetError(
                    f"manifest record {record['id']!r} references token id {max(text_ids)}, "
                    f"but vocabulary has {len(vocabulary)} tokens"
                )
            mel_value = record.get("mel", record.get("mel_path"))
            if mel_value is not None and not isinstance(mel_value, str):
                raise DatasetError(f"manifest record {record['id']!r}: mel path must be a string")
            speaker_id = record.get("speaker_id", 0)
            style_id = record.get("style_id", 0)
            for name, value in (("speaker_id", speaker_id), ("style_id", style_id)):
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise DatasetError(
                        f"manifest record {record['id']!r}: {name} must be a non-negative integer"
                    )

    def __len__(self) -> int:
        return len(self.records)

    def _text_ids(self, record: Mapping[str, Any]) -> Tensor:
        text_ids = record.get("text_ids")
        if text_ids is None:
            tokens = record.get("phonemes")
            if tokens is None:
                try:
                    tokens = phonemize(record["text"])
                except (FrontendError, RuntimeError) as exc:
                    raise DatasetError(f"could not encode record {record['id']!r}: {exc}") from exc
            text_ids = self.vocabulary.encode(tokens)
        result = torch.tensor(text_ids, dtype=torch.long)
        if result.ndim != 1 or result.numel() == 0:
            raise DatasetError(f"record {record['id']!r} produced empty text ids")
        return result

    def _load_mel(self, index: int, record: Mapping[str, Any]) -> Tensor:
        cached = self._mel_cache.get(index)
        if cached is not None:
            return cached
        mel_value = record.get("mel", record.get("mel_path"))
        if mel_value is not None:
            mel_path = _resolve_manifest_path(self.manifest_path, mel_value)
            if not mel_path.is_file():
                raise DatasetError(
                    f"mel cache for record {record['id']!r} does not exist: {mel_path}"
                )
            loaded = _safe_torch_load(mel_path)
            if isinstance(loaded, Mapping):
                loaded = loaded.get("mel")
            if not isinstance(loaded, Tensor):
                raise DatasetError(f"mel cache is not a tensor: {mel_path}")
            mel = loaded.detach().to(dtype=torch.float32, device="cpu")
        else:
            if self.audio_config is None:
                raise DatasetError(
                    f"record {record['id']!r} has no mel cache and no AudioConfig was supplied"
                )
            wav_value = record.get("wav", record.get("wav_path"))
            wav_path = _resolve_manifest_path(self.manifest_path, wav_value)
            try:
                waveform, _ = load_wav(
                    wav_path, target_sample_rate=self.audio_config.sample_rate, mono=True
                )
                mel = mel_spectrogram(waveform, self.audio_config).cpu()
            except AudioError as exc:
                raise DatasetError(f"could not process record {record['id']!r}: {exc}") from exc
        expected_mels = self.audio_config.n_mels if self.audio_config is not None else None
        if mel.ndim != 2 or mel.shape[0] < 1 or mel.shape[1] < 1:
            raise DatasetError(
                f"record {record['id']!r} mel must have shape [n_mels, frames], got {tuple(mel.shape)}"
            )
        if expected_mels is not None and mel.shape[0] != expected_mels:
            raise DatasetError(
                f"record {record['id']!r} mel has {mel.shape[0]} bins; expected {expected_mels}"
            )
        if not torch.isfinite(mel).all():
            raise DatasetError(f"record {record['id']!r} mel contains NaN or infinity")
        mel = mel.contiguous()
        if self.cache_mels:
            self._mel_cache[index] = mel
        return mel

    def __getitem__(self, index: int) -> dict[str, Any]:
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("dataset index must be an integer")
        record = self.records[index]
        text_ids = self._text_ids(record)
        mel = self._load_mel(index, record)
        return {
            "id": record["id"],
            "text": record["text"],
            "phonemes": record.get("phonemes"),
            "text_ids": text_ids,
            "mel": mel,
            "speaker_id": torch.tensor(record.get("speaker_id", 0), dtype=torch.long),
            "style_id": torch.tensor(record.get("style_id", 0), dtype=torch.long),
        }


class TTSCollate:
    """Pad variable-length samples and create stop/gate targets."""

    def __init__(
        self,
        frames_per_step: int = 1,
        *,
        mel_padding_value: float = 0.0,
        sort_by_text_length: bool = True,
    ) -> None:
        if (
            isinstance(frames_per_step, bool)
            or not isinstance(frames_per_step, int)
            or frames_per_step < 1
        ):
            raise DatasetError("frames_per_step must be a positive integer")
        if isinstance(mel_padding_value, bool) or not isinstance(
            mel_padding_value, (int, float)
        ) or not math.isfinite(float(mel_padding_value)):
            raise DatasetError("mel_padding_value must be a finite number")
        if not isinstance(sort_by_text_length, bool):
            raise DatasetError("sort_by_text_length must be a boolean")
        self.frames_per_step = frames_per_step
        self.mel_padding_value = float(mel_padding_value)
        self.sort_by_text_length = sort_by_text_length

    def __call__(self, batch: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not batch:
            raise DatasetError("cannot collate an empty batch")
        indexed = list(enumerate(batch))
        if self.sort_by_text_length:
            indexed.sort(key=lambda pair: int(pair[1]["text_ids"].numel()), reverse=True)
        ordered = [sample for _, sample in indexed]

        text_tensors: list[Tensor] = []
        mel_tensors: list[Tensor] = []
        n_mels: int | None = None
        for batch_index, sample in enumerate(ordered):
            text_ids = sample.get("text_ids")
            mel = sample.get("mel")
            if not isinstance(text_ids, Tensor) or text_ids.ndim != 1 or text_ids.numel() < 1:
                raise DatasetError(f"batch sample {batch_index}: text_ids must be a non-empty tensor")
            if not isinstance(mel, Tensor) or mel.ndim != 2 or mel.shape[1] < 1:
                raise DatasetError(
                    f"batch sample {batch_index}: mel must have shape [n_mels, frames]"
                )
            if n_mels is None:
                n_mels = mel.shape[0]
            elif mel.shape[0] != n_mels:
                raise DatasetError("all batch samples must use the same number of mel bins")
            text_tensors.append(text_ids.to(dtype=torch.long, device="cpu"))
            mel_tensors.append(mel.to(dtype=torch.float32, device="cpu"))

        text_lengths = torch.tensor([tensor.numel() for tensor in text_tensors], dtype=torch.long)
        mel_lengths = torch.tensor([tensor.shape[1] for tensor in mel_tensors], dtype=torch.long)
        text_ids = pad_sequence(
            text_tensors, batch_first=True, padding_value=0
        )
        max_mel_length = int(mel_lengths.max().item())
        remainder = max_mel_length % self.frames_per_step
        if remainder:
            max_mel_length += self.frames_per_step - remainder
        assert n_mels is not None
        mels = torch.full(
            (len(ordered), n_mels, max_mel_length),
            self.mel_padding_value,
            dtype=torch.float32,
        )
        max_decoder_steps = max_mel_length // self.frames_per_step
        gate_targets = torch.ones(
            (len(ordered), max_decoder_steps), dtype=torch.float32
        )
        for batch_index, mel in enumerate(mel_tensors):
            length = mel.shape[1]
            mels[batch_index, :, :length] = mel
            decoder_length = math.ceil(length / self.frames_per_step)
            # The final real frame group is the first step at which the decoder stops.
            gate_targets[batch_index, : max(0, decoder_length - 1)] = 0.0

        speaker_ids = torch.stack(
            [torch.as_tensor(sample.get("speaker_id", 0), dtype=torch.long) for sample in ordered]
        ).view(-1)
        style_ids = torch.stack(
            [torch.as_tensor(sample.get("style_id", 0), dtype=torch.long) for sample in ordered]
        ).view(-1)
        return {
            "ids": [sample.get("id") for sample in ordered],
            "text": [sample.get("text") for sample in ordered],
            "text_ids": text_ids,
            "text_lengths": text_lengths,
            "input_lengths": text_lengths,
            "mels": mels,
            "mel_targets": mels,
            "mel_lengths": mel_lengths,
            "output_lengths": mel_lengths,
            "gate_targets": gate_targets,
            "speaker_ids": speaker_ids,
            "style_ids": style_ids,
        }


def collate_tts(
    batch: Sequence[Mapping[str, Any]],
    frames_per_step: int = 1,
    *,
    mel_padding_value: float = 0.0,
    sort_by_text_length: bool = True,
) -> dict[str, Any]:
    """Functional wrapper around :class:`TTSCollate`."""

    return TTSCollate(
        frames_per_step,
        mel_padding_value=mel_padding_value,
        sort_by_text_length=sort_by_text_length,
    )(batch)


# Common spelling in DataLoader examples.
tts_collate_fn = collate_tts


__all__ = [
    "DatasetError",
    "METADATA_HEADER",
    "MetadataRecord",
    "TTSCollate",
    "TTSDataset",
    "collate_tts",
    "read_manifest",
    "read_metadata",
    "tts_collate_fn",
    "write_metadata",
]
