"""Train the small Tacotron-style model used by this project.

The loop is intentionally plain PyTorch.  Keeping the orchestration here (and
the signal processing/model in their own modules) makes each part inspectable
for people learning how a TTS system is assembled from scratch.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, is_dataclass
import json
from pathlib import Path
import random
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from .config import TTSConfig, load_config
from .dataset import TTSCollate, TTSDataset
from .frontend import Vocabulary
from .losses import TacotronLoss
from .model import TacotronLite


CHECKPOINT_FORMAT_VERSION = 1


@dataclass(frozen=True)
class TrainingResult:
    """Paths and metrics produced by :func:`train`."""

    latest_checkpoint: Path
    best_checkpoint: Path
    best_validation_loss: float
    epochs_completed: int
    optimizer_steps: int


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch without assuming CUDA is installed."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Reproducibility is preferable to a small speed gain in this educational
    # baseline.  Some CUDA operations can still be nondeterministic depending
    # on the installed PyTorch/CUDA pair, so we do not force deterministic
    # algorithms (which would make otherwise valid setups fail).
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def resolve_device(requested: str | torch.device | None = "auto") -> torch.device:
    """Resolve ``auto`` to CUDA, Apple MPS, or CPU in that order."""

    if isinstance(requested, torch.device):
        device = requested
    else:
        name = (requested or "auto").strip().lower()
        if name == "auto":
            if torch.cuda.is_available():
                name = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                name = "mps"
            else:
                name = "cpu"
        device = torch.device(name)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but this PyTorch build cannot use CUDA")
    if device.type == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS was requested, but it is not available")
    return device


def _seed_worker(worker_id: int) -> None:
    """Give every DataLoader worker a deterministic NumPy/Python RNG."""

    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def build_dataloaders(
    config: TTSConfig,
    device: torch.device,
) -> tuple[DataLoader[Mapping[str, Any]], DataLoader[Mapping[str, Any]], Vocabulary]:
    """Build train/validation loaders from ``prepare`` command outputs."""

    assert config.data is not None
    assert config.audio is not None
    assert config.model is not None
    assert config.training is not None

    prepared_dir = Path(config.data.prepared_dir)
    train_manifest = prepared_dir / "manifest_train.jsonl"
    validation_manifest = prepared_dir / "manifest_val.jsonl"
    vocabulary_path = prepared_dir / "vocab.json"
    missing = [
        path
        for path in (train_manifest, validation_manifest, vocabulary_path)
        if not path.is_file()
    ]
    if missing:
        formatted = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(
            f"prepared TTS data is incomplete ({formatted}); run "
            "`python -m tts_from_scratch.prepare --config ...` first"
        )

    vocabulary = Vocabulary.load(vocabulary_path)
    # Manifest entries already point at on-disk mel caches.  Keeping every mel
    # again in the main process grows without bound on multi-hour corpora, so
    # in-memory caching is opt-in for future custom DataConfig variants.
    cache_mels = bool(getattr(config.data, "cache_mels", False))
    train_dataset = TTSDataset(
        train_manifest,
        vocabulary,
        config.audio,
        cache_mels=cache_mels,
    )
    validation_dataset = TTSDataset(
        validation_manifest,
        vocabulary,
        config.audio,
        cache_mels=cache_mels,
    )
    if len(train_dataset) == 0:
        raise ValueError("the training manifest contains no usable examples")
    if len(validation_dataset) == 0:
        raise ValueError(
            "the validation manifest is empty; prepare at least two utterances "
            "and use a non-zero data.val_ratio"
        )

    collate = TTSCollate(frames_per_step=config.model.frames_per_step)
    generator = torch.Generator()
    generator.manual_seed(config.training.seed)
    common: dict[str, Any] = {
        "batch_size": config.training.batch_size,
        "num_workers": config.training.num_workers,
        "collate_fn": collate,
        "pin_memory": device.type == "cuda",
        "worker_init_fn": _seed_worker,
    }
    if config.training.num_workers > 0:
        common["persistent_workers"] = True

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=generator,
        **common,
    )
    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        **common,
    )
    return train_loader, validation_loader, vocabulary


def _move_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, Tensor):
        return value.to(device, non_blocking=device.type == "cuda")
    if isinstance(value, Mapping):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    return value


def _forward_training(model: nn.Module, batch: Mapping[str, Any]) -> Any:
    required = ("text_ids", "text_lengths", "mels", "mel_lengths")
    missing = [key for key in required if key not in batch]
    if missing:
        raise KeyError(f"training batch is missing: {', '.join(missing)}")
    return model(
        batch["text_ids"],
        batch["text_lengths"],
        batch["mels"],
        batch["mel_lengths"],
    )


def _compute_losses(
    criterion: nn.Module,
    outputs: Any,
    batch: Mapping[str, Any],
) -> Mapping[str, Tensor]:
    losses = criterion(
        outputs,
        batch["mels"],
        batch["mel_lengths"],
        batch["text_lengths"],
    )
    if isinstance(losses, Tensor):
        return {"loss": losses, "total_loss": losses}
    if not isinstance(losses, Mapping):
        raise TypeError("TacotronLoss must return a Tensor or a mapping of Tensors")
    return losses


def _total_loss(losses: Mapping[str, Tensor]) -> Tensor:
    for name in ("loss", "total_loss"):
        value = losses.get(name)
        if isinstance(value, Tensor):
            return value
    raise KeyError("loss output does not contain a Tensor named 'loss' or 'total_loss'")


def _make_grad_scaler(enabled: bool) -> Any:
    # PyTorch 2.0-2.2 exposed the CUDA-specific spelling, while newer releases
    # recommend torch.amp.GradScaler.  Both produce checkpoints containing only
    # tensors and primitive values.
    grad_scaler = getattr(torch.amp, "GradScaler", None)
    if grad_scaler is not None:
        try:
            return grad_scaler("cuda", enabled=enabled)
        except TypeError:
            return grad_scaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _autocast(device: torch.device, enabled: bool) -> Any:
    return torch.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=enabled,
    )


def _plain_config(config: TTSConfig) -> dict[str, Any]:
    if hasattr(config, "to_dict"):
        value = config.to_dict()
    elif is_dataclass(config):
        value = asdict(config)
    else:
        raise TypeError("config must provide to_dict() or be a dataclass")
    # A JSON round trip guarantees the checkpoint contains no custom objects.
    return json.loads(json.dumps(value, ensure_ascii=False))


def _plain_vocabulary(vocabulary: Vocabulary) -> dict[str, Any]:
    token_to_id = getattr(vocabulary, "token_to_id", None)
    if not isinstance(token_to_id, Mapping):
        raise TypeError("Vocabulary must expose a token_to_id mapping")
    normalized = {str(token): int(index) for token, index in token_to_id.items()}
    by_index = [token for token, _ in sorted(normalized.items(), key=lambda pair: pair[1])]
    return {"token_to_id": normalized, "id_to_token": by_index}


def _checkpoint_payload(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    config: TTSConfig,
    vocabulary: Vocabulary,
    epoch: int,
    global_step: int,
    best_validation_loss: float,
    validation_loss: float,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_validation_loss": float(best_validation_loss),
        "validation_loss": float(validation_loss),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "config": _plain_config(config),
        "vocab": _plain_vocabulary(vocabulary),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        payload["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    return payload


def save_checkpoint(payload: Mapping[str, Any], path: str | Path) -> Path:
    """Atomically save a state-dict-only checkpoint."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        torch.save(dict(payload), temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def load_checkpoint(path: str | Path, device: torch.device) -> Mapping[str, Any]:
    """Load only the safe types accepted by PyTorch's weights-only unpickler."""

    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise TypeError("checkpoint root must be a mapping")
    if "model_state_dict" not in checkpoint:
        raise KeyError("checkpoint does not contain model_state_dict")
    return checkpoint


def restore_training_state(
    checkpoint: Mapping[str, Any],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
) -> tuple[int, int, float]:
    """Restore model/optimizer/AMP and return epoch, step and best metric."""

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    optimizer_state = checkpoint.get("optimizer_state_dict")
    if isinstance(optimizer_state, Mapping):
        optimizer.load_state_dict(optimizer_state)
    scaler_state = checkpoint.get("scaler_state_dict")
    if isinstance(scaler_state, Mapping):
        scaler.load_state_dict(scaler_state)
    rng_state = checkpoint.get("torch_rng_state")
    if isinstance(rng_state, Tensor):
        torch.set_rng_state(rng_state.cpu())
    cuda_rng_states = checkpoint.get("cuda_rng_state_all")
    if torch.cuda.is_available() and isinstance(cuda_rng_states, Sequence):
        torch.cuda.set_rng_state_all(list(cuda_rng_states))

    next_epoch = int(checkpoint.get("epoch", -1)) + 1
    global_step = int(checkpoint.get("global_step", 0))
    best_loss = float(checkpoint.get("best_validation_loss", float("inf")))
    return next_epoch, global_step, best_loss


def _train_epoch(
    *,
    model: nn.Module,
    loader: DataLoader[Any],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    device: torch.device,
    amp_enabled: bool,
    accumulation_steps: int,
    grad_clip: float,
    log_every: int,
    epoch: int,
    global_step: int,
) -> tuple[float, int]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0
    seen_batches = 0
    total_batches = len(loader)
    epoch_started = time.monotonic()

    for batch_index, raw_batch in enumerate(loader):
        batch = _move_to_device(raw_batch, device)
        with _autocast(device, amp_enabled):
            outputs = _forward_training(model, batch)
            losses = _compute_losses(criterion, outputs, batch)
            loss = _total_loss(losses)

        if not bool(torch.isfinite(loss.detach()).item()):
            optimizer.zero_grad(set_to_none=True)
            print(
                f"epoch={epoch + 1} batch={batch_index + 1}: "
                "non-finite loss; discarded accumulated gradients"
            )
            continue

        group_start = (batch_index // accumulation_steps) * accumulation_steps
        group_size = min(accumulation_steps, total_batches - group_start)
        scaler.scale(loss / group_size).backward()
        should_step = (
            (batch_index + 1) % accumulation_steps == 0
            or batch_index + 1 == total_batches
        )
        if should_step:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

        loss_value = float(loss.detach().item())
        running_loss += loss_value
        seen_batches += 1
        if (batch_index + 1) % log_every == 0 or batch_index + 1 == total_batches:
            average = running_loss / max(seen_batches, 1)
            elapsed = time.monotonic() - epoch_started
            print(
                f"epoch={epoch + 1} batch={batch_index + 1}/{total_batches} "
                f"step={global_step} loss={average:.5f} elapsed={elapsed:.1f}s"
            )

    if seen_batches == 0:
        raise RuntimeError("every batch had a non-finite loss")
    return running_loss / seen_batches, global_step


def validate(
    model: nn.Module,
    loader: DataLoader[Any],
    criterion: nn.Module,
    device: torch.device,
    *,
    amp_enabled: bool = False,
) -> float:
    """Compute teacher-forced validation loss without creating gradients."""

    model.eval()
    total = 0.0
    count = 0
    with torch.inference_mode():
        for raw_batch in loader:
            batch = _move_to_device(raw_batch, device)
            with _autocast(device, amp_enabled):
                outputs = _forward_training(model, batch)
                losses = _compute_losses(criterion, outputs, batch)
                loss = _total_loss(losses)
            if bool(torch.isfinite(loss).item()):
                total += float(loss.item())
                count += 1
    if count == 0:
        raise RuntimeError("validation produced no finite losses")
    return total / count


def train(
    config: TTSConfig | str | Path,
    *,
    resume: str | Path | None = None,
    device: str | torch.device | None = "auto",
) -> TrainingResult:
    """Train a model, writing ``latest.pt`` and the best ``best.pt``."""

    if not isinstance(config, TTSConfig):
        config = load_config(config)
    config.validate()
    assert config.audio is not None
    assert config.model is not None
    assert config.training is not None

    runtime_device = resolve_device(device)
    seed_everything(config.training.seed)
    train_loader, validation_loader, vocabulary = build_dataloaders(
        config, runtime_device
    )
    config.model.vocab_size = len(vocabulary)

    model = TacotronLite(
        vocab_size=len(vocabulary),
        n_mels=config.audio.n_mels,
        config=config.model,
        padding_idx=int(getattr(vocabulary, "pad_id", 0)),
    ).to(runtime_device)
    criterion = TacotronLoss(
        gate_weight=config.training.gate_weight,
        guided_attention_weight=config.training.guided_attention_weight,
        guided_attention_sigma=config.training.guided_attention_sigma,
    ).to(runtime_device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.lr,
        weight_decay=config.training.weight_decay,
    )
    amp_enabled = bool(config.training.amp and runtime_device.type == "cuda")
    scaler = _make_grad_scaler(amp_enabled)

    start_epoch = 0
    global_step = 0
    best_validation_loss = float("inf")
    if resume is not None:
        checkpoint = load_checkpoint(resume, runtime_device)
        start_epoch, global_step, best_validation_loss = restore_training_state(
            checkpoint, model, optimizer, scaler
        )
        print(
            f"resumed {resume}: next_epoch={start_epoch + 1}, "
            f"step={global_step}, best_val={best_validation_loss:.5f}"
        )

    output_dir = Path(config.training.output_dir)
    latest_path = output_dir / "latest.pt"
    best_path = output_dir / "best.pt"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"device={runtime_device} amp={amp_enabled} "
        f"batch={config.training.batch_size} "
        f"accumulation={config.training.gradient_accumulation_steps} "
        f"effective_batch="
        f"{config.training.batch_size * config.training.gradient_accumulation_steps}"
    )

    epochs_completed = start_epoch
    for epoch in range(start_epoch, config.training.epochs):
        training_loss, global_step = _train_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=runtime_device,
            amp_enabled=amp_enabled,
            accumulation_steps=config.training.gradient_accumulation_steps,
            grad_clip=config.training.grad_clip,
            log_every=config.training.log_every,
            epoch=epoch,
            global_step=global_step,
        )
        validation_loss = validate(
            model,
            validation_loader,
            criterion,
            runtime_device,
            amp_enabled=amp_enabled,
        )
        improved = validation_loss < best_validation_loss
        if improved:
            best_validation_loss = validation_loss

        payload = _checkpoint_payload(
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            config=config,
            vocabulary=vocabulary,
            epoch=epoch,
            global_step=global_step,
            best_validation_loss=best_validation_loss,
            validation_loss=validation_loss,
        )
        save_checkpoint(payload, latest_path)
        if improved:
            save_checkpoint(payload, best_path)
        epochs_completed = epoch + 1
        print(
            f"epoch={epoch + 1}/{config.training.epochs} "
            f"train={training_loss:.5f} val={validation_loss:.5f} "
            f"best={best_validation_loss:.5f}"
        )

    if epochs_completed == 0:
        raise ValueError("training.epochs must be greater than the resumed epoch")
    return TrainingResult(
        latest_checkpoint=latest_path,
        best_checkpoint=best_path,
        best_validation_loss=best_validation_loss,
        epochs_completed=epochs_completed,
        optimizer_steps=global_step,
    )


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the from-scratch Japanese TTS")
    parser.add_argument("--config", required=True, help="path to the TTS JSON config")
    parser.add_argument(
        "--resume",
        help="latest.pt or another state-dict checkpoint to resume from",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="auto, cpu, cuda, cuda:0, or mps (default: auto)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)
    result = train(args.config, resume=args.resume, device=args.device)
    print(f"latest checkpoint: {result.latest_checkpoint}")
    print(f"best checkpoint:   {result.best_checkpoint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "TrainingResult",
    "build_dataloaders",
    "load_checkpoint",
    "resolve_device",
    "save_checkpoint",
    "seed_everything",
    "train",
    "validate",
]
