"""Data preparation, audio, and configuration smoke tests."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


# The pre-existing global Anaconda environment in this workspace loads two
# OpenMP runtimes. Production instructions use a clean environment; this flag
# is limited to the test process so the implementation can still be verified.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch

from tts_from_scratch.audio import load_wav, mel_spectrogram, mel_to_wav, save_wav
from tts_from_scratch.config import (
    AudioConfig,
    DataConfig,
    ModelConfig,
    TTSConfig,
    TrainingConfig,
    load_config,
)
from tts_from_scratch.dataset import MetadataRecord, TTSCollate, TTSDataset, write_metadata
from tts_from_scratch.frontend import Vocabulary, normalize_text
from tts_from_scratch.prepare import prepare_dataset


class TTSDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)

    def test_baseline_config_aliases_and_frontend_primitives(self) -> None:
        config = load_config("configs/tts_baseline.json")
        assert config.audio is not None
        assert config.data is not None
        assert config.model is not None
        assert config.training is not None
        self.assertEqual(config.audio.griffin_lim_iters, 64)
        self.assertEqual(config.data.val_ratio, 0.05)
        self.assertEqual(config.model.encoder_kernel, 5)
        self.assertEqual(config.training.grad_clip, 1.0)
        self.assertEqual(normalize_text("  ＡＩ\tです。  "), "AI です。")

        vocabulary = Vocabulary.build((["k", "o", "N"], ["k", "a"]))
        encoded = vocabulary.encode(["k", "a"])
        self.assertEqual(encoded[0], vocabulary.bos_id)
        self.assertEqual(encoded[-1], vocabulary.eos_id)
        self.assertEqual(vocabulary.decode(encoded), ["k", "a"])

    def test_pcm_mel_inverse_and_prepared_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root / "raw"
            wavs = raw / "wavs"
            wavs.mkdir(parents=True)
            audio = AudioConfig(
                sample_rate=8_000,
                n_fft=64,
                win_length=64,
                hop_length=16,
                n_mels=12,
                f_max=4_000,
                griffin_lim_iters=2,
            )
            time = torch.arange(800, dtype=torch.float32) / audio.sample_rate
            waveform = 0.2 * torch.sin(2.0 * torch.pi * 440.0 * time)
            save_wav(wavs / "000001.wav", waveform, audio.sample_rate)
            save_wav(wavs / "000002.wav", waveform * 0.8, audio.sample_rate)
            write_metadata(
                [
                    MetadataRecord("000001", "wavs/000001.wav", "あ", "adult", "neutral"),
                    MetadataRecord("000002", "wavs/000002.wav", "い", "adult", "neutral"),
                ],
                raw / "metadata.psv",
            )

            config = TTSConfig(
                audio=audio,
                data=DataConfig(
                    metadata_path=str(raw / "metadata.psv"),
                    prepared_dir=str(root / "processed"),
                    val_ratio=0.5,
                    min_seconds=0.05,
                    max_seconds=1.0,
                ),
                model=ModelConfig(frames_per_step=2),
                training=TrainingConfig(output_dir=str(root / "run")),
            )
            with patch(
                "tts_from_scratch.prepare.phonemize",
                side_effect=lambda text: ["a"] if text == "あ" else ["i"],
            ):
                summary = prepare_dataset(config)
            self.assertEqual(summary.train_records, 1)
            self.assertEqual(summary.validation_records, 1)
            self.assertEqual(summary.speakers, 1)

            processed = root / "processed"
            vocabulary = Vocabulary.load(processed / "vocab.json")
            train = TTSDataset(processed / "manifest_train.jsonl", vocabulary, audio)
            validation = TTSDataset(processed / "manifest_val.jsonl", vocabulary, audio)
            batch = TTSCollate(frames_per_step=2)([train[0], validation[0]])
            self.assertEqual(batch["text_ids"].shape[0], 2)
            self.assertEqual(batch["mels"].shape[1], audio.n_mels)
            self.assertEqual(
                batch["gate_targets"].shape[1], batch["mels"].shape[2] // 2
            )
            self.assertTrue(bool(torch.isfinite(batch["mels"]).all()))

            mel = mel_spectrogram(waveform, audio)
            reconstructed = mel_to_wav(mel, audio, iterations=2)
            output = root / "reconstructed.wav"
            save_wav(output, reconstructed, audio.sample_rate)
            decoded, sample_rate = load_wav(output)
            self.assertEqual(sample_rate, audio.sample_rate)
            self.assertGreater(decoded.numel(), 0)
            self.assertTrue(bool(torch.isfinite(decoded).all()))


if __name__ == "__main__":
    unittest.main()
