"""Shape, masking and gradient tests for the from-scratch acoustic model."""

from __future__ import annotations

import os
import unittest


# Some Windows Python distributions load two compatible OpenMP runtimes through
# NumPy and PyTorch.  This keeps the unit test process usable on those installs.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch

from tts_from_scratch.config import ModelConfig
from tts_from_scratch.losses import TacotronLoss
from tts_from_scratch.model import TacotronLite


class TacotronLiteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)

    def setUp(self) -> None:
        torch.manual_seed(7)
        self.n_mels = 8
        self.config = ModelConfig(
            vocab_size=32,
            embedding_dim=16,
            encoder_channels=16,
            encoder_kernel=3,
            encoder_layers=3,
            encoder_lstm=8,
            prenet_dim=12,
            attention_rnn=16,
            decoder_rnn=16,
            attention_dim=8,
            location_channels=8,
            location_kernel=3,
            postnet_channels=16,
            postnet_kernel=3,
            postnet_layers=3,
            dropout=0.1,
            frames_per_step=2,
            max_decoder_steps=4,
            gate_threshold=0.5,
        )
        self.model = TacotronLite(32, self.n_mels, self.config, padding_idx=0)
        # Non-zero ids after text_lengths deliberately verify that lengths, not
        # just a lucky run of zero padding ids, control the encoder and attention.
        self.text_ids = torch.tensor(
            [[1, 2, 3, 4, 5], [6, 7, 8, 20, 21]], dtype=torch.long
        )
        self.text_lengths = torch.tensor([5, 3], dtype=torch.long)
        self.mels = torch.randn(2, self.n_mels, 7)
        self.mel_lengths = torch.tensor([7, 5], dtype=torch.long)

    def test_teacher_forcing_backward_and_padding_masks(self) -> None:
        self.model.train()
        outputs = self.model(
            self.text_ids, self.text_lengths, self.mels, self.mel_lengths
        )

        self.assertEqual(tuple(outputs["mel_before"].shape), (2, self.n_mels, 8))
        self.assertEqual(tuple(outputs["mel_after"].shape), (2, self.n_mels, 8))
        self.assertEqual(tuple(outputs["gate_logits"].shape), (2, 4))
        self.assertEqual(tuple(outputs["alignments"].shape), (2, 4, 5))
        self.assertTrue(torch.equal(outputs["output_lengths"], self.mel_lengths))
        self.assertTrue(
            torch.equal(
                outputs["alignments"][1, :, 3:],
                torch.zeros_like(outputs["alignments"][1, :, 3:]),
            )
        )
        self.assertTrue(
            torch.equal(
                outputs["mel_after"][1, :, 5:],
                torch.zeros_like(outputs["mel_after"][1, :, 5:]),
            )
        )

        criterion = TacotronLoss(
            frames_per_step=self.config.frames_per_step,
            gate_weight=0.5,
            guided_attention_weight=0.1,
            guided_attention_sigma=0.2,
        )
        losses = criterion(
            outputs, self.mels, self.mel_lengths, self.text_lengths
        )
        expected_keys = {
            "loss",
            "total_loss",
            "mel_before_loss",
            "mel_after_loss",
            "gate_loss",
            "guided_attention_loss",
        }
        self.assertEqual(set(losses), expected_keys)
        for loss in losses.values():
            self.assertEqual(loss.ndim, 0)
            self.assertTrue(bool(torch.isfinite(loss)))

        losses["loss"].backward()
        gradient = self.model.decoder.mel_projection.weight.grad
        self.assertIsNotNone(gradient)
        assert gradient is not None
        self.assertTrue(bool(torch.isfinite(gradient).all()))
        self.assertGreater(float(gradient.abs().sum()), 0.0)

    def test_encoder_and_losses_ignore_padding_values(self) -> None:
        self.model.eval()
        changed_text = self.text_ids.clone()
        changed_text[1, 3:] = torch.tensor([29, 30])
        with torch.no_grad():
            memory_a = self.model.encoder(self.text_ids, self.text_lengths)
            memory_b = self.model.encoder(changed_text, self.text_lengths)
            outputs = self.model(
                self.text_ids, self.text_lengths, self.mels, self.mel_lengths
            )
        self.assertTrue(torch.allclose(memory_a, memory_b, atol=0.0, rtol=0.0))

        changed_targets = self.mels.clone()
        changed_targets[1, :, 5:] = 10_000.0
        criterion = TacotronLoss(frames_per_step=2)
        original = criterion(
            outputs, self.mels, self.mel_lengths, self.text_lengths
        )
        changed = criterion(
            outputs, changed_targets, self.mel_lengths, self.text_lengths
        )
        self.assertTrue(
            torch.allclose(original["mel_before_loss"], changed["mel_before_loss"])
        )
        self.assertTrue(
            torch.allclose(original["mel_after_loss"], changed["mel_after_loss"])
        )
        self.assertTrue(torch.allclose(original["loss"], changed["loss"]))

    def test_autoregressive_inference_shapes(self) -> None:
        self.model.eval()
        # A zero threshold deterministically exercises early stopping without
        # requiring a trained checkpoint; min_decoder_steps still forces 2 steps.
        outputs = self.model.inference(
            self.text_ids,
            self.text_lengths,
            max_decoder_steps=4,
            gate_threshold=0.0,
            min_decoder_steps=2,
        )
        self.assertEqual(tuple(outputs["mel_before"].shape), (2, self.n_mels, 4))
        self.assertEqual(tuple(outputs["mel_after"].shape), (2, self.n_mels, 4))
        self.assertEqual(tuple(outputs["gate_logits"].shape), (2, 2))
        self.assertEqual(tuple(outputs["alignments"].shape), (2, 2, 5))
        self.assertTrue(
            torch.equal(outputs["output_lengths"], torch.tensor([4, 4]))
        )
        self.assertTrue(bool(torch.isfinite(outputs["mel_after"]).all()))
        self.assertTrue(
            torch.equal(
                outputs["alignments"][1, :, 3:],
                torch.zeros_like(outputs["alignments"][1, :, 3:]),
            )
        )


if __name__ == "__main__":
    unittest.main()
