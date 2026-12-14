"""Model loading, one training epoch, and evaluation for Wav2Vec2 CTC."""

from __future__ import annotations

import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import Wav2Vec2ForCTC

from bharatasr.decode import greedy_decode
from bharatasr.metrics import error_rates
from bharatasr.text import CTCVocabulary

MODEL_INPUTS = ("input_values", "attention_mask", "labels")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(model_id: str, revision: str) -> Wav2Vec2ForCTC:
    """Pretrained Wav2Vec2 with a frozen CNN encoder and per-clip mean CTC loss."""
    model = Wav2Vec2ForCTC.from_pretrained(model_id, revision=revision)
    model.config.ctc_loss_reduction = "mean"
    model.freeze_feature_encoder()
    model.wav2vec2.masked_spec_embed.data.uniform_()
    return model


def train_one_epoch(
    model: Wav2Vec2ForCTC,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_accum_steps: int,
    max_grad_norm: float,
    log_every: int = 100,
) -> float:
    """One pass over loader; returns the mean training loss."""
    model.train()
    optimizer.zero_grad()
    total_loss = 0.0
    for step, batch in enumerate(loader, start=1):
        inputs = {key: batch[key].to(device) for key in MODEL_INPUTS}
        loss = model(**inputs).loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"loss is {loss.item()} at step {step}")
        (loss / grad_accum_steps).backward()
        total_loss += loss.item()
        if step % grad_accum_steps == 0 or step == len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            optimizer.zero_grad()
        if step % log_every == 0:
            print(f"  step {step}/{len(loader)}  loss {total_loss / step:.4f}")
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(
    model: Wav2Vec2ForCTC, loader: DataLoader, device: torch.device, vocabulary: CTCVocabulary
) -> dict:
    """Mean loss, corpus WER/CER and every prediction over `loader`."""
    model.eval()
    losses, predictions = [], []
    for batch in loader:
        inputs = {key: batch[key].to(device) for key in MODEL_INPUTS}
        output = model(**inputs)
        losses.append(output.loss.item())
        frame_lengths = model._get_feat_extract_output_lengths(inputs["attention_mask"].sum(-1))
        hypotheses = greedy_decode(output.logits, frame_lengths, vocabulary)
        for sample_id, reference, hypothesis in zip(batch["ids"], batch["texts"], hypotheses):
            predictions.append({"id": sample_id, "reference": reference, "hypothesis": hypothesis})
    rates = error_rates([p["reference"] for p in predictions], [p["hypothesis"] for p in predictions])
    return {"loss": sum(losses) / len(losses), **rates, "predictions": predictions}