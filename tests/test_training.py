from __future__ import annotations

import torch
from torch.utils.data import DataLoader
from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

from bharatasr.data.collator import collate
from bharatasr.training import evaluate, train_one_epoch


def tiny_model() -> Wav2Vec2ForCTC:
    config = Wav2Vec2Config(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        conv_dim=(16,),
        conv_kernel=(3,),
        conv_stride=(2,),
        num_conv_pos_embeddings=16,
        num_conv_pos_embedding_groups=2,
        ctc_loss_reduction="mean",
    )
    return Wav2Vec2ForCTC(config)


def tiny_loader(vocabulary) -> DataLoader:
    torch.manual_seed(0)
    items = [
        {
            "input_values": torch.randn(400 + 50 * i),
            "labels": torch.tensor(vocabulary.encode("hi")),
            "id": f"utt-{i}",
            "text": "hi",
        }
        for i in range(4)
    ]
    return DataLoader(items, batch_size=2, collate_fn=collate)


def test_train_one_epoch_lowers_loss(vocabulary):
    torch.manual_seed(0)
    model = tiny_model()
    loader = tiny_loader(vocabulary)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    device = torch.device("cpu")
    losses = [train_one_epoch(model, loader, optimizer, device, 2, 1.0) for _ in range(5)]
    assert losses[-1] < losses[0]


def test_evaluate_returns_metrics_and_predictions(vocabulary):
    result = evaluate(tiny_model(), tiny_loader(vocabulary), torch.device("cpu"), vocabulary)
    assert set(result) == {"loss", "wer", "cer", "predictions"}
    assert [p["id"] for p in result["predictions"]] == ["utt-0", "utt-1", "utt-2", "utt-3"]
    assert result["predictions"][0]["reference"] == "hi"