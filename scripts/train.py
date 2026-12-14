"""Fine-tune Wav2Vec2 on the train split and keep the model with the best val WER."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import Wav2Vec2CTCTokenizer

from bharatasr.data.collator import collate
from bharatasr.data.config import load_config
from bharatasr.data.dataset import SpeechDataset
from bharatasr.text import CTCVocabulary
from bharatasr.training import evaluate, load_model, pick_device, set_seed, train_one_epoch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    paths = load_config(args.data_config)["paths"]
    set_seed(config["seed"])
    device = pick_device()
    print(f"device: {device}")

    model_id, revision = config["model"]["id"], config["model"]["revision"]
    vocabulary = CTCVocabulary.from_tokenizer(
        Wav2Vec2CTCTokenizer.from_pretrained(model_id, revision=revision)
    )
    model = load_model(model_id, revision).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )

    def make_loader(split: str, shuffle: bool) -> DataLoader:
        frame = pd.read_parquet(Path(paths["split_dir"]) / f"{split}.parquet")
        dataset = SpeechDataset(frame, paths["audio_dir"], vocabulary)
        return DataLoader(
            dataset,
            batch_size=config["batch_size"],
            shuffle=shuffle,
            num_workers=config["num_workers"],
            collate_fn=collate,
        )

    train_loader = make_loader("train", shuffle=True)
    val_loader = make_loader("val", shuffle=False)
    print(f"train: {len(train_loader.dataset)} clips, val: {len(val_loader.dataset)} clips")

    history_path = Path(config["history_path"])
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text("")

    def log(entry: dict) -> None:
        with history_path.open("a") as file:
            file.write(json.dumps(entry) + "\n")
        print(entry)

    val = evaluate(model, val_loader, device, vocabulary)
    log({"epoch": 0, "val_loss": val["loss"], "val_wer": val["wer"], "val_cer": val["cer"]})
    best_wer, best_epoch = val["wer"], 0
    best_dir = Path(config["checkpoint_dir"]) / "best"

    for epoch in range(1, config["max_epochs"] + 1):
        start = time.time()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, device,
            config["grad_accum_steps"], config["max_grad_norm"],
        )
        val = evaluate(model, val_loader, device, vocabulary)
        log({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val["loss"],
            "val_wer": val["wer"],
            "val_cer": val["cer"],
            "seconds": round(time.time() - start),
        })
        if val["wer"] < best_wer:
            best_wer, best_epoch = val["wer"], epoch
            model.save_pretrained(best_dir)
            print(f"new best val WER {best_wer:.4f}, saved to {best_dir}")
        elif epoch - best_epoch >= config["patience"]:
            print(f"no improvement for {config['patience']} epochs, stopping")
            break

    print(f"best val WER {best_wer:.4f} at epoch {best_epoch}")


if __name__ == "__main__":
    main()