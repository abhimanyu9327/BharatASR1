"""Compare the pretrained and fine-tuned models on the test set, clean and with white noise."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from torch.utils.data import DataLoader
from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2ForCTC

from bharatasr.data.collator import collate
from bharatasr.data.config import load_config
from bharatasr.data.dataset import SpeechDataset
from bharatasr.text import CTCVocabulary
from bharatasr.training import evaluate, load_model, pick_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/best")
    parser.add_argument("--noise-clips", type=int, default=200)
    args = parser.parse_args()

    config = load_config(args.config)
    paths = load_config(args.data_config)["paths"]
    device = pick_device()
    print(f"device: {device}")

    model_id, revision = config["model"]["id"], config["model"]["revision"]
    vocabulary = CTCVocabulary.from_tokenizer(
        Wav2Vec2CTCTokenizer.from_pretrained(model_id, revision=revision)
    )
    models = {
        "pretrained": load_model(model_id, revision).to(device),
        "finetuned": Wav2Vec2ForCTC.from_pretrained(args.checkpoint).to(device),
    }

    test = pd.read_parquet(Path(paths["split_dir"]) / "test.parquet")
    subset = test.sample(n=args.noise_clips, random_state=config["seed"])
    conditions = [
        ("clean", test, None),
        ("subset_clean", subset, None),
        ("subset_10dB", subset, 10.0),
        ("subset_0dB", subset, 0.0),
    ]

    results, predictions = [], []
    for condition, frame, snr_db in conditions:
        dataset = SpeechDataset(
            frame, paths["audio_dir"], vocabulary, snr_db=snr_db, noise_seed=config["seed"]
        )
        loader = DataLoader(
            dataset,
            batch_size=1,
            num_workers=config["num_workers"],
            collate_fn=collate,
        )
        for name, model in models.items():
            result = evaluate(model, loader, device, vocabulary)
            results.append({
                "condition": condition,
                "model": name,
                "clips": len(frame),
                "wer": result["wer"],
                "cer": result["cer"],
            })
            print(results[-1])
            predictions += [
                {"condition": condition, "model": name, **row} for row in result["predictions"]
            ]

    report_dir = Path(paths["report_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "test_results.json").write_text(json.dumps(results, indent=2) + "\n")
    with (report_dir / "test_predictions.jsonl").open("w") as file:
        for row in predictions:
            file.write(json.dumps(row) + "\n")
    print(f"wrote {len(results)} results and {len(predictions)} predictions to {report_dir}")


if __name__ == "__main__":
    main()