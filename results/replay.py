"""Validate a full set of aligned predictions and reproduce all official scores."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data import calculate_accuracy, prepare_data

SPLITS = ("wordshk", "colloquial", "classical")


def replay(path):
    with path.open(encoding="utf-8") as source:
        metadata = json.loads(next(source))
        predictions = [json.loads(line) for line in source]
    all_texts, all_positions, all_labels = [], [], []
    segments = {}
    for name in SPLITS:
        data = ROOT / "data"
        for extension in ("sent", "lb"):
            file = data / f"{name}.{extension}"
            if hashlib.sha256(file.read_bytes()).hexdigest() != metadata["corpus_sha256"][file.name]:
                raise ValueError(f"Corpus file differs from the scored revision: {file.name}")
        texts, positions, labels, _ = prepare_data(data / f"{name}.sent", data / f"{name}.lb")
        first = len(all_texts)
        segments[name] = slice(first, first + len(texts))
        all_texts.extend(texts)
        all_positions.extend(positions)
        all_labels.extend(labels)

    fingerprint = hashlib.sha256(json.dumps(all_texts, ensure_ascii=False).encode()).hexdigest()
    if fingerprint != metadata["texts_sha256"]:
        raise ValueError("Corpus texts or order differ from the archived predictions")
    if len(all_texts) != len(predictions) or any(len(text) != len(row) for text, row in zip(all_texts, predictions)):
        raise ValueError("Every code point in the corpus needs one aligned prediction")

    for name, section in {**segments, "all": slice(None)}.items():
        texts, positions, labels = all_texts[section], all_positions[section], all_labels[section]
        acc, per = calculate_accuracy(predictions[section], texts, positions, labels)
        print(f"{name:10s} {len(texts):4d} rows   accuracy {acc:.6f}   PER {per:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    replay(parser.parse_args().predictions)
