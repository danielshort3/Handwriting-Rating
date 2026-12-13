"""Reproduce the published weights' per-image scores, without training or network access."""
import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.ReLU(),
                         nn.Conv2d(b, b, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))


def network():
    model = nn.Sequential()
    for i, (a, b) in enumerate(((1, 64), (64, 128), (128, 256)), 1):
        model.add_module(f"conv_block_{i}", block(a, b))
    model.add_module("classifier", nn.Sequential(
        nn.Flatten(), nn.Linear(2304, 4096), nn.ReLU(), nn.Dropout(),
        nn.Linear(4096, 4096), nn.ReLU(), nn.Dropout(), nn.Linear(4096, 10)))
    path = ROOT / "models/model_3.pth"
    print("Weights SHA-256", hashlib.sha256(path.read_bytes()).hexdigest())
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def personal():
    files = sorted((ROOT / "custom_data").glob("[0-9]/*.jpg"))
    labels = np.array([int(f.parent.name) for f in files])
    assert np.all(np.bincount(labels, minlength=10) == 11)
    pixels = []
    for path in files:
        with Image.open(path) as im:
            resized = im.convert("RGB").resize((28, 28), Image.Resampling.BILINEAR)
            pixels.append(255 - np.asarray(resized.convert("L")))
    return np.array(pixels), labels


def mnist():
    data = ROOT / "data"
    x = np.fromfile(next(data.rglob("t10k-images-idx3-ubyte")), dtype=np.uint8, offset=16)
    y = np.fromfile(next(data.rglob("t10k-labels-idx1-ubyte")), dtype=np.uint8, offset=8)
    assert len(y) == 10000
    return x.reshape(10000, 28, 28), y


@torch.inference_mode()
def score(model, images, truth):
    x = torch.tensor(images, dtype=torch.float32).unsqueeze(1) / 255
    pred = torch.cat([model(chunk).argmax(dim=1) for chunk in x.split(64)]).numpy()
    print(int((pred == truth).sum()), "/", len(truth))
    print(np.bincount(truth[pred == truth], minlength=10))
    return pred


if __name__ == "__main__":
    torch.set_num_threads(4)
    model = network()
    images, truth = personal()
    pred = score(model, images, truth)
    with (ROOT / "personal-predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["sample", "digit", "prediction"])
        writer.writerows(zip(range(1, len(pred) + 1), truth, pred))
    print("Predictions for 9", pred[truth == 9])
    score(model, *mnist())
