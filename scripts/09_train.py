"""Trains one YOLOX model on VisDrone and scores it like phase 1 and 2.

Easiest way: bash scripts/train_on_server.sh (it calls this script for every run).
One run:     python3 scripts/09_train.py --run B_zoom --seed 0
First look:  python3 scripts/09_train.py --check
"""

import argparse
import importlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from skydots import network
from skydots.classes import CLASS_NAMES
from skydots.crops import LOOKS, make_crops, to_targets
from skydots.errors import list_objects
from skydots.predict import look_twice
from skydots.score import bootstrap_ci, evaluate
from skydots.visdrone import load_truth, photo_paths, without_places_of

cv2.setNumThreads(0)  # threads of OpenCV and background processes do not mix: the processes would wait for ever

why = importlib.import_module("04_why")
zoom_report = importlib.import_module("06_zoom")

# One change per run. "before" is the COCO model without any training.
RUNS = {
    "before": None,
    "A_tiles": {"looks": "tiles", "rare_first": False},
    "B_zoom": {"looks": "zoom", "rare_first": False},
    "C_rare": {"looks": "zoom", "rare_first": True},
}

FULL_EPOCHS = 30
LEARNING_RATE = 0.01 / 64  # for one picture, as in the official training
LAST_RATE = 0.05           # the learning rate ends at 5% of its start
WARM_UP_EPOCHS = 1
EMA_DECAY = 0.9998
SCORE_LIMIT = 0.05
REPORT_STEP = 50
SEEN = ["whole photo", "tiles", "tiles 2x"]
MIXES = [SEEN[:1], SEEN[:2], SEEN]
CHECK_STEPS = 60
LONGEST_WAIT = 300  # seconds without a new photo, then stop with an error instead of waiting for ever


def read_arguments():
    """Read the settings from the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", choices=list(RUNS), help="what to train")
    parser.add_argument("--check", action="store_true", help="only test the data and the loss, 1 to 2 minutes")
    parser.add_argument("--model", choices=list(network.MODELS), default="nano")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=FULL_EPOCHS)
    parser.add_argument("--photos-per-step", type=int, default=16, help="each photo gives 5 pictures")
    parser.add_argument("--workers", type=int, default=8, help="processes that read photos")
    parser.add_argument("--data", default="data", help="folder with the two VisDrone folders")
    parser.add_argument("--limit", type=int, help="use only the first N photos, for a quick test")
    arguments = parser.parse_args()
    if arguments.run is None and not arguments.check:
        parser.error("choose --run NAME or --check")
    return arguments


# ---------- data ----------

class TrainingPhotos(Dataset):
    """Each item is one photo, cut into five pictures."""

    def __init__(self, folder, names, truths, size, settings, seed):
        """Remember where the photos are and how to cut them."""
        self.folder = Path(folder, "images")
        self.names = names
        self.truths = truths
        self.size = size
        self.looks = LOOKS[settings["looks"]]
        self.rare_first = settings["rare_first"]
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        """Number of photos."""
        return len(self.names)

    def __getitem__(self, number):
        """The five pictures of one photo. Same seed, epoch and photo give the same pictures."""
        rng = np.random.default_rng([self.seed, self.epoch, number])
        name = self.names[number]
        image = cv2.imread(str(self.folder / f"{name}.jpg"))
        if image is None:
            raise RuntimeError(f"Cannot read the photo {name}")
        return make_crops(image, self.truths[name], self.size, self.looks, self.rare_first, rng)


def make_batch(photos):
    """Put the pictures of several photos into two tensors."""
    crops = [crop for photo in photos for crop in photo]
    rows = max(1, max(len(labels) for _, _, labels in crops))
    images = np.stack([canvas.transpose(2, 0, 1) for canvas, _, _ in crops])
    targets = np.stack([to_targets(boxes, labels, rows) for _, boxes, labels in crops])
    return torch.from_numpy(images), torch.from_numpy(targets)


def load_training_photos(arguments, settings):
    """The training photos, without the places that appear in the validation photos."""
    train = Path(arguments.data, "VisDrone2019-DET-train")
    val = Path(arguments.data, "VisDrone2019-DET-val")
    all_names = [path.stem for path in photo_paths(train)]
    if len(all_names) == 0:
        raise SystemExit(f"No photos in {train}/images")
    val_names = [path.stem for path in photo_paths(val)]
    names = without_places_of(all_names, val_names)
    print(f"{len(names)} training photos, {len(all_names) - len(names)} left out (same place as a validation photo)")
    size = network.MODELS[arguments.model]["size"]
    return TrainingPhotos(train, names[:arguments.limit], load_truth(train), size, settings, arguments.seed)


def make_loader(photos, arguments):
    """Reads and mixes the photos in the background."""
    return DataLoader(
        photos,
        batch_size=arguments.photos_per_step,
        shuffle=True,
        drop_last=len(photos) > arguments.photos_per_step,
        num_workers=arguments.workers,
        collate_fn=make_batch,
        pin_memory=torch.cuda.is_available(),
        timeout=LONGEST_WAIT if arguments.workers > 0 else 0,
    )


# ---------- training ----------

def learning_rate_at(step, steps_per_epoch, epochs, pictures_per_step):
    """Starts at zero, rises for one epoch, then falls in a smooth curve."""
    highest = LEARNING_RATE * pictures_per_step
    warm_up = WARM_UP_EPOCHS * steps_per_epoch
    if step < warm_up:
        return highest * ((step + 1) / warm_up) ** 2
    progress = (step - warm_up) / max(1, epochs * steps_per_epoch - warm_up)
    curve = (1 + math.cos(math.pi * progress)) / 2
    return highest * (LAST_RATE + (1 - LAST_RATE) * curve)


def train(model, photos, arguments, folder, device):
    """Train, save after every epoch, and continue there after a stop. Returns the averaged model."""
    from yolox.utils import ModelEMA

    loader = make_loader(photos, arguments)
    pictures_per_step = arguments.photos_per_step * len(photos.looks)
    optimizer = network.make_optimizer(model, 0.0)
    averaged = ModelEMA(model, EMA_DECAY)
    history = []
    last = folder / "last.pt"
    if last.exists():
        saved = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        averaged.ema.load_state_dict(saved["averaged"])
        averaged.updates = saved["updates"]
        optimizer.load_state_dict(saved["optimizer"])
        history = saved["history"]
        print(f"continue after epoch {len(history)}")

    for epoch in range(len(history), arguments.epochs):
        photos.epoch = epoch
        torch.manual_seed(1000 * arguments.seed + epoch)
        history.append(train_one_epoch(model, averaged, optimizer, loader, epoch, arguments, pictures_per_step, device))
        state = {
            "model": model.state_dict(), "averaged": averaged.ema.state_dict(), "updates": averaged.updates,
            "optimizer": optimizer.state_dict(), "history": history,
        }
        torch.save(state, folder / "new.pt")
        (folder / "new.pt").replace(last)  # a stop while saving cannot destroy the old file
        (folder / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    return averaged.ema, history


def train_one_epoch(model, averaged, optimizer, loader, epoch, arguments, pictures_per_step, device):
    """One time over all photos. Returns the mean losses."""
    model.train()
    sums = {"total": 0.0, "box": 0.0, "objectness": 0.0, "name": 0.0}
    start = time.perf_counter()
    for number, (images, targets) in enumerate(loader, start=1):
        step = epoch * len(loader) + number - 1
        rate = learning_rate_at(step, len(loader), arguments.epochs, pictures_per_step)
        for group in optimizer.param_groups:
            group["lr"] = rate
        images = images.to(device, non_blocking=True).float()
        targets = targets.to(device, non_blocking=True)
        losses = network.compute_loss(model, images, targets)
        if not torch.isfinite(losses["total"]):
            raise SystemExit(f"The loss is not a number (epoch {epoch + 1}, step {number}). Lower the learning rate.")
        optimizer.zero_grad()
        losses["total"].backward()
        optimizer.step()
        averaged.update(model)
        for key in sums:
            sums[key] += float(losses[key])
        if number % REPORT_STEP == 0 or number == len(loader):
            seconds = (time.perf_counter() - start) / number
            steps_left = arguments.epochs * len(loader) - step - 1
            means = "  ".join(f"{key} {value / number:.2f}" for key, value in sums.items())
            print(f"epoch {epoch + 1}/{arguments.epochs}  step {number}/{len(loader)}  {means}  "
                  f"rate {rate:.5f}  {1000 * seconds:.0f} ms per step  {steps_left * seconds / 3600:.1f} h left", flush=True)
    means = {key: value / len(loader) for key, value in sums.items()}
    means["seconds"] = time.perf_counter() - start
    return means


# ---------- score ----------

def find_all(model, model_name, folder, limit, device):
    """Run the model over the validation photos: whole photo, tiles, and tiles 2x."""
    size = network.MODELS[model_name]["size"]
    shrinking = network.TorchDetector(model, size, device, resize="area")
    enlarging = network.TorchDetector(model, size, device, resize="linear")
    looks = {name: {} for name in SEEN}
    paths = photo_paths(folder)[:limit]
    for number, path in enumerate(paths, start=1):
        image = cv2.imread(str(path))
        whole, tiles, _ = look_twice(shrinking, image, SCORE_LIMIT)
        _, enlarged, _ = look_twice(enlarging, image, SCORE_LIMIT, zoom=2)
        for name, found in zip(SEEN, [whole, tiles, enlarged]):
            looks[name][path.stem] = found
        if number % 100 == 0:
            print(f"scored {number} of {len(paths)} photos", flush=True)
    return looks


def score(looks, truths):
    """The numbers of phase 1 and 2 for one model."""
    result = {}
    for mix in MIXES:
        detections = zoom_report.put_together([looks[name] for name in mix])
        numbers = evaluate(detections, truths)
        item = {key: numbers[key] for key in ["ap50", "ap50_95", "per_class", "recall_by_size"]}
        item["ap50_ci"] = bootstrap_ci(detections, truths)
        item["easy_objects"] = why.easy_objects(list_objects(detections, truths), len(truths))
        result[" + ".join(mix)] = item
    return result


def save_looks(looks, path):
    """Save all boxes, so that two runs can be compared photo by photo."""
    columns = {"photo": [], "look": [], "boxes": [], "scores": [], "labels": []}
    names = sorted(looks[SEEN[0]])
    for look_number, look_name in enumerate(SEEN):
        for photo_number, photo_name in enumerate(names):
            found = looks[look_name][photo_name]
            count = len(found["scores"])
            columns["photo"].append(np.full(count, photo_number))
            columns["look"].append(np.full(count, look_number))
            for key in ["boxes", "scores", "labels"]:
                columns[key].append(found[key])
    arrays = {key: np.concatenate(parts) for key, parts in columns.items()}
    np.savez_compressed(path, photo_names=np.array(names), **arrays)


def check_start(result, model_name):
    """Before training, the model must be as good as in phase 2. If not, something is broken."""
    old = json.loads((ROOT / "results/phase2_zoom.json").read_text())[model_name]["mixes"]
    for name in ["whole photo + tiles", "whole photo + tiles + tiles 2x"]:
        now, before = 100 * result[name]["ap50"], 100 * old[name]["ap50"]
        print(f"CHECK {name}: phase 2 gave {before:.2f}, this computer gives {now:.2f}")
        if abs(now - before) > 0.3:
            raise SystemExit("The start model is not the one of phase 2. Do not train before this is clear.")


# ---------- quick check ----------

def draw_crops(photos, path):
    """Save the pictures of three photos with their boxes, to look at them before training."""
    rows = []
    for number in range(min(3, len(photos))):
        cells = []
        for canvas, boxes, labels in photos[number]:
            picture = canvas.copy()
            for (x1, y1, x2, y2), label in zip(boxes.astype(int), labels):
                top_left, above = (int(x1), int(y1)), (int(x1), int(y1) - 2)
                cv2.rectangle(picture, top_left, (int(x2), int(y2)), (60, 220, 60), 1)
                cv2.putText(picture, CLASS_NAMES[label][:3], above, cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 255), 1)
            cells.append(picture)
        rows.append(np.hstack(cells))
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack(rows))
    print("look at", path)


def check_loss(model, photos, device):
    """Learn the same few pictures again and again. The loss must fall, or there is a mistake in the code."""
    images, targets = make_batch([photos[number] for number in range(min(4, len(photos)))])
    images, targets = images.to(device).float(), targets.to(device)
    optimizer = network.make_optimizer(model, 0.002)
    model.train()
    values = []
    for _ in range(CHECK_STEPS):
        loss = network.compute_loss(model, images, targets)["total"]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        values.append(loss.item())
    first, last = np.mean(values[:5]), np.mean(values[-5:])
    print(f"CHECK loss on the same 20 pictures: {first:.2f} -> {last:.2f} after {CHECK_STEPS} steps")
    if last > 0.8 * first:
        raise SystemExit("The model cannot even learn 20 pictures by heart. Do not train before this is clear.")


# ---------- main ----------

def run_folder_name(arguments):
    """Name of the run. Short tests get their own name, so nobody mistakes them for the real run."""
    name = f"{arguments.model}_{arguments.run}_seed{arguments.seed}"
    if arguments.epochs != FULL_EPOCHS:
        name += f"_{arguments.epochs}epochs"
    if arguments.limit is not None:
        name += f"_{arguments.limit}photos"
    return name


def describe(arguments, device):
    """The settings and the computer, for the log and the result file."""
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT)
    return {
        "run": arguments.run, "model": arguments.model, "seed": arguments.seed, "epochs": arguments.epochs,
        "photos_per_step": arguments.photos_per_step, "limit": arguments.limit, "settings": RUNS.get(arguments.run),
        "commit": commit.stdout.strip(), "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
    }


def main():
    """Check, or train one run and score it."""
    arguments = read_arguments()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(arguments.seed)
    description = describe(arguments, device)
    print(json.dumps(description), flush=True)
    model = network.build(arguments.model, ROOT / f"models/yolox_{arguments.model}.pth").to(device)

    if arguments.check:
        photos = load_training_photos(arguments, RUNS["C_rare"])
        draw_crops(photos, ROOT / "results/pictures/training_crops.png")
        check_loss(model, photos, device)
        return

    name = run_folder_name(arguments)
    folder = ROOT / "results/raw/phase3" / name
    folder.mkdir(parents=True, exist_ok=True)
    history = []
    if RUNS[arguments.run] is not None:
        photos = load_training_photos(arguments, RUNS[arguments.run])
        model, history = train(model, photos, arguments, folder, device)

    val = Path(arguments.data, "VisDrone2019-DET-val")
    truths = load_truth(val)
    looks = find_all(model, arguments.model, val, arguments.limit, device)
    truths = {photo: truths[photo] for photo in looks[SEEN[0]]}
    save_looks(looks, folder / "found.npz")
    result = score(looks, truths)
    for mix_name, item in result.items():
        print(f"RESULT {name}  {mix_name}: AP50 {100 * item['ap50']:.1f}", flush=True)
    if arguments.run == "before" and arguments.limit is None:
        check_start(result, arguments.model)
    if RUNS[arguments.run] is not None:
        network.export_onnx(model, network.MODELS[arguments.model]["size"], ROOT / f"models/skydots_{name}.onnx")
    out = ROOT / "results/phase3"
    out.mkdir(parents=True, exist_ok=True)
    summary = {"description": description, "history": history, "scores": result}
    (out / f"{name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("finished", name)


if __name__ == "__main__":
    main()
