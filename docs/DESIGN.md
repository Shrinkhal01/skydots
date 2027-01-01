# SkyDots: design

## Why

Objects in drone photos are tiny. In VisDrone (validation set, 548 photos, 38,759 objects) the middle object is
23 pixels wide. A detector that shrinks a 1360 pixel photo to 416 pixels sees it as 7 pixels.

SkyDots answers one question with measured numbers:
**how many tiny objects can a small computer find, and what does each improvement cost in time?**

## Goals

1. Every number is measured by a script in this repository. Headline numbers have a 95% confidence interval.
2. The core (IoU, NMS, tiling, average precision) is written by hand, tested, and easy to read.
3. It ends as a service on Linux: small model, measured speed, safe defaults.

## Not goals

- No new network architecture. No claim to be state of the art.
- No tracking and no video in the first version.
- It must never be used to follow people. It counts objects in photos.

## Approaches considered

| Approach | Good | Bad |
|---|---|---|
| A. Train first, measure later | exciting | no baseline, nobody knows what helped |
| **B. Measure first, change one thing at a time (chosen)** | every gain has a proof | slower start |
| C. Use Ultralytics for everything | fast to build | the interesting parts are hidden; AGPL licence |

## Phases

| Phase | Result | Skill it trains |
|---|---|---|
| **1. Baseline** | one pass against slicing, two model sizes, accuracy and time | vision, statistics, DSA |
| 2. Why it fails | errors by size, class and crowding; pictures of misses | analysis |
| 3. Train | fine-tune YOLOX on VisDrone, one change per run, several seeds | deep learning |
| 4. Shrink | INT8, accuracy lost against time won | edge deployment |
| 5. Serve | a small HTTP service in a container, non-root, systemd, limits | Linux, security |
| 6. Show | demo, two-page report, the test-dev set opened once | communication |

## What phase 2 changed in the plan for phase 3

1. **Train on tiles at 1x and 2x.** Objects smaller than 8 pixels, as the network sees them, are never found.
2. **Show bus, truck and motorcycle more often.** Wrong names cost most in the rare classes.
3. **Measure "easy objects" after every run** (32 pixels or more, not hidden, alone). Before training the small model finds 71% of them.
4. **Leave the removal of doubles alone.** A perfect one would win 0.1 points.

5. **Leave out 297 training photos** that show the same place as a validation photo.

Training runs on the college server with NVIDIA H200 GPUs: `scripts/train_on_server.sh`.

## Rules for the experiment

- Phases 1 to 5 use the **validation** set only. The **test-dev** set is opened once, in phase 6.
- Thresholds are fixed before the run: score 0.05 for average precision, NMS IoU 0.5.
- Confidence intervals: bootstrap over **photos**, 1,000 rounds, seed 0. Two methods are compared on the same photos (paired).

## Classes

The detectors were trained on COCO. Six classes exist in both worlds:

| SkyDots class | VisDrone | COCO |
|---|---|---|
| person | pedestrian (1), people (2) | person (0) |
| bicycle | bicycle (3) | bicycle (1) |
| car | car (4), van (5) | car (2) |
| motorcycle | motor (10) | motorcycle (3) |
| bus | bus (9) | bus (5) |
| truck | truck (6) | truck (7) |

- Tricycle (7), awning-tricycle (8) and "others" (11) have no COCO class. They become **ignore boxes**.
- VisDrone "ignored regions" (0) are ignore boxes, too.
- A detection that matches no object and lies at least 50% inside an ignore box is not counted, neither right nor wrong.

## Interfaces (fixed, both builders rely on them)

A box is `[x1, y1, x2, y2]` in photo pixels (float). A list of n boxes is a NumPy array of shape (n, 4).
Detections of one photo: a dict `{"boxes": (n,4) float32, "scores": (n,) float32, "labels": (n,) int64}`.
Truth of one photo: a dict `{"boxes": (m,4) float32, "labels": (m,) int64, "occlusion": (m,) int64, "ignore": (k,4) float32}`.
Occlusion is the mark of VisDrone: 0 = nothing hidden, 1 = up to half, 2 = more than half.
Labels are 0..5 = person, bicycle, car, motorcycle, bus, truck (`skydots/classes.py`, `CLASS_NAMES`).

| File | Functions |
|---|---|
| `skydots/boxes.py` | `iou_matrix(a, b)`, `inside_share(a, b)`, `nms(boxes, scores, labels, iou_limit)` -> kept indices, best score first |
| `skydots/tiles.py` | `make_tiles(width, height, size, overlap)` -> list of `(x, y, w, h)`; `merge(whole, from_tiles, iou_limit, inside_limit)` -> detections |
| `skydots/score.py` | `match_photo(det, truth, iou_limit)`; `average_precision(...)`; `evaluate(dets, truths)` -> AP50, AP50:95, per class, recall by size; `bootstrap_ci(...)`, `paired_bootstrap(...)`, `bootstrap_mean(values, photo, photo_count)` |
| `skydots/errors.py` | `sort_misses(det, truth)` -> one reason for each object; `sort_false_alarms(det, truth)` -> kind and target; `repair(det, truth, kind)`; `covered_share(boxes)`; `list_objects(dets, truths)` |
| `skydots/visdrone.py` | `load_truth(folder)` -> `{photo name: truth}`; `photo_paths(folder)` |
| `skydots/detector.py` | `Detector(onnx_path)`; `.detect(image_bgr, score_limit)` -> detections in photo pixels; `.input_size` |
| `skydots/predict.py` | `one_pass(detector, image, ...)`, `sliced(detector, image, ..., zoom=1)` |
| `scripts/01_run.py` | runs one setting over all photos, saves detections and times |
| `scripts/02_report.py` | reads them, writes `results/phase1.json` and `docs/PHASE_1.md` tables |
| `scripts/04_why.py` | reason for every miss, value of each repair, crowds, easy objects |
| `scripts/05_check_with_tide.py` | compares the repair values with the official TIDE tool |
| `scripts/06_zoom.py` | scores enlarged tiles, by size in the photo and as the network sees it |
| `scripts/07_pictures.py` | sheets of errors, they stay on your computer |
| `scripts/08_figures.py` | the two charts of phase 2 |
| `skydots/crops.py` | `make_crops(image, truth, size, looks, rare_first, rng)` -> list of (picture, boxes, labels) |
| `skydots/network.py` | `build(name, weights)`; `compute_loss(model, images, targets)`; `TorchDetector`; `export_onnx(...)` |
| `scripts/09_train.py` | trains and scores one run |
| `scripts/10_compare.py` | compares all runs, writes `results/phase3.md` |
| `scripts/train_on_server.sh` | the whole phase 3 with one command |

## Code style (the owner learns from this code)

- Simple Python that a student can read. One idea per line. No clever one-liners.
- Short functions with clear names. A one-line docstring for each function.
- Only NumPy, OpenCV and ONNX Runtime at run time. No PyTorch before phase 3.
- Tests first. Small worked examples with numbers that can be checked by hand.

## Data licence

VisDrone photos are for academic use. They are **not** copied into this repository, and photos with people are not
published. YOLOX weights are Apache-2.0 (Megvii).
