# SkyDots

**Finding tiny objects in drone photos on a small computer, with every number measured.**

In drone photos, people and cars are only dots. In the VisDrone validation set (548 photos, 38,759 objects) the middle
object is 23 pixels wide. A small detector shrinks the photo first, and the dots disappear.

> **Status: phase 1 of 6.** Nothing is trained yet. These are ready-made YOLOX models (trained on COCO).

## Result so far

| Same time, one processor core | AP50 | 95% CI | Median time |
|---|---|---|---|
| Large model (YOLOX-S), one look at the photo | 15.8 | 14.8 to 17.2 | 169 ms |
| **Small model (YOLOX-Nano), looking at tiles** | **18.9** | **18.0 to 20.0** | **176 ms** |

- **Looking closer beat thinking harder.** For almost the same time, the small model with tiles is
  **3.0 points better** than the big model with one look (95% CI +2.1 to +3.8, same photos).
- Tiles raise the small model from **6.5 to 18.9** AP50. The price is 11 times more time.
- Objects of 16 to 32 pixels found: **2% with one look, 33% with tiles**.
- **Below 8 pixels nearly nothing is found**, by any setting. That is the next problem.

All tables: [results/phase1_tables.md](results/phase1_tables.md). What it means: [docs/PHASE_1.md](docs/PHASE_1.md).

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
python3 -m pytest -q
./scripts/get_data.sh
python3 scripts/01_run.py --model nano --mode sliced --resize area --photos data/VisDrone2019-DET-val --models models --limit 20
```

To repeat the full table, run all six settings without `--limit`, then
`python3 scripts/02_report.py --photos data/VisDrone2019-DET-val`.

## How it works

```
photo --+--> whole photo, made smaller ------> YOLOX --+
        |                                              +--> join the boxes --> objects
        +--> tiles, at full size (20% overlap) > YOLOX --+
```

| File | What it does |
|---|---|
| `skydots/boxes.py` | overlap of boxes (IoU) and removal of doubles (NMS), written by hand |
| `skydots/tiles.py` | cuts the photo, and three rules to join the boxes |
| `skydots/score.py` | average precision, recall by size, bootstrap confidence intervals |
| `skydots/detector.py` | runs YOLOX with ONNX Runtime |
| `skydots/visdrone.py` | reads the dataset |
| `scripts/` | download, run, report, and a check against the official COCO tool |

## Limits

- **Validation set only.** The join rule was chosen on it, so 18.9 is slightly optimistic. The test-dev set stays closed until phase 6.
- Six classes that exist in both datasets. Tricycles are ignored, vans count as cars. **Do not compare with the VisDrone leaderboard.**
- Detections below a score of 0.05 are cut off.
- Times are from a cloud server (Intel Xeon, 1 thread), not yet from a small device.
- It counts objects. It must not be used to follow people.

## Plan

1. **Baseline (done)** 2. Why it fails 3. Train 4. Shrink to INT8 5. Serve on Linux 6. Final test and demo. Details: [docs/DESIGN.md](docs/DESIGN.md)

## Credits

Built by **Shrinkhal**, with **Claude** (Anthropic) as a coding assistant. Models: YOLOX by Megvii (Apache-2.0).
Data: VisDrone (Zhu et al., Tianjin University), for academic use, not included here. Code: MIT.
