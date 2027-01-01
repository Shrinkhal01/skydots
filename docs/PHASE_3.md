# Phase 3: train

**State: ready to start.** Results come after the training.

## The question
The model learned from COCO, so mostly from photos taken on the ground. **What does it win when it learns from drone photos?**

**Picture it:** a driver who knows every street from the car now gets a map from above. Same city, new view.

## Your prediction (write it before you start)
> AP50 of the small model with all looks is **22.1** now. After training it will be: ____
> The class that wins most will be: ____, because ____

## Three runs, one change each
Say it as **"All Birds Climb"**:

| | Run | What is new | Because phase 2 showed |
|---|---|---|---|
| | before | nothing, no training | the start: 22.1 |
| **A** | A_tiles | train on the whole photo and on tiles | 29% of the easy objects are missed |
| **B** | B_zoom | half of the tiles are enlarged 2x | below 8 network pixels nothing is found |
| **C** | C_rare | choose the class first, then the object | wrong names cost most for bus and truck |

Each run is done with **3 seeds**, because one lucky run proves nothing.

## How one photo becomes five training pictures
1. Ignore boxes are painted **gray** -> because the model must not learn "nothing is here" where nobody looked.
2. The photo is mirrored, half of the time.
3. Five pictures: the whole photo, 2 tiles, 2 tiles enlarged 2x -> because the detector looks the same way later.
4. Colours change a little -> because light is never the same.
5. Objects under **4 network pixels** are left out -> because nothing can be learned from them.

Example for the whole photo: 1360 pixels become 416, so everything is multiplied by 0.31.
A person of 12 pixels becomes 12 x 0.31 = **3.7** -> left out. A car of 40 pixels becomes **12.2** -> stays.

Look at real ones: `results/pictures/training_crops.png` (made by `--check`).

## Two traps, already closed
- **The same place in training and validation.** 24 places appear in both lists: the same street from the same drone, seconds apart.
  These **297 training photos are left out**, 6,174 stay. Otherwise the score would be too good.
  The test photos of phase 6 share no place with the training photos (only the file names were read).
- **Numbers that are too short.** The fast number type of the GPU (bfloat16) moves in steps of **2 pixels** near 400.
  For a person of 8 pixels that is a quarter of the body. So the last part of the network uses normal numbers.

## Start it on the server
```bash
git clone https://github.com/Shrinkhal01/skydots.git && cd skydots   # only the first time
git switch phase-3-train && git pull
tmux new -s skydots                 # because the training must survive a lost connection
bash scripts/train_on_server.sh
```
- **Leave:** press `Ctrl+b`, then `d`. **Come back:** `tmux attach -t skydots`.
- **Stopped?** Start the same command again. Finished runs are skipped, a half run continues after its last epoch.
- **First only test it:** `ONLY_CHECK=1 bash scripts/train_on_server.sh`
- The script takes only **free** GPUs, at most 2, because others use the server, too. Choose yourself with `GPUS="1"`.
- The log shows the hours that are left after the first 50 steps.

## Before it trains, it checks itself
| Check | It stops when |
|---|---|
| all tests | one fails |
| 20 pictures learned by heart | the loss does not fall by 20% |
| the model without training | AP50 is more than 0.3 away from phase 2 |

## Get the results to your Mac
```bash
cd ~/Shrinkhal-Github/Projects/skydots
scp -r YOUR_SERVER:skydots/results/phase3 YOUR_SERVER:skydots/results/phase3.md YOUR_SERVER:skydots/results/phase3_gains.json results/
scp "YOUR_SERVER:skydots/models/skydots_*.onnx" models/
```

## Honest limits
- Learning rate, 30 epochs and the picture sizes are common values. They were **not** tuned.
- The **last** model counts, not the best one on the validation photos -> because choosing there would be cheating a little.
- The script was rehearsed on a small computer without a GPU. The time on the H200 is not known yet.
- A short rehearsal (B_zoom, 800 photos, 2 epochs) lifted AP50 from 21.7 to 38.7 on 40 random validation photos.
  That only proves that the training works. It is **not** a result: too few photos, no interval.

## Your work
**Read, in this order:** `skydots/crops.py` (`make_crops` from top to bottom) -> `skydots/network.py` (`compute_loss`) -> `scripts/09_train.py` (`train_one_epoch`)

**Write again until it is fluent**
1. `choose_window`: why can the window never leave the photo?
2. `train_one_epoch`: the five lines every training has: picture in, loss, `zero_grad`, `backward`, `step`.

**Prepare to explain:** why 297 photos are left out, why there are 3 seeds, and why only one thing changes per run.
