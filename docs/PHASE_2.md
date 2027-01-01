# Phase 2: why it fails

## The question
Phase 1 found **32.6%** of all objects (small model with tiles). **What happened to the other 67.4%?**

**Picture it:** a teacher marks an exam. "Wrong" teaches nothing. The teacher writes next to each answer **why** it is wrong.

## Six reasons, one for each object
Say it as **"Five Uncles Went Looking, Saw Nothing"**:

| | Reason | Meaning | Small model with tiles |
|---|---|---|---|
| **F** | found | right name, IoU 0.5 or more, score 0.3 or more | 32.6% |
| **U** | unsure | box and name are right, but the score is below 0.3 | 19.0% |
| **W** | wrong class | the box fits, the name is wrong | 5.2% |
| **L** | loose box | the name is right, the IoU is only 0.1 to 0.5 | 15.1% |
| **S** | shared box | the only fitting box already belongs to a neighbour | 0.2% |
| **N** | not seen | no box near it | 27.9% |

The first reason that fits is taken, from top to bottom.

![Reasons by size](../results/phase2_reasons.png)

## A worked example: loose box
- Real car: (0, 0, 10, 10). Box of the model: (0, 6, 10, 16), so it lies **6 pixels too low**.
- Shared area: 10 x 4 = **40**. Together: 100 + 100 - 40 = **160**.
- IoU = 40 / 160 = **0.25** -> below 0.5 -> **loose box**.
- The same 6 pixels on a car of 60 pixels: 60 x 54 = 3240, together 3960, IoU **0.82** -> found.
- **Tiny objects lose more**, because the same mistake in pixels is a larger part of them.

## What each error costs
"What would AP50 be **if this error did not exist?**" Each one is repaired alone, so the values do not add up.

| Error | Small model with tiles | Big model with tiles |
|---|---|---|
| **not seen** | **+9.6** | **+13.3** |
| **loose box** | **+7.9** | **+7.4** |
| **wrong class** | **+7.9** | **+9.1** |
| false alarm on background | +1.0 | +1.3 |
| double box | +0.1 | +0.1 |

- **Misses cost a lot, false alarms cost little.** A better rule against doubles is not worth the work.
- **Wrong class** hits the **rare** classes: bus +16.8, motorcycle +10.9, truck +10.0, but person only +1.5
  -> because each class counts the same in the mean, and the few right boxes drown:
  **8,494** boxes call a car "truck", only **354** "truck" boxes lie on a real truck.

## The main result: two walls
Phase 1 left one question open: below 8 pixels nearly nothing is found. **Why?**
Test: cut **smaller tiles and enlarge them** 2 or 4 times. The photo stays the same, the network sees larger objects.

![Found by size](../results/phase2_zoom.png)

- **Wall 1, the grid.** Seen smaller than 8 pixels: **less than 1%** is found, by every look
  -> because the finest grid cell of YOLOX is 8 pixels.
- **Cars:** left four different curves, right the curves for 0.31x, 1x and 2x nearly become **one**
  -> because for cars the size **as the network sees it** decides. So enlarging works.
- **Wall 2, the photo.** People at the same network size are found **less** the more they were enlarged
  -> because enlarging makes pixels bigger, **it adds no detail**. People under 8 pixels stay at 2% or less, even at 4x.

**Picture it:** wall 1 is a fishing net with holes that are too big. Wall 2 is a blurred photo: a magnifying glass only shows a bigger blur.

### What does it win?

| Looks | AP50 | Gain over phase 1 (95% interval) | Found under 8 px | Time |
|---|---|---|---|---|
| Small model, whole photo + tiles (phase 1) | 18.9 | | 0.2% | 204 ms |
| **Small model, and tiles 2x** | **22.1** | **+3.3 (+2.8 to +3.7)** | 6.1% | 775 ms |
| Small model, and tiles 4x | 19.8 | +1.0 (+0.4 to +1.5) | 9.4% | 2781 ms |
| Big model, whole photo + tiles (phase 1) | 29.1 | | 0.0% | 1380 ms |
| **Big model, and tiles 2x** | **33.2** | **+4.2 (+3.5 to +4.9)** | 7.1% | 4960 ms |

- **2x helps both models. 4x goes too far:** it finds a few more tiny objects, but AP50 falls again (22.1 -> 19.8).
  I did not measure why. My guess: tiles of 104 pixels cut larger objects into pieces.
- **The price is high:** 3.8 times the time for +3.3 points. The big model with normal tiles needs 6.8 times the time and wins +10.2.
- **Lesson:** look closer **once**, then think harder.
- This computer is slower than the one of phase 1 (204 against 176 ms for the same work). Compare times only inside this table.

## Crowded or hidden?
Crowded objects are found less often. But objects in a crowd are also more often **hidden**. Which one is the cause?
Only objects of 16 to 32 pixels, so size cannot be the answer (small model with tiles, found in %):

| | car, alone | car, crowded | person, alone | person, crowded |
|---|---|---|---|---|
| **nothing hidden** | 72.1 | 57.8 | 57.3 | 38.1 |
| **up to half hidden** | 34.0 | 15.3 | 27.4 | 32.3 |

Crowded = 30% or more of the box lies under one neighbour.

- **Hidden is the larger loss, in both classes:** cars 72 -> 34, people 57 -> 27. Both are clear.
- **Crowded costs extra, but not always.** Clear for people with nothing hidden (57 -> 38) and for half hidden cars (34 -> 15).
  In the other two cases the intervals overlap, so I cannot say.
- **A trap I nearly fell into:** for all classes together, half hidden objects gave 24.6 alone and 24.2 crowded.
  That looks like "the crowd does not matter". In truth half hidden cars **lose** a lot, and the mean hides it.
- **Lesson:** look at each class before you believe a mean.

## No excuse: the easy objects
- Large (32 pixels or more), nothing hidden, alone: the small model still misses **29%**, the big one **17%**.
- In 24 random pictures of them, about **17 are clear vehicles seen steeply from above** (judged by eye)
  -> because the model learned from COCO, and most COCO photos are taken from the ground.
- **Training has to repair this.** These objects are already large enough, so no zoom will.

## What the pictures showed
- 24 random "false alarms on background" with a score of 0.5 or more: **about half are real objects that nobody marked**
  (a bus, parked cars, people). I judged this by eye, please look again yourself.
- So the true precision is a little **better** than measured.

## Can we trust the numbers?
- All ten AP50 values of phase 1 came out **exactly the same** in a new run.
- The repair values agree with the official **TIDE** tool within **0.3 points** (`scripts/05_check_with_tide.py`).
- The small difference has two causes: TIDE repairs each object only once over all kinds of errors, and it also repairs boxes inside ignore boxes.
- Intervals: 1,000 bootstrap rounds over photos. All tables: [causes](../results/phase2_why.md), [zoom](../results/phase2_zoom.md).

## Honest limits
- Everything here is measured on the validation set. The 2x zoom was **chosen** on it, like the joining rule.
- Enlarged tiles also show **less of the surroundings**. That could be a part of wall 2. I did not separate the two.
- "Hidden" is a mark by the people who labelled VisDrone, in three rough steps.
- More than half hidden objects are found **more** often in a crowd (13.9%) than alone (2.6%). I do **not** know why.
- "Seen from above" and "not marked" come from looking at 24 pictures each. VisDrone has no mark for them.
- Times come from the first 50 photos, on a cloud server with one thread.

## What this means for phase 3

| Decision | Because |
|---|---|
| **Train on tiles at 1x and 2x** | below 8 network pixels nothing is found (wall 1) |
| **Do not use 4x** | AP50 falls from 22.1 to 19.8 |
| **Show bus, truck and motorcycle more often** | wrong names cost most in rare classes |
| **Do not tune the removal of doubles** | it is worth 0.1 points |
| **Measure "easy objects" again after training** | this number shows if the view from above was learned |

## Your work

**Read, in this order:** `errors.py` (`sort_misses` -> `sort_false_alarms` -> `repair`) -> `predict.py` (`look_twice`, the `zoom`) -> `score.py` (`bootstrap_mean`)

**Write again until it is fluent**
1. `sort_misses`: why is the list of reasons written from the last to the first?
2. `covered_share`
3. `bootstrap_mean`: why does it draw photos and not objects?

Check yourself: `python3 -m pytest tests/test_errors.py -q`

**Look yourself:** open `results/pictures/false_alarms_on_background.png` and `missed_easy.png` (made by `scripts/07_pictures.py`).
Count the real objects and the views from above. Do you get my numbers?

**Predict first, then try**
- Set `FITS` in `errors.py` to 0.3. Which reason shrinks most?
- The whole photo is shrunk by 0.31 for the small model. How large must a car be in the photo to pass wall 1?
  Calculate 8 / 0.31, then look at the grey curve on the left.

**Say aloud in one minute:** "Why are tiny objects lost?", with the two walls and the number 8.
