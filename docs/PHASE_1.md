# Phase 1: the baseline

## The question
Is it better to use a **bigger model**, or to **look closer** with a small one?

**Picture it:** you search for ants on a football field. You can buy better glasses (big model), or walk along the field with
your old glasses (tiles).

## What was measured
- 548 photos, 2 models, one look or tiles, 2 ways to shrink, 3 ways to join the boxes.
- Everything on the same photos, one processor core, 1,000 bootstrap rounds.

## Why one look fails: a worked example
- Photo 1360 pixels wide -> model input 416 -> factor 416 / 1360 = **0.31**
- Middle object: 23 pixels x 0.31 = **7 pixels**
- The finest cell of YOLOX is **8 pixels**. The object is smaller than one cell -> it is lost.
- With tiles the factor is **1**, so the object keeps its 23 pixels.

## What came out
- **Tiles: +12.4 AP50** for the small model (6.5 -> 18.9), **+13.3** for the big one (15.8 -> 29.1).
- **Small model + tiles beats big model + one look** at almost the same time.
- **A better shrinking method changed nothing** (-0.1, interval -0.3 to +0.1). I had expected a gain.

## The surprise: the clever rule lost
Boxes from tiles and from the full photo must be joined. Three rules:

| Rule | Idea | AP50 small | AP50 big |
|---|---|---|---|
| **simple** | all boxes together, remove doubles by IoU | **18.9** | **29.1** |
| trusted | sure boxes of the full photo come first | 17.6 | 27.0 |
| whole_first | every box of the full photo comes first | 13.7 | 22.9 |

- `whole_first` lost, **because** a very unsure box (score 0.07) could delete a sure one (0.85).
- `trusted` also deletes a box that lies **inside** another box of its class. That is right for one wide table, **but wrong for a crowd**:
  a parked car behind another car lies half inside its box, too.
- **Lesson:** a rule that repairs one photo can damage 548. Measure it.

## Can we trust the number?
- Our AP50 and the **official COCO tool** give the same value to 5 decimals in three settings (`scripts/03_check_with_coco.py`).
- Intervals come from drawing **photos**, not objects, because objects in one photo belong together.

## Honest limits
- The simple rule was **chosen** on these photos. The final proof is the test-dev set in phase 6.
- AP50 of 18.9 is still **low**. The model never saw a photo from above.
- The simple rule still draws one large car two times now and then.
- The time for tiles was measured with the `trusted` rule. Joining is a tiny part of it.

## Your work

**Read, in this order:** `boxes.py` (`iou_matrix`, `nms`) -> `tiles.py` (`make_tiles`, `join_simple`) -> `score.py` (`match_photo`, `average_precision`)

**Write again until it is fluent**
1. IoU of two boxes
2. NMS for one class
3. `make_tiles`
4. average precision for one class

Check yourself: `python3 -m pytest tests/test_boxes.py tests/test_tiles.py -q`

**Predict first, then try**
- Set `JOIN_IOU` in `tiles.py` to 0.9. More or fewer boxes? Better or worse AP50?
- `overlap_share=0` in `look_twice`. Which objects are lost?

**Say aloud in one minute:** "Bigger model or closer look?", with the two numbers 15.8 and 18.9.
