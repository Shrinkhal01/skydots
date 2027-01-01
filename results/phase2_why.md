<!-- made by scripts/04_why.py, do not edit by hand -->

## What happened to each object

| Share of all objects, in % | found | unsure | wrong class | loose box | shared box | not seen | objects |
|---|---|---|---|---|---|---|---|
| nano, one look, area | 9.5 | 7.9 | 1.9 | 14.7 | 0.1 | 65.9 | 37182 |
| nano, tiles, simple | 32.6 | 19.0 | 5.2 | 15.1 | 0.2 | 27.9 | 37182 |
| s, one look, area | 21.6 | 10.8 | 2.2 | 11.4 | 0.3 | 53.6 | 37182 |
| s, tiles, simple | 43.2 | 15.4 | 3.3 | 11.1 | 0.3 | 26.7 | 37182 |

## The same by size: nano, tiles, simple

| Share of all objects, in % | found | unsure | wrong class | loose box | shared box | not seen | objects |
|---|---|---|---|---|---|---|---|
| <8 px | 0.2 | 2.0 | 1.7 | 16.9 | 0.0 | 79.3 | 2289 |
| 8-16 px | 9.8 | 17.1 | 5.6 | 19.6 | 0.3 | 47.6 | 9380 |
| 16-32 px | 33.0 | 24.9 | 6.4 | 15.3 | 0.3 | 20.1 | 13981 |
| 32-96 px | 55.5 | 17.2 | 4.4 | 11.2 | 0.0 | 11.7 | 10481 |
| >=96 px | 73.4 | 12.9 | 3.1 | 6.7 | 0.0 | 3.9 | 1051 |

## The same by size: s, tiles, simple

| Share of all objects, in % | found | unsure | wrong class | loose box | shared box | not seen | objects |
|---|---|---|---|---|---|---|---|
| <8 px | 0.0 | 0.6 | 0.1 | 9.1 | 0.0 | 90.1 | 2289 |
| 8-16 px | 12.9 | 17.3 | 3.3 | 16.7 | 0.3 | 49.6 | 9380 |
| 16-32 px | 46.7 | 21.1 | 4.6 | 10.6 | 0.4 | 16.5 | 13981 |
| 32-96 px | 70.7 | 10.5 | 2.6 | 7.8 | 0.2 | 8.4 | 10481 |
| >=96 px | 88.0 | 4.3 | 1.6 | 4.4 | 0.0 | 1.7 | 1051 |

## What each repair is worth, in AP50 points (95% interval)

| If this error did not exist | nano, tiles, simple | s, tiles, simple |
|---|---|---|
| loose box | +7.9 (+7.5 to +8.3) | +7.4 (+7.0 to +7.9) |
| wrong class | +7.9 (+7.1 to +8.7) | +9.1 (+8.1 to +10.0) |
| double | +0.1 (+0.1 to +0.2) | +0.1 (+0.1 to +0.1) |
| background | +1.0 (+0.9 to +1.1) | +1.3 (+1.1 to +1.4) |
| not seen | +9.6 (+9.0 to +10.4) | +13.3 (+12.5 to +14.3) |

## The same for each class: nano, tiles, simple

| If this error did not exist | person | bicycle | car | motorcycle | bus | truck |
|---|---|---|---|---|---|---|
| loose box | +14.5 | +3.2 | +17.6 | +9.8 | +1.4 | +1.2 |
| wrong class | +1.5 | +6.0 | +1.9 | +10.9 | +16.8 | +10.0 |
| double | +0.3 | +0.0 | +0.5 | +0.1 | +0.0 | +0.0 |
| background | +2.8 | +0.1 | +1.8 | +0.6 | +0.4 | +0.2 |
| not seen | +21.0 | +7.0 | +13.0 | +12.9 | +2.5 | +1.4 |

## The same for each class: s, tiles, simple

| If this error did not exist | person | bicycle | car | motorcycle | bus | truck |
|---|---|---|---|---|---|---|
| loose box | +11.4 | +5.0 | +12.1 | +10.8 | +1.5 | +3.7 |
| wrong class | +1.1 | +7.3 | +1.3 | +9.2 | +22.6 | +13.0 |
| double | +0.2 | +0.0 | +0.2 | +0.1 | +0.0 | +0.0 |
| background | +2.2 | +0.6 | +1.7 | +1.0 | +1.2 | +1.0 |
| not seen | +26.3 | +11.6 | +13.9 | +17.4 | +6.1 | +4.1 |

## Found by size and class: nano, tiles, simple

| Found, in % | person | bicycle | car | motorcycle | bus | truck |
|---|---|---|---|---|---|---|
| <8 px | 0.1 (0.0 to 0.3) | too few (49) | 0.5 (0.0 to 1.2) | 0.0 (0.0 to 0.0) | too few (9) | too few (11) |
| 8-16 px | 7.7 (6.7 to 8.7) | 0.0 (0.0 to 0.0) | 20.4 (17.9 to 22.9) | 3.2 (2.2 to 4.3) | too few (28) | 0.0 (0.0 to 0.0) |
| 16-32 px | 37.6 (35.3 to 39.7) | 1.8 (0.9 to 3.0) | 41.9 (39.5 to 44.1) | 14.1 (12.0 to 16.3) | 5.1 (1.2 to 10.9) | 7.1 (3.9 to 10.5) |
| 32-96 px | 63.9 (59.4 to 68.6) | 13.0 (8.4 to 17.8) | 61.3 (58.2 to 64.4) | 19.0 (15.8 to 22.9) | 48.5 (36.0 to 59.8) | 23.5 (18.7 to 28.1) |
| >=96 px | too few (28) | too few (3) | 76.1 (71.3 to 80.3) | too few (7) | too few (32) | 42.5 (32.6 to 52.0) |

## Found by size and class: s, tiles, simple

| Found, in % | person | bicycle | car | motorcycle | bus | truck |
|---|---|---|---|---|---|---|
| <8 px | 0.0 (0.0 to 0.0) | too few (49) | 0.1 (0.0 to 0.5) | 0.0 (0.0 to 0.0) | too few (9) | too few (11) |
| 8-16 px | 9.3 (8.2 to 10.4) | 0.6 (0.0 to 1.5) | 28.1 (25.5 to 31.0) | 5.0 (3.8 to 6.3) | too few (28) | 0.0 (0.0 to 0.0) |
| 16-32 px | 52.2 (49.4 to 54.6) | 9.9 (7.5 to 12.5) | 57.7 (54.8 to 60.5) | 23.8 (21.2 to 26.1) | 19.0 (9.3 to 30.0) | 11.6 (6.7 to 16.5) |
| 32-96 px | 74.4 (70.8 to 78.0) | 29.0 (23.0 to 35.6) | 77.2 (74.4 to 79.9) | 34.6 (31.0 to 38.5) | 61.2 (49.4 to 72.5) | 43.3 (37.6 to 49.4) |
| >=96 px | too few (28) | too few (3) | 89.9 (87.3 to 92.4) | too few (7) | too few (32) | 64.4 (53.1 to 75.0) |

## Easy objects: 32 px or more, nothing hidden, alone

| Found, in % | all classes | person | bicycle | car | motorcycle | bus | truck |
|---|---|---|---|---|---|---|---|
| nano, tiles, simple | 70.8 (66.4 to 75.2) | 85.6 (80.8 to 89.6) | too few (22) | 72.8 (67.6 to 78.3) | 15.0 (8.2 to 22.5) | too few (30) | 52.5 (42.5 to 62.5) |
| s, tiles, simple | 82.6 (78.5 to 86.6) | 90.5 (86.3 to 94.1) | too few (22) | 84.7 (79.8 to 89.7) | 31.7 (23.1 to 40.2) | too few (30) | 75.8 (65.0 to 85.4) |
| *number of objects* | 3345 | 348 | 22 | 2726 | 120 | 30 | 99 |

## Crowded or hidden? nano, tiles, simple, 16-32 px, all classes

| Found, in % | alone | touched | crowded |
|---|---|---|---|
| nothing hidden | 54.6 (51.1 to 57.7) | 46.2 (42.7 to 49.6) | 34.6 (30.9 to 38.2) |
| up to half hidden | 24.6 (22.1 to 27.4) | 24.8 (22.6 to 26.9) | 24.2 (22.2 to 26.1) |
| more than half hidden | 2.6 (0.9 to 4.7) | 2.8 (0.9 to 5.2) | 13.9 (11.4 to 16.5) |

## Crowded or hidden? nano, tiles, simple, 16-32 px, person

| Found, in % | alone | touched | crowded |
|---|---|---|---|
| nothing hidden | 57.3 (53.8 to 60.7) | 45.3 (40.4 to 50.4) | 38.1 (33.9 to 42.4) |
| up to half hidden | 27.4 (22.7 to 32.1) | 25.2 (21.3 to 29.3) | 32.3 (29.2 to 35.2) |
| more than half hidden | 5.4 (0.0 to 12.5) | too few (36) | 18.1 (13.3 to 23.0) |

## Crowded or hidden? nano, tiles, simple, 16-32 px, car

| Found, in % | alone | touched | crowded |
|---|---|---|---|
| nothing hidden | 72.1 (65.2 to 78.3) | 70.8 (65.0 to 76.4) | 57.8 (45.8 to 68.9) |
| up to half hidden | 34.0 (29.3 to 38.5) | 32.6 (29.7 to 35.7) | 15.3 (12.4 to 18.3) |
| more than half hidden | 2.3 (0.0 to 5.2) | 2.2 (0.0 to 4.7) | 5.4 (2.8 to 8.4) |

## Crowded or hidden? s, tiles, simple, 16-32 px, all classes

| Found, in % | alone | touched | crowded |
|---|---|---|---|
| nothing hidden | 65.6 (61.9 to 68.7) | 58.8 (55.0 to 62.3) | 51.8 (48.0 to 55.0) |
| up to half hidden | 37.5 (34.3 to 40.4) | 43.0 (40.3 to 45.7) | 39.9 (37.3 to 42.4) |
| more than half hidden | 4.3 (1.8 to 7.2) | 10.0 (5.4 to 14.3) | 20.6 (17.8 to 23.6) |

## Crowded or hidden? s, tiles, simple, 16-32 px, person

| Found, in % | alone | touched | crowded |
|---|---|---|---|
| nothing hidden | 70.9 (67.3 to 74.7) | 59.9 (54.0 to 65.8) | 55.8 (51.4 to 60.0) |
| up to half hidden | 40.5 (35.1 to 45.3) | 38.9 (34.0 to 43.8) | 48.6 (44.5 to 52.7) |
| more than half hidden | 5.4 (0.0 to 12.3) | too few (36) | 24.5 (19.2 to 30.2) |

## Crowded or hidden? s, tiles, simple, 16-32 px, car

| Found, in % | alone | touched | crowded |
|---|---|---|---|
| nothing hidden | 81.7 (74.6 to 87.9) | 81.9 (75.0 to 87.4) | 78.1 (68.1 to 87.5) |
| up to half hidden | 51.3 (46.3 to 56.2) | 57.1 (53.2 to 60.9) | 36.1 (31.3 to 40.3) |
| more than half hidden | 4.6 (1.4 to 8.7) | 11.8 (5.4 to 18.3) | 15.2 (10.7 to 19.6) |

## Missed objects, which wrong name did they get? nano, tiles, simple

| Real object, called -> | person | bicycle | car | motorcycle | bus | truck |
|---|---|---|---|---|---|---|
| person | 0 | 41 | 243 | 132 | 0 | 9 |
| bicycle | 63 | 0 | 55 | 68 | 0 | 3 |
| car | 36 | 0 | 0 | 19 | 94 | 247 |
| motorcycle | 285 | 57 | 451 | 0 | 2 | 33 |
| bus | 0 | 0 | 26 | 0 | 0 | 9 |
| truck | 6 | 0 | 54 | 1 | 16 | 0 |

## Missed objects, which wrong name did they get? s, tiles, simple

| Real object, called -> | person | bicycle | car | motorcycle | bus | truck |
|---|---|---|---|---|---|---|
| person | 0 | 48 | 92 | 122 | 0 | 2 |
| bicycle | 39 | 0 | 31 | 65 | 0 | 0 |
| car | 19 | 2 | 0 | 6 | 21 | 155 |
| motorcycle | 198 | 91 | 255 | 0 | 1 | 6 |
| bus | 0 | 0 | 26 | 0 | 0 | 15 |
| truck | 2 | 0 | 37 | 2 | 9 | 0 |

## All fitting boxes, right and wrong names: nano, tiles, simple

| Real object, called -> | person | bicycle | car | motorcycle | bus | truck |
|---|---|---|---|---|---|---|
| person | 6471 | 431 | 757 | 918 | 5 | 89 |
| bicycle | 50 | 193 | 83 | 171 | 1 | 11 |
| car | 176 | 17 | 10525 | 286 | 2893 | 8494 |
| motorcycle | 408 | 487 | 1073 | 1506 | 13 | 253 |
| bus | 8 | 0 | 130 | 0 | 147 | 155 |
| truck | 23 | 1 | 317 | 18 | 246 | 354 |

## All fitting boxes, right and wrong names: s, tiles, simple

| Real object, called -> | person | bicycle | car | motorcycle | bus | truck |
|---|---|---|---|---|---|---|
| person | 7074 | 492 | 263 | 953 | 1 | 18 |
| bicycle | 57 | 393 | 58 | 275 | 1 | 9 |
| car | 34 | 7 | 11734 | 87 | 1111 | 7778 |
| motorcycle | 513 | 902 | 664 | 2004 | 3 | 110 |
| bus | 0 | 0 | 111 | 0 | 153 | 171 |
| truck | 3 | 1 | 330 | 6 | 240 | 442 |
