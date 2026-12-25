<!-- made by scripts/02_report.py, do not edit by hand -->

## Accuracy and time

| Setting | AP50 | 95% CI | AP50:95 | Median time | Slowest 5% |
|---|---|---|---|---|---|
| nano, one look, linear | **6.5** | 6.0 to 7.2 | 3.3 | 14 ms | 15 ms |
| nano, one look, area | **6.5** | 5.9 to 7.1 | 3.3 | 16 ms | 18 ms |
| nano, tiles, simple | **18.9** | 18.0 to 20.0 | 8.9 | 176 ms | 217 ms |
| nano, tiles, whole_first | **13.7** | 13.2 to 14.4 | 5.6 | 176 ms | 217 ms |
| nano, tiles, trusted | **17.6** | 16.8 to 18.5 | 7.8 | 176 ms | 217 ms |
| s, one look, linear | **16.0** | 14.9 to 17.3 | 9.0 | 167 ms | 169 ms |
| s, one look, area | **15.8** | 14.8 to 17.2 | 9.0 | 169 ms | 171 ms |
| s, tiles, simple | **29.1** | 27.7 to 30.8 | 15.8 | 1179 ms | 1224 ms |
| s, tiles, whole_first | **22.9** | 21.9 to 24.3 | 11.3 | 1179 ms | 1224 ms |
| s, tiles, trusted | **27.0** | 25.7 to 28.6 | 13.8 | 1179 ms | 1224 ms |

## Differences, measured on the same photos

| Question | Change in AP50 | 95% CI | Clear? |
|---|---|---|---|
| Better resize, nano | -0.1 | -0.3 to +0.1 | no |
| Better resize, s | -0.2 | -0.3 to +0.1 | no |
| Tiles, nano | +12.4 | +11.7 to +13.2 | yes |
| Tiles, s | +13.3 | +12.2 to +14.2 | yes |
| Rule trusted against whole_first, nano | +3.9 | +3.3 to +4.4 | yes |
| Rule trusted against whole_first, s | +4.1 | +3.4 to +4.8 | yes |
| Rule trusted against simple, nano | -1.2 | -1.6 to -1.0 | yes |
| Rule trusted against simple, s | -2.1 | -2.7 to -1.6 | yes |
| Bigger model, one look | +9.4 | +8.6 to +10.4 | yes |
| Small model with tiles against big model with one look | +3.0 | +2.1 to +3.8 | yes |

## Objects found by size (score above 0.3)

| Setting | <8 px | 8-16 px | 16-32 px | 32-96 px | >=96 px |
|---|---|---|---|---|---|
| nano, one look, linear | 0.0 | 0.0 | 2.1 | 24.5 | 59.4 |
| nano, one look, area | 0.0 | 0.0 | 2.2 | 24.6 | 59.4 |
| nano, tiles, simple | 0.2 | 9.8 | 33.0 | 55.5 | 73.4 |
| nano, tiles, whole_first | 0.2 | 8.3 | 19.5 | 32.3 | 62.5 |
| nano, tiles, trusted | 0.2 | 9.6 | 31.0 | 50.7 | 69.9 |
| s, one look, linear | 0.0 | 0.6 | 12.9 | 50.5 | 82.0 |
| s, one look, area | 0.0 | 0.6 | 12.9 | 50.7 | 82.4 |
| s, tiles, simple | 0.0 | 12.9 | 46.7 | 70.7 | 88.0 |
| s, tiles, whole_first | 0.0 | 8.9 | 26.3 | 54.7 | 83.1 |
| s, tiles, trusted | 0.0 | 12.4 | 43.9 | 67.6 | 86.8 |
| *number of objects* | 2289 | 9380 | 13981 | 10481 | 1051 |

## AP50 by class

| Setting | person | bicycle | car | motorcycle | bus | truck |
|---|---|---|---|---|---|---|
| nano, one look, linear | 5.0 | 0.2 | 25.5 | 2.0 | 4.6 | 1.9 |
| nano, one look, area | 4.8 | 0.0 | 25.1 | 1.7 | 5.0 | 2.1 |
| nano, tiles, simple | 32.6 | 4.0 | 49.1 | 14.8 | 8.8 | 3.8 |
| nano, tiles, whole_first | 22.7 | 3.6 | 37.8 | 13.4 | 2.7 | 2.1 |
| nano, tiles, trusted | 30.3 | 3.7 | 47.0 | 14.8 | 6.5 | 3.4 |
| s, one look, linear | 15.5 | 1.9 | 47.3 | 9.3 | 14.8 | 7.4 |
| s, one look, area | 14.9 | 1.8 | 47.0 | 8.8 | 14.9 | 7.6 |
| s, tiles, simple | 40.9 | 10.4 | 63.1 | 24.4 | 22.2 | 13.5 |
| s, tiles, whole_first | 30.7 | 8.3 | 56.2 | 20.4 | 12.5 | 8.9 |
| s, tiles, trusted | 38.4 | 9.5 | 61.5 | 23.2 | 17.5 | 11.9 |
| *number of objects* | 13969 | 1287 | 16039 | 4886 | 251 | 750 |
