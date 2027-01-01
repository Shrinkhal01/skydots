# Review log

One row for each mistake that was found. Each one becomes a **rule**, so the next review starts smarter.
At most 3 rounds for each phase.

## Phase 2, round 1

| Found | Fixed? | Rule from now on |
|---|---|---|
| 4 detector tests looked for the model in a folder of an old computer, so they were **always skipped**, also on GitHub | 1 of 4 runs now. The other 3 need the reference photo from the repository `shrinkhal-portfolio-base` next to this one | **1. Read the skipped tests, not only the green ones.** No absolute paths in tests |
| First version of the crowd result: "the crowd does not matter for half hidden objects". True for the mean, wrong for cars | yes, the table now shows cars and people apart | **2. Look at each class before you believe a mean** |
| First idea about tiny objects: "only the grid is the limit". The 4x test showed a second limit, the photo itself | yes, both walls are described | **3. When one limit is removed, test one step further** |
| About half of the sure false alarms on background are real objects without a label (judged by eye, 24 pictures) | written into the limits | **4. Look at pictures before you believe a count** |
| Two sentences in the first draft were stronger than the data: a crowd effect with overlapping intervals, and a reason for the loss at 4x that nobody measured | yes, both now say what is not known | **5. Before writing "because", ask: did I measure this?** |

## Still open

- GitHub runs the tests without the model file, so the real model is only tested on your own computer.
