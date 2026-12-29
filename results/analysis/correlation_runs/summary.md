# Correlation with the box closed, half open and open (25 December 2026)

Correlation: 1 = two photos show the same pattern, 0 = nothing in common. All values are means over many photo pairs.
Errors: three separate blocks of 500 s (8 min 20 s, 50 photos) after the first 5 minutes. Three blocks give only a rough error.

| | box closed | box half open | box open |
|---|---|---|---|
| Correlation, photos 10 s apart (median) | 0.997 | 0.970 | 0.960 |
| Photos 10 s apart below 0.9 | 0 of 179 | 14 of 179 | 31 of 179 |
| Correlation, 5 min apart, whole run | 0.899 | 0.582 | 0.842 |
| the same, three separate blocks after 5 min | 0.906 ± 0.011 | 0.637 ± 0.040 | 0.853 ± 0.068 |
| Correlation, 10 min apart, whole run | 0.741 | 0.382 | 0.725 |
| Falls below 0.8, whole run | 8.1 min | 2.0 min | 6.6 min |
| Falls below 0.8, without the first 5 min | 7.7 min | 2.6 min | 8.9 min |
| Falls below 0.5, whole run | 23.8 min | 6.7 min | 19.9 min |
| Falls below 0.5, without the first 5 min | not reached | 8.6 min | not reached |
| Simple exponential, whole / without 5 min | does not fit / does not fit | fits / does not fit | does not fit / does not fit |
| Stretched fit, whole run | 25 min, shape 1.32 (longer than the fit) | 10 min, shape 0.90 | 31 min, shape 1.18 (longer than the fit) |
| Stretched fit, without the first 5 min | 24 min, shape 1.28 (longer than the fit) | 13 min, shape 0.86 | 33 min, shape 1.34 (longer than the fit) |
| Last photo against the first (old way) | 0.43 | 0.01 | 0.43 |
| SLM change per minute (after 5 min, mean of the blocks) | +0.008 °C | -0.034 °C | -0.015 °C |
| Largest picture shift, added up | 0.17 channel pixels | 0.25 channel pixels | 0.25 channel pixels |
| Range of the mean brightness | 8 % | 8 % | 5 % |
| Pixels at 255 | 1.8 to 2.7 % | 2.1 to 3.3 % | 1.9 to 2.5 % |

## What the data shows (for these three runs)
- **Fast changes:** with the box closed, photos 10 s apart are almost the same (mean loss 0.3 %). Half open they
  lose 3.8 %, open 5.4 %. The loss does not grow from 10 s to 20 s, so these changes come and go; they are no drift.
- **Slow drift:** the half open run lost its pattern fastest. Closed and open can't be told apart: the open run was
  uneven (5 min correlation 0.72 in its first block, 0.93 in its last one).
- **The slow drift was smaller at the end of every run** than at its start, so the first minutes count a lot. The fast changes
  of the open run did not get smaller.
- **No sideways shift:** at most about a quarter of a channel pixel, not the same in the four channels; correcting it changes the
  mean correlation by at most 0.009. Brightness is not the reason either (the correlation ignores a common factor).
- **Pixels at 255** make the values a little uncertain, but the order of the runs at 5 and 10 min stays the same without them.
- **SLM temperature alone is not enough:** at the start of the closed run the correlation fell to 0.82 and came back to
  0.95, while the SLM sensor only rose slowly.

## The dip in the closed run
Not one bad photo, no shift (0.08 pixels), no brightness change (68.5 to 67.9), and it is in the whole picture. The
pattern moved away smoothly for about 110 s and then came back the same way: the photo of 20 s looks like the one of
400 s (0.98), the photo of 30 s like the one of 330 s (0.98). Something in the setup turned around. The
warm-up run also starts with fast changes, so a settling after the start of a run is likely; which part settles is not known.

## The same SLM temperature change
- **About 0.2 °C: too few pairs.** The runs reach this change after different times: closed 17 to 25 min, half open
  3 to 10 min, open 8 to 19 min. No group with the same lag and the same SLM
  change has at least 5 pairs in two runs.
- **About 0.1 °C, about 8 min apart: closed 0.76, open 0.91.** The closed run lost more at the same SLM change and
  lag. But most groups have only one or two pairs that share no time: a hint, no proof. Closed / half open: no common group.
- In the three runs together the loss follows the SLM change (rank correlation 0.91) a bit better than the time between the photos
  (0.79). Pairs overlap, so this describes the data and is no test.
- Warm-up, extra check: the SLM change per loss to 1/e is not constant (0.19 °C in the first 20 min, 0.49 °C at 60 to 80 min).

## Only likely
- Moving air causes the fast changes with an open box: they are small when it is closed. Nobody measured the air.
- The fast drift in the half open run has to do with cooling: the SLM and the box air cooled fastest there, most of all at its start.

## What the data cannot prove
- That the box position is the reason. There is one run per position, one after another, with different SLM temperatures, and
  the half open run started with a box still warm from the closed run (22.7 °C, open run 21.9 °C).
- That half open is worse than open. The half open run came first after opening the box and had to cool down most.
- Which part drifts (sample, SLM or optics).

Next measurement that would help: each position at least twice, in mixed order, each after about 30 min of waiting in that position.
