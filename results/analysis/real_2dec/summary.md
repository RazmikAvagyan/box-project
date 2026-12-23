# Real runs of 2026-12-02: Map agent (AI and rules) and the 60-min drift run

Data: results/from_lab_2026-12-02 (read only). Grid 8 (N = 64), focus point 27, one focus photo every 30 s, check_map every 60 s, maps at least 120 s apart, box read only (cooler broken). No AI was called for this analysis.

**The runs are not equal conditions.** They ran one after another with the SLM warming up: the SLM started at AI (Gemini) 27.91 °C, rules run 1 28.69 °C, rules run 2 29.15 °C and warmed at 1.46, 0.84, 0.65 °C/h. **Rules run 1 never re-mapped after its second map at 155 s**: its last check was at 6.5 min, then the map predictor (which sees only the box temperature) skipped 16 checks; it is switched off for the real runs since. Rules run 2 stopped at 22.5 min (box timeout, before the fix) and is rebuilt from the lab database. Eta relative to the eta right after the run's first map takes out the different starting eta, but depends on how good that one map was (the AI run's first map gave 29.2, its later ones a median of 43.1); eta relative to the median post-map eta of the run is less tied to one map. Neither takes out the different warm-up.

## Per run

| run | min | mean η | η after 1st map | mean η / η after 1st map | last η / η after 1st map | median η after maps | mean η / median η after maps | maps | mapping % of time (maps + checks) | checks (skipped) | median check | SLM start → end (°C) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AI (Gemini) | 30.0 | 36.2 | 29.2 | 1.24 | 1.53 | 42.4 | 0.85 | 5 | 2.4 (4.4) | 24 (0) | 0.868 | 27.91 → 28.63 |
| rules run 1 | 30.0 | 33.3 | 37.5 | 0.89 | 0.55 | 41.6 | 0.80 | 2 | 1.0 (1.5) | 6 (16) | 0.929 | 28.69 → 29.09 |
| rules run 2 | 22.5 | 38.7 | 39.6 | 0.98 | 0.93 | 40.4 | 0.96 | 2 | 1.4 (3.1) | 16 (0) | 0.873 | 29.15 → 29.39 |

## Per map

**Post-map η (η after) is the median of the first 3 focus photos after the map** (one photo jitters by about ±2), everywhere in this summary, also in the relative columns above. η before = last photo before the next map. Slope and SLM rate are linear fits over the photos until the next map (at least 3 photos); the slope is in % per min of the fit's value at the map time.

| run | map at (min) | in use (min) | η after | η before next | η slope (%/min) | SLM rate (°C/min) | time to < 0.9 (min) | time to < 0.8 (min) |
|---|---|---|---|---|---|---|---|---|
| AI (Gemini) | 0.0 | 9.6 | 29.2 | 27.1 | -0.25 | 0.0300 | not reached (≥ 9.6) | not reached (≥ 9.6) |
| AI (Gemini) | 9.6 | 6.0 | 37.9 | 33.2 | -2.20 | 0.0275 | 5.9 | not reached (≥ 6.0) |
| AI (Gemini) | 15.6 | 7.5 | 42.4 | 34.1 | -2.55 | 0.0229 | 5.4 | not reached (≥ 7.5) |
| AI (Gemini) | 23.1 | 6.0 | 43.8 | 39.2 | -2.04 | 0.0208 | 5.9 | not reached (≥ 6.0) |
| AI (Gemini) | 29.1 | 0.9 | 44.5 | - | - | - | not reached (≥ 0.9) | not reached (≥ 0.9) |
| rules run 1 | 0.0 | 2.6 | 37.5 | 36.7 | -2.03 | 0.0162 | not reached (≥ 2.6) | not reached (≥ 2.6) |
| rules run 1 | 2.6 | 27.4 | 45.6 | - | -2.24 | 0.0138 | 7.9 | 10.9 |
| rules run 2 | 0.0 | 17.1 | 39.6 | 34.6 | -0.54 | 0.0106 | 17.0 | not reached (≥ 17.1) |
| rules run 2 | 17.1 | 5.4 | 41.3 | - | -1.93 | 0.0109 | 5.4 | not reached (≥ 5.4) |

## Drift run (14:08, 60 min, box closed, no maps)

SLM 24.08 → 27.77 °C, box air 21.45 → 22.77 °C. Correlation of the reference frame to the first frame:

| below | at (min) | SLM rise (°C) | box rise (°C) |
|---|---|---|---|
| 0.5 | 3.5 | +0.31 | +0.12 |
| 0.1 | 10.7 | +0.94 | +0.35 |
| 0 | 32.0 | +2.41 | +0.89 |

Lagged correlation of d(corr)/dt with the temperature rates (60 s moving average first; positive lag: the temperature change comes first):

- dSLM/dt: -0.61 at lag 0, most negative -0.63 at -8.0 min (the curve is nearly flat around its minimum: no clear lag)
- dBox/dt: -0.44 at lag 0, most negative -0.45 at -6.0 min (the curve is nearly flat around its minimum: no clear lag)

Both temperatures rise steadily through the run while the correlation falls, so these correlations also hold for any two slow trends; they cannot separate the SLM from the box air or from time.

## Focus test after the clipping fix (13:02, grid 8)

| patterns per input | point | η | theory | shutter divisor | linearity | lower bound |
|---|---|---|---|---|---|---|
| 8 | 0 | 33.9 | 50.5 | 16 | 0.928 | no |
| 8 | 27 | 31.5 | 50.5 | 8 | 0.925 | no |
| 8 | 63 | 31.7 | 50.5 | 8 | 0.925 | no |
| 16 | 0 | 36.7 | 50.5 | 16 | 0.932 | no |
| 16 | 27 | 34.5 | 50.5 | 16 | 0.932 | no |
| 16 | 63 | 34.2 | 50.5 | 16 | 0.932 | no |

## In short

- **Does the AI keep eta higher?** Not shown. Relative to the eta right after its first map the AI run averaged 1.24 (higher than both rules runs: rules 0.89 and 0.98), but mostly because its first map was weak; relative to the median post-map eta it averaged 0.85 (between the two rules runs: 0.80 and 0.96); in absolute eta 36.2 (between the two rules runs: 33.3 and 38.7). The AI did keep re-mapping where rules run 1 stopped, and it ended at 44.8 (0.9 min after its last map) against 20.7. With one run each, a different warm-up state and rules run 1 never re-mapping, this is no fair test.
- **Cost:** the AI made 5 maps (4 re-maps), 2.4 % of the run measuring maps (4.4 % with checks) and 24 checks, against 1.0 % (2 maps) and 1.4 % (2 maps) for the rules runs.
- **Map lifetime vs SLM warming:** over the 8 maps with a fit, the eta slope after a map and the SLM warming rate correlate with r = +0.08: no clear dependence. The median eta slope is -2.0 % per minute, at warming rates of 0.011-0.030 °C/min; the maps whose eta barely fell (slope above -1 %/min: AI (Gemini) at 0 min, -0.25 %/min, rules run 2 at 0 min, -0.54 %/min) are all first maps of their runs. Few maps, and the warming rate, map quality and time of day go together, so this cannot rule out a dependence either.
