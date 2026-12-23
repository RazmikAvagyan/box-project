# Real runs: AI (Gemini, 2 Dec) vs rules (7 Dec)

Data read only: the AI run real_agent_gemini_2026-12-02_14-12 and the rules run real_agent_rules_2026-12-07_13-52. Both 30 min, grid 8, focus point 27, check every 60 s, maps at least 120 s apart, predictor off in the rules run (REAL_AGENT_RUN use_prediction False). The two runs started at a similar SLM and box temperature, but on different days.

**Mapping share:** each run's summary.json `map_time_share_pct` is maps **plus** checks (lab_time_on_maps_s sums measure_map and check_map). Both runs are shown with both definitions below, computed the same way.

| run | maps | mean η | η ≥ 35 (% of photos) | mapping % (maps only) | mapping % (maps + checks) | checks | SLM start → end (°C) | box start → end (°C) |
|---|---|---|---|---|---|---|---|---|
| AI (Gemini) 2 Dec | 5 | 36.2 | 62 | 2.4 | 4.4 | 24 | 27.91 → 28.63 | 22.82 → 23.11 |
| rules 7 Dec | 7 | 38.6 | 88 | 3.5 | 5.6 | 27 | 27.96 → 28.63 | 22.81 → 23.07 |

**Correction:** the rules brain is not limited to 2 maps. The "2 maps" in the 2 Dec analysis (results/analysis/real_2dec) is right only for those two rules runs: rules run 1 stopped re-mapping because of the predictor bug, and rules run 2 crashed at 22.5 min. With the predictor off, the rules run of 7 Dec made 7 maps (6 re-maps).

**First re-map at ~300 s (rules run):** the check that triggered it is **not stored** in the files available here. steps.csv keeps one check per loop, and after a re-map that is the verify check (0.940 at the 300 s loop). The run made 27 checks, but steps.csv shows only 21: the 6 missing ones are the 6 checks that triggered a re-map. This run's lab database (results/lab_state.sqlite on the lab PC, 7 Dec) is not in results/from_lab_2026-12-02/; the copy there ends with the 2 Dec runs. Stale limit at that moment: the run had no verify check yet (the first map at t = 0 has none; the photos at 30 and 60 s show no check), so fewer than fresh_n = 3 fresh verify checks → the fixed limit **0.8**. With the predictor off, the triggering check was therefore below 0.8 (the check before it, at 210 s, was 0.875).

