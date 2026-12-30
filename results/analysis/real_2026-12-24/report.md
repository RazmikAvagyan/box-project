# Two real runs on 24 December 2026: rules and AI

- **Run 1 (rules):** `real_agent_rules_1h_closed_2026-12-24_16-55`
- **Run 2 (AI, Gemini):** `real_agent_gemini_1h_closed_2026-12-24_17-56`

Both runs took 60 minutes on the real setup with the box closed. They used the same grid (8 x 8), focus point (27) and
check settings. The cooler was off the whole time in both runs. The 3-minute test (16-10) is left out.

## Main result

- Run 1 made 7 maps and had a mean focus η of 37.3. Run 2 made 4 maps and had 34.9.
- **This does not show that rules are better than AI.** There is only one run of each kind, and in run 2 the AI made the same
  decision as the rules every time it was asked.
- So the difference must come from something else: the state of the setup, the timing of the limit change, or chance.

## Table

|  | Run 1 (rules) | Run 2 (AI, Gemini) |
|---|---|---|
| Focus η, whole run (mean ± standard deviation) | 37.3 ± 3.1 | 34.9 ± 2.7 |
| Focus η, without the first 15 min | 37.9 ± 2.5 | 35.5 ± 2.2 |
| Number of maps | 7 | 4 |
| Mean time between maps (min) | 9.5 | 16.4 |
| Number of checks | 48 | 45 |
| Median check | 0.907 | 0.904 |
| Lowest check | 0.758 | 0.748 |
| Time on maps + checks (s) | 59 + 71 = 130 (3.6 %) | 33 + 66 = 100 (2.8 %) |
| SLM temperature, start to end (°C) | 28.72 to 29.20 (+0.49) | 29.20 to 29.39 (+0.19) |
| AI calls (failed) | 0 (0) | 4 (0) |
| Missed box readings | 52 (longest gap 99 s) | 0 |

The ± is the spread of the photos within one run. It is not the uncertainty of the mean, and it can't be used to test
whether the runs differ. "Time between maps" is from one map to the next.

Words used here:
- **Focus η:** how much brighter the focus is than the average background.
- **Map check:** how well the map still predicts the camera image (1 = perfect).
- **Limit:** below this check value the map counts as too old.

## What the plots show (measured)

**1. Focus η (`01_eta.png`).** η jumps up after each new map, except that the last jump in each run is small, and then falls
slowly. Directly after a new map, η also gets lower during the hour: from about 42 to 36 in run 1 and from about 38 to 36 in
run 2 (mean of the first 3 photos, without each run's first map). The check of a new map stays about the same (0.94 to 0.95). So a
part of the fall in η is not seen by the check.

**2. Map check (`02_check.png`).** The limit is 0.80 at first. After 3 new maps have been checked, it becomes 0.9 x the median
of the last 3 new-map checks, which is about 0.85. This happened after **27.8 min in run 1, but only after 49.3 min in run 2**.
The limit is not saved in the database. It was calculated from the agent's rule, and it fits all 84 "too old or not" decisions
in the notes.

**3. Temperatures (`03_temperatures.png`).** In run 1 everything warmed more: SLM +0.49 °C (run 2: +0.19), box +0.23 °C
(+0.08), room +0.2 °C (0.0). Run 2 started where run 1 ended, with an already warm SLM. In run 1, 52 box readings in a row were
missed, from 3050 s to 3140 s. The longest time without a good reading was 99 s. The box line is flat there because the last
good value was used again. Checks and focus photos went on normally.

**4. How fast a map gets old (`04_map_ageing.png`).** Each thin line is one map, and each thick line is the average of a run's
maps. The first map of each run is left out completely. The last map is only a thin line and not in the average, because the
end of the run cut it off. Each thick line ends where the first of its maps was replaced.

Maps got old faster in run 1: at an age of about 7 min the average check was 0.85 in run 1 and 0.91 in run 2. Run 2 reached
0.83 only after 17 min.

**Run 2's average comes from only 2 maps** (run 1: 5 maps), and these two got old at very different speeds. **The difference does
not show that the AI is better:** the AI made the same decisions as the rules, it does not change how fast a map gets old, and
there is only one run of each kind.

The small text under the plot gives the SLM warming of each run. This table shows when the check of each map fell to 0.85, and how much the SLM had
warmed by then:

| Run | Map made at | Age when the check fell to 0.85 | SLM change by then | SLM warming while the map was used |
|---|---|---|---|---|
| 1 | 11.6 min | 5.0 min | +0.05 °C | 0.65 °C/h |
| 1 | 19.1 min | 5.6 min | +0.05 °C | 0.57 °C/h |
| 1 | 27.6 min | about 7 min (replaced at 0.850) | +0.05 °C | 0.47 °C/h |
| 1 | 34.6 min | 8.7 min | +0.05 °C | 0.37 °C/h |
| 1 | 44.1 min | 12.7 min | +0.08 °C | 0.36 °C/h |
| 2 | 3.1 min | 10.9 min | +0.03 °C | 0.19 °C/h |
| 2 | 20.1 min | 20.3 min | +0.05 °C | 0.17 °C/h |

The last map of each run is not in the table, because its check did not fall that far before the run ended.

## The questions

### Did the AI ever decide differently from the rules?

**No.** Run 2 had 42 scheduled checks. The AI was asked 4 times, always after the fixed check had already said "map too old".
All 4 times it chose "measure a new map", which is also what the rules do.

The first of these was refused by the safety check, because the last map was only 94 s old (at least 120 s are needed). The
rules' plan was refused for the same reason. The AI was never asked while the map was still good, so these runs can't show
whether it would choose a better moment than the rules.

### Can the stronger SLM warming in run 1 explain the different number of maps?

**Possibly a part of it, but the data does not prove it.**

For it:
- Slower SLM warming goes together with slower ageing, between the runs and also inside run 1.
- At a check of 0.85, the age of the maps differs by a factor of 4 (5 to 20 min). The SLM change is more alike (0.03 to
  0.08 °C).

Against a simple answer:
- The SLM sensor has steps of about 0.027 °C, so these changes are only 1 to 3 steps. This is too coarse for an exact rule.
- At the same SLM change (about 0.05 °C), the mean check was lower in run 2 (0.83) than in run 1 (0.86). The maps in run 2 were
  also older then. So the SLM change alone does not explain everything.
- Box and room warmed more in run 1 too, and everything slowed down with time. One run of each kind can't separate these.

Two other things also changed the number of maps:
- **The limit.** The last 3 maps of run 1 were made at checks of 0.850, 0.845 and 0.847. With the old limit of 0.80 they would
  not have been made at that moment. In run 2, two maps fell below 0.85 but stayed in use for 6 and 9 more minutes, because the
  limit was still 0.80.
- **The first map.** Run 2 replaced it after 3 min, run 1 after 11.5 min. This gave run 2 one early extra map.

### The first map gives a low check. How long does this last?

- **Run 1:** the check rose from 0.81 (1.6 min) to 0.91 (5.6 min) with the same map, then fell. Checks are 1 to 1.5 min apart,
  so the best moment was between about 4.5 and 7 min. η rose at the same time, from 29 to 37. **So the improvement lasted about
  5 to 6 minutes.** The check never reached the 0.94 to 0.95 of later new maps.
- **Run 2:** the check did not get better. It went from 0.77 (1.5 min) to 0.75 (3.1 min), then the map was replaced. We can't
  know if it would have improved later. The new map at 3.1 min was good at once (0.945).

The first map is not checked directly after it is made, only after 1.5 min. So we can't tell if it was bad from the start or
became bad in that time.

*Possible explanation, not measured:* the setup changes quickly just after the start (for example the SLM when it begins to
show patterns), so the first map belongs to a state that is soon gone. In run 1 the setup may have come back close to that
state for a short time.

## What we can and cannot conclude

**Measured:**
- Maps got old faster in run 1, and the SLM, box and room warmed more in run 1.
- The AI chose the same as the rules in 4 of 4 cases.
- The higher limit started 21 minutes earlier in run 1.
- The first map was poor in both runs.
- Missing box readings for 99 s did not stop the run or the maps.

**Possible explanations only:**
- SLM warming makes maps old. It fits the data, but box, room and time since the start changed together with it.
- The first map is poor because the setup is still settling.

**We cannot say:**
- that rules or AI is better,
- that more maps caused the higher η in run 1. η was already higher in run 1 directly after most new maps,
- what the AI would do if it were asked earlier.

## Ideas for the next runs

- Do several runs of each kind and change the order (rules first, then AI first).
- Let the SLM show patterns for some time before the first map, and start every run at a similar SLM temperature.
- Check the first map directly after it is made.
- To test the AI itself, ask it also when the map is not yet too old.

## Make the plots and the table again

    python -m analysis.real_runs <run folder> <run folder> ... --out results/analysis/<name>

All single values are in `details.json`. This report is written by hand; the script does not change it.
