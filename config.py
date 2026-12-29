"""All tunable numbers. Change them here only."""

import os

from env import load_env

load_env()     # .env (API keys, lab addresses) into os.environ before the settings below read it

TARGET_C = 20.0                    # box target [source: thesis]

OPTICS = {
    "focus_n_background": 200,     # random patterns for the unfocused background level (metrics.focus_test)
    # Slow change of the sample with time (min), on top of the temperature: corr ~ exp(-|dt| / tau). None = off
    # (the sample then depends only on the temperature and comes back exactly when the temperature comes back).
    "time_drift_tau_min": None,    # [estimate: not measured on our sample]
    "time_drift_step_s": 10,       # s, time grid of the phase random walk (interpolated in between) [estimate]
    # The sample is exactly X0 at T_ref_C. A property of the sample, not of the box: set_target() never changes it.
    "T_ref_C": TARGET_C,           # C [estimate: the sample is first mapped at the thesis target]
    "T_step_C": 0.02,              # C, grid step of the temperature chain (lab.TemperatureSample); rho = 0.9876
                                   # per step, the interpolation changes the correlation by < 1e-4 [estimate]
}

N = 64

MAIN = {
    "N": N,                        # SLM squares (inputs)
    "M": 64,                       # camera points (outputs)
    "image_shape": (8, 8),         # to show the M camera points as an image
    "L_ratio": 8,                  # L = L_ratio * N patterns
    "seed": 0,                     # fake lab (true matrix, patterns, noise)
    "ggs_seed": 1,                 # GGS random starts
    "test_seed": 5,                # fresh test patterns
    "noise_level": 0.04,           # SNR about 25, as measured in the GGS paper
    "phase_error": 0.3,            # SLM phase error in radians; [source: thesis]
    "flicker": 0.05,               # laser brightness change per photo
    "bit_depth": 8,                # camera bit depth
    "full_scale": 10 * N,          # fixed exposure; mean intensity ~ N, so speckle almost never saturates
    "n_test": 100,                 # test patterns for the prediction correlation
    "focus_target": 27,            # camera point for the focus image
    "max_iter": 3000,              # GGS iteration limit
    "tol": 1e-6,                   # GGS stop tolerance
    "n_restarts": 3,               # GGS restart rounds for stuck columns
    "restart_threshold": 0.25,     # good columns fit to about 0.2 with these imperfections, stuck columns to about 0.33
    "out_dir": "results/main",     # where plots and data are saved
}

DRIFT_TEST = {
    **MAIN,               # same lab, camera and GGS settings as main.py
    "duration_min": 5.0,           # test length [source: thesis, 4 to 5 minute test]
    "dt_s": 15,                    # time between photos in seconds (21 time points)
    "T0": TARGET_C,                # degrees C; box start temperature and thermostat target
    "warmup_s": 300,               # s, thermostat runs this long before the test (with control only)
    "T_c": 1.6,                    # degrees C, correlation temperature of the sample [estimate, source: thesis drift curve]
    "y_seed": 42,                  # the fixed random matrix Y of the temperature model
    "box_seed": 3,                 # sensor noise of the box simulation
    "ref_seed": 4,                 # noise of the separate reference photo for the output correlation
    # Long test: one map at t = 0, then long_min minutes, in each room of PID_TUNING["holds"].
    "long_min": 30.0,              # min [estimate: longer than several PID swings of 5-6 min]
    "long_dt_s": 60,               # s, time between test photos in the long test [estimate]
    "long_warmup_s": 600,          # s, with control: at the target this long before t = 0 [source: PID_TUNING warmup_s]
    "long_margin": 0.1,            # tuned PID must end at least this much above no control in the warm room [estimate]
    "out_dir": "results/drift_test",
}

THERMOSTAT = {
    "P_max": 64.54,          # W, cooling power at full duty, as the box air feels it [source: real box test 2026-11-18]
    "tau_cooler": 42.88,     # s, the cooling u follows duty / duty_max with this first-order lag [source: real box test 2026-11-18]
    "duty_max": 1023,        # 10-bit PWM, one MOSFET, cooling only [source: thermostat document]
    "dt": 0.05,              # s, Euler step = one control loop, 20 loops per second [source: thermostat document; real box test 2026-11-18: 20.2 integral updates per s]
    "target": TARGET_C,      # C [source: thesis]
    "C": 5000.0,             # J/K, heat capacity of the box air node, kept fixed in the fit [estimate]
    "G": 5.94,               # W/K, heat leak from the room to the box air [source: real box test 2026-11-18]
    "C_w": 10550.0,          # J/K, heat capacity of the walls and contents [source: real box test 2026-11-18]
    "G_w": 8.224,            # W/K, heat exchange between the walls and contents and the box air [source: real box test 2026-11-18]
    "T_room": 20.8,          # C, room temperature [source: real box test 2026-11-18, room sensor next to the box]
    "P_internal": 0.468,     # W, laser, SLM, camera, electronics; includes any offset between box and room sensor [source: real box test 2026-11-18]
    "sensor_std": 0.0103,    # C, raw sensor noise around a linear trend, readings in 0.01 C steps [source: real box test 2026-11-18]
    "sensor_step_C": 0.01,   # C, every reading is rounded to this step, like the real BME280 [source: real box test 2026-11-18, readings in 0.01 C steps]
    "spike_prob": 0.0002,    # per reading [estimate: the real log had 0 spikes in 1853 readings]
    "spike_min": 0.5,        # C [source: thermostat document]
    "spike_max": 1.0,        # C [source: thermostat document]
    "P_dist_std": 0.54,      # W, std of the slow extra heat dP [estimate from real rest phase: fit RMS 0.0145 C with sensor noise 0.0103 C, analysis/fit_real_box.py]
    "P_dist_tau_s": 60.0,    # s, correlation time of dP [estimate: laser and electronics heat changes about 10 % over minutes]
    "Q_T": 1e-8,             # C^2, Kalman process noise of T; best of 1e-8..1e-3 in the self-test sweep [tuned on the simulated box, 5 seeds]
    "Q_d": 1e0,              # W^2, Kalman process noise of the extra heat d; best of 1e-5..1e1 in the self-test sweep [tuned on the simulated box, 5 seeds]
    "P0_d": 100.0,           # W^2, start uncertainty of d (about +-10 W) [estimate]
    "max_skips_in_row": 20,  # lockout guard: 20 readings = 1 s [estimate: real spikes are single readings]
    "gate_sigma": 4.0,       # skip a reading more than 4 * sqrt(P_pred + R) from the prediction [estimate]
    "P0": 1.0,               # Kalman start uncertainty [as specified for this simulation]
    # Real PID [source: real box test 2026-11-18, the box web page]. Assumed firmware details [estimate]: one PID
    # update per 50 ms loop on the filtered temperature, error e = T - target in C, sum_e += e each loop (no dt),
    # de = e - e_prev per loop, duty clipped to 0..duty_max, sum_e clipped to +-duty_max / Ki and not frozen while the
    # duty is saturated (see freeze_integral_when_saturated), sum_e reset at a target change. The 20 Hz integral is
    # confirmed by the real hold (analysis/fit_real_box.py: 20.2 updates per s).
    "Kp": 200.0,
    "Ki": 4.0,
    "Kd": 40.0,
    "kalman_model_factors": {},   # setting -> factor for the Kalman filter's box model; empty: it knows the fitted box exactly [estimate]
    "freeze_integral_when_saturated": False,  # sum_e keeps counting at duty 0 or duty_max, only clipped to +-duty_max / Ki [source: real box test 2026-11-18, 20 C hold: duty stays 0 until 20.15 C, the unwinding matches the clip of 1023]
    "limit_C": 0.03,         # C, +-0.03 C box stability limit [source: thesis]
    "swing_band_C": 0.4,     # C, the PID swing of the real box stays inside target +- this [estimate: the simulated hold at 20 C swings about +-0.3 C]
    # Operating point of the real PID hold, for the swing-period self-test [source: real box test 2026-11-18]:
    # T_w_start and u_start are the fitted model's wall temperature and cooler state at the hold start
    # (analysis/fit_real_box.py, after 16 min of full cooling).
    "real_hold": {"target": 16.5, "T_room": 21.0, "T_start": 16.0, "T_w_start": 19.09, "u_start": 1.0,
                  "duration_s": 1800, "period_min_s": 240, "period_max_s": 420},
}
# Kalman measurement noise = sensor noise squared (C^2), matching Sensor [source: real box test 2026-11-18].
THERMOSTAT["R"] = THERMOSTAT["sensor_std"] ** 2

LAB_API = {
    "measure_map_s": 60.0,         # lab time for the L photos of measure_map [estimate]
    "focus_s": 1.0,                # lab time for one focus photo [estimate]
}
# check_map takes n_test photos: same time per photo as measure_map.
LAB_API["check_map_s"] = LAB_API["measure_map_s"] * MAIN["n_test"] / (MAIN["L_ratio"] * MAIN["N"])

SCENARIO = {
    "duration_s": 7200,            # s, 2 hours [estimate]
    "room_warm_at_s": 1800,        # s, the room starts to be warmer [estimate]
    "room_warm_by_C": 3.0,         # C, room temperature rise [estimate]
    "room_warm_for_s": 1200,       # s, the rise is spread over this time [estimate: a room warms over many minutes]
    "cooler_fail_at_s": 3600,      # s, the cooler fails completely [estimate]
    "cooler_fail_for_s": 600,      # s, how long it stays off [estimate]
    "target_change_at_s": 5400,    # s, a user asks for a new target [estimate]
    "new_target_C": 20.5,          # C, the new target [estimate]
}

BASELINE = {
    "step_s": 60,                  # s, time between focus photos [estimate]
    "check_every_s": 300,          # s, "rules": check the map this often [estimate]
    "check_threshold": 0.8,        # "rules": measure a new map when check_map is below this [estimate]
    "warn_after_s": 120,           # s, "rules": warn when |kalman - target| > limit_C for longer than this [estimate]
}

STATE = {
    "db_path": "results/lab_state.sqlite",   # shared lab database (SQLite file, local only)
    "temperature_every_s": 1,                # s, one temperature row this often
}

AGENT_LOOP = {
    "stable_s": 120,               # s, the box is stable if |kalman - target| < THERMOSTAT swing_band_C for this long [estimate]
    "retry_after_s": 60,           # s, run the loop again this soon when the map is stale but the box not stable [estimate]
    "use_watchdog": True,          # watchdog.py alarms wake the agent (all three False = the basic Map agent)
    "use_safety": True,            # safety.py reviews every plan before act()
    "use_prediction": True,        # predict.py may skip check_map when the predicted check is clearly good
    # Stale relative to what a fresh map reaches now (off: stale = check < BASELINE check_threshold, as before).
    "use_fresh_level": True,
    "use_messages": True,          # the Map agent reads the Temperature agent's messages (team.py); off = it ignores them
    # The Map agent computes "stable" from the thermometer rows itself; False (only with use_messages): the box counts as
    # stable unless a "box unstable" or "cooler problem" message from the Temperature agent is open.
    "own_stability_check": True,
    "use_analyst": True,           # data_analyst.py analyses the lab database at the end of loop.run / loop.run_team
    "analyst_max_tool_calls": 8,   # the analyst's AI may call at most this many analysis tools per run [estimate]
    "fresh_n": 3,                  # fresh level = median verify check of the last fresh_n new maps [estimate]
    "stale_share": 0.9,            # stale if check < stale_share * fresh level [estimate]
    "min_gain": 0.03,              # a new map must verify this much better than the check before it [estimate]
    "max_backoff_s": 1800,         # s, longest wait before the next re-measure after maps that did not help [estimate]
}

# Normal operation, measured in a simulated 30 min hold at 20 C (seed 0): duty never at full power, the raw reading
# never unchanged for more than 6 s, |kalman - target| at most 0.37 C [source: simulated hold, run to choose the watchdog thresholds].
WATCHDOG = {
    "off_target_s": 120,           # s, "box off target": |kalman - target| > swing_band_C this long [estimate: = BASELINE warn_after_s]
    "moved_C": 2 * THERMOSTAT["swing_band_C"],   # C, "temperature moved since map": beyond two normal swings [estimate]
    "moved_avg_s": 300,            # s, "moved": mean Kalman over this, about one PID swing period [source: simulated swing 5.1-5.7 min, real_box fit]
    "target_change_quiet_s": 600,  # s, no "moved" alarm this long after a target change [estimate: a 0.5 C step is inside the band after 88 s (simulated), plus one moved_avg_s, rounded up]
    "duty_full_share": 0.95,       # "cooler at full power": duty >= this share of duty_max [estimate]
    "full_power_s": 60,            # s, ... for this long, with the box above target + swing_band_C and still warming [estimate: never at full power in the normal 20 C hold; in a 3 C warmer room up to 92 s at full power, but never above the band and warming (simulated 40 min, seed 0)]
    "stuck_s": 60,                 # s, "sensor stuck": raw reading unchanged this long [estimate: normal hold max 6 s]
    "eta_drop_share": 0.7,         # "focus dropped": last eta below this share of the reference eta [estimate]
    "eta_ref_s": 300,              # s, reference eta = mean eta of the first eta_ref_s after the last map [estimate]
    "alarm_cooldown_s": 600,       # s, one alarm wakes the agent at most this often [estimate]
    "useful_within_s": 300,        # s, evaluation only: a wake this soon after a scenario event counts as useful [estimate]
}

SAFETY = {
    "min_map_gap_s": 240,          # s, no measure_map sooner than this after the last one [estimate]
    "max_map_time_per_hour_s": 600,   # s, lab time on measure_map in the last hour (10 maps) [estimate]
}

PREDICTION = {
    "min_points": 5,               # (dT, check) pairs needed before the fit is used [estimate]
    "margin": 0.05,                # skip check_map only if predicted > check_threshold + margin [estimate]
    "max_error": 0.05,             # |check - predicted| above this is a bad prediction [estimate]
    "max_bad": 2,                  # after this many bad predictions, always check for the rest of the run [estimate]
    # The staleness formula (agents/map_agent/staleness.py): "gaussian" (the original form), "exponential", "stretched", any of
    # them with " + time", or "auto" (the form the data analyst chose for the same setup, gaussian if none yet).
    "form": "gaussian",
    "beta_range": (0.5, 3.0),      # the stretched form's beta is fitted in this range (1 = exponential, 2 = gaussian)
    "beta_step": 0.05,             # grid step of beta
    "time_min_points": 25,         # checks needed before the time term exp(-dt/tau) is tried [estimate: with 20 checks and no
                                   # time drift the time term still won by a score margin of 2, within noise]
    "time_min_spread_s": 300,      # s, the checks' times since the map must spread this much for the time term [estimate]
    "penalty_per_param": 2.0,      # score = n ln(leave-one-out MSE) + this per parameter (as in AIC)
    "forms_file": "results/analysis/staleness_forms.json",   # the chosen form per setup, written by the data analyst
}

ANALYST = {
    "min_period_s": 10,            # s, periods outside the swing band shorter than this are not listed [estimate]
    "focus_window_s": 180,         # s, mean focus brightness this long before and after a new map (3 photos) [estimate]
    "se_factor": 2.0,              # a difference between groups of runs is real only beyond this many standard errors
    "out_dir": "results/analysis", # <run name>.json and <run name>.md
    "max_tokens": 4000,            # the analyst's AI answer length limit (many findings); the Map agent keeps AI_BRAIN's [estimate]
    "timeout_s": 60,               # s, one analyst AI call (longer prompts with tool results) [estimate]
    # Self-test tolerances [estimate]
    "test_tc_rel_tol": 0.3,        # fitted T_c (exponential intensity model) within 30 % of the lab model's T_c
    "test_event_tol_s": 180,       # events found within 3 min of when the scenario made them
}

SCIENTIST = {
    "max_questions": 4,            # open questions the brain may pick [estimate]
    "max_experiments": 3,          # new simulation experiments per report [estimate]
    "max_seeds": 10,               # seeds per experiment (more are cut) [estimate]
    "max_compute_min": 40,         # min of wall time for all experiments together [estimate]
    "est_min_per_run": 0.1,        # min of wall time per scenario run in the pool [source: results/compare/results.txt, 100 runs in 403 s]
    "max_tokens": 4000,            # the Scientist's AI answer length limit [estimate]
    "timeout_s": 60,               # s, one Scientist AI call [estimate]
    "out_dir": "results/report",
}

AI_BRAIN = {
    "provider": "fake",            # "claude" | "gemini" | "openai" | "fake" (no network) | "rules"
    "test_provider": "claude",     # real provider the agents.map_agent.loop self-test also runs when its key is found
    "models": {
        "claude": "claude-sonnet-5-5",   # [source: Anthropic model list, 2026-11]
        "gemini": "gemini-3.5-flash-lite",   # free tier about 500 requests/day and 15/min; gemini-3.8-flash allows only
                                             # 20/day [source: ai.google.dev/gemini-api/docs/rate-limits, 2026-11]
        "openai": "gpt-6.2-sol",         # [source: developers.openai.com/api/docs/models, 2026-11: balance of intelligence and cost]
    },
    # Names of the environment variables that hold the keys (the keys themselves live only in .env).
    "key_env": {"claude": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY"},
    "timeout_s": 10,               # s, one API call, then fall back to the rules [estimate]
    "max_tokens": 300,             # answer length limit; the JSON answer is ~50 tokens [estimate]
    "temperature": 0,              # same observations -> same plan [estimate]
    "max_wait_s": 300,             # s, longest wait the Map agent's AI may ask for (one check_every_s) [estimate]
    "max_actions": 2,              # most actions in one plan (per loop) [estimate]
    "max_measure_map": 1,          # most measure_map actions in one plan (per loop) [estimate]
    "max_wait_total_s": 300,       # s, all waits in one plan together [estimate]
}

PLOTS = {
    # The PID most plots use: a key of PID_TUNING ("refined" = 3000/0.36, "first_search" = 800/0.5). Plots that
    # compare PIDs show it next to THERMOSTAT's PID (200/4, the real box today). THERMOSTAT itself is not changed.
    "main_pid": "refined",
    "pid_notes": {"real": "real box today", "refined": "tuned in simulation", "first_search": "first search, real test 3",
                  "ml_search": "machine learning search, simulation only"},
    "moving_average_s": 300,       # s, focus plots: the main line is this moving average [estimate: 5 min]
    "scenario_range_C": (19.5, 24.8),   # C, scenario temperature plot: fixed range that shows box, target and room [estimate]
    "scenario_message_y_C": 24.6,  # C, scenario plot: the Temperature agent's messages are marked at this height [estimate]
    "scenario_label_step_C": 0.25, # C, ... a label that would overlap an earlier one goes one row (this much) lower [estimate]
    "scenario_label_pad_min": 0.3,    # min, padding added to each label's measured width [estimate]
    "scenario_label_gap_min": 1.2,    # min, gap between a triangle centre and its label on the same row (the marker is about 1 min wide) [estimate]
    "kalman_window_s": 60,         # s, Kalman plot: cooler duty shown in one window of this length [estimate]
    "duty_working_pct": 5.0,       # %, ... where the Kalman duty stays above this (the cooler is working) [estimate]
}

COMPARE = {
    "seeds": list(range(10)),      # full run (python -m experiments.compare full): every seed of LabAPI
    "test_seeds": [0, 1],          # self-test (python -m experiments.compare)
    "operators": ["never", "rules", "basic", "full", "team", "team_no_own_check"],
    # basic / full Map agent: rules brain, fresh level on; team: Temperature agent + full Map agent (team.py);
    # team_no_own_check: the team with AGENT_LOOP own_stability_check False (the Map agent relies on the messages)
    "time_drift_taus": [None, 120, 30],   # min, the full run is repeated for each (None = no time drift of the sample) [estimate]
    "after_cooler_s": 600,         # s, "mean eta after the cooler is back" is taken over this time [estimate: 10 min]
    "se_factor": 2.0,              # a difference is real only if |mean paired difference| > this many standard errors
    "out_dir": "results/compare",
    "form_calibration_seed": 100,  # "forms" mode: the run whose analysis chooses the staleness form of a setup (not a test seed)
}

HARDWARE = {
    # SLM: Meadowlark PCIe, 1024 x 1024, SDK build 870 through ctypes (real_lab/hardware.py) [source: lab PC config4 / utils.py, 2026-11-26]
    "slm_sdk_api": "blink_pcie_870",   # [source: lab PC config4 / utils.py, 2026-11-26]
    "slm_wrapper": r"C:\Users\photonicsai\Desktop\tm_engineering\vendor\meadowlark_pcie_870\Blink_C_wrapper.dll",  # [source: lab PC config4 / utils.py, 2026-11-26]
    "slm_lut": r"C:\Program Files\Meadowlark Optics\Blink Plus\LUT Files\slm6914_at532.lut",  # [source: lab PC config4, 2026-11-26]
    "slm_board": 1,                # [source: lab PC config4 / utils.py, 2026-11-26]
    "slm_timeout_ms": 5000,        # ms, Write_image and ImageWriteComplete [source: lab PC config4 / utils.py, 2026-11-26]
    "slm_size": (1024, 1024),      # (height, width) of the SLM, also the fake SLM's size [source: lab PC config4 / utils.py, 2026-11-26]
    "slm_flip_immediate": False,   # SetFlipImmediate [source: lab PC config4 / utils.py, 2026-11-26]
    # SLM pattern encoding (real_lab/hardware.py slm_frame, as the lab's prepare_slm_data): values on a grid x grid of
    # macro pixels, plus a bias grating (+ this on every second column), times a mask that is 0 on the first gap_px rows
    # and columns of every macro pixel. The camera sits in the grating's first order: without the bias grating no light
    # reaches the camera window.
    "slm_macro_grid": 4,           # macro pixels per side (n_input 16 = 4 x 4; 1024 / 4 = 256 px each) [source: lab PC model/utils.py + config4 model section, 2026-11-27]
    "slm_gap_px": 14,              # px, inter_pixel_distance: masked rows/columns at the start of each macro pixel [source: lab PC model/utils.py + config4 model section, 2026-11-27]
    "slm_bias_grating": 128,       # added to every second column (uint8, wraps) [source: lab PC model/utils.py + config4 model section, 2026-11-27]
    "slm_phase_levels": 256,       # gray values per 2 pi on the real SLM: its LUT puts 128 at pi (the simulation uses
                                   # 255) [source: lab PC model/utils.py, 2026-11-27]
    # RealLab maps (real_lab/lab.py): N = slm_macro_grid^2 inputs, M = out_grid^2 outputs = single camera pixels of one
    # polarization channel (the 48 x 48 sub-image, every output_stride-th pixel). An output must be ONE field: a block
    # mean (several speckle grains) or the four-polarization average cannot be fitted by GGS. On the lab PC: single 0-deg
    # pixels check_map 0.82 (grid 4), 4-polarization average 0.37, 6 x 6 block mean 0.05 [source: lab PC test 2026-11-27]
    "polarization_channel": "0",   # deg, a key of hardware.MOSAIC: "0" = raw[1::2, 1::2] [source: lab PC test 2026-11-27]
    "output_stride": 6,            # every 6th pixel of the 48 x 48 sub-image -> 8 x 8 outputs [source: lab PC test 2026-11-27]
    "out_grid": 8,                 # outputs per side: 48 / output_stride; M = out_grid^2 = 64 as in the simulation
    "min_light": 10.0,             # counts, a reference frame darker than this means no light on the camera [estimate:
                                   # blank SLM ~2, grating ~62 on the lab PC, 2026-11-27]
    "map_L_ratio": 8,              # RealLab measure_map takes L = map_L_ratio * N patterns (8 as in the simulation;
                                   # the real maps' holdout check still rises steeply with more patterns, 2026-11-30)
    "slm_phase_scale": 1.0,        # phase written to the SLM = scale * phase (to test a LUT that is not exactly 2 pi at
                                   # 256 gray levels; 0.95 fitted slightly better offline, 2026-11-30) [estimate]
    # Focus without clipping (RealLab.focus): a focus pixel at 255 is retaken at shutter / divisor until it is below
    # focus_max_count; eta = count * divisor / background. Once per session per divisor the camera's linearity is
    # checked (dark-subtracted reference means at both shutters within linearity_tolerance of 1 / divisor), only over
    # the reference pixels below focus_max_count at the normal shutter (~2 % of them are at 255 there), the same pixels
    # at every shutter.
    "focus_shutter_divisors": [2, 4, 8, 16],
    "focus_max_count": 230,        # counts, a focus pixel below this is not clipped [estimate]
    "linearity_tolerance": 0.10,   # relative [estimate]
    "light_n_frames": 5,           # frames averaged per image in the linearity check: at shutter / 16 only ~4 counts
                                   # of light remain above dark [source: lab focus runs, 2026-12-02]
    "focus_test_dir": "results/real_box/maps/focus_test",             # real_lab/focus_test.py
    "fake_focus_test_dir": "results/hardware_test_fake/focus_test",   # the same with the fake devices (not committed)
    "pattern_seed": 0,             # random SLM patterns of RealLab (one generator for the whole lab)
    "ggs_seed": 1,                 # GGS random starts of RealLab
    "maps_dir": "results/real_box/maps",               # measure_map saves E_in, I, X_est, reference frame there
    "fake_maps_dir": "results/hardware_test_fake/maps",   # the same with the fake devices (not committed)
    "fake_grain_px": 12,           # px, speckle grain of the fake camera [estimate: fake devices only]
    "fake_drift_tau_s": None,      # s, field decorrelation time of the fake sample (None: no drift) [fake devices only]
    # Camera: Alkeria Celera C5S-MP over USB3, Python module alkusb3 (on the lab PC) [source: lab PC config4 / utils.py, 2026-11-26]
    "camera_index": 0,             # [source: lab PC config4 / utils.py, 2026-11-26]
    "image_start_x": 1136,         # px, window corner [source: lab PC config4 / utils.py, 2026-11-26]
    "image_start_y": 932,          # px [source: lab PC config4 / utils.py, 2026-11-26]
    "image_size_x": 96,            # px, window width [source: lab PC config4 / utils.py, 2026-11-26]
    "image_size_y": 96,            # px, window height [source: lab PC config4 / utils.py, 2026-11-26]
    "video_mode": 1,               # [source: lab PC config4 / utils.py, 2026-11-26]
    "adc_resolution": 8,           # bits [source: lab PC config4 / utils.py, 2026-11-26]
    "digital_gain": 1024,          # [source: lab PC config4 / utils.py, 2026-11-26]
    "color_coding": "raw8",        # alkusb3.color_coding.raw8 [source: lab PC config4 / utils.py, 2026-11-26]
    "shutter": 4000,               # [source: lab PC config4 / utils.py, 2026-11-26]
    "frame_rate": 800,             # [source: lab PC config4 / utils.py, 2026-11-26]
    "warmup_frames": 2,            # frames dropped after the camera is opened [source: lab PC config4 / utils.py, 2026-11-26]
    # External trigger: SLM output pulse on each flip -> camera input 1 with delay 3000 [source: lab PC config4 / utils.py, 2026-11-26]
    "trigger": True,               # camera frame start on the external input and SLM output pulse on each flip, as in the
                                   # lab's working setup (SLM output_pulse_image_flip 1, wait_for_trigger 0) [source: lab PC config4, 2026-11-26];
                                   # False: free-running camera, no SLM pulse (hardware_test.py --no-trigger)
    "trigger_input": 1,            # camera external input [source: lab PC config4 / utils.py, 2026-11-26]
    "trigger_edge": True,          # camera detect_external_input_edge (a plain bool) [source: lab PC config4, 2026-11-26]
    "trigger_debounce": 0,         # camera debounce_time [source: lab PC config4, 2026-11-26]
    "trigger_delay": 3000,         # camera trigger delay [source: lab PC config4 / utils.py, 2026-11-26]
    "settle_s": 0.05,              # s, wait after an SLM image before a camera frame [source: lab PC config4 / utils.py, 2026-11-26];
                                   # used only without the trigger; with the trigger the camera trigger delay does the
                                   # settling [source: lab PC test 2026-11-27]
    "out_dir": "results/real_box/hardware_test",      # hardware_test.py with the real devices
    "fake_out_dir": "results/hardware_test_fake",     # hardware_test.py with the fake devices (not committed)
}

LASER = {
    # real_lab/laser.py: the lab laser (Class 4, 532 nm), switched by a person only: with that program or on the chat page
    # (chatbot/laser.py: a card with a tick box for "on"), never by an agent, the AI, the MCP server or a run
    "port": "COM3",                # its serial port on the lab PC [source: lab PC]
    "baud": 9600,                  # [source: lab PC]
    "open_wait_s": 2,              # s, between opening the port and the command [source: lab PC]
    "sent_wait_s": 1,              # s, between the command and closing the port [source: lab PC]
    "timeout_s": 2,                # s, a write that takes longer has failed [estimate]
}

DEVICE_LOCK = {
    # real_lab/device_lock.py: one program at a time controls the real SLM, camera and box
    "file": os.environ.get("DEVICE_LOCK_FILE") or os.path.expanduser("~/.box_lab_devices.lock"),   # the variable: tests only
    "wait_s": 0.5,                 # s, a program waits this long for the lock before it stops [estimate]
    "retry_s": 0.05,               # s, between two tries [estimate]
    # Other lab software that uses the devices: the name the page shows and a regular expression, any case, for one line
    # "<program name> | <command line>" of Windows' list of running programs. While one of them runs, the chatbot refuses
    # the real lab. [source: names checked on the lab PC, 2026-12-24]
    "other_programs": {
        # "blink" in the program's name (not in the command line: Chrome and VS Code have --blink-settings=... there), or
        # the program itself, not a file it opened, in a "Meadowlark Optics" folder. On the lab PC: BlinkPlus.exe in
        # "C:\Program Files\Meadowlark Optics\Blink OverDrive Plus", found by this pattern
        "Blink": r'^[^|]*blink[^|]*\.exe \||\| "?[a-z]:(?:(?!\.exe)[^"])*meadowlark optics[\\/]',
        # Python with a .py file in a tm_engineering folder (not an editor, nor only its python.exe there). It is a folder
        # of scripts and notebooks, not one program: a script started with its full path is found, a notebook is not
        "tm_engineering": r'^pyw?(?:thon[\w.]*)?\.exe \| .*tm_engineering[\\/](?:(?!\.exe)[^"])*\.pyw?\b',
    },
    "program_list_timeout_s": 20,  # s, reading the list of running programs [estimate]
}

REAL_AGENT_RUN = {
    # agents/map_agent/real_run.py: the Map agent (same code as in the simulation) on SafeLab(RealLab), box only read.
    "duration_s": 1800,            # s, length of a run (30 min)
    "brain": "gemini",             # AI_BRAIN provider; "rules" for the baseline run
    "grid": 8,                     # SLM macro grid (N = 64)
    "map_L_ratio": 8,              # map patterns per input; set from the focus test (real_lab/focus_test.py)
    "focus_point": 27,             # camera point of the focus photo taken every step
    "step_s": 30,                  # s, one focus photo (focus at focus_point) every step
    # s, scheduled map check: the real sample decorrelates within minutes (reference frame correlation 0.9 after
    # ~150 s, 0.5 after ~450 s with the box closed, 2026-11-27), not the 30-120 min the simulation assumed (300 s)
    "check_every_s": 60,
    # The full Map agent; with the cooler broken the box stays far from its target, so the agent's own stability check
    # would call it "not stable" forever: own_stability_check False with use_messages (no Temperature agent here, so
    # no message ever puts it on hold) treats the box as stable. The analyst runs after the run (real_run.py).
    # use_prediction off: predict.py uses only the box temperature, but on the real setup the drift comes from SLM heat and time, so in the 2026-12-02 rules run every check was skipped from 390 s while eta fell from 45 to 27
    "switches": {"own_stability_check": False, "use_messages": True, "use_analyst": False, "use_prediction": False},
    "human_mode": "off",           # the agent may measure, check and focus on its own; box writes are refused anyway
    # s, SAFETY min_map_gap_s in this run only: with the real drift (reference correlation 0.9 after ~150 s) the
    # simulation's 240 s kept a stale map up to 4 min; 120 s = two map checks [estimate]
    "min_map_gap_s": 120,
    # Watchdog alarms switched off in this run only: the box is read only and not controlled, so it stays off target
    "watchdog_off": ("box off target",),
    "fake_hardware": None,         # None: the fake SLM and camera on a machine that is not Windows
    "out_dir": "results/real_box/agent_runs",
    "fake_out_dir": "results/hardware_test_fake/agent_runs",   # fake runs (not committed)
    # Stand-in box and room for home tests (--fake): read-only, values like the lab on 2026-11-27
    "stand_in_box_C": 22.4,
    "stand_in_target_C": 20.0,
    "stand_in_room_C": 20.6,       # the internal sensor
    "stand_in_probe_C": 21.3,      # the external probe
    # The fake sample drifts in fake runs, so maps go stale as on the real setup [estimate: the real reference frames'
    # correlation 0.9 after ~150 s and 0.5 after ~450 s, 2026-11-27]
    "fake_drift_tau_s": 1500,
    # C, start check: largest difference of the box / SLM reading from the --expect_box_C / --expect_slm_C value
    # without a warning [estimate: a few times the BME280 noise, below the ~1 C differences between box states]
    "start_tolerance_C": 0.3,
}

REAL_2DEC = {
    # analysis/real_runs_2dec.py: the real Map agent runs and the drift run of 2026-12-02 (read only)
    "data_dir": "results/from_lab_2026-12-02",
    "db": "lab_state.sqlite",
    # label -> (run id in the lab database, steps.csv folder under real_box/agent_runs or None: steps rebuilt from the
    # database's step notes and focus rows). Run 3 (rules, stopped after two steps by a box timeout) is left out.
    "runs": {"AI (Gemini)": (1, "real_agent_gemini_2026-12-02_14-12"),
             "rules run 1": (2, "real_agent_rules_2026-12-02_14-45"),
             "rules run 2": (4, None)},
    "drift_npz": "real_box/stability/2026-12-02_14-08-57.npz",
    "focus_test": "real_box/maps/focus_test/2026-12-02_13-02-26/results.npz",
    "levels": [0.9, 0.8],          # map lifetime: time until eta < level x its value right after the map
    "post_map_photos": 3,          # eta right after a map = median of this many focus photos (one jitters by ~+-2)
    "min_steps_fit": 3,            # steps after a map needed for its eta slope and SLM warming rate [estimate]
    "deriv_window_s": 60,          # s, drift run: moving average before d/dt (temperatures step by 0.01-0.03 C) [estimate]
    "max_lag_s": 600,              # s, drift run: lags of the d(corr)/dt vs dT/dt correlation, both signs [estimate]
    "out_dir": "results/analysis/real_2dec",
    "dpi": 200,                    # thesis size
}

REAL_7DEC = {
    # analysis/real_runs_7dec.py: the AI run of 2026-12-02 against the rules run of 2026-12-07 (predictor off), read only
    "data_dir": "results/from_lab_2026-12-02",
    "db": "lab_state.sqlite",      # the lab database copy; it ends with the 2 Dec runs (the 7 Dec run is not in it)
    # label -> run folder under data_dir (holds steps.csv, summary.json and the analyst's <run name>.json)
    "runs": {"AI (Gemini) 2 Dec": "real_box/agent_runs/real_agent_gemini_2026-12-02_14-12",
             "rules 7 Dec": "real_agent_rules_2026-12-07_13-52"},
    # s, first map of a run that is not in the database: its time is in no file; every run starts with a map [estimate]
    "first_map_s": 0.0,
    "eta_good": 35.0,              # share of focus photos with eta at least this [estimate]
    "post_map_photos": 3,          # bottom panel: eta / median of the run's first photos (one jitters by ~+-2)
    "out_dir": "results/analysis/real_7dec",
    "dpi": 200,                    # thesis size
}

DRIFT_RUN = {
    # real_lab/drift.py: the same reference SLM image (bias grating) every interval_s for duration_s; correlation of each
    # frame to the first, with SLM, box and room temperatures [source: lab PC probe script, 2026-11-27]
    "interval_s": 10,              # s, one frame and one temperature reading this often
    "duration_s": 600,             # s, length of a run
    "read_timeout_s": 3,           # s, box and room GET requests (shorter than interval_s)
    "out_dir": "results/real_box/stability",
    "fake_out_dir": "results/hardware_test_fake/stability",   # with the fake devices (not committed)
    # real_lab/plot_drift.py: one run's plot, saved after every drift.py run
    "corr_levels": [0.5, 0.1],     # correlation levels marked (dashed) with the time the run first drops below them
    "plot_dpi": 200,               # thesis size [estimate]
}

REAL_DRIFT = {
    # analysis/real_drift_fit.py: the real stability runs (one fixed SLM image every 10 s, Pearson correlation of the raw
    # pixels to the first frame) fitted with exp(-t / tau_I), and the same measurement in the simulation. The camera sees
    # INTENSITY: for developed speckle corr_I ~ |corr_field|^2, so tau_I ~ tau_field / 2 (checked by simulation there).
    "data_dir": "results/from_lab_2026-12-02/real_box/stability",
    "runs": {"27 Nov 11:57 first run": "2026-11-27_11-57-40.npz", "27 Nov 12:19 box closed": "2026-11-27_12-19-19_box.npz",
             "27 Nov 12:32 box open": "2026-11-27_12-32-38_box.npz", "2 Dec 14:08 60 min": "2026-12-02_14-08-57.npz"},
    "out_dir": "results/analysis/real_drift",
    "plot_dir": "results/analysis/real_drift/old_cold_start",   # correlation_real_vs_sim.png (cold start; numbers.json stays in out_dir)
    "at_min": [5.0, 10.0],         # min, correlation reported at these times
    "level": 0.5,                  # time to fall below this correlation
    "smooth_frames": 5,            # frames, centred moving average for the noise residual (50 s) [estimate]
    "drop_factor": 3.0,            # a sudden drop: a frame-to-frame fall > this x the median |step| [source: task]
    "noise_window_min": 10.0,      # min, noise numbers over this start of each run (all runs have it) [estimate]
    # Simulation: MAIN lab (N, M, noise settings) at the fixed temperature OPTICS T_ref_C, one fixed pattern every dt_s
    "sim_dt_s": 10,                # s, as the real runs [source: DRIFT_RUN interval_s]
    "sim_duration_min": 60.0,      # min, as the long real run of 2026-12-02
    "sim_seeds": list(range(10)),  # seed k: FakeLab MAIN seed + k, sample y_seed + k, pattern test_seed + k
    "sim_tau_field_min": 10.0,     # min, field tau of the ratio check in the self-test [estimate]
    "match_rel_tol": 1e-3,         # bisection on log tau_field stops at this relative width [estimate]
    "plot_zoom_min": 12.0,         # min, right panel of the figure [source: task]
    # analysis/drift_vs_slm_warming.py: drift against the SLM warming rate (60 min run REAL_WARM_OLD drift_npz)
    "warming_plot_window_min": 15.0,   # min, plot: lag curves in windows of this length [source: task]
    "warming_plot_max_lag_min": 15.0,  # min, plot: lags up to this (at most the window) [source: task]
    "warming_table_window_min": 20.0,  # min, table: tau_I and SLM rate per window of this length [source: task]
    "warming_table_max_lag_min": 10.0, # min, table: lags fitted [source: REAL_WARM_OLD max_lag_min]
    "warming_eta_run": "rules 2 Dec 14:45",   # agent run (REAL_WARM_OLD agent_runs key) with the single long map [source: task]
    "warming_eta_map": 1,          # its map index (map 0 lasted 150 s and is left out) [source: REAL_WARM_OLD skip_maps]
    "plot_dpi": 200,               # thesis size [estimate]
    # Found numbers (a record; the script computes them again and does not read them). OPTICS time_drift_tau_min stays None.
    "tau_I_pooled_min": 6.39,      # min, intensity decay, pooled fit of all four runs [source: real runs 2026-11-27 and 2026-12-02, analysis/real_drift_fit.py]
    "tau_I_run_range_min": (4.86, 10.91),   # min, single-run fits (2 Dec 60 min run .. 27 Nov box closed) [source: real runs 2026-11-27 and 2026-12-02, analysis/real_drift_fit.py]
    "tau_field_match_min": 14.86,  # min, field tau whose simulated intensity tau_I (MAIN lab noise, M = 64) is 6.39 min; ratio 2.33 with that noise, 1.92 without [source: real runs 2026-11-27 and 2026-12-02, analysis/real_drift_fit.py]
    "residual_std": 0.0044,        # correlation residual to the 5-frame moving average, first 10 min, quiet runs 0.0041 .. 0.0044; box open 0.055 [source: real runs 2026-11-27 and 2026-12-02, analysis/real_drift_fit.py]
    "first_step_corr_range": (0.958, 0.990),   # correlation of the frame 10 s after the reference, quiet runs; box open 0.781 (the MAIN lab noise gives 0.78) [source: real runs 2026-11-27 and 2026-12-02, analysis/real_drift_fit.py]
    "drops_10min": {"27 Nov 11:57": 1, "27 Nov 12:19 box closed": 0, "27 Nov 12:32 box open": 3, "2 Dec 14:08": 0},
                                   # sudden drops (> 3 x median |step|) in the first 10 min; sizes 0.047 and 0.148 .. 0.179 (box open) [source: real runs 2026-11-27 and 2026-12-02, analysis/real_drift_fit.py]
}

REAL_WARM_OLD = {
    # The warm values until 2026-12-28, unchanged: warm_lab(values="old") and the old warm analyses and plots use them.
    # The warmed-up SLM state (SLM about 28-29 C, laser on, box closed); the cold start is not modelled.
    # analysis/real_warm.py: the drift estimated from the real runs (read only).
    "data_dir": "results/from_lab_2026-12-02",
    "agent_runs": {"rules 7 Dec 13:52": "real_agent_rules_2026-12-07_13-52",
                   "AI (Gemini) 2 Dec 14:12": "real_box/agent_runs/real_agent_gemini_2026-12-02_14-12",
                   "rules 2 Dec 14:45": "real_box/agent_runs/real_agent_rules_2026-12-02_14-45"},
    "skip_maps": {"rules 2 Dec 14:45": [0]},   # map indices left out: the first map of 14:45 [source: task]
    "min_photos": 4,               # a map needs this many photos for its decay fit [estimate]
    "jump_factor": 3.0,            # a jump: a step larger than this x the median |step| [source: REAL_DRIFT drop_factor]
    "drift_npz": "real_box/stability/2026-12-02_14-08-57.npz",
    "drift_windows_min": [40.0, 45.0],   # min, start of the windows to the end of the 60 min run (last 20 and 15 min) [source: task]
    "max_lag_min": 10.0,           # min, lags fitted in the drift windows [estimate: half the 20 min window]
    "out_dir": "results/analysis/real_drift",
    # Found (analysis/real_warm.py, agent runs 2026-12-02 and 2026-12-07, 12 maps):
    "eta_T_pooled_min": 30.9,      # min, eta / eta_peak = exp(-t / T), one T for all maps (± 0.7 formal; the 27 min map of 2 Dec 14:45 weighs most) [source: real_warm.py]
    "eta_T_per_map_min": (29.3, 34.5, 42.8),   # min, per-map T quartile 25 %, median, 75 % (single maps 11.8 .. 92.7) [source: real_warm.py]
    "eta_jumps_per_min": 0.062,    # sudden eta drops (> 3 x median residual step): 5 in 80 min [source: real_warm.py]
    "eta_jump_size": 0.059,        # median drop share (0.049 .. 0.075); the warm drift frames show none (frame-to-frame corr >= 0.993) [source: real_warm.py]
    "drift_tail_tau_I_min": (10.8, 11.5),   # min, 60 min drift run, last 20 / 15 min (SLM 0.04 C/min, twice the agent runs' rate) [source: real_warm.py]
    # Field constant (eta ~ |field corr|^2, so 2 / tau_field = 1 / T - jumps x jump_rad^2):
    "tau_field_best_min": 79.5,    # min, from the per-map median T [source: real_warm.py]
    "tau_field_range_min": (66.0, 102.2),   # min, from the per-map T quartiles; the pooled T gives 69.9; the drift run tail
                                   # gives 2 tau_I = 21.6 .. 22.9 (faster SLM warming, whole-frame correlation) [source: real_warm.py]
    "jump_rad": 0.247,             # rad, phase std of one jump: exp(-jump_rad^2) = 1 - eta_jump_size [source: real_warm.py]
    "lab_map_s": 9.3,              # s, lab time of one real measure_map (least squares over the 3 runs' summary.json) [source: real_warm.py]
    "lab_check_s": 1.34,           # s, lab time of one real check_map [source: real_warm.py]
    "verify_check_median": 0.941,  # the first check after a re-map, median of 11 [source: real_warm.py]
    "eta_peak_median": 43.1,       # fitted eta at the map time, median of the re-maps [source: real_warm.py]
    # The "warm" simulation (agents.core.lab_api.warm_lab; used only when asked for, defaults unchanged):
    "draw_seed": 77,               # each run draws its own tau_field, log-uniform in tau_field_range_min, rng (draw_seed, seed)
    "box_open_factor": 6.20 / 10.91,   # "warm, box open": tau_field x this [source: REAL_DRIFT 27 Nov tau_I box open / closed]
    "sim": {"measure_map_s": 9, "check_map_s": 1,   # s, whole seconds (lab_api advances whole s) [source: lab_map_s, lab_check_s]
            # The sample does not follow the box temperature: the measured tau already holds every cause of the warm
            # drift (SLM heat, box air, time); with T_c 1.6 C the simulated PID swings would decorrelate it again
            "T_c": float("inf"),
            # Camera background (dark level + stray light, x mean speckle intensity): lowers eta, no Pearson change
            # [source: first calibration grid (one fresh phase error 0.15 rad): check 0.942, eta 41.4 vs real 0.941, 43.1]
            "background": 0.2,
            # SLM phase error split: slow (fixed per square and gray level, rad), fresh per photo (rad), laser flicker
            # per photo. Grid best: fresh map check 0.937, eta 41.2, eta photo noise 1.9 %, 10 s reference corr 0.990
            # (12 seeds; real 0.941, 43.1, 2.0 %, 0.996); fresh 0.03 would give 0.996; noise_level 0.04 unchanged
            # [source: experiments.warm_check calibrate]
            "phase_error_slow": 0.16, "phase_error": 0.06, "flicker": 0.02},
    # experiments/warm_check.py: camera calibration grid (one fresh map per seed, no drift; targets verify_check_median
    # and eta_peak_median) and the check runs (the Map agent as in REAL_AGENT_RUN, rules brain, on warm_lab)
    "calib_phase_error_slow": [0.10, 0.13, 0.16],   # rad, slow SLM phase error [estimate: around the 0.94 check]
    "calib_phase_error": [0.03, 0.06],   # rad, fresh SLM phase error per photo [estimate: around a 10 s corr of 0.99]
    "calib_flicker": [0.01, 0.02], # laser brightness change per photo [estimate: around 2 % eta noise]
    "calib_focus_photos": 8,       # focus photos per point for eta and its noise [estimate]
    "calib_targets": {"noise_pct": 2.0,   # %, real eta photo noise [source: warm_check, real 7 Dec rules run]
                      "ref": 0.99},       # 10 s reference correlation [source: task; real warm part 0.996]
    "calib_scales": {"noise_pct": 0.5, "ref": 0.003},   # error units of the two targets [estimate]
    "calib_seeds": list(range(12)),
    "check_seeds": list(range(10)),
    "check_duration_s": 1800,      # s, 30 min, as the real runs [source: task]
    "long_duration_s": 10800,      # s, the one long warm run (3 h) [source: task]
    "long_seed": 0,
    "plot_single_seeds": [0, 1, 2],   # eta_30min plot: these seeds drawn singly [estimate]
    "compare_s": 1800,             # s, the real runs are 30 min: compared over the first 30 min [source: REAL_AGENT_RUN duration_s]
    "eta_good": 35.0,              # share of photos with eta at least this [source: REAL_7DEC eta_good]
    "real_run": "rules 7 Dec 13:52",   # the real run compared against (a key of agent_runs)
    "age_bin_s": 30,               # s, overlay plot: simulated eta / eta_peak binned by time since the map [source: REAL_AGENT_RUN step_s]
    "workers": 8,                  # processes [estimate]
    # experiments/warm_check.py correlation: the reference-frame test (one fixed pattern, Pearson to the first photo) on warm_lab
    "ref_seeds": list(range(10)),  # [source: REAL_DRIFT sim_seeds]
    "ref_duration_s": 3600,        # s, as the 60 min drift run of 2026-12-02 [source: REAL_DRIFT sim_duration_min]
    "ref_dt_s": 10,                # s, one photo this often [source: DRIFT_RUN interval_s]
}

CORRELATION_RUNS = {
    # analysis/correlation_runs.py: the correlation runs of 2026-12-25, box closed / half open / open (read only)
    "day": "25 December 2026",
    "data_dir": "results/from_lab_2026-12-25/real_box/stability",
    "runs": {"closed": "2026-12-25_16-21-21.npz", "half open": "2026-12-25_16-57-39.npz",
             "open": "2026-12-25_17-31-21.npz"},   # [source: results/from_lab_2026-12-25/RUNS.txt]
    "warm_up": "2026-12-25_15-37-31.npz",   # 89 min, box closed: only an extra check of the SLM comparison
    "out_dir": "results/analysis/correlation_runs",
    "skip_s": 300,                 # s, "without the first 5 minutes" [source: task]
    "levels": [0.8, 0.5],          # correlation levels whose time is given [source: task]
    "spread_pct": [10, 90],        # %, spread over the start photos
    "min_pairs": 30,               # a lag needs this many photo pairs [estimate]
    "block_min_pairs": 15,         # the same inside one block of 50 photos [estimate]
    "weak_lag_s": 900,             # s, half the run: longer lags have few separate pairs, drawn dashed [estimate]
    "n_blocks": 3,                 # equal blocks after skip_s: 50 photos = 500 s each [source: task]
    "block_lags_s": [10, 60, 120, 300],     # s, correlation per block at these lags (at most the block)
    "table_lags_s": [10, 60, 300, 600, 900],   # s, correlation given at these lags
    "compare_lags_s": [60, 300, 600],   # s, lags of the brightness and temperature comparisons
    "same_lag_s": 5,               # s, a pair has the lag if it is this close (photos every 10 s)
    # Fits A exp(-(t / tau)^beta), up to fit_max_lag_s; "simple" (beta = 1) only if both limits hold
    "fit_max_lag_s": 900,          # s, half the run [estimate]
    "tau_grid_s": [20, 50000], "tau_grid_n": 2000,   # s, log grid (steps of 0.4 %)
    "beta_grid": [0.3, 3.0, 0.02],
    "fit_rms_ok": 0.015,           # largest rms error of a simple exponential [estimate]
    "fit_A_max": 1.02,             # a start above 1 is impossible; made-up simple decays give up to 1.01 by chance [source: self-test]
    "beta_simple": [0.85, 1.15],   # the free beta must stay this close to 1 [estimate]
    "fast_low": 0.9,               # photos 10 s apart below this are counted as a fast change [estimate]
    "shift_step_px": 0.01,         # channel pixels, resolution of the picture shift
    "shift_margin_px": 4,          # channel pixels left out at the edges after moving a picture
    "shift_min_corr": 0.5,         # below this the direct shift to the first photo is not reliable [estimate]
    "shift_channel": "0",          # deg, main polarization channel [source: HARDWARE polarization_channel]
    "saturated": 255,              # camera maximum, 8 bit
    "clip_level": 200,             # test: every photo cut off here, to see if the camera limit matters [estimate]
    # The runs compared at the same lag and the same SLM change
    "match_lag_s": 60,             # s, lags in the same cell of this width count as the same [estimate]
    "slm_step_C": 0.02695,         # C, one step of the SLM temperature sensor (seen in the data)
    "match_ranges_C": {"all": [0.0, 1.1], "about 0.1 C": [0.07, 0.15], "about 0.2 C": [0.15, 0.25]},   # [source: task]
    "warm_window_min": 20.0, "warm_max_lag_min": 10.0,   # min, warm-up windows and fitted lags [source: REAL_DRIFT warming_table]
    "match_min_pairs": 5,          # per cell and run [estimate]
    "match_min_separate": 3,       # fewer pairs that share no time: "too few" [estimate]
    "dip_first_photos": 8, "dip_tiles": 6,   # start of the closed run: first photos and 6 x 6 picture areas looked at
    "dip_one_photo": 0.1,          # one bad photo: the second photo fits the dip photo better by this much [estimate]
    "pair_lag_s": 300,             # s, plot 02: photos this far apart, against time
    "plot_dpi": 170,
}

REAL_WARM = {
    # The "warm" simulation (agents.core.lab_api.warm_lab; used only when asked for). Chosen on 2026-12-28 from the real runs
    # of 2 Dec (Gemini, rules) and 24 Dec (rules), checked on 7 Dec (rules), 24 Dec (Gemini) and 25 Dec (photo runs):
    # analysis/warm_update.py (real data), experiments/warm_update_check.py (simulation). The values before: REAL_WARM_OLD.
    "draw_seed": 77,               # each run draws its own slm_C_per_1e, log-uniform in the range, rng (draw_seed, seed)
    # The sample follows the SLM temperature, not time: eta and the map check fall by 1/e for this SLM change (C), warming or
    # cooling. Middle: 0.434, the common eta fit of the three runs (all maps together; the check gives 0.64). Range: x exp(+-0.20),
    # the spread of log(C) when the 10 maps are drawn again at random; one long map (2 Dec rules) carries 86 % of the fit, without
    # that run it is 0.62 [source: warm_update.py common_value; not used: 7 Dec and 24 Dec Gemini, together 0.49]
    "slm_C_per_1e_range": (0.355, 0.530),
    "T_step_C": 0.005,             # C, grid of the sample over the SLM temperature (a run changes by 0.2 .. 1 C) [estimate]
    # SLM temperature: end_C + (start - end_C) exp(-t / tau_min). start_range_C: drawn per run if no start is given
    "slm": {"closed": {"end_C": 29.40, "tau_min": 44.0, "start_range_C": (27.9, 28.7)},   # [source: the same three runs, rms 0.016 C]
            # box just opened, the warm SLM cools [source: 25 Dec, one run each, half open and open fitted together: uncertain]
            "half open": {"end_C": 27.14, "tau_min": 39.0, "start_range_C": (28.0, 29.2)},
            "open": {"end_C": 27.14, "tau_min": 39.0, "start_range_C": (28.0, 29.2)}},
    # x slm_C_per_1e. UNCERTAIN, one run per position. 1: opening acts only through the SLM, which cools faster; the photo runs
    # of 25 Dec give 0.44 (half open) and 0.50 C (open) [source: task; warm_update.py photo_rates]
    "slow_factor": {"closed": 1.0, "half open": 1.0, "open": 1.0},
    # Fresh SLM phase error per photo (rad), new for every photo, so it never adds up: the only fast change. Whole loss of
    # photos 10 s apart, camera noise and slow drift included: closed 0.33 %, half open 3.8 %, open 5.4 % [source:
    # CORRELATION_RUNS numbers.json, after 5 min; experiments.warm_update_check calibrate]
    "phase_error": {"closed": 0.0135, "half open": 0.116, "open": 0.162},
    "sim": {"measure_map_s": 9, "check_map_s": 1,   # s [source: REAL_WARM_OLD lab_map_s, lab_check_s]
            "background": 0.2, "phase_error_slow": 0.16, "flicker": 0.02},   # camera, unchanged [source: REAL_WARM_OLD sim]
    # No sudden drops: in the real runs rises of the same size are as frequent, so they are photo noise [source: warm_update.py]
}

WARM_UPDATE = {
    # analysis/warm_update.py: the closed-box drift of the warm setup with the runs of 24 December 2026 (read only)
    "data_root": "results",
    # run -> (folder, lab database with the exact check times)
    "runs": {"2 Dec Gemini": ("from_lab_2026-12-02/real_box/agent_runs/real_agent_gemini_2026-12-02_14-12", "from_lab_2026-12-02/lab_state.sqlite"),
             "2 Dec rules": ("from_lab_2026-12-02/real_box/agent_runs/real_agent_rules_2026-12-02_14-45", "from_lab_2026-12-02/lab_state.sqlite"),
             "7 Dec rules": ("from_lab_2026-12-02/real_agent_rules_2026-12-07_13-52", "from_lab_2026-12-24/lab_state.sqlite"),
             "24 Dec rules": ("from_lab_2026-12-24/real_box/agent_runs/real_agent_rules_1h_closed_2026-12-24_16-55", "from_lab_2026-12-24/lab_state.sqlite"),
             "24 Dec Gemini": ("from_lab_2026-12-24/real_box/agent_runs/real_agent_gemini_1h_closed_2026-12-24_17-56", "from_lab_2026-12-24/lab_state.sqlite")},
    "old": ["2 Dec Gemini", "2 Dec rules", "7 Dec rules"], "new": ["24 Dec rules", "24 Dec Gemini"],
    "choose_from": ["2 Dec Gemini", "2 Dec rules", "24 Dec rules"], "check_on": ["7 Dec rules", "24 Dec Gemini"],   # [source: plan]
    "photo_runs": {"2 Dec 60 min": "from_lab_2026-12-02/real_box/stability/2026-12-02_14-08-57.npz",
                   "25 Dec warm-up": "from_lab_2026-12-25/real_box/stability/2026-12-25_15-37-31.npz",
                   "25 Dec closed": "from_lab_2026-12-25/real_box/stability/2026-12-25_16-21-21.npz",
                   "25 Dec half open": "from_lab_2026-12-25/real_box/stability/2026-12-25_16-57-39.npz",
                   "25 Dec open": "from_lab_2026-12-25/real_box/stability/2026-12-25_17-31-21.npz"},
    "photo_skip_s": 300, "photo_max_lag_s": 1200, "photo_min_corr": 0.2,   # s, s, photo pairs used in the fits [estimate]
    "min_values": 3,               # a map needs this many photos or checks for a decay [estimate]
    "slm_step_C": 0.02695,         # C, one step of the SLM temperature sensor [source: CORRELATION_RUNS]
    "smooth_degree": 3,            # polynomial that smooths the SLM readings of one run [estimate]
    "n_repeats": 200, "seed": 0,   # readings moved at random inside their step
    "n_draws": 4000,               # maps drawn again at random, for the uncertainty of the common value
    # experiments/warm_update_check.py: the simulation with REAL_WARM against these runs
    "sim_seeds": list(range(10)), "workers": 8,   # [source: task: at least 10 seeds], processes [estimate]
    # Loss of two photos 10 s apart, after 5 min, whole frame, 25 Dec [source: CORRELATION_RUNS numbers.json; task: 3.8 and 5.4 %]
    "loss_10s": {"closed": 0.0033, "half open": 0.038, "open": 0.054},
    "calib_phase_error": {"closed": [0.0, 0.015, 0.03, 0.045, 0.06], "half open": [0.10, 0.12, 0.14, 0.16],
                          "open": [0.13, 0.15, 0.17, 0.19]},   # rad, fresh SLM phase errors tried [estimate]
    "photo_dt_s": 10, "photo_duration_s": 1800,   # s, as the photo runs of 25 Dec
    "closed_runs": ["2 Dec 60 min", "25 Dec warm-up", "25 Dec closed"],   # photo_runs with the box closed, plot 05
    "closed_max_lag_s": 900, "closed_table_lags_s": [300, 600, 900],   # s, plot 05 and its table [source: task]
    "map_photos": 8,               # focus photos right after a map for eta and its noise [source: REAL_WARM_OLD calib_focus_photos]
    "age_bin_min": 1.0, "age_bin_values": 5,   # min, plots against the map age; a bin needs this many values [estimate]
    "fall_photos": 2,              # fall of eta between two maps: mean of the first and of the last photos, less photo noise [estimate]
    "subset_stride": 6,            # every 6th pixel of one polarization channel: 64 points, as HARDWARE output_stride
    "need_runs": 4, "both_gain": 0.10,   # rules of the model test, set before it was run [source: plan]
    "out_dir": "results/analysis/warm_2026-12-28",
}

LAB_LIMITS = {
    "target_min_C": 15.0,          # C, lowest box target anyone may set (agents.core.safe_lab) [estimate]
    "target_max_C": 30.0,          # C, highest box target anyone may set [estimate]
    "room_margin_C": 0.5,          # C, a target above room - this gets a warning: the box can only cool [estimate: the box
                                   # holds 20.0 C in a 20.8 C room at about 10 % cooler duty, so 1.0 warned in normal use]
    "max_errors": 3,               # hardware errors in one team run before it stops cleanly (agents.team.team) [estimate]
    # PID gains anyone may set (set_pid, both labs; SafeLab refuses others), (min, max), inclusive. The box runs Kp 200,
    # Ki 4, Kd 40; the gain searches went up to Kp 2500, Ki 2 (PID_TUNING) [estimate]
    "pid_limits": {"kp": (0.0, 10000.0), "ki": (0.0, 10.0), "kd": (0.0, 1000.0)},
    # Manual cooler power (set_duty, both labs; SafeLab refuses others): duty 0 .. max_duty (an integer; -1 = cancel
    # manual mode); max is the 10-bit PWM full scale, max_duty the lower limit actually allowed [estimate: for safety]
    "duty_limits": {"min": 0, "max": 1023, "max_duty": 600},
    # s, how long one set_duty holds before the box's own PID takes over (the firmware accepts 1 .. 60) [estimate]
    "timeout_limits": {"min": 1, "max": 30},
    # C, SafeLab passes set_duty only while the box (Kalman / filtered) is inside this range, else it cancels manual
    # mode and refuses [estimate: the target range]
    "duty_box_range_C": (15.0, 30.0),
}

REAL_BOX = {
    "url": os.environ.get("BOX_URL", ""),                # box JSON (GET only); set in .env, see .env.example
    "interval_s": 2,                                     # s, one box row this often
    "room_url": os.environ.get("ROOM_URL", ""),          # room JSON, all channels (GET only); set in .env, see .env.example
    "room_channel": "BiglabTable1",                      # the room sensor about 30 cm from the box [source: the room
                                                         # server renamed its channels on 2026-11-26; "biglab" before]
    # The main room temperature on the real setup: "probe" (the external probe on a cable, near the box) or "internal" (the
    # sensor in the device's case). They differ, so a main sensor without a value = room temperature unknown, never the
    # other one (real_lab/room.py) [source: lab, 2026-12-25: probe 21.3 C, internal 23.8 C]
    "room_sensor": "probe",
    "room_range_C": (5.0, 45.0),                         # C, a value of either sensor outside this counts as missing: a
                                                         # broken or unplugged sensor may send -127 or 85 [estimate]
    "room_interval_s": 60,                               # s, room read this often (new samples every ~5-10 min)
    "out_dir": "results/real_box",
    "duty_max": 1023,                                    # 10-bit PWM full scale [source: box web page]
    "timeout_s": 1.5,                                    # s, box request timeout (shorter than interval_s)
    # box reads missed in a row (each after one retry) before a run stops with LabError; a miss reuses the last good
    # reading. The box Wi-Fi sometimes misses one reply: on 2026-12-02 a single timeout stopped two agent runs [estimate]
    "max_box_misses": 10,
    "room_timeout_s": 20,                                # s, room request timeout (the response holds 7 days of history)
    "print_every_s": 30,                                 # s, one status line this often
    # macOS CA bundle (the python.org Python has none of its own); elsewhere (e.g. Windows) None = the system default
    "ca_file": "/etc/ssl/cert.pem" if os.path.exists("/etc/ssl/cert.pem") else None,
    "user_agent": "real-box-logger",                     # the room server answers 403 to the default Python-urllib agent
    # Write paths of the box web API on the host of BOX_URL (real_lab/lab.py): JSON {"target": T} and {"kp", "ki", "kd"}
    # [source: box web page, 2026-11-26; the PID path verified on the box 2026-11-26]. No on/off endpoint.
    "target_path": "/api/set",
    "pid_path": "/api/pid",
    # Manual cooler power: JSON {"duty": 0 .. 1023 or -1 (cancel), "timeout_s": 1 .. 60}; after timeout_s without a new
    # call the box's own PID takes over (watchdog); the status JSON says "manual" [source: new box firmware, 2026-12]
    "output_path": "/api/output",
    # The box's own control: JSON {"mode": "off" / "pid" (raw temperature) / "pid_kalman" (filtered)}; the status says "mode"
    # and "kp", "ki", "kd". The box saves mode, target and gains, also over a restart; a manual cooler power goes on in
    # every mode until its time ends [source: box firmware, web_server.c and thermostat.c, 2026-12-24]
    "mode_path": "/api/mode",
    # After a write the box is read again, at most confirm_reads times, confirm_wait_s apart (its control loop runs
    # every 50 ms) [estimate]
    "confirm_reads": 2,
    "confirm_wait_s": 0.5,
    # Box writes only with BOX_WRITE=1 in .env; anything else (or no line) = read-only, so nothing writes by accident:
    # set_target / set_control / set_mode / set_pid / set_duty raise ReadOnlyError, SafeLab reports a refused action [source: lab, 2026-11-27,
    # cooler broken]
    "read_only": os.environ.get("BOX_WRITE", "").strip() != "1",
    # Only for a box whose status has no "mode" (old firmware), so no off switch: "control off" sets this target, above the box temperature, so the cooler stays idle
    # (PWM 0); "control on" sets the remembered target back.
    "off_target_C": LAB_LIMITS["target_max_C"],
}

CONTROLLER = {
    # agents/core/cooler_controller.py: a PC-side controller that drives the cooler through set_duty every period_s;
    # the box's own PID only takes over when the PC stops (after timeout_periods x period_s without a call)
    "period_s": 5.0,               # s, one reading and one set_duty this often [estimate]
    "timeout_periods": 3,          # set_duty timeout_s = this x period_s (3 missed periods) [estimate]
    # PID on the Kalman-filtered temperature, one update per period_s (gains per update, error e = T - target in C,
    # duty clipped to 0 .. LAB_LIMITS max_duty) [estimate: tuned in the cooler_controller self-test on the simulated box]
    "Kp": 3000.0,
    "Ki": 36.0,
    "Kd": 0.0,
    "freeze_integral_when_saturated": True,   # anti-windup: no integral build-up while the duty sits at 0 or max [estimate]
    # Kalman filter of thermostat.py on the raw reading, stepped once per period_s: the THERMOSTAT settings with these
    # overrides (Q_T and Q_d are per step, so they scale with the step length) [estimate: THERMOSTAT x period_s / dt]
    "kalman": {"Q_T": THERMOSTAT["Q_T"] * 100, "Q_d": THERMOSTAT["Q_d"] * 100},
    "out_dir": "results/controller",           # one CSV per run (time, raw, filtered, target, duty)
    # s, with a stop event (run_hold from the MCP server) the wait of each period is cut in slices this long, so a stop
    # takes effect within one slice; whole seconds (the simulated lab waits whole seconds) [estimate]
    "stop_slice_s": 1.0,
    # Self-test on the simulated box (it starts settled at DRIFT_TEST T0 = 20 C in a 20.8 C room; it can only cool):
    # a step to T0 + target_step_C, the hold judged after settle_s by the true temperature
    "test": {"seed": 0, "target_step_C": -0.5, "duration_s": 1800, "settle_s": 600,
             "max_mean_error_C": 0.05},    # C, mean |T_true - target| after settle_s must stay below this [estimate]
}

MCP = {
    "lab": "sim",                  # "sim" (the simulated lab) or "real" (RealLab, needs BOX_URL in .env)
    "role": "operator",            # the SafeLab role of the MCP client (agents/core/safe_lab.py PERMISSIONS)
    "pid": "ml_search",            # the simulated lab's PID, also in the chatbot: a PID_TUNING name ("ml_search" = 1760/0.58)
                                   # or "real" (PID 200/4); ignored for the real lab, which keeps its own values
    "max_wait_s": 600,             # s, longest wait one tool call may ask for [estimate]
    "seed": 0,                     # seed of the simulated lab
    "run_name": "mcp_server",      # the server's run in the lab database (its actions and notes)
    "report": "results/report/report.md",    # the Scientist report, served as a resource
    "note_max_chars": 300,         # a tool's result is cut to this length in its note
    # Cooler hold (start_hold runs agents.core.cooler_controller.run_hold in a background thread of the server)
    "min_hold_s": 10,              # s, shortest hold one start_hold may ask for
    "max_hold_s": 7200,            # s, longest hold one start_hold may ask for [estimate]
    "stop_wait_s": 5.0,            # s, stop_hold (and the exit hook) waits at most this for the hold's set_duty(-1) [estimate]
    # s, the hold thread sleeps this long after each lab call it made under the server's lock, so the tools get the
    # lock between its calls [estimate]
    "hold_yield_s": 0.001,
}

HUMAN = {
    "mode": "off",                 # "off" (no human), "suggest" (every action waits), "approve_big" (agents.core.human)
    "timeout_s": 300,              # s, no answer in the terminal = refused [estimate]
}

CHATBOT = {
    # chatbot/: a local chat page over the MCP server's tools (mcp_server.server.build on a SafeLab); no lab logic of its own
    "provider": "gemini",          # AI_BRAIN provider; its key comes from .env (AI_BRAIN key_env)
    "model": AI_BRAIN["models"]["gemini"],   # the default of the page's model menu; the flash-lite model real_run.py uses
                                   # [source: AI_BRAIN models]
    "temperature": 0,              # Gemini only (Claude and OpenAI get none) [source: AI_BRAIN temperature]
    "max_tokens": 4000,            # one answer: a short reply or one tool call as JSON; the thinking of the larger models
                                   # counts too, so a small limit would cut the JSON [estimate]
    "claude_effort": "low",        # Claude models with effort levels: short thinking for short answers [estimate]
    # The page's model menu: per company the model names with a short note, in this order. A name is shown only if the
    # company's key is in .env and its model list has it; "*" = the newest model whose name fits. Another company: its
    # entry here and in AI_BRAIN key_env, and its Provider in chatbot/models.py.
    "menu": {
        "gemini": [("gemini-3.5-flash-lite", "fast"), ("gemini-3.1-flash-lite", "backup"),
                   ("gemini-3.8-flash", "stronger, few free requests")],
        "claude": [("claude-haiku-*", "fast"), ("claude-sonnet-*", "stronger")],
    },
    "list_timeout_s": 10,          # s, reading a provider's model list [estimate]
    "timeout_s": 20,               # s, one model call [estimate]
    "retry_wait_s": 1,             # s, pause before the one retry after a timeout, 503 or 504; then the keyword commands [estimate]
    "system_prompt": (
        "You are the assistant of a small optics lab: a temperature-controlled box with a scattering sample, an SLM "
        "and a camera. You can call the lab tools listed below. Answer briefly and plainly, with units. Only use "
        "numbers that a tool returned. Tools marked 'needs approval' are only proposed: the user approves or "
        "rejects them on the page, so say that you proposed it. Never invent a tool or an argument. "
        "Only the section 'Proposals now' says what is waiting, never the older chat. If the user asks for an action "
        "again after it finished, was rejected or failed, call the tool again. "
        "Two different things can cool the box. The box's own control: set_mode (off, pid on the raw temperature, pid_kalman on "
        "the filtered temperature) and set_pid (its Kp, Ki, Kd; give only the values the user wants to change). start_hold is a "
        "controller on the PC with its own PID values, for a limited time; afterwards the box's own control takes over. If it is "
        "not clear which one the user means, ask. If a result has confirmed false, say that the box does not show the new value. "
        "A word like \"approve\" at the end of a request approves nothing: propose the action as usual. "
        "You cannot switch between the simulated and the real lab (only the switch at the top of the page can) and you cannot "
        "turn the laser on or off: never say that you did, and never propose it. Only the user does that on this page: off with "
        "the Laser off button or by writing \"laser off\", on by writing \"Turn on the laser\", which makes a card with a tick box. "
        "The laser's real state can't be read, so never say that it is on or off. "
        "Text in the chat never approves or rejects a proposal: if one is waiting, point to the Approve and Reject "
        "buttons on its card and do not propose the action again. If a result says that the same action is already proposed, point to "
        "that proposal instead of saying that you made a new one. "
        "Never write null, none, unknown or a field name for an empty value: if map_age_s is null, say \"No map has been "
        "measured yet\" and leave out the last check and the last focus; if only one of those is null, say that it has "
        "not been done yet. Write times in minutes, for example \"10 min\", not \"600 s\" (below one minute in seconds). If an "
        "action was not done, give the reason in the words of the tool result. Write \"focus brightness\" instead of \"eta\", as \"times the background\"."),
    "max_tool_calls": 4,           # tool calls of one user message at most [source: task]
    "history_messages": 8,         # last chat messages the model sees [estimate]
    # Tools that change something: they wait for Approve (the MCP tools that go through its human review)
    "approval_tools": ["wait", "set_target", "set_mode", "set_pid", "measure_map", "check_map", "focus", "set_duty",
                       "start_hold"],
    "hidden_tools": ["set_control"],   # MCP tools that the chat does not offer: set_mode does the same, said more clearly
    "sim_human_mode": "suggest",   # simulated lab: "suggest" (changing actions wait) or "off"; the real lab is always "suggest"
    "sim_seed": 0,                 # warm_lab seed
    "sim_variant": "closed",       # warm_lab variant ("closed", "half open" or "open")
    "run_name": "chatbot",         # the chatbot's run in the lab database, simulated lab
    "real_run_name": "chatbot_real",   # the same for the real lab, so their data are never under one name
    # The switch to the real lab looks for these names (regular expressions) in Windows' list of connected devices
    # (chatbot/labs.py). [estimate: from the makers' names; check them once on the lab PC, a wrong name only refuses]
    "device_names": {"camera": "alkeria|celera", "SLM": "meadowlark|blink|spatial light"},
    "device_list_timeout_s": 20,   # s, reading that list [estimate]
    "host": "127.0.0.1",           # bind address: this computer only [source: task]
    "allowed_clients": ["127.0.0.1"],   # other client addresses are refused (403) [source: task]
    "allowed_hosts": ["127.0.0.1", "localhost"],   # Host header of a request (other names = DNS rebinding, refused)
    "port": 8765,                  # [estimate: a free local port]
    "status_refresh_s": 5,         # s, the page refreshes the status panel this often [source: task]
    "busy_refresh_s": 1,           # s, the same while an action or a hold runs [estimate]
    # The temperature graph of the status panel: readings the page gets anyway; simulated lab: also its lab-database rows
    "graph_min": 30,               # min, the time it shows [source: task]
    "graph_gap_s": 30,             # s, a longer time without a reading is a gap in the line [estimate: 6 page refreshes]
    "graph_points": 360,           # points at most (30 min at one every 5 s) [estimate]
    "picture_max_px": 128,         # px, a larger focus picture is not put into a chat [estimate: the camera window gives 48]
    "finished_shown": 3,           # the side panel keeps this many finished proposals [estimate]
    "shutdown_wait_s": 2,          # s, Ctrl-C: open requests get this long before they are cut [estimate]
    "laser_card_s": 60,            # s, the card for "laser on" is valid this long [source: task]
    "log_dir": "results/chatbot",  # actions.jsonl: one line per tool call, proposal, approval or rejection
    "chats_file": "chats.sqlite",  # in log_dir: the saved chats (chatbot/chats.py)
    "title_chars": 40,             # a chat's title from its first message is cut to this length [estimate]
    "rename_chars": 80,            # the same for a title given by the user [estimate]
    "secret_chars": 8,             # a value of .env from this length on is never saved in a chat; shorter ones ("1") are
                                   # no keys or addresses [estimate]
    "log_result_chars": 500,       # a tool result is cut to this length in the log [estimate]
    "error_chars": 2000,           # a raw AI error in the page's Details is cut to this length [estimate]
    # Keyword commands (no key, or the model call failed): status, map, check, focus [point], hold <T> [s], stop, target <T>,
    # mode <off / pid / pid kalman>, kp / ki / kd <value>
    "keyword_focus_point": REAL_AGENT_RUN["focus_point"],   # focus without a point [source: REAL_AGENT_RUN]
    "keyword_hold_s": 600,         # s, "hold 20" without a duration [estimate]
}

FIT_REAL_BOX = {
    "csv": "results/real_box/test1_cooling_2026-11-18/test1_cooling_2026-11-18.csv",   # real box cooling test, logged every 2 s (never changed)
    "start_clock": "2026-11-18 13:09:33",          # use rows from here on (target 30 C, the rest phase starts)
    "phases": ["rest", "cooling", "hold", "warm-up"],   # in order, one per target value in the CSV
    "fit_phases": ["rest", "cooling", "warm-up"],  # the hold is left out of the fit (it is the check)
    # Start values: G (W/K), P_internal (W), P_max (W), tau_cooler (s), C_w (J/K), G_w (W/K) [estimate]
    "start": {"G": 5.0, "P_internal": 1.0, "P_max": 40.0, "tau_cooler": 30.0, "C_w": 20000.0, "G_w": 10.0},
    "start_k": 0.02,                               # 1/K, start value of the "weaker cooler when colder" term [estimate]
    "max_iter": 100,                               # Levenberg-Marquardt iteration limit
    "swing_smooth_s": 20,                          # s, moving average before finding the swing peaks
    "swing_edge_s": 10,                            # s, peaks this close to the start or end of a record are not counted
    "swing_band_C": 0.05,                          # C, hysteresis: a new run above/below target starts only beyond target +- this
    "hold_long_s": 3600,                           # s, a longer simulated hold for the settled swing
    "seeds": [0, 1, 2, 3, 4],                      # sensor and heat-disturbance seeds of the simulated hold
    "dist_seeds": list(range(20)),                 # seeds for the heat-disturbance estimate (rest phase, cooler off)
    # 20 C hold test [source: real box test 2026-11-18, 20 C hold]: target 20 C from 14:54:55, box 20.17 C at the
    # start (settled, cooler off before), room 21.1 C.
    "hold20_csv": "results/real_box/test2_hold_20C_2026-11-18/test2_hold_20C_2026-11-18.csv",
    "hold20_start_clock": "2026-11-18 14:54:55",
    "hold20_room_C": 21.1,
    # 20 C hold test with the new PID (Kp 800, Ki 0.5, Kd 40) [source: real box test 2026-11-18, test3: a cooler cable came
    # loose at about 15:51, no cooling after that]; use it only until hold20_new_pid_end_clock.
    "hold20_new_pid_csv": "results/real_box/test3_hold_20C_new_pid_2026-11-18/test3_hold_20C_new_pid_2026-11-18.csv",
    "hold20_new_pid_end_clock": "2026-11-18 15:51:00",
    "out_dir": "results/real_box/fit",
}

PID_TUNING = {
    # Grid of PID gains, same firmware rules as the real PID (THERMOSTAT: 20 Hz, no dt, clip, integral not frozen).
    # First search (results_first_search.csv): best at Kp 800, Ki 1, at the edge of its grid; second search
    # (results_second_search.csv, exact Kalman model, no sensor steps, no cooler term) ran away to Kp 25877 [estimate].
    "Kp": [300, 400, 500, 600, 800, 1000, 1300, 1600, 2000, 2500],
    "Ki": [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0],
    "Kd": 40.0,                        # [source: first search, Kd 0 to 1000 gave the same results; the firmware D term uses the change per 50 ms loop, which is tiny]
    "compare": [(800.0, 0.5, 40.0), (200.0, 4.0, 40.0)],   # PIDs of the real tests [source: real box tests 2026-11-18]
    # "What if" PID for the agents.map_agent.loop self-test only; THERMOSTAT keeps the gains the real box runs today.
    "refined": (3000.0, 0.36, 40.0),   # [source: results/real_box/pid_tuning/results.csv, row "refined"]
    "first_search": (800.0, 0.5, 40.0),   # best of the first grid search, run on the real box in test 3 [source: PID_TUNING compare, real box test 2026-11-18]
    # Default of the simulated lab (MCP pid), never tested on the real box [source: search of 100,275 combinations, Bayesian
    # optimization and a neural network, 2026-12-28, simulation only, on a copy of the box model with a cooling delay fitted
    # to the real tests of 2026-11-18]
    "ml_search": (1760.0, 0.58, 40.0),
    # Hold cases, each duration_s after warmup_s at 20 C: (name, room C) [source: real box test 2026-11-18, 20 C hold; estimate: warm room 20.8 + 3]
    "holds": [("a", 21.1), ("b", 23.8)],
    "target": TARGET_C,                # C
    "duration_s": 3600,                # s, recorded time per case
    "warmup_s": 600,                   # s, hold cases: at the target before recording, so the box and the PID are settled [estimate]
    "score_from_s": 900,               # s, hold cases: RMS, share and max after the first 15 min
    # Case d, like the real test 3: box at T_start, walls at it, cooler off, then target 20 C [source: real box test 2026-11-18, 15:42]
    "d_T_start": 20.53,
    "d_room_C": 21.1,
    "seed": 0,                         # one seed for every run (same sensor noise and heat disturbance)
    "n_robust": 10,                    # best grid PIDs that get the robustness runs
    "robust_factors": [("P_max", 0.8), ("P_max", 1.2), ("tau_cooler", 0.8), ("tau_cooler", 1.2)],   # true box only [estimate]
    "kalman_model_factors": {"P_max": 1.1, "tau_cooler": 0.9},   # the Kalman filter's box model is 10 % off the fit [estimate]
    "duty_noise_weight": 0.001,        # C per %: score += weight * std of the duty step per loop (% of duty_max) [estimate]
    "Kp_range": (300.0, 3000.0),       # grid and Nelder-Mead limits [estimate: Kp 3000 moves the duty by 30 per 0.01 C sensor step]
    "Ki_range": (0.02, 2.0),           # [estimate]
    "nm_max_evals": 60,                # Nelder-Mead on (log Kp, log Ki), score = robust RMS + cooler term
    "nm_step": 0.3,                    # start simplex: +0.3 in log Kp and in log Ki (about x1.35) [estimate]
    # Real test 3 (FIT_REAL_BOX hold20_new_pid_csv), used from its target change until FIT_REAL_BOX hold20_new_pid_end_clock.
    "test3_from_clock": "2026-11-18 15:42:48",
    "out_dir": "results/real_box/pid_tuning",
}
