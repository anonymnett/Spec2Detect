# Spec2Detect

Anonymous code for the ICAPS paper *Spec2Detect: Deployment-Aware STL Construction and Monitor Preparation*. The manuscript is `docs/paper.pdf`. SWaT and HAI recordings are not in this repository; HAI test4 and test5 stay sealed.

Spec2Detect builds a calibrated past-time STL monitor on frozen group scores, stores a deployment contract (sensors, shared payload, quality, valid history), and prepares a spare beside the primary so monitoring can continue after sensor loss. Numerical tools own windows, thresholds, memory, and gates. FIFO or an LLM may only pick a listed edit. Streaming uses no LLM and no future outage times.

![Figure 1. Spec2Detect pipeline: sensor-aware models, STL construction, monitor library, runtime recovery.](docs/figures/figure1.png)

Group models (AR, rolling variance, linear, MLP) are fit on permitted normal data and frozen. Construction generate–test–feedback expands legal edits, calibrates on clean data, and locks a qualified formula with its own thresholds (budget 72; windows 3, 5, 10, 15, 30, 60). Qualification is labelled-normal FAR at most 0.05 and protocol loss within 0.15 of the primary, plus a union that fits the byte cap. The library may store alternatives; execution uses one alarm monitor at a time. Output is ALARM, CLEAR, or UNKNOWN until component depth and formula age are valid.

Readiness is every loaded key at depth and formula age at least the compiled need (paper eq. 3). Cold history is \(d+k-1\): 8 s on SWaT (\(6+3-1\)) and 19 s on HAI (\(10+10-1\)). Prepare loads a compatible spare while the primary still runs; retain keeps component history but starts formula age at zero; activate requires sensors, memory, and valid history. Dwell is 30 samples.

Caps are 8,967 B (SWaT) and 222,440 B (HAI). Construction-selection has 21 SWaT events and 15 HAI events at 1 Hz.

**Table 1 (paper).** SWaT prior fallback: 20/21 detected, FAR 0.0217, FA/h 50.200, union 11,238 B, does not fit, history 60 s. Constructed continuity spare \(H_3(P1 \lor P5)\) / AR: 19/21, FAR 0.0277, FA/h 36.793, union 6,731 B, fits, history 8 s (40.1% less payload). HAI FIFO \(H_{10}(P4)\) / linear: 12/15, FAR 0.0092, FA/h 10.485, union 127,960 B, fits, 19 s. HAI greedy/LLM \(H_{10}(P4)\) / MLP: 13/15, FAR 0.0094, FA/h 10.403, union 145,248 B, fits, 19 s.

**Table 2 (paper).** After a late drop (1,800 s horizon), UNKNOWN seconds are SWaT 8 / 8 / 0 (cold / retain / prepared), HAI linear 19 / 10 / 0, HAI MLP 19 / 19 / 0, and 1,680 for all three when HAI P4 is down. Event-onset outages: SWaT 19/21 for all three policies (prepared is earlier on six jointly detected events); HAI linear 10/15, 11/15, 12/15; HAI MLP 11/15, 11/15, 13/15. Listed rollouts have zero contract violations.

**Table 3 (paper).** SWaT low-alarm: FIFO 16/21 at FA/h 13.920; DeepSeek 17/21 at 11.820 (5/5 seeds). SWaT recall option: FIFO 20/21 at 62.594; DeepSeek 21/21 at 72.742 (4/5; fifth seed 20/21, 60 s history). HAI FA/h-first: FIFO 12/15 at 10.485; DeepSeek 13/15 at 10.403 (5/5). HAI recall option: FIFO 13/15 at 29.930; DeepSeek 13/15 at 10.403 (5/5).

STL operators and calibration live under `src/spec2detect/sensorroute_actr/` (`stl_monitor.py`, `protocol_v2.py`, `temporal_layer_exp2.py`). The ALBI-inspired loop is `structural_albi_pool_v1.py` (LLM returns only `edit_id`). Cold and retaining reactive are `choose_gated` in `exec/run_gated_executive_v1.py`; prepared is `choose_prepared` in `exec/run_gated_executive_v3.py`. Set `PYTHONPATH=src` to import the library.
