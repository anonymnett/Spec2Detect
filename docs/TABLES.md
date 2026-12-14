# Frozen tables (two-dataset preparation paper)

## Table 1 — Quality and deployment

### SWaT (cap 8,967 B)

| Monitor | Recall | FAR | FA/h | Union | Fits? | History |
|---|---:|---:|---:|---:|---|---:|
| Prior fallback | 0.952 | 0.0217 | 50.200 | 11,238 | No | 60 s |
| `H[0,3](P1 ∨ P5)` / AR | 0.905 | 0.0277 | 36.793 | 6,731 | Yes | 8 s |
| `H[0,3](P1 ∨ P3 ∨ P5)` / AR | 0.810 | 0.0128 | 11.820 | 8,706 | Yes | 8 s |

Not an overall-better detector. Check split: continuity FAR 0.119; low-FA/h recall 0.75.

### HAI (cap 222,440 B)

| Monitor | Recall | FAR | FA/h | Union | Fits? | History |
|---|---:|---:|---:|---:|---|---:|
| `H[0,10](P4)` / linear (FIFO) | 0.800 | 0.0092 | 10.485 | 127,960 | Yes | 19 s |
| `H[0,10](P4)` / MLP (DeepSeek 5/5 vs FIFO) | 0.867 | 0.0094 | 10.403 | 145,248 | Yes | 19 s |

Both fit. No confirmation split.

## Table 2 — Execution (main)

Cold / retaining / prepared UNKNOWN: SWaT P4-down 8 / 8 / **0**; HAI MLP P1-down 19 / 19 / **0**; HAI linear P1-down 19 / **10** / **0**; HAI P4-down all UNKNOWN.

Event-aligned: SWaT 19 tie-hit, 2 tie-miss, prepared faster on 6 delays. HAI MLP prepared recovers E07, E09. Violations 0.

## Table 3 — LLM contribution (simple FIFO vs ALBI [1])

FIFO is short numeric. ALBI is LLM-only. Three wins: first monitor (HAI), second spare (SWaT leftover 4/4), cheaper same leftover (SWaT cal 4).

| Dataset | Simple FIFO | LLM (ALBI) | Contribution |
|---|---|---|---|
| **HAI** | Linear `H[0,10](P4)` 0.800 / 10.485 | MLP **0.867 / 10.403**, 5/5 | Better **first** monitor |
| **SWaT** | FA/h lock 11.820 misses 4 events; FIFO second spare 3/4 | 2/5 **4/4**; 3/5 3/4 at cal 4, FA/h 51.1 | **Second spare** + cheaper leftover |
