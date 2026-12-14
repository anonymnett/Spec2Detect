# Spec2Detect (anonymous ICAPS code)

Supplementary **source** for the ICAPS submission *Spec2Detect: Deployment-Aware STL Construction and Monitor Preparation*. This folder is the algorithm, not the experiment dump: no result JSON, no paid-run logs, no SMD census, no extra pilots.

Datasets (SWaT, HAI 21.03) are **not** included. HAI `test4.csv` / `test5.csv` stay sealed in the paper protocol.

## Paper → files

| Paper | Code |
|---|---|
| STL operators, \(\rho\), alarm \(\rho \ge \mathrm{thr}\) | `src/spec2detect/sensorroute_actr/stl_monitor.py` |
| Calibration \(\beta=0.01\), `policy_need`, rank | `src/spec2detect/sensorroute_actr/protocol_v2.py` |
| Scores, FAR, FA/h, event recall | `src/spec2detect/sensorroute_actr/temporal_layer_exp2.py` |
| Legal edits, FIFO window expansion | `structural_edit_proposer_v1.py`, `v2`, `structural_edit_corrected_v1.py` |
| ALBI loop (LLM returns only `edit_id`; host calibrates) | `structural_albi_pool_v1.py` |
| Frozen LLM system prompt | `docs/SYSTEM_PROMPT.txt` |
| Qualification \(L=(1-R)+0.1\cdot(\mathrm{FA/h})/\mathrm{fa\_ref}\), \(\tau=L_{\mathrm{primary}}+0.15\), FAR \(\le 0.05\) | `common_adapter_v1.py` (`HaiTool`); SWaT uses the same \(L\) in the host study scripts |
| Shared-component payload / recovery state | `recovery_model_v1.py` |
| Cold / retaining reactive | `exec/run_gated_executive_v1.py` (`choose_gated`) |
| Prepared (ours) | `exec/run_gated_executive_v3.py` (`choose_prepared`) |
| Dwell, legal actions, history counters | `exec/run_reconfig_search_gap_v1.py` |
| HAI groups, sealed files | `src/spec2detect/hai.py` |
| SWaT P1–P6 groups | `src/spec2detect/swat_transfer.py` |
| Frozen table snapshot | `docs/TABLES.md` |

Construction: FIFO takes the front of the current-parent pool. The LLM uses the retained-parent ALBI loop and must return one listed `edit_id`. Windows and thresholds stay with the host.

Executive: UNKNOWN until component depth and formula age are valid. Prepare is legal only if the spare fits beside the primary and sensors match.

## Not in this folder

Full experiment scripts, result directories, OpenRouter ledgers, SMD, and detector-fit caches. Those live in the private study tree, not this anonymous package.

## Layout

```
src/spec2detect/          # importable library
exec/                     # executive policies (read `choose_gated` / `choose_prepared`)
docs/                     # frozen prompt + table snapshot
```

Set `PYTHONPATH=src` if you import the library. Optional: `HAI_DATA_ROOT`, `SWAT_DATA_ROOT`.
