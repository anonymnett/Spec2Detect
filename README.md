# Spec2Detect: Deployment-Aware STL Construction and Monitor Preparation

Spec2Detect builds a calibrated past-time STL monitor on frozen group scores, stores a deployment contract
(sensors, shared payload, quality, valid history), and prepares a spare beside the primary so monitoring can
continue after sensor loss. Numerical tools own windows, thresholds, memory, and gates. FIFO or an LLM may only
pick a listed edit. Streaming uses no LLM and no future outage times.

![Figure 1](figures/figure1.png)

## Repository Layout

- `exec/` — Deterministic runtime executive (`policies.py`, `runtime.py`, Algorithm 1 in the supplement) and contract verification (`check_contracts.py`).
- `src/spec2detect/sensorroute_actr/` —
  - `protocol_v2.py`: Warm-up (`formula_need` / `policy_need`), calibration (`thr_sorted`, `calibrate`), and protocol loss (`protocol_loss`).
  - `stl_monitor.py`, `temporal_layer_exp2.py`, `aggregation.py`: Past-time STL grammar (`H`, `O`, `and`, `or`), score evaluation, and episode accounting.
  - `structural_albi_pool_v1.py`, `structural_edit_proposer_v1.py`, `structural_edit_proposer_v2.py`, `structural_edit_corrected_v1.py`: Tool-checked ALBI edit-test-feedback construction loop and host-assisted system prompt.
  - `common_adapter_v1.py`: Dataset adapter for SWaT and HAI 21.03 score streams.
- `src/spec2detect/` — Group model and dataset split manifests (`hai.py`, `hai_detection.py`, `swat_transfer.py`, `group_ar.py`, `group_mlp.py`).

## Quick Verification

```bash
pip install -r requirements.txt
PYTHONPATH=src python exec/check_contracts.py
```

`exec/check_contracts.py` verifies cold vs. component-retaining vs. prepared history transitions, inclusive-tail calibration under ties, cold history requirements (`d + k - 1`), primary restoration under the 30-sample dwell, and the frozen system prompt hash.

> **Note:** Licensed SWaT and HAI 21.03 recordings and fitted model checkpoints are not distributed in this repository.
