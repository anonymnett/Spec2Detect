# Spec2Detect

Anonymous source for the ICAPS paper *Spec2Detect: Deployment-Aware STL Construction and Monitor Preparation*. This folder is the **main-result code** only: STL monitors, the host-guided ALBI construction loop used for Table 3, and the Table 2 executives. Datasets are not included. HAI test4 and test5 stay sealed.


Spec2Detect builds a calibrated past-time STL monitor on frozen group scores, stores a deployment contract 
(sensors, shared payload, quality, valid history), and prepares a spare beside the primary so monitoring can 
continue after sensor loss. Numerical tools own windows, thresholds, memory, and gates. FIFO or an LLM may only 
pick a listed edit. Streaming uses no LLM and no future outage times
![Figure 1](figures/figure1.png)

Group scores are frozen, then combined with past-time STL. \(H_k\) is a window minimum and \(O_k\) a window maximum, including the current sample. \(H_3(P1 \lor P5)\) is implemented as `H[0,3]`. Qualification is FAR \(\le 0.05\) and \(L \le L_{\mathrm{primary}} + 0.15\), with

\[
L = (1 - R_{\mathrm{sel}}) + 0.1 \cdot \frac{\mathrm{FA/h}_{\mathrm{sel}}}{\mathrm{fa}_{\mathrm{ref}}}.
\]

A spare fits when shared-component union \(\le\) cap (8,967 B SWaT, 222,440 B HAI). Cold history is \(d+k-1\): 8 s on SWaT and 19 s on HAI. Output is ALARM, CLEAR, or UNKNOWN until every key is at depth and formula age meets the need. Dwell is 30 samples. The LLM returns only a listed `edit_id`; tools set windows and thresholds. Table 3 uses the **host-guided** ALBI prompt in `structural_albi_pool_v1.py` (grammar, parents, measured feedback, and named next tests). FIFO is the numeric queue.

**Table 1.** SWaT prior fallback 20/21, FAR 0.0217, FA/h 50.200, union 11,238 B, does not fit, 60 s. Continuity spare \(H_3(P1 \lor P5)\) / AR: 19/21, 0.0277, 36.793, 6,731 B, fits, 8 s. HAI FIFO \(H_{10}(P4)\) / linear: 12/15, 0.0092, 10.485, 127,960 B, 19 s. HAI greedy/LLM \(H_{10}(P4)\) / MLP: 13/15, 0.0094, 10.403, 145,248 B, 19 s.

**Table 2.** Late drop UNKNOWN (s): SWaT 8 / 8 / 0, HAI linear 19 / 10 / 0, HAI MLP 19 / 19 / 0, HAI P4-down 1,680 for all. Event-onset: SWaT 19/21 all three (prepared earlier on six joint events); HAI linear 10/15, 11/15, 12/15; HAI MLP 11/15, 11/15, 13/15.

**Table 3 (host-guided ALBI).** SWaT low-alarm: FIFO 16/21 at 13.920 vs DeepSeek 17/21 at 11.820 (5/5). SWaT recall option: 20/21 at 62.594 vs 21/21 at 72.742 (4/5; fifth seed 20/21). HAI FA/h-first: 12/15 at 10.485 vs 13/15 at 10.403 (5/5). HAI recall option: 13/15 at 29.930 vs 13/15 at 10.403 (5/5).

```
src/spec2detect/sensorroute_actr/   STL, calibration, host-guided ALBI loop
src/spec2detect/hai.py              HAI groups; sealed confirmation files
src/spec2detect/swat_transfer.py    SWaT P1–P6 groups
exec/runtime.py                     ready, prepare, activate, release; retaining keeps available-group counters
exec/policies.py                    choose_gated (cold vs retain is the retain= flag), choose_prepared
figures/figure1.png
```

Set `PYTHONPATH=src` to import the library. Other study scripts and result dumps stay out of this repository.
