"""
SWaT Transfer Protocol Specification & Manifest
===============================================
Encapsulates SWaT dataset splits, channel groupings, candidate detector adapter
specifications, and data exposure audit for transfer benchmark.

Data Roles:
- Normal Fit: rows 0 to 247,500 of normal.csv (100% normal operation)
- Normal Calibration: rows 247,500 to 495,000 of normal.csv (100% normal operation)
- Development Selection: rows 0 to 224,960 of attack.csv (11,720 attack samples)
- Development Check: rows 224,960 to 337,440 of attack.csv (37,559 attack samples)
- Sealed Confirmation: rows 337,440 to 449,919 of attack.csv (5,305 attack samples; sealed)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

SWAT_OFFICIAL_PATH = Path(os.environ.get("SWAT_DATA_ROOT", "data/swat_official/Physical"))

SWAT_PROCESS_GROUPS = {
    "P1": ["FIT101", "LIT101", "MV101", "P101", "P102"],
    "P2": ["AIT201", "AIT202", "AIT203", "FIT201", "MV201", "P201", "P202", "P203", "P204", "P205", "P206"],
    "P3": ["DPIT301", "FIT301", "LIT301", "MV301", "MV302", "MV303", "MV304", "P301", "P302"],
    "P4": ["AIT401", "AIT402", "FIT401", "LIT401", "P401", "P402", "P403", "P404", "UV401"],
    "P5": ["AIT501", "AIT502", "AIT503", "AIT504", "FIT501", "FIT502", "FIT503", "FIT504", "P501", "P502", "PIT501", "PIT502", "PIT503"],
    "P6": ["FIT601", "P601", "P602", "P603"],
}

SWAT_MONITORED_TARGETS = [c for g in SWAT_PROCESS_GROUPS.values() for c in g]
assert len(SWAT_MONITORED_TARGETS) == 51

SWAT_SPLIT_MANIFEST = {
    "dataset": "SWaT (Secure Water Treatment)",
    "official_source": str(SWAT_OFFICIAL_PATH),
    "normal_samples_total": 495000,
    "attack_samples_total": 449919,
    "channels_total": 51,
    "monitored_targets_total": 51,
    "monitored_target_rule": "Every telemetry channel in SWaT (51 channels across P1-P6) is an explicit monitored target. Grouped architectures concatenate their stage-level monitored outputs along the channel axis in canonical order before identical system-level score aggregation.",
    "stages_total": 6,
    "splits": {
        "train_fit": {
            "source_file": "normal.csv",
            "start_row": 0,
            "end_row": 247500,
            "sample_count": 247500,
            "positives": 0,
            "role": "model_training",
        },
        "normal_calibration": {
            "source_file": "normal.csv",
            "start_row": 247500,
            "end_row": 495000,
            "sample_count": 247500,
            "positives": 0,
            "role": "alarm_threshold_calibration",
        },
        "development_selection": {
            "source_file": "attack.csv",
            "start_row": 0,
            "end_row": 224960,
            "sample_count": 224960,
            "positives": 11720,
            "attack_prevalence": 0.0521,
            "role": "search_and_model_selection",
        },
        "development_check": {
            "source_file": "attack.csv",
            "start_row": 224960,
            "end_row": 337440,
            "sample_count": 112480,
            "positives": 37559,
            "attack_prevalence": 0.3339,
            "role": "post_selection_generalization_check",
        },
        "sealed_confirmation": {
            "source_file": "attack.csv",
            "start_row": 337440,
            "end_row": 449919,
            "sample_count": 112479,
            "positives": 5305,
            "attack_prevalence": 0.0472,
            "status": "SEALED_CONFIRMATION",
            "role": "future_unseen_confirmation",
        },
    },
}

SWAT_CANDIDATE_CATALOG = [
    {"construction_id": "rolling_var:all_channels", "family": "rolling_var", "organization": "all_channels"},
    {"construction_id": "ar:all_channels", "family": "ar", "organization": "all_channels"},
    {"construction_id": "ar:process_groups", "family": "ar", "organization": "process_groups"},
    {"construction_id": "compact_mlp:all_channels", "family": "compact_mlp", "organization": "all_channels"},
    {"construction_id": "compact_mlp:process_groups", "family": "compact_mlp", "organization": "process_groups"},
    {"construction_id": "iforest:all_channels", "family": "iforest", "organization": "all_channels"},
    {"construction_id": "iforest:process_groups", "family": "iforest", "organization": "process_groups"},
    {"construction_id": "usad:all_channels", "family": "usad", "organization": "all_channels"},
    {"construction_id": "usad:process_groups", "family": "usad", "organization": "process_groups"},
    {"construction_id": "tranad:all_channels", "family": "tranad", "organization": "all_channels"},
    {"construction_id": "tranad:process_groups", "family": "tranad", "organization": "process_groups"},
]


def get_swat_metadata_prompt(with_metadata: bool = True) -> str:
    if with_metadata:
        return """Verified SWaT Physical Plant Domain Metadata:
- 51 physical continuous and discrete telemetry variables recorded at 1 Hz from an industrial water treatment testbed.
- Sequential physical process stages:
  * P1 (Raw Water Intake & Supply, 5 channels: FIT101, LIT101, MV101, P101, P102)
  * P2 (Chemical Dosing / Pre-treatment, 11 channels: AIT201-203, FIT201, MV201, P201-206)
  * P3 (Ultrafiltration UF, 9 channels: DPIT301, FIT301, LIT301, MV301-304, P301-302)
  * P4 (Dechlorination & UV Disinfection, 9 channels: AIT401-402, FIT401, LIT401, P401-404, UV401)
  * P5 (Reverse Osmosis RO, 13 channels: AIT501-504, FIT501-504, PIT501-503, P501-502)
  * P6 (RO Reject & Backwash Water Storage, 4 channels: FIT601, P601-603)
- Input organizations: 'all_channels' evaluates joint multi-stage telemetry; 'process_groups' fits independent modular models per physical stage P1-P6.
"""
    else:
        return """Domain Information:
- Semantics, plant stage tags, and physical units are withheld.
- Continuous multi-channel sensor and actuator telemetry (51 channels).
"""
