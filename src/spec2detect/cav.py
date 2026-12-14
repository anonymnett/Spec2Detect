"""Loader for the Van Wyk CAV sensor-anomaly release.

The release is one Safety Pilot Model Deployment vehicle, not a multi-vehicle
benchmark. Each single-anomaly setting is a length-29800 trace with a separate
ground-truth series for every channel. Value files in one folder sometimes
repeat the same arrays and sometimes store different injections on the same
fault locations. This module keeps those cases distinct.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CHANNELS: tuple[str, ...] = (
    "in_vehicle_longitudinal_speed",
    "gps_speed",
    "in_vehicle_longitudinal_accel",
)
SENSOR_IDS: tuple[str, ...] = ("sensor_1", "sensor_2", "sensor_3")
CSV_COLUMNS: tuple[str, ...] = (
    "InVehicle_Longitudinal_Speed",
    "GPS_Speed",
    "InVehicle_Longitudinal_Accel",
)

# Stated in Description.docx: first 23840 epochs are the paper's train split
# and the last 5960 are its test split. Both sides contain injected faults.
PUBLISHED_TRAIN_END = 23840
TRACE_LENGTH = 29800
NORMAL_LENGTH = 30000

# A labeled-normal sample must match the clean trace inside this tolerance.
# Fault labels may still cover the start of a drift, where the injected
# change is smaller than the tolerance.
CHANGE_TOLERANCE = 1e-3


@dataclass(frozen=True, eq=False)
class CavRealization:
    """One injected trace and the per-channel labels that cover its changes."""

    family: str
    setting: str
    values: np.ndarray
    labels: np.ndarray
    source_values: tuple[str, ...]

    @property
    def name(self) -> str:
        return f"{self.family}/{self.setting}"


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def data_package_dir() -> Path:
    package = (
        project_root()
        / "data"
        / "CAV-Sensor-Anomaly-Detection-Dataset"
        / "Data package"
    )
    if not package.is_dir():
        raise FileNotFoundError(
            f"CAV data package not found at {package}. "
            "Clone https://github.com/next-generation-mobility-systems-lab/"
            "CAV-Sensor-Anomaly-Detection-Dataset into Spec2Detect/data."
        )
    return package


def _read_channel_matrix(path: Path) -> np.ndarray:
    with path.open(newline="") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        raise ValueError(f"empty csv: {path}")
    header = [cell.strip() for cell in rows[0]]
    column_index = []
    for name in CSV_COLUMNS:
        matches = [i for i, cell in enumerate(header) if cell == name]
        if len(matches) != 1:
            raise ValueError(f"{path} header {header} does not contain one {name}")
        column_index.append(matches[0])

    values = []
    for row in rows[1:]:
        if not row or all(cell.strip() == "" for cell in row):
            continue
        values.append([float(row[i]) for i in column_index])
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != 3:
        raise ValueError(f"{path} produced shape {matrix.shape}")
    return matrix


def _read_label_vector(path: Path) -> np.ndarray:
    labels = []
    with path.open() as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            labels.append(float(text.split(",")[0]))
    vector = np.asarray(labels, dtype=np.float64)
    if vector.size == 0 or not np.isin(vector, (0.0, 1.0)).all():
        raise ValueError(f"{path} is not a 0/1 ground-truth vector")
    return vector


def _sensor_column(name: str) -> int | None:
    compact = name.lower().replace("_", "").replace(" ", "")
    for index, token in enumerate(("sensor1", "sensor2", "sensor3")):
        if token in compact:
            return index
    return None


def load_normal() -> np.ndarray:
    """Clean three-channel trace, shape (30000, 3).

    The csv continues with empty rows after epoch 29999. Those rows are dropped.
    """

    values = _read_channel_matrix(data_package_dir() / "Data without anomalies.csv")
    if values.shape != (NORMAL_LENGTH, 3):
        raise ValueError(f"expected normal shape {(NORMAL_LENGTH, 3)}, got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("normal trace contains non-finite values")
    return values


def iter_setting_dirs() -> list[Path]:
    """Directories that hold one single-anomaly magnitude and duration."""

    root = data_package_dir() / "Single Anomaly Types"
    settings = []
    for family_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        if family_dir.name.startswith("."):
            continue
        for setting_dir in sorted(path for path in family_dir.iterdir() if path.is_dir()):
            if setting_dir.name.startswith("."):
                continue
            if any(setting_dir.glob("Ground_truth*.csv")):
                settings.append(setting_dir)
    return settings


def _labels_for_setting(setting_dir: Path) -> np.ndarray:
    columns: dict[int, np.ndarray] = {}
    for path in sorted(setting_dir.glob("Ground_truth*.csv")):
        column = _sensor_column(path.name)
        if column is None:
            raise ValueError(f"cannot tell which sensor {path.name} labels")
        if column in columns:
            raise ValueError(f"duplicate label column in {setting_dir}: {path.name}")
        columns[column] = _read_label_vector(path)
    if tuple(sorted(columns)) != (0, 1, 2):
        raise ValueError(f"{setting_dir} does not have labels for all three sensors")
    labels = np.column_stack([columns[i] for i in range(3)])
    if labels.shape != (TRACE_LENGTH, 3):
        raise ValueError(f"{setting_dir} labels have shape {labels.shape}")
    return labels


def _check_labels_cover_changes(
    values: np.ndarray,
    labels: np.ndarray,
    normal: np.ndarray,
    source: str,
) -> None:
    delta = np.abs(values - normal[: len(values)])
    changed = delta > CHANGE_TOLERANCE
    labeled = labels == 1.0
    if changed.shape != labeled.shape:
        raise ValueError(f"{source} change mask does not match labels")
    extra = int(np.sum(changed & ~labeled))
    if extra:
        raise ValueError(
            f"{source} has {extra} samples that differ from the clean trace "
            f"by more than {CHANGE_TOLERANCE} but are labeled normal"
        )


def load_setting(setting_dir: Path, normal: np.ndarray | None = None) -> list[CavRealization]:
    """Load one single-anomaly setting, collapsing exact duplicate value files."""

    if normal is None:
        normal = load_normal()
    labels = _labels_for_setting(setting_dir)
    family = setting_dir.parent.name.removesuffix(" attack").lower().replace(" ", "_")
    value_paths = sorted(setting_dir.glob("Sensor*.csv"))
    if not value_paths:
        raise ValueError(f"no sensor value files in {setting_dir}")

    realizations: list[CavRealization] = []
    for path in value_paths:
        values = _read_channel_matrix(path)
        if values.shape != labels.shape:
            raise ValueError(f"{path.name} shape {values.shape} != labels {labels.shape}")
        _check_labels_cover_changes(values, labels, normal, path.name)
        duplicate_index = next(
            (
                index
                for index, existing in enumerate(realizations)
                if np.allclose(existing.values, values)
            ),
            None,
        )
        if duplicate_index is None:
            realizations.append(
                CavRealization(
                    family=family,
                    setting=setting_dir.name,
                    values=values,
                    labels=labels,
                    source_values=(path.name,),
                )
            )
        else:
            existing = realizations[duplicate_index]
            realizations[duplicate_index] = CavRealization(
                family=existing.family,
                setting=existing.setting,
                values=existing.values,
                labels=existing.labels,
                source_values=existing.source_values + (path.name,),
            )
    return realizations


def load_single_anomaly_catalog(
    normal: np.ndarray | None = None,
) -> list[CavRealization]:
    """Every deduplicated single-anomaly realization, in filesystem order."""

    if normal is None:
        normal = load_normal()
    catalog = []
    for setting_dir in iter_setting_dirs():
        catalog.extend(load_setting(setting_dir, normal=normal))
    return catalog
