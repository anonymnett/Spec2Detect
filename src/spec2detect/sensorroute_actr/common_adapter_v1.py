"""Dataset adapters for one structural construction engine.

SWaT and SMD keep their frozen stage libraries and assignment names.
HAI uses process groups and the fitted linear and MLP families. Those
families are not renamed to the SWaT assignment labels. Coefficient caps
stay coefficient counts. Payload is coefficient bytes plus lag-state bytes.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from spec2detect.group_ar import GroupAR
from spec2detect.group_mlp import GroupMLP
from spec2detect.hai import (
    DATA_ROOT,
    DEVELOPMENT_FILES,
    LAG,
    PROCESS_NAMES,
    SYSTEM_LABEL,
    TRAIN_FILES,
    assert_permitted,
    target_indices,
)
from spec2detect.hai_detection import DTYPE_BYTES, FAMILY_DTYPE
from spec2detect.sensorroute_actr import protocol_v2 as P
from spec2detect.sensorroute_actr import stl_monitor as M
from spec2detect.sensorroute_actr import structural_edit_proposer_v1 as V1
from spec2detect.sensorroute_actr import temporal_layer_exp2 as T

ROOT = Path(os.environ.get("SPEC2DETECT_ROOT", Path(__file__).resolve().parents[3]))
HAI_FAMILIES = ("linear", "mlp")
HAI_GROUPS = PROCESS_NAMES
HAI_DEPTH = LAG


def legal_menu(clauses, assignment: str, available, families: tuple[str, str], unavailable: tuple[str, ...]):
    """Same edit grammar as the frozen menu, with the dataset's own families and masks."""
    menu = []
    stages = [stage for stage in available if stage not in unavailable]
    for idx, clause in enumerate(clauses):
        target = f"clause_{idx}"
        if V1._depth(clause) < M.MAX_DEPTH:
            for edit in ("wrap_hist", "wrap_once"):
                menu.append(V1.Edit(edit, target, assignment, window_set=V1.WINDOW_SET))
        if clause.get("op") == "or":
            present = [arg.get("name") for arg in clause.get("args", []) if arg.get("op") == "stage"]
            for stage in stages:
                if stage not in present and len(clause["args"]) < M.MAX_ARGS:
                    menu.append(V1.Edit("add_branch", target, assignment, stage=stage))
            if len(clause.get("args", [])) > 2:
                for stage in present:
                    menu.append(V1.Edit("drop_branch", target, assignment, stage=stage))
        if clause.get("op") == "stage":
            for repl in stages:
                if repl != clause["name"]:
                    menu.append(V1.Edit("replace_stage", target, assignment, stage=clause["name"], replacement=repl))
        if clause.get("op") == "or":
            present = [arg.get("name") for arg in clause.get("args", []) if arg.get("op") == "stage"]
            for arg in clause.get("args", []):
                if arg.get("op") != "stage":
                    continue
                for repl in stages:
                    if repl != arg["name"] and repl not in present:
                        menu.append(V1.Edit("replace_stage", target, assignment, stage=arg["name"], replacement=repl))
    other = families[1] if assignment == families[0] else families[0]
    menu.append(V1.Edit("set_assignment", "clause_0", other))
    uniq = {edit.key(): edit for edit in menu}
    return [uniq[key] for key in sorted(uniq)]


def install_menu(families: tuple[str, str], unavailable: tuple[str, ...]) -> None:
    def wrapped(clauses, assignment, available):
        return legal_menu(clauses, assignment, available, families, unavailable)

    V1.legal_menu = wrapped


def component_payload(coefficient_bytes: int, n_inputs: int, family: str) -> dict:
    state_bytes = int(HAI_DEPTH * n_inputs * DTYPE_BYTES[FAMILY_DTYPE[family]])
    return {
        "coefficient_bytes": int(coefficient_bytes),
        "state_bytes": state_bytes,
        "payload_bytes": int(coefficient_bytes) + state_bytes,
        "coefficient_count_is_not_payload": True,
    }


class HaiPack:
    def __init__(self):
        self.opened: list[str] = []
        manifest = json.loads((ROOT / "results/hai_pilot/manifest.json").read_text())
        intervals = json.loads((ROOT / "results/hai_pilot/intervals.json").read_text())
        fits = json.loads((ROOT / "results/hai_detection_v1/model_fits.json").read_text())
        self.channels = list(manifest["channels"])
        self.groups = {name: tuple(manifest["groups"][name]) for name in HAI_GROUPS}
        self.fits = {row["candidate_id"]: row for row in fits["models"]}
        self.intervals = intervals
        self.models = {}
        self.position = {name: index for index, name in enumerate(self.channels)}
        self._load_models()
        raw_cal, self.y_cal = self._role_scores("normal_calibration", TRAIN_FILES, labels=False)
        raw_sel, self.y_sel = self._role_scores("development_selection", DEVELOPMENT_FILES, labels=True)
        self.q99 = {}
        self.z_cal = {}
        self.z_sel = {}
        for family in HAI_FAMILIES:
            scale = np.quantile(raw_cal[family], 0.99, axis=0)
            if np.any(scale <= 0):
                raise RuntimeError(f"{family} calibration q99 is not positive")
            self.q99[family] = scale
            self.z_cal[family] = raw_cal[family] / scale
            self.z_sel[family] = raw_sel[family] / scale

    def _open(self, name: str, columns: list[str]) -> pd.DataFrame:
        assert_permitted(name)
        if name in ("test4.csv", "test5.csv"):
            raise PermissionError(f"{name} stays sealed")
        self.opened.append(name)
        return pd.read_csv(DATA_ROOT / name, usecols=columns)

    def _load_models(self) -> None:
        for family in HAI_FAMILIES:
            for group in HAI_GROUPS:
                candidate = f"{family}:{group}"
                row = self.fits[candidate]
                if row["status"] != "fitted":
                    raise RuntimeError(f"{candidate} is not a fitted model")
                path = ROOT / row["artifact"]
                if family == "linear":
                    blob = np.load(path)
                    model = GroupAR(
                        tuple(self.position[name] for name in blob["inputs"].tolist()),
                        LAG,
                        0.001,
                        outputs=tuple(self.position[name] for name in blob["outputs"].tolist()),
                    )
                    model.beta_ = np.asarray(blob["beta"], dtype=np.float64)
                    self.models[candidate] = (model, np.asarray(blob["mean"]), np.asarray(blob["scale"]))
                else:
                    from spec2detect.group_mlp import _ResidualNet

                    blob = torch.load(path, map_location="cpu", weights_only=False)
                    inputs = list(blob["inputs"])
                    outputs = list(blob["outputs"])
                    model = GroupMLP(
                        tuple(self.position[name] for name in inputs),
                        lag=LAG,
                        hidden=int(blob["hidden"]),
                        outputs=tuple(self.position[name] for name in outputs),
                    )
                    net = _ResidualNet(LAG * len(inputs), int(blob["hidden"]), len(outputs))
                    net.load_state_dict(blob["state_dict"])
                    net.eval()
                    model.net_ = net
                    blob = {"mean": blob["mean"], "scale": blob["scale"]}
                    self.models[candidate] = (model, np.asarray(blob["mean"]), np.asarray(blob["scale"]))
                if int(model.parameter_count) != int(row["active_coefficients"]):
                    raise RuntimeError(f"{candidate} coefficient count changed")
                if int(model.parameter_bytes) != int(row["coefficient_bytes"]):
                    raise RuntimeError(f"{candidate} coefficient bytes changed")

    def _series(self, name: str) -> np.ndarray:
        frame = self._open(name, self.channels)
        values = frame[self.channels].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise RuntimeError(f"{name} contains a non-finite channel value")
        return values

    def _labels(self, name: str) -> np.ndarray:
        frame = self._open(name, [SYSTEM_LABEL])
        return (pd.to_numeric(frame[SYSTEM_LABEL], errors="coerce").fillna(0).to_numpy() > 0).astype(np.int64)

    def _role_scores(self, role: str, files: tuple[str, ...], labels: bool):
        scores = {family: [] for family in HAI_FAMILIES}
        ys = []
        for name in files:
            series = self._series(name)
            roles = self.intervals["files"][name]
            targets = target_indices(roles[role], LAG, roles.get("timestamp_breaks_after") or [])
            if labels:
                ys.append(self._labels(name)[targets])
            for family in HAI_FAMILIES:
                columns = []
                for group in HAI_GROUPS:
                    model, mean, scale = self.models[f"{family}:{group}"]
                    scaled = (series - mean) / scale
                    residual = model.score(scaled, targets)
                    columns.append(residual.max(axis=1))
                scores[family].append(np.column_stack(columns))
        y = np.concatenate(ys) if ys else np.zeros(sum(len(part) for part in scores["linear"]), dtype=np.int64)
        packed = {family: np.concatenate(scores[family], axis=0) for family in HAI_FAMILIES}
        return packed, y

    def payload(self, family: str, group: str) -> dict:
        row = self.fits[f"{family}:{group}"]
        return component_payload(int(row["coefficient_bytes"]), len(self.groups[group]), family)

    def primary(self) -> dict:
        comps = {("linear", group): self.payload("linear", group)["payload_bytes"] for group in HAI_GROUPS}
        return {"components": comps, "payload": int(sum(comps.values()))}

    def cap(self) -> int:
        primary = self.primary()["payload"]
        spare = max(self.payload(family, group)["payload_bytes"] for family in HAI_FAMILIES for group in HAI_GROUPS)
        return int(primary + spare)

    def union_bytes(self, assignment: str, groups: list[str]) -> int:
        comps = dict(self.primary()["components"])
        for group in groups:
            comps[(assignment, group)] = self.payload(assignment, group)["payload_bytes"]
        return int(sum(comps.values()))


class HaiTool:
    def __init__(self, pack: HaiPack):
        self.pack = pack
        self.available = HAI_GROUPS
        self.families = HAI_FAMILIES
        self.calls = []
        self.searches = {}
        self.kept = {}
        self.last_threshold = 0.0
        self.last_thresholds = []
        primary = self._primary_metrics()
        self.primary = pack.primary()
        self.cap = pack.cap()
        self.tau = float(primary["loss"]) + 0.15
        self.fa_ref = float(primary["fa_per_h"]) if primary["fa_per_h"] > 0 else 1.0
        self.primary_metrics = primary

    def _search(self, family: str):
        if family not in HAI_FAMILIES:
            raise RuntimeError(f"{family} is not a registered HAI family")
        if family not in self.searches:
            ev = T.Evaluator(
                {"cal": self.pack.z_cal[family], "sel": self.pack.z_sel[family]},
                {"cal": np.zeros(len(self.pack.z_cal[family]), np.int64), "sel": self.pack.y_sel},
                stages=list(HAI_GROUPS),
                beta=P.BETA,
                strict=True,
                stage_depth={group: HAI_DEPTH for group in HAI_GROUPS},
            )
            self.searches[family] = ev
        return self.searches[family]

    def _loss(self, metrics: dict) -> float:
        return (1.0 - float(metrics["recall"])) + 0.1 * float(metrics["fa_per_h"]) / self.fa_ref

    def _primary_metrics(self) -> dict:
        # Primary system score is the maximum of the four linear process scores.
        cal = self.pack.z_cal["linear"].max(axis=1)
        sel = self.pack.z_sel["linear"].max(axis=1)
        ordered = np.sort(cal)
        threshold = float(ordered[min(len(ordered) - 1, int(np.ceil((1.0 - P.BETA) * len(ordered))) - 1)])
        alarm = sel > threshold
        normal = self.pack.y_sel == 0
        hours = float(normal.sum() / 3600.0)
        events = T.event_table(self.pack.y_sel)
        metrics = T.light_metrics(alarm, np.concatenate([[0], np.cumsum(self.pack.y_sel)]), events, normal, hours)
        loss = (1.0 - float(metrics["recall"])) + 0.1 * float(metrics["fa_per_h"]) / (float(metrics["fa_per_h"]) or 1.0)
        return {
            "threshold": threshold,
            "recall": float(metrics["recall"]),
            "far": float(metrics["far"]),
            "fa_per_h": float(metrics["fa_per_h"]),
            "loss": float(loss),
            "events": len(events),
        }

    def __call__(self, clauses, assignment: str, window):
        for clause in clauses:
            M.validate(clause, HAI_GROUPS, T.WINDOWS, True)
        stamp = (M.policy_key(clauses), assignment, window)
        if stamp in self.calls:
            raise RuntimeError(f"duplicate calibration {stamp}")
        self.calls.append(stamp)
        ev = self._search(assignment)
        metrics = ev.light(clauses, "sel")
        thr, _ = ev.calibrate(clauses)
        self.last_thresholds = [float(value) for value in thr]
        self.last_threshold = float(thr[0])
        used = sorted(set().union(*[T.stages_in(clause) for clause in clauses]))
        union = self.pack.union_bytes(assignment, used)
        loss = self._loss(metrics)
        qualified = float(metrics["far"]) <= 0.05 + 1e-12 and loss <= self.tau + 1e-12 and union <= self.cap
        warmup = int(P.policy_need(clauses, {group: HAI_DEPTH for group in used}))
        outcome = V1.Outcome(
            text=M.policy_text(clauses),
            key=M.policy_key(clauses),
            clauses=clauses,
            assignment=assignment,
            window=window,
            threshold=float(thr[0]),
            recall=float(metrics["recall"]),
            far=float(metrics["far"]),
            fa_per_h=float(metrics["fa_per_h"]),
            median_delay=float(metrics["median_delay"]),
            detected=int(metrics["detected"]),
            qualified=bool(qualified),
            union=union,
            warmup=warmup,
            cap=self.cap,
            excess_components=[],
            history_note=f"valid history requires {warmup} samples; shared primary components are not credited",
            events_gained=[],
            events_lost=[],
            false_alarm_episode_delta=0,
            threshold_previous=None,
            complexity=T.complexity(clauses),
        )
        self.kept[(outcome.text, outcome.assignment)] = (outcome, loss, list(clauses))
        return outcome
