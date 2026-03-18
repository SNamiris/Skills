"""
M-H Analyzer
Hysteresis loop metrics: Hc, Mr, Ms, susceptibility, and magnetic classification.
"""

from dataclasses import asdict, dataclass
from typing import Dict, List

import numpy as np


@dataclass
class MHBranch:
    field: np.ndarray
    moment: np.ndarray
    label: str


@dataclass
class BackgroundFit:
    slope: float
    intercept: float
    r_squared: float


@dataclass
class MHMetrics:
    Hc: float
    Mr: float
    Ms: float
    chi: float
    classification: str
    Hc_forward: float = np.nan
    Hc_reverse: float = np.nan
    Mr_forward: float = np.nan
    Mr_reverse: float = np.nan
    loop_area: float = np.nan
    background_slope: float = np.nan
    background_intercept: float = np.nan
    background_r_squared: float = np.nan


class MHAnalyzer:
    def analyze(self, field: np.ndarray, moment: np.ndarray) -> Dict:
        field, moment = self._clean(field, moment)
        if field.size < 4:
            raise ValueError("At least 4 valid M-H data points required.")

        bg = self.fit_high_field_background(field, moment)
        corrected = self.remove_linear_background(moment, field, bg.slope)
        branches = self.split_branches(field, corrected)
        hc = self.find_coercivity(branches)
        mr = self.find_remanence(branches)
        ms = self.estimate_saturation(field, corrected)
        chi = self.calculate_low_field_susceptibility(field, corrected)
        area = self._loop_area(branches)
        cls_ = self.classify(chi, hc.get("mean", np.nan), mr.get("mean", np.nan), ms)

        metrics = MHMetrics(
            Hc=float(hc.get("mean", np.nan)), Mr=float(mr.get("mean", np.nan)),
            Ms=float(ms), chi=float(chi), classification=cls_,
            Hc_forward=float(hc.get("forward", np.nan)), Hc_reverse=float(hc.get("reverse", np.nan)),
            Mr_forward=float(mr.get("forward", np.nan)), Mr_reverse=float(mr.get("reverse", np.nan)),
            loop_area=float(area),
            background_slope=float(bg.slope), background_intercept=float(bg.intercept),
            background_r_squared=float(bg.r_squared),
        )

        summary = (
            f"Classification: {metrics.classification} | "
            f"Hc = {self._fmt(metrics.Hc)} Oe | "
            f"Mr = {self._fmt(metrics.Mr)} emu | "
            f"Ms = {self._fmt(metrics.Ms)} emu | "
            f"chi = {self._fmt(metrics.chi)} emu/Oe"
        )

        return {
            "branches": branches,
            "background_fit": bg,
            "background_fit_dict": asdict(bg),
            "corrected_moment": corrected,
            "metrics": metrics,
            "metrics_dict": asdict(metrics),
            "summary": summary,
        }

    # ------------------------------------------------------------------
    def split_branches(self, field: np.ndarray, moment: np.ndarray) -> List[MHBranch]:
        field, moment = self._clean(field, moment)
        if field.size < 2:
            return [MHBranch(field, moment, "forward")]
        tps = self._all_turning_indices(field)
        if not tps:
            return [MHBranch(field, moment, "forward")]
        labels = ["forward", "reverse", "return"]
        cuts = [0] + tps + [field.size]
        branches = []
        for i in range(len(cuts) - 1):
            s, e = cuts[i], cuts[i + 1] + (1 if i < len(cuts) - 2 else 0)
            e = min(e, field.size)
            if e - s < 2:
                continue
            lbl = labels[i] if i < len(labels) else f"branch_{i}"
            branches.append(MHBranch(field[s:e], moment[s:e], lbl))
        return branches if branches else [MHBranch(field, moment, "forward")]

    def fit_high_field_background(self, field: np.ndarray, moment: np.ndarray) -> BackgroundFit:
        field, moment = self._clean(field, moment)
        if field.size < 2:
            return BackgroundFit(np.nan, np.nan, np.nan)
        threshold = np.quantile(np.abs(field), 0.8)
        mask = np.abs(field) >= threshold
        if mask.sum() < 2:
            mask = np.ones_like(field, dtype=bool)
        slope, intercept = np.polyfit(field[mask], moment[mask], 1)
        pred = slope * field[mask] + intercept
        return BackgroundFit(float(slope), float(intercept), float(self._r2(moment[mask], pred)))

    def remove_linear_background(self, moment: np.ndarray, field: np.ndarray, slope: float) -> np.ndarray:
        return np.asarray(moment, dtype=float) - slope * np.asarray(field, dtype=float)

    def find_coercivity(self, branches: List[MHBranch]) -> Dict[str, float]:
        result: Dict[str, float] = {}
        vals = []
        for b in branches:
            hc = self._interp_x_at_y0(b.field, b.moment)
            result[b.label] = hc
            if np.isfinite(hc):
                vals.append(abs(hc))
        result["mean"] = float(np.mean(vals)) if vals else float("nan")
        return result

    def find_remanence(self, branches: List[MHBranch]) -> Dict[str, float]:
        result: Dict[str, float] = {}
        vals = []
        for b in branches:
            mr = self._interp_y_at_x0(b.field, b.moment)
            result[b.label] = mr
            if np.isfinite(mr):
                vals.append(abs(mr))
        result["mean"] = float(np.mean(vals)) if vals else float("nan")
        return result

    def estimate_saturation(self, field: np.ndarray, corrected: np.ndarray) -> float:
        field, corrected = self._clean(field, corrected)
        if field.size == 0:
            return float("nan")
        threshold = np.quantile(np.abs(field), 0.8)
        mask = np.abs(field) >= threshold
        hf, hm = field[mask], corrected[mask]
        pos, neg = hm[hf >= 0], hm[hf < 0]
        if pos.size and neg.size:
            return float(0.5 * (abs(np.mean(pos)) + abs(np.mean(neg))))
        return float(np.mean(np.abs(hm))) if hm.size else float("nan")

    def calculate_low_field_susceptibility(self, field: np.ndarray, moment: np.ndarray) -> float:
        field, moment = self._clean(field, moment)
        if field.size < 2:
            return float("nan")
        mask = np.abs(field) < 500
        if mask.sum() < 3:
            mask = np.abs(field) <= np.quantile(np.abs(field), 0.2)
        if mask.sum() < 2:
            return float("nan")
        slope, _ = np.polyfit(field[mask], moment[mask], 1)
        return float(slope)

    def classify(self, chi: float, Hc: float, Mr: float, Ms: float) -> str:
        has_hysteresis = (np.isfinite(Hc) and Hc > 10) or \
                         (np.isfinite(Mr) and np.isfinite(Ms) and abs(Mr) > 0.02 * max(abs(Ms), 1e-12))
        if np.isfinite(Hc) and Hc > 10:
            return "ferromagnetic"
        if not has_hysteresis and np.isfinite(chi):
            return "diamagnetic" if chi < 0 else "paramagnetic"
        return "unclassified"

    # ------------------------------------------------------------------
    def _all_turning_indices(self, field: np.ndarray) -> List[int]:
        d = np.diff(field)
        if d.size == 0:
            return []
        tol = max(float(np.nanmax(np.abs(field))), 1.0) * 1e-6
        sgn = np.sign(d)
        sgn[np.abs(d) <= tol] = 0.0
        sgn = self._fill_zero(sgn)
        changes = np.where(sgn[:-1] * sgn[1:] < 0)[0]
        if len(changes):
            return sorted(set(int(c + 1) for c in changes))
        return [int(np.nanargmax(np.abs(field)))]

    def _interp_x_at_y0(self, x: np.ndarray, y: np.ndarray) -> float:
        cands = []
        for i in range(len(x) - 1):
            if not np.isfinite([x[i], x[i+1], y[i], y[i+1]]).all():
                continue
            if y[i] == 0:
                cands.append(float(x[i]))
            if y[i] * y[i+1] < 0:
                frac = -y[i] / (y[i+1] - y[i])
                cands.append(float(x[i] + frac * (x[i+1] - x[i])))
        return float(min(cands, key=abs)) if cands else float("nan")

    def _interp_y_at_x0(self, x: np.ndarray, y: np.ndarray) -> float:
        cands = []
        for i in range(len(x) - 1):
            if not np.isfinite([x[i], x[i+1], y[i], y[i+1]]).all():
                continue
            if x[i] == 0:
                cands.append(float(y[i]))
            if x[i] * x[i+1] < 0:
                frac = -x[i] / (x[i+1] - x[i])
                cands.append(float(y[i] + frac * (y[i+1] - y[i])))
        return float(min(cands, key=abs)) if cands else float("nan")

    def _loop_area(self, branches: List[MHBranch]) -> float:
        if len(branches) < 2 or branches[0].field.size < 2 or branches[1].field.size < 2:
            return float("nan")
        f1, m1 = self._monotonic(branches[0].field, branches[0].moment)
        f2, m2 = self._monotonic(branches[1].field, branches[1].moment)
        lo = max(float(np.min(f1)), float(np.min(f2)))
        hi = min(float(np.max(f1)), float(np.max(f2)))
        if hi <= lo:
            return float("nan")
        grid = np.linspace(lo, hi, 400)
        return float(np.trapz(np.abs(np.interp(grid, f1, m1) - np.interp(grid, f2, m2)), grid))

    def _monotonic(self, f, m):
        order = np.argsort(f)
        f, m = np.asarray(f, dtype=float)[order], np.asarray(m, dtype=float)[order]
        uf, ui = np.unique(f, return_index=True)
        return uf, m[ui]

    def _clean(self, a, b):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        fin = np.isfinite(a) & np.isfinite(b)
        return a[fin], b[fin]

    def _fill_zero(self, s):
        s = np.asarray(s, dtype=float).copy()
        nz = np.flatnonzero(s)
        if nz.size == 0:
            return s
        s[:nz[0]] = s[nz[0]]
        for i in range(nz[0] + 1, s.size):
            if s[i] == 0:
                s[i] = s[i - 1]
        return s

    def _r2(self, obs, pred):
        ss_res = np.sum((obs - pred) ** 2)
        ss_tot = np.sum((obs - np.mean(obs)) ** 2)
        return 1.0 if ss_tot == 0 else float(1.0 - ss_res / ss_tot)

    def _fmt(self, v):
        return "nan" if not np.isfinite(v) else f"{v:.4g}"
