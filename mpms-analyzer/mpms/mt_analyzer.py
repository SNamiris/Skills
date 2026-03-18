"""
M-T Analyzer
Susceptibility, Curie-Weiss fitting, transition detection, and ZFC/FC comparison.
"""

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class CurieWeissFit:
    curie_constant: float
    weiss_temperature: float
    effective_moment: float
    r_squared: float


@dataclass
class TransitionPoint:
    temperature: float
    kind: str
    score: float
    method: str


@dataclass
class ZFCFCComparison:
    bifurcation_temp: float
    max_separation: float


class MTAnalyzer:
    def analyze(self, temp: np.ndarray, field: np.ndarray, moment: np.ndarray) -> Dict:
        temp, field, moment = self._clean3(temp, field, moment)
        if temp.size < 5:
            raise ValueError("At least 5 valid M-T data points required.")

        split = self._split_sweeps(temp, field, moment)
        zfc_fc = None
        a_temp, a_field, a_moment = temp, field, moment

        if split is not None:
            zfc, fc = split["zfc"], split["fc"]
            a_temp, a_field, a_moment = zfc["temperature"], zfc["field"], zfc["moment"]
            zfc_fc = self.compare_zfc_fc(zfc["temperature"], zfc["moment"],
                                         fc["temperature"], fc["moment"])

        chi = self.calculate_susceptibility(a_field, a_moment)
        cw = self.fit_curie_weiss(a_temp, chi)
        transitions = self.detect_transition(a_temp, a_moment, chi)

        lines = []
        if cw:
            lines.append(f"Curie-Weiss: C = {cw.curie_constant:.4g}, "
                         f"theta = {cw.weiss_temperature:.4g} K, "
                         f"mu_eff = {cw.effective_moment:.4g} mu_B")
        else:
            lines.append("Curie-Weiss fit: unavailable")
        if transitions:
            lines.append("Transitions: " + "; ".join(
                f"{t.kind} near {t.temperature:.4g} K ({t.method})" for t in transitions))
        else:
            lines.append("Transitions: none detected")
        if zfc_fc:
            lines.append(f"ZFC/FC: bifurcation = {self._fmt(zfc_fc.bifurcation_temp)} K, "
                         f"max sep = {self._fmt(zfc_fc.max_separation)} emu")

        return {
            "temperature": a_temp, "field": a_field, "moment": a_moment,
            "susceptibility": chi,
            "curie_weiss_fit": cw,
            "curie_weiss_fit_dict": asdict(cw) if cw else None,
            "transitions": transitions,
            "transition_dicts": [asdict(t) for t in transitions],
            "zfc_fc_comparison": zfc_fc,
            "zfc_fc_comparison_dict": asdict(zfc_fc) if zfc_fc else None,
            "split_sweeps": split,
            "summary": "\n".join(lines),
        }

    # ------------------------------------------------------------------
    def calculate_susceptibility(self, field: np.ndarray, moment: np.ndarray) -> np.ndarray:
        field, moment = np.asarray(field, dtype=float), np.asarray(moment, dtype=float)
        chi = np.full(moment.shape, np.nan, dtype=float)
        scale = float(np.nanmedian(np.abs(field[np.isfinite(field)]))) if np.isfinite(field).any() else 1.0
        eps = max(scale * 1e-9, 1e-12)
        valid = np.isfinite(field) & np.isfinite(moment) & (np.abs(field) > eps)
        chi[valid] = moment[valid] / field[valid]
        return chi

    def fit_curie_weiss(
        self, temp: np.ndarray, chi: np.ndarray,
        fit_range: Optional[Tuple[float, float]] = None,
    ) -> Optional[CurieWeissFit]:
        temp, chi = np.asarray(temp, dtype=float), np.asarray(chi, dtype=float)
        ok = np.isfinite(temp) & np.isfinite(chi) & (chi != 0)
        temp, chi = temp[ok], chi[ok]
        if temp.size < 3:
            return None

        lo = float(np.quantile(temp, 0.7)) if fit_range is None else fit_range[0]
        hi = float(np.max(temp)) if fit_range is None else fit_range[1]
        mask = (temp >= lo) & (temp <= hi)
        if mask.sum() < 3:
            return None

        x, y = temp[mask], 1.0 / chi[mask]
        slope, intercept = np.polyfit(x, y, 1)
        if abs(slope) < 1e-20:
            return None

        C = 1.0 / slope
        theta = -intercept / slope
        # NOTE: mu_eff = sqrt(8C) is valid only when chi is in molar units (emu·K/(mol·Oe)).
        # If chi is per-sample, user must divide C by n_mol first.
        mu_eff = np.sqrt(8.0 * abs(C)) if C > 0 else float("nan")
        r2 = self._r2(y, slope * x + intercept)
        return CurieWeissFit(float(C), float(theta), float(mu_eff), float(r2))

    def detect_transition(
        self, temp: np.ndarray, moment: np.ndarray,
        chi: Optional[np.ndarray] = None,
    ) -> List[TransitionPoint]:
        temp, moment = np.asarray(temp, dtype=float), np.asarray(moment, dtype=float)
        ok = np.isfinite(temp) & np.isfinite(moment)
        temp, moment = temp[ok], moment[ok]
        if temp.size < 5:
            return []

        order = np.argsort(temp)
        temp, moment = temp[order], moment[order]
        transitions: List[TransitionPoint] = []
        tol = max(float(np.ptp(temp)) * 0.02, 2.0)

        sm = self._smooth(moment)
        dmdt = np.gradient(sm, temp)
        trans_cand = self._significant_peak(temp, dmdt, "magnetic transition", "dM/dT")
        if trans_cand:
            self._add_transition(transitions, trans_cand, tol)

        if chi is not None:
            chi_arr = np.asarray(chi, dtype=float)[ok][order]
            v = np.isfinite(chi_arr)
            if v.sum() >= 5:
                tv, cv = temp[v], chi_arr[v]
                chi_t = self._smooth(cv * tv)
                dct = np.gradient(chi_t, tv)
                afm_cand = self._significant_peak(tv, dct, "possible AFM transition", "d(chi*T)/dT")
                if afm_cand:
                    self._add_transition(transitions, afm_cand, tol)

        transitions.sort(key=lambda t: t.temperature)
        return transitions

    def compare_zfc_fc(
        self,
        zfc_temp: np.ndarray, zfc_moment: np.ndarray,
        fc_temp: np.ndarray, fc_moment: np.ndarray,
    ) -> ZFCFCComparison:
        zt, zm = self._prep_curve(zfc_temp, zfc_moment)
        ft, fm = self._prep_curve(fc_temp, fc_moment)
        if zt.size < 2 or ft.size < 2:
            return ZFCFCComparison(float("nan"), float("nan"))

        lo = max(float(np.min(zt)), float(np.min(ft)))
        hi = min(float(np.max(zt)), float(np.max(ft)))
        if hi <= lo:
            return ZFCFCComparison(float("nan"), float("nan"))

        grid = np.linspace(lo, hi, max(100, min(500, max(zt.size, ft.size))))
        sep = np.abs(np.interp(grid, ft, fm) - np.interp(grid, zt, zm))
        max_sep = float(np.max(sep))
        if max_sep <= 0:
            return ZFCFCComparison(float("nan"), max_sep)

        indices = np.where(sep >= 0.05 * max_sep)[0]
        bif = float(grid[indices[0]]) if len(indices) else float("nan")
        return ZFCFCComparison(bif, max_sep)

    # ------------------------------------------------------------------
    def _split_sweeps(self, temp, field, moment):
        if temp.size < 10:
            return None
        sm = self._smooth(temp)
        d = np.diff(sm)
        if d.size < 2:
            return None
        tol = max(float(np.ptp(sm)), 1.0) * 1e-4
        sgn = np.sign(d)
        sgn[np.abs(d) <= tol] = 0.0
        sgn = self._fill_zero(sgn)
        changes = np.where(sgn[:-1] * sgn[1:] < 0)[0]
        si = None
        if len(changes) > 0:
            for c in changes:
                cand = int(c + 1)
                if cand >= 5 and (temp.size - cand) >= 5:
                    si = cand
                    break
        # Also detect dual warming sweeps (no direction change but large temp drop)
        if si is None:
            diffs = np.diff(temp)
            t_range = float(np.ptp(temp))
            if t_range > 0:
                jumps = np.where(np.abs(diffs) > 0.3 * t_range)[0]
                for j in jumps:
                    cand = int(j + 1)
                    if cand >= 5 and (temp.size - cand) >= 5:
                        si = cand
                        break
        if si is None:
            return None
        return {
            "split_index": si,
            "zfc": {"temperature": temp[:si], "field": field[:si], "moment": moment[:si]},
            "fc": {"temperature": temp[si:], "field": field[si:], "moment": moment[si:]},
        }

    def _prep_curve(self, t, v):
        t, v = np.asarray(t, dtype=float), np.asarray(v, dtype=float)
        ok = np.isfinite(t) & np.isfinite(v)
        t, v = t[ok], v[ok]
        if t.size == 0:
            return t, v
        order = np.argsort(t)
        t, v = t[order], v[order]
        ut, ui = np.unique(t, return_index=True)
        return ut, v[ui]

    def _significant_peak(self, temp, deriv, kind, method, snr_threshold=3.0):
        fin = np.isfinite(deriv)
        if fin.sum() < 5:
            return None
        abs_d = np.abs(deriv[fin])
        peak_val = float(np.max(abs_d))
        median_val = float(np.median(abs_d))
        mad = float(np.median(np.abs(abs_d - median_val)))
        noise = max(mad * 1.4826, 1e-30)
        snr = (peak_val - median_val) / noise
        if snr < snr_threshold:
            return None
        idx = int(np.nanargmax(np.abs(deriv)))
        score = min(snr / 10.0, 1.0)
        return TransitionPoint(float(temp[idx]), kind, float(score), method)

    def _add_transition(self, lst, cand, tol):
        for i, e in enumerate(lst):
            if abs(e.temperature - cand.temperature) <= tol:
                if cand.score > e.score:
                    lst[i] = cand
                return
        lst.append(cand)

    def _smooth(self, values):
        values = np.asarray(values, dtype=float)
        if values.size < 5:
            return values.copy()
        w = min(11, values.size if values.size % 2 == 1 else values.size - 1)
        if w < 3:
            return values.copy()
        try:
            from scipy.signal import savgol_filter
            return savgol_filter(values, window_length=w, polyorder=min(3, w - 1), mode="interp")
        except ImportError:
            k = np.ones(min(5, values.size), dtype=float)
            k /= k.sum()
            return np.convolve(values, k, mode="same")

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

    def _clean3(self, a, b, c):
        a, b, c = np.asarray(a, dtype=float), np.asarray(b, dtype=float), np.asarray(c, dtype=float)
        ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
        return a[ok], b[ok], c[ok]

    def _r2(self, obs, pred):
        ss_res = np.sum((obs - pred) ** 2)
        ss_tot = np.sum((obs - np.mean(obs)) ** 2)
        return 1.0 if ss_tot == 0 else float(1.0 - ss_res / ss_tot)

    def _fmt(self, v):
        return "nan" if not np.isfinite(v) else f"{v:.4g}"
