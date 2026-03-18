"""
MPMS Visualizer
Publication-ready plots for M-H loops, M-T curves, 1/chi-T, and ZFC/FC.
"""

from typing import Dict, List, Optional

import numpy as np


class MPMSVisualizer:
    def __init__(self, style: str = "default"):
        self.style = style
        self._setup_matplotlib()

    def _setup_matplotlib(self):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            self.plt = plt
            plt.rcParams.update({
                "figure.figsize": (9, 6), "figure.dpi": 100,
                "axes.labelsize": 12, "axes.titlesize": 14,
                "xtick.labelsize": 10, "ytick.labelsize": 10,
                "legend.fontsize": 10, "lines.linewidth": 1.6,
            })
            self.available = True
        except ImportError:
            self.available = False

    # ------------------------------------------------------------------
    def plot_mh(
        self, field: np.ndarray, moment: np.ndarray,
        corrected_moment: Optional[np.ndarray] = None,
        branches: Optional[List] = None, metrics=None,
        title: str = "M-H Loop", save_path: Optional[str] = None,
    ) -> Optional[str]:
        if not self.available:
            return self._text_plot(field, moment, title, "Field (Oe)")

        fig, ax = self.plt.subplots(figsize=(8, 6))
        ax.plot(field, moment, color="0.65", label="Raw")

        if corrected_moment is not None:
            ax.plot(field, corrected_moment, color="#0b66c3", label="BG-corrected")

        if branches:
            colors = ["#c23b22", "#008080"]
            for b, c in zip(branches, colors):
                ax.plot(b.field, b.moment, color=c, alpha=0.9, label=b.label.title())

        ann = self._mh_annotation(metrics)
        if ann:
            ax.text(0.02, 0.98, ann, transform=ax.transAxes, va="top", ha="left",
                    fontsize=9, bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85})

        ax.axhline(0, color="black", lw=0.8, alpha=0.5)
        ax.axvline(0, color="black", lw=0.8, alpha=0.5)
        ax.set_xlabel("Magnetic Field (Oe)")
        ax.set_ylabel("Moment (emu)")
        ax.set_title(title)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend()
        self.plt.tight_layout()

        path = save_path or "mh_loop.png"
        self.plt.savefig(path, dpi=150, bbox_inches="tight")
        self.plt.close(fig)
        return path

    # ------------------------------------------------------------------
    def plot_mt(
        self, temperature: np.ndarray, moment: np.ndarray,
        chi: Optional[np.ndarray] = None,
        transitions: Optional[List] = None,
        title: str = "M-T Curve", save_path: Optional[str] = None,
    ) -> Optional[str]:
        if not self.available:
            return self._text_plot(temperature, moment, title, "Temperature (K)")

        if chi is not None:
            fig, (ax1, ax2) = self.plt.subplots(2, 1, figsize=(8, 8), sharex=True,
                                                 gridspec_kw={"height_ratios": [2, 1]})
        else:
            fig, ax1 = self.plt.subplots(figsize=(8, 6))
            ax2 = None

        ax1.plot(temperature, moment, color="#c23b22", label="Moment")
        ax1.set_ylabel("Moment (emu)")
        ax1.set_title(title)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)

        if transitions and moment.size > 0 and np.isfinite(moment).any():
            y_top = float(np.nanmax(moment[np.isfinite(moment)]))
            for t in transitions:
                ax1.axvline(t.temperature, color="#555", ls="--", alpha=0.7)
                ax1.text(t.temperature, y_top,
                         f"{t.temperature:.3g} K", rotation=90, va="top")

        if ax2 is not None:
            ax2.plot(temperature, chi, color="#0b66c3", label="chi")
            ax2.set_xlabel("Temperature (K)")
            ax2.set_ylabel("chi (emu/Oe)")
            ax2.spines["top"].set_visible(False)
            ax2.spines["right"].set_visible(False)
        else:
            ax1.set_xlabel("Temperature (K)")

        self.plt.tight_layout()
        path = save_path or "mt_curve.png"
        self.plt.savefig(path, dpi=150, bbox_inches="tight")
        self.plt.close(fig)
        return path

    # ------------------------------------------------------------------
    def plot_zfc_fc(
        self, zfc_temp: np.ndarray, zfc_moment: np.ndarray,
        fc_temp: np.ndarray, fc_moment: np.ndarray,
        comparison=None, title: str = "ZFC/FC Comparison",
        save_path: Optional[str] = None,
    ) -> Optional[str]:
        if not self.available:
            return self._text_plot(zfc_temp, zfc_moment, title, "Temperature (K)")

        fig, ax = self.plt.subplots(figsize=(8, 6))
        ax.plot(zfc_temp, zfc_moment, color="#0b66c3", label="ZFC")
        ax.plot(fc_temp, fc_moment, color="#c23b22", label="FC")

        if comparison is not None and np.isfinite(getattr(comparison, "bifurcation_temp", np.nan)):
            all_m = np.concatenate([zfc_moment, fc_moment])
            y_top = float(np.nanmax(all_m[np.isfinite(all_m)])) if np.isfinite(all_m).any() else 0
            ax.axvline(comparison.bifurcation_temp, color="#555", ls="--", alpha=0.7)
            ax.text(comparison.bifurcation_temp, y_top,
                    f"T_irr: {comparison.bifurcation_temp:.3g} K", rotation=90, va="top")

        ax.set_xlabel("Temperature (K)")
        ax.set_ylabel("Moment (emu)")
        ax.set_title(title)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend()
        self.plt.tight_layout()

        path = save_path or "zfc_fc.png"
        self.plt.savefig(path, dpi=150, bbox_inches="tight")
        self.plt.close(fig)
        return path

    # ------------------------------------------------------------------
    def plot_inverse_susceptibility(
        self, temp: np.ndarray, chi_inv: np.ndarray,
        fit: Optional[Dict] = None, save_path: Optional[str] = None,
        title: str = "Curie-Weiss Analysis",
    ) -> Optional[str]:
        if not self.available:
            return self._text_plot(temp, chi_inv, title, "Temperature (K)")

        temp, chi_inv = np.asarray(temp, dtype=float), np.asarray(chi_inv, dtype=float)
        if temp.size == 0 or not np.isfinite(temp).any():
            return self._text_plot(temp, chi_inv, title, "Temperature (K)")

        fig, ax = self.plt.subplots(figsize=(8, 6))
        fin = np.isfinite(temp) & np.isfinite(chi_inv)
        ax.scatter(temp[fin], chi_inv[fin], c="black", s=10, label="1/chi Data")

        if fit:
            theta = fit.get("weiss_temperature", fit.get("theta", 0))
            C = fit.get("curie_constant", fit.get("C", 1))
            t_min, t_max = float(np.min(temp[fin])), float(np.max(temp[fin]))
            t_fit = np.linspace(t_min, t_max, 200)
            ax.plot(t_fit, (t_fit - theta) / C, "r--",
                    label=f"CW fit (theta={theta:.1f} K)")
            if t_min <= theta <= t_max:
                ax.axvline(theta, color="gray", ls=":", alpha=0.5)

        ax.set_xlabel("Temperature (K)")
        ax.set_ylabel("1/chi (Oe/emu)")
        ax.set_title(title)
        if fin.any() and float(np.nanmin(chi_inv[fin])) >= 0:
            ax.set_ylim(bottom=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend()
        self.plt.tight_layout()

        path = save_path or "inverse_chi.png"
        self.plt.savefig(path, dpi=150, bbox_inches="tight")
        self.plt.close(fig)
        return path

    # ------------------------------------------------------------------
    def create_metric_table(self, metrics, analysis_type: str = "mh") -> str:
        if not metrics:
            return "No metrics available."

        def _get(name):
            return metrics.get(name, np.nan) if isinstance(metrics, dict) else getattr(metrics, name, np.nan)

        header = "| Parameter | Value | Unit |"
        sep = "|-----------|-------|------|"
        rows = [header, sep]

        if analysis_type == "mh":
            items = [("Hc", "Oe"), ("Mr", "emu"), ("Ms", "emu"),
                     ("chi", "emu/Oe"), ("classification", "")]
        else:
            items = [("curie_constant", "emu*K/Oe"), ("weiss_temperature", "K"),
                     ("effective_moment", "mu_B"), ("r_squared", "")]

        for key, unit in items:
            val = _get(key)
            if isinstance(val, float):
                vs = f"{val:.4g}" if np.isfinite(val) else "N/A"
            else:
                vs = str(val) if val else "N/A"
            rows.append(f"| {key} | {vs} | {unit} |")
        return "\n".join(rows)

    # ------------------------------------------------------------------
    def _mh_annotation(self, metrics) -> str:
        if metrics is None:
            return ""

        def _v(name):
            try:
                return float(metrics.get(name, np.nan) if isinstance(metrics, dict) else getattr(metrics, name, np.nan))
            except (TypeError, ValueError):
                return np.nan

        cls_ = (metrics.get("classification", "") if isinstance(metrics, dict)
                else getattr(metrics, "classification", ""))
        parts = []
        if cls_:
            parts.append(f"Class: {cls_}")
        for k, lbl, u in [("Hc", "Hc", "Oe"), ("Mr", "Mr", "emu"),
                           ("Ms", "Ms", "emu"), ("chi", "chi", "emu/Oe")]:
            v = _v(k)
            if np.isfinite(v):
                parts.append(f"{lbl} = {v:.4g} {u}")
        return "\n".join(parts)

    def _text_plot(self, x, y, title, xlabel) -> str:
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if x.size == 0:
            return f"{title}: no data"
        lines = [title, "=" * 60]
        h, w = 20, 60
        y_min, y_max = float(np.nanmin(y)), float(np.nanmax(y))
        yn = np.zeros_like(y) if y_max == y_min else (y - y_min) / (y_max - y_min)
        idx = np.linspace(0, len(x) - 1, w).astype(int)
        for row in range(h, -1, -1):
            th = row / h
            lines.append("|" + "".join("#" if yn[i] >= th else " " for i in idx) + "|")
        lines.append("+" + "-" * w + "+")
        lines.append(f"{xlabel}: {np.nanmin(x):.4g} to {np.nanmax(x):.4g}")
        return "\n".join(lines)
