"""
Spectrum Visualizer
Creates publication-quality plots for Raman and Fluorescence spectra
"""

import numpy as np
from typing import List, Optional, Dict, Tuple

class SpectrumVisualizer:
    def __init__(self, style: str = 'default'):
        self.style = style
        self._setup_matplotlib()

    def _setup_matplotlib(self):
        try:
            import matplotlib.pyplot as plt
            import matplotlib
            matplotlib.use('Agg')
            self.plt = plt
            plt.rcParams.update({
                'figure.figsize': (10, 6), 'figure.dpi': 100,
                'axes.labelsize': 12, 'axes.titlesize': 14,
                'xtick.labelsize': 10, 'ytick.labelsize': 10,
                'legend.fontsize': 10, 'lines.linewidth': 1.5,
            })
            self.available = True
        except ImportError:
            self.available = False

    def plot_raman(self, wavenumber: np.ndarray, intensity: np.ndarray,
                   peaks: List = None, title: str = "Raman Spectrum",
                   save_path: str = None, show_assignments: bool = True) -> Optional[str]:
        if not self.available:
            return self._text_plot(wavenumber, intensity, "Raman")

        fig, ax = self.plt.subplots(figsize=(12, 6))
        ax.plot(wavenumber, intensity, 'b-', linewidth=1.2, label='Spectrum')
        ax.fill_between(wavenumber, intensity, alpha=0.1, color='blue')

        if peaks:
            peak_x = [p.position for p in peaks]
            peak_y = [p.intensity for p in peaks]
            ax.scatter(peak_x, peak_y, c='red', s=50, zorder=5, marker='v')
            if show_assignments:
                for p in peaks:
                    if p.assignment:
                        ax.annotate(f"{p.position:.0f}\n{p.assignment}",
                            xy=(p.position, p.intensity), xytext=(0, 15),
                            textcoords='offset points', ha='center', fontsize=8, rotation=45)

        ax.set_xlabel('Raman Shift (cm-1)')
        ax.set_ylabel('Intensity (a.u.)')
        ax.set_title(title)
        ax.invert_xaxis()
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        self.plt.tight_layout()

        path = save_path or "raman_spectrum.png"
        self.plt.savefig(path, dpi=150, bbox_inches='tight')
        self.plt.close()
        return path

    def plot_fluorescence(self, wavelength: np.ndarray, intensity: np.ndarray,
                          peaks: List = None, excitation: float = None,
                          title: str = "Fluorescence Spectrum",
                          save_path: str = None) -> Optional[str]:
        if not self.available:
            return self._text_plot(wavelength, intensity, "Fluorescence")

        fig, ax = self.plt.subplots(figsize=(12, 6))
        colors = self._wavelength_to_rgb(wavelength)

        for i in range(len(wavelength) - 1):
            ax.fill_between(wavelength[i:i+2], intensity[i:i+2], color=colors[i], alpha=0.7)
        ax.plot(wavelength, intensity, 'k-', linewidth=0.5)

        if peaks:
            for p in peaks:
                ax.axvline(p.wavelength, color='gray', linestyle='--', alpha=0.5)
                label = f"{p.wavelength:.0f} nm"
                if p.fluorophore:
                    label += f"\n({p.fluorophore})"
                ax.annotate(label, xy=(p.wavelength, p.intensity), xytext=(0, 10),
                    textcoords='offset points', ha='center', fontsize=9)

        if excitation:
            ax.axvline(excitation, color='purple', linestyle='-', linewidth=2,
                       label=f'Excitation: {excitation} nm')
            ax.legend()

        ax.set_xlabel('Wavelength (nm)')
        ax.set_ylabel('Intensity (a.u.)')
        ax.set_title(title)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        self.plt.tight_layout()

        path = save_path or "fluorescence_spectrum.png"
        self.plt.savefig(path, dpi=150, bbox_inches='tight')
        self.plt.close()
        return path

    def _wavelength_to_rgb(self, wavelengths: np.ndarray) -> List[Tuple]:
        colors = []
        for wl in wavelengths:
            if wl < 380:
                rgb = (0.5, 0, 0.5)
            elif wl < 440:
                rgb = ((440 - wl) / 60, 0, 1)
            elif wl < 490:
                rgb = (0, (wl - 440) / 50, 1)
            elif wl < 510:
                rgb = (0, 1, (510 - wl) / 20)
            elif wl < 580:
                rgb = ((wl - 510) / 70, 1, 0)
            elif wl < 645:
                rgb = (1, (645 - wl) / 65, 0)
            elif wl < 780:
                rgb = (1, 0, 0)
            else:
                rgb = (0.5, 0, 0)
            colors.append(rgb)
        return colors

    def _text_plot(self, x: np.ndarray, y: np.ndarray, spectrum_type: str) -> str:
        lines = [f"\n{spectrum_type} Spectrum (ASCII representation)", "=" * 60]
        height, width = 20, 60
        y_norm = (y - y.min()) / (y.max() - y.min())
        x_indices = np.linspace(0, len(x) - 1, width).astype(int)

        for row in range(height, -1, -1):
            threshold = row / height
            line = "".join("#" if y_norm[xi] >= threshold else " " for xi in x_indices)
            lines.append(f"|{line}|")

        lines.append("+" + "-" * width + "+")
        lines.append(f" {x.min():.0f}" + " " * (width - 10) + f"{x.max():.0f}")
        unit = "Wavenumber (cm-1)" if spectrum_type == "raman" else "Wavelength (nm)"
        lines.append(" " * 20 + unit)
        return "\n".join(lines)

    def create_peak_table(self, peaks: List, spectrum_type: str = "raman") -> str:
        if not peaks:
            return "No peaks found."

        header = "| Position (cm-1) | Intensity | Assignment |" if spectrum_type == "raman" else "| Wavelength (nm) | Intensity | Fluorophore |"
        separator = "|" + "-" * 17 + "|" + "-" * 11 + "|" + "-" * 30 + "|"
        lines = [header, separator]

        for p in peaks:
            pos = f"{p.position:.1f}" if spectrum_type == "raman" else f"{p.wavelength:.1f}"
            assign = (p.assignment if spectrum_type == "raman" else p.fluorophore) or "-"
            intensity = f"{p.intensity:.2e}" if p.intensity > 1000 else f"{p.intensity:.2f}"
            lines.append(f"| {pos:>15} | {intensity:>9} | {assign:<28} |")
        return "\n".join(lines)
