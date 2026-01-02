"""
Fluorescence Spectrum Analyzer with Fluorophore Identification
Supports common fluorophores and emission/excitation wavelength matching
"""

import numpy as np
from typing import List, Dict, Optional
from dataclasses import dataclass

@dataclass
class FluorescencePeak:
    wavelength: float  # nm
    intensity: float
    assignment: str = ""
    fluorophore: str = ""
    confidence: float = 0.0

FLUOROPHORE_DB = {
    "DAPI": {"ex": 358, "em": 461, "color": "blue", "use": "DNA staining"},
    "Hoechst 33342": {"ex": 350, "em": 461, "color": "blue", "use": "DNA staining"},
    "FITC": {"ex": 495, "em": 519, "color": "green", "use": "Immunofluorescence"},
    "Alexa Fluor 488": {"ex": 495, "em": 519, "color": "green", "use": "Immunofluorescence"},
    "GFP": {"ex": 488, "em": 509, "color": "green", "use": "Protein tagging"},
    "EGFP": {"ex": 488, "em": 507, "color": "green", "use": "Protein tagging"},
    "YFP": {"ex": 514, "em": 527, "color": "yellow", "use": "Protein tagging"},
    "Rhodamine B": {"ex": 543, "em": 565, "color": "orange", "use": "General staining"},
    "TRITC": {"ex": 550, "em": 570, "color": "orange", "use": "Immunofluorescence"},
    "Texas Red": {"ex": 596, "em": 615, "color": "red", "use": "Immunofluorescence"},
    "Alexa Fluor 594": {"ex": 590, "em": 617, "color": "red", "use": "Immunofluorescence"},
    "mCherry": {"ex": 587, "em": 610, "color": "red", "use": "Protein tagging"},
    "Cy5": {"ex": 649, "em": 670, "color": "far-red", "use": "Immunofluorescence"},
    "Alexa Fluor 647": {"ex": 650, "em": 668, "color": "far-red", "use": "Immunofluorescence"},
    "Cy7": {"ex": 743, "em": 767, "color": "NIR", "use": "In vivo imaging"},
    "QD525": {"ex": 405, "em": 525, "color": "green", "use": "Quantum dot"},
    "QD605": {"ex": 405, "em": 605, "color": "orange", "use": "Quantum dot"},
    "QD655": {"ex": 405, "em": 655, "color": "red", "use": "Quantum dot"},
    "Tryptophan": {"ex": 280, "em": 348, "color": "UV", "use": "Protein intrinsic"},
    "Tyrosine": {"ex": 274, "em": 303, "color": "UV", "use": "Protein intrinsic"},
    "Phenylalanine": {"ex": 257, "em": 282, "color": "UV", "use": "Protein intrinsic"},
    "NADH": {"ex": 340, "em": 460, "color": "blue", "use": "Metabolic imaging"},
    "FAD": {"ex": 450, "em": 525, "color": "green", "use": "Metabolic imaging"},
    "Collagen": {"ex": 325, "em": 400, "color": "UV-blue", "use": "Tissue autofluorescence"},
    "Elastin": {"ex": 350, "em": 420, "color": "blue", "use": "Tissue autofluorescence"},
    "Lipofuscin": {"ex": 450, "em": 600, "color": "orange", "use": "Aging marker"},
    "Chlorophyll a": {"ex": 430, "em": 685, "color": "far-red", "use": "Photosynthesis"},
    "Chlorophyll b": {"ex": 460, "em": 650, "color": "red", "use": "Photosynthesis"},
    "Phycoerythrin": {"ex": 565, "em": 575, "color": "orange", "use": "Algae/cyanobacteria"},
    "Phycocyanin": {"ex": 620, "em": 650, "color": "red", "use": "Algae/cyanobacteria"},
    "ZnO": {"ex": 325, "em": 380, "color": "UV", "use": "Semiconductor"},
    "ZnS": {"ex": 320, "em": 440, "color": "blue", "use": "Semiconductor"},
    "CdS": {"ex": 400, "em": 520, "color": "green", "use": "Semiconductor"},
    "CdSe": {"ex": 480, "em": 580, "color": "orange", "use": "Semiconductor"},
    "Eu3+": {"ex": 394, "em": 615, "color": "red", "use": "Lanthanide probe"},
    "Tb3+": {"ex": 369, "em": 545, "color": "green", "use": "Lanthanide probe"},
    "Ce3+": {"ex": 254, "em": 360, "color": "UV", "use": "Scintillator"},
    "Nd3+": {"ex": 580, "em": 1064, "color": "NIR", "use": "Laser material"},
}

FLUORESCENCE_PHENOMENA = {
    (300, 400): ["UV autofluorescence", "Aromatic amino acids", "NADH"],
    (400, 500): ["Blue autofluorescence", "Collagen", "FAD", "Some minerals"],
    (500, 600): ["Green-yellow fluorescence", "GFP family", "FITC", "Flavins"],
    (600, 700): ["Red fluorescence", "Chlorophyll", "Porphyrins", "mCherry"],
    (700, 900): ["Near-infrared", "In vivo imaging dyes", "Cy7", "ICG"],
}

class FluorescenceAnalyzer:
    def __init__(self, tolerance: float = 15.0):
        self.tolerance = tolerance
        self.peaks: List[FluorescencePeak] = []

    def find_peaks(self, wavelength: np.ndarray, intensity: np.ndarray,
                   prominence: float = 0.1, min_distance: int = 5) -> List[FluorescencePeak]:
        try:
            from scipy.signal import find_peaks as scipy_find_peaks
        except ImportError:
            return self._simple_peak_find(wavelength, intensity, prominence)

        norm_intensity = (intensity - intensity.min()) / (intensity.max() - intensity.min())
        peak_indices, _ = scipy_find_peaks(norm_intensity, prominence=prominence, distance=min_distance)

        self.peaks = []
        for idx in peak_indices:
            self.peaks.append(FluorescencePeak(
                wavelength=float(wavelength[idx]), intensity=float(intensity[idx])
            ))
        return self.peaks

    def _simple_peak_find(self, wavelength: np.ndarray, intensity: np.ndarray,
                          threshold: float) -> List[FluorescencePeak]:
        norm = (intensity - intensity.min()) / (intensity.max() - intensity.min())
        peaks = []
        for i in range(1, len(intensity) - 1):
            if norm[i] > norm[i-1] and norm[i] > norm[i+1] and norm[i] > threshold:
                peaks.append(FluorescencePeak(wavelength=float(wavelength[i]), intensity=float(intensity[i])))
        self.peaks = peaks
        return peaks

    def identify_fluorophore(self, emission_wavelength: float,
                             excitation_wavelength: Optional[float] = None) -> List[Dict]:
        matches = []
        for name, props in FLUOROPHORE_DB.items():
            em_diff = abs(props["em"] - emission_wavelength)
            if em_diff <= self.tolerance:
                score = 1 - em_diff / self.tolerance
                if excitation_wavelength is not None:
                    ex_diff = abs(props["ex"] - excitation_wavelength)
                    if ex_diff <= self.tolerance * 2:
                        score = (score + (1 - ex_diff / (self.tolerance * 2))) / 2
                    else:
                        score *= 0.5
                matches.append({
                    "name": name, "excitation": props["ex"], "emission": props["em"],
                    "color": props["color"], "use": props["use"], "score": score
                })
        return sorted(matches, key=lambda x: x["score"], reverse=True)

    def assign_peaks(self, peaks: Optional[List[FluorescencePeak]] = None,
                     excitation: Optional[float] = None) -> List[FluorescencePeak]:
        if peaks is None:
            peaks = self.peaks
        for peak in peaks:
            matches = self.identify_fluorophore(peak.wavelength, excitation)
            if matches:
                best = matches[0]
                peak.fluorophore = best["name"]
                peak.assignment = f"{best['name']} ({best['use']})"
                peak.confidence = best["score"]
        return peaks

    def interpret_emission_range(self, wavelength: float) -> str:
        for (low, high), phenomena in FLUORESCENCE_PHENOMENA.items():
            if low <= wavelength <= high:
                return f"Emission at {wavelength:.1f} nm: Possible sources include {', '.join(phenomena)}"
        return f"Emission at {wavelength:.1f} nm: Outside common fluorescence ranges"

    def calculate_stokes_shift(self, excitation: float, emission: float) -> Dict:
        shift_nm = emission - excitation
        shift_cm = 1e7 * (1/excitation - 1/emission)
        if shift_nm < 20:
            interpretation = "Small Stokes shift: Likely rigid fluorophore, minimal solvent relaxation"
        elif shift_nm < 50:
            interpretation = "Moderate Stokes shift: Typical for organic dyes"
        elif shift_nm < 100:
            interpretation = "Large Stokes shift: Significant excited-state relaxation"
        else:
            interpretation = "Very large Stokes shift: May indicate ESIPT, ICT, or aggregation effects"
        return {"shift_nm": shift_nm, "shift_cm-1": shift_cm, "interpretation": interpretation}

    def analyze_emission_spectrum(self, wavelength: np.ndarray, intensity: np.ndarray,
                                   excitation: Optional[float] = None) -> Dict:
        result = {"peaks": [], "fluorophore_matches": [], "phenomena": [], "stokes_shift": None, "summary": ""}

        self.find_peaks(wavelength, intensity)
        self.assign_peaks(excitation=excitation)
        result["peaks"] = self.peaks

        for peak in self.peaks:
            matches = self.identify_fluorophore(peak.wavelength, excitation)
            result["fluorophore_matches"].extend(matches[:3])
            result["phenomena"].append(self.interpret_emission_range(peak.wavelength))

        if excitation and self.peaks:
            main_emission = max(self.peaks, key=lambda p: p.intensity).wavelength
            result["stokes_shift"] = self.calculate_stokes_shift(excitation, main_emission)

        summary_lines = [f"Found {len(self.peaks)} emission peaks:"]
        for p in self.peaks:
            if p.fluorophore:
                summary_lines.append(f"  {p.wavelength:.1f} nm: {p.assignment} (confidence: {p.confidence:.2f})")
            else:
                summary_lines.append(f"  {p.wavelength:.1f} nm: Unassigned")

        if result["stokes_shift"]:
            summary_lines.append(f"\nStokes shift: {result['stokes_shift']['shift_nm']:.1f} nm")
            summary_lines.append(result["stokes_shift"]["interpretation"])

        result["summary"] = "\n".join(summary_lines)
        return result

    def interpret_spectrum_origin(self, wavelength: np.ndarray, intensity: np.ndarray,
                                   excitation: Optional[float] = None) -> str:
        peaks = self.find_peaks(wavelength, intensity)
        interpretations = []

        for peak in peaks:
            wl = peak.wavelength
            if 280 <= wl <= 350:
                interpretations.append(f"UV emission at {wl:.0f} nm: Likely from aromatic amino acids (Trp, Tyr)")
            elif 400 <= wl <= 480:
                interpretations.append(f"Blue emission at {wl:.0f} nm: May be NADH, collagen autofluorescence, or DAPI-like dyes")
            elif 500 <= wl <= 550:
                interpretations.append(f"Green emission at {wl:.0f} nm: Typical of FAD, GFP, FITC, or green QDs")
            elif 550 <= wl <= 620:
                interpretations.append(f"Yellow-orange emission at {wl:.0f} nm: May be rhodamine, mCherry, or lipofuscin")
            elif 620 <= wl <= 700:
                interpretations.append(f"Red emission at {wl:.0f} nm: Chlorophyll, Cy5, or far-red protein")
            elif wl > 700:
                interpretations.append(f"NIR emission at {wl:.0f} nm: Cy7, ICG, or NIR-emitting materials")

        return "\n".join(interpretations) if interpretations else "No significant fluorescence peaks detected"
