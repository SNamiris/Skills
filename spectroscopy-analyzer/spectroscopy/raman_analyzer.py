"""
Raman Spectrum Analyzer with Peak Identification and Database Lookup
Supports RRUFF database query and common functional group identification
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import requests

@dataclass
class RamanPeak:
    position: float  # cm^-1
    intensity: float
    assignment: str = ""
    confidence: float = 0.0

# Common Raman bands database (cm^-1)
RAMAN_BANDS_DB = {
    # C-H vibrations
    (2800, 3000): {"assignment": "C-H stretch (alkanes)", "group": "C-H"},
    (3000, 3100): {"assignment": "C-H stretch (alkenes/aromatics)", "group": "=C-H"},
    (1340, 1380): {"assignment": "C-H bend (CH3)", "group": "CH3"},
    (1450, 1470): {"assignment": "C-H bend (CH2)", "group": "CH2"},

    # C-C vibrations
    (800, 1200): {"assignment": "C-C stretch (aliphatic)", "group": "C-C"},
    (1580, 1620): {"assignment": "C=C stretch (aromatic ring)", "group": "C=C aromatic"},
    (1620, 1680): {"assignment": "C=C stretch (alkene)", "group": "C=C"},

    # Carbonyl
    (1650, 1750): {"assignment": "C=O stretch", "group": "C=O"},
    (1680, 1710): {"assignment": "C=O stretch (amide I)", "group": "Amide I"},

    # Aromatic
    (990, 1010): {"assignment": "Ring breathing (benzene)", "group": "Benzene"},
    (1000, 1005): {"assignment": "Symmetric ring breathing (phenylalanine)", "group": "Phe"},
    (1580, 1600): {"assignment": "Ring stretch (aromatic)", "group": "Aromatic"},

    # N-H / Amide
    (3100, 3500): {"assignment": "N-H stretch", "group": "N-H"},
    (1500, 1560): {"assignment": "N-H bend (amide II)", "group": "Amide II"},
    (1230, 1280): {"assignment": "C-N stretch (amide III)", "group": "Amide III"},

    # O-H
    (3200, 3600): {"assignment": "O-H stretch (water/alcohol)", "group": "O-H"},

    # S-S / S-H
    (500, 550): {"assignment": "S-S stretch (disulfide)", "group": "S-S"},
    (2550, 2600): {"assignment": "S-H stretch", "group": "S-H"},

    # Phosphate
    (960, 980): {"assignment": "PO4 symmetric stretch", "group": "PO4"},
    (1080, 1100): {"assignment": "PO4 asymmetric stretch", "group": "PO4"},

    # Carbon materials
    (1340, 1360): {"assignment": "D band (disordered carbon)", "group": "Carbon D"},
    (1570, 1590): {"assignment": "G band (graphitic carbon)", "group": "Carbon G"},
    (2680, 2720): {"assignment": "2D band (graphene)", "group": "Carbon 2D"},

    # Minerals
    (460, 465): {"assignment": "Si-O-Si bend (quartz)", "group": "Quartz"},
    (206, 210): {"assignment": "Quartz A1 mode", "group": "Quartz"},
    (1085, 1090): {"assignment": "CO3 symmetric stretch (calcite)", "group": "Calcite"},
    (280, 285): {"assignment": "Calcite lattice mode", "group": "Calcite"},

    # Biological
    (1655, 1660): {"assignment": "Amide I (alpha-helix)", "group": "Protein alpha-helix"},
    (1670, 1680): {"assignment": "Amide I (beta-sheet)", "group": "Protein beta-sheet"},
    (1440, 1450): {"assignment": "CH2 scissor (lipids)", "group": "Lipid"},
    (1295, 1305): {"assignment": "CH2 twist (lipids)", "group": "Lipid"},
    (780, 790): {"assignment": "DNA backbone (O-P-O)", "group": "DNA"},
    (725, 735): {"assignment": "Adenine ring breathing", "group": "DNA/RNA"},
}

class RamanAnalyzer:
    def __init__(self, tolerance: float = 15.0):
        self.tolerance = tolerance
        self.peaks: List[RamanPeak] = []

    def find_peaks(self, wavenumber: np.ndarray, intensity: np.ndarray,
                   prominence: float = 0.1, min_distance: int = 5) -> List[RamanPeak]:
        try:
            from scipy.signal import find_peaks as scipy_find_peaks
        except ImportError:
            return self._simple_peak_find(wavenumber, intensity, prominence)

        norm_intensity = (intensity - intensity.min()) / (intensity.max() - intensity.min())
        peak_indices, _ = scipy_find_peaks(norm_intensity, prominence=prominence, distance=min_distance)

        self.peaks = []
        for idx in peak_indices:
            peak = RamanPeak(position=float(wavenumber[idx]), intensity=float(intensity[idx]))
            self.peaks.append(peak)
        return self.peaks

    def _simple_peak_find(self, wavenumber: np.ndarray, intensity: np.ndarray,
                          threshold: float) -> List[RamanPeak]:
        norm = (intensity - intensity.min()) / (intensity.max() - intensity.min())
        peaks = []
        for i in range(1, len(intensity) - 1):
            if norm[i] > norm[i-1] and norm[i] > norm[i+1] and norm[i] > threshold:
                peaks.append(RamanPeak(position=float(wavenumber[i]), intensity=float(intensity[i])))
        self.peaks = peaks
        return peaks

    def assign_peaks(self, peaks: Optional[List[RamanPeak]] = None) -> List[RamanPeak]:
        if peaks is None:
            peaks = self.peaks

        for peak in peaks:
            pos = peak.position
            best_match = None
            best_distance = float('inf')

            for (low, high), info in RAMAN_BANDS_DB.items():
                if low - self.tolerance <= pos <= high + self.tolerance:
                    center = (low + high) / 2
                    distance = abs(pos - center)
                    if distance < best_distance:
                        best_distance = distance
                        best_match = info

            if best_match:
                peak.assignment = best_match["assignment"]
                peak.confidence = max(0, 1 - best_distance / 100)
        return peaks

    def query_rruff(self, mineral_name: str) -> Optional[Dict]:
        try:
            url = f"https://rruff.info/rruff_export.php?mineral={mineral_name}&format=json"
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                return response.json()
        except Exception:
            pass
        return None

    def search_rruff_by_peaks(self, peak_positions: List[float]) -> List[Dict]:
        suggestions = []
        mineral_peaks = {
            "Quartz": [128, 206, 265, 355, 395, 464, 696, 795, 1085],
            "Calcite": [156, 282, 712, 1086, 1435],
            "Aragonite": [153, 180, 206, 701, 705, 1085],
            "Dolomite": [176, 299, 724, 1098],
            "Gypsum": [414, 493, 619, 670, 1008, 1135],
            "Anatase": [144, 197, 399, 515, 519, 639],
            "Rutile": [143, 235, 447, 612, 826],
            "Hematite": [225, 245, 292, 411, 500, 612, 660, 1320],
            "Magnetite": [310, 540, 670],
            "Pyrite": [343, 379, 430],
            "Diamond": [1332],
            "Graphite": [1350, 1580, 2700],
        }

        for mineral, ref_peaks in mineral_peaks.items():
            matches = 0
            for pos in peak_positions:
                for ref in ref_peaks:
                    if abs(pos - ref) <= self.tolerance:
                        matches += 1
                        break

            if matches > 0:
                score = matches / max(len(peak_positions), len(ref_peaks))
                suggestions.append({
                    "mineral": mineral, "score": score,
                    "matched_peaks": matches, "reference_peaks": ref_peaks
                })
        return sorted(suggestions, key=lambda x: x["score"], reverse=True)

    def analyze(self, wavenumber: np.ndarray, intensity: np.ndarray,
                find_peaks: bool = True, assign: bool = True) -> Dict:
        result = {"peaks": [], "assignments": [], "mineral_matches": [], "summary": ""}

        if find_peaks:
            self.find_peaks(wavenumber, intensity)
        if assign:
            self.assign_peaks()

        result["peaks"] = self.peaks
        result["assignments"] = [
            {"position": p.position, "assignment": p.assignment, "confidence": p.confidence}
            for p in self.peaks if p.assignment
        ]

        peak_positions = [p.position for p in self.peaks]
        result["mineral_matches"] = self.search_rruff_by_peaks(peak_positions)[:5]

        assigned = [p for p in self.peaks if p.assignment]
        summary_lines = [f"Found {len(self.peaks)} peaks, {len(assigned)} assigned:"]
        for p in assigned[:10]:
            summary_lines.append(f"  {p.position:.1f} cm-1: {p.assignment}")

        if result["mineral_matches"]:
            summary_lines.append("\nPossible mineral matches:")
            for m in result["mineral_matches"][:3]:
                summary_lines.append(f"  {m['mineral']} (score: {m['score']:.2f})")

        result["summary"] = "\n".join(summary_lines)
        return result

    def interpret_spectrum_type(self, wavenumber: np.ndarray, intensity: np.ndarray) -> str:
        peaks = self.find_peaks(wavenumber, intensity)
        peak_pos = [p.position for p in peaks]
        interpretations = []

        has_d = any(1330 <= p <= 1370 for p in peak_pos)
        has_g = any(1560 <= p <= 1600 for p in peak_pos)
        has_2d = any(2650 <= p <= 2750 for p in peak_pos)

        if has_d and has_g:
            interpretations.append("Carbon material detected (D and G bands present)")
            if has_2d:
                interpretations.append("Graphene/graphite characteristics (2D band present)")

        has_amide1 = any(1640 <= p <= 1690 for p in peak_pos)
        has_phe = any(995 <= p <= 1010 for p in peak_pos)
        if has_amide1 and has_phe:
            interpretations.append("Protein signatures detected (Amide I and Phe)")

        has_quartz = any(460 <= p <= 470 for p in peak_pos)
        has_calcite = any(1080 <= p <= 1095 for p in peak_pos)
        if has_quartz:
            interpretations.append("Possible quartz (Si-O-Si bending ~464 cm-1)")
        if has_calcite:
            interpretations.append("Possible carbonate mineral (CO3 stretch ~1086 cm-1)")

        return "\n".join(interpretations) if interpretations else "No characteristic patterns identified"
