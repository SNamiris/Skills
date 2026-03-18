"""
MPMS Data Reader
Supports Quantum Design MPMS3 .dat files with [Header] and [Data] sections.
"""

from io import StringIO
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


class MPMSReader:
    SUPPORTED_FORMATS = [".dat"]
    TEMPERATURE_COL = "Temperature (K)"
    FIELD_COL = "Magnetic Field (Oe)"
    MOMENT_COL = "Moment (emu)"
    FALLBACK_MOMENT_COL = "DC Moment Fixed Ctr (emu)"
    COMBINED_MOMENT_COL = "Moment (emu) [combined]"

    def __init__(self):
        self.data = None
        self.metadata: Dict[str, Any] = {}
        self.temperature: Optional[np.ndarray] = None
        self.field: Optional[np.ndarray] = None
        self.moment: Optional[np.ndarray] = None
        self.measurement_type: Optional[str] = None

    def read(self, filepath: str) -> Dict[str, Any]:
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError("pandas is required: pip install pandas") from exc

        path = Path(filepath)
        if path.suffix.lower() not in self.SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported format: {path.suffix}")

        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        header_idx = self._find_section(lines, "[Header]")
        data_idx = self._find_section(lines, "[Data]")

        if data_idx is None:
            raise ValueError("Missing [Data] section in MPMS file.")

        h_start = header_idx + 1 if header_idx is not None else 0
        self.metadata = self._parse_header(lines[h_start:data_idx])
        self.metadata["filepath"] = str(path)

        self.data = self._read_dataframe(lines[data_idx + 1:], pd)
        self._coerce_numeric(self.data, pd)

        for col in (self.TEMPERATURE_COL, self.FIELD_COL):
            if col not in self.data.columns:
                raise ValueError(f"Required column not found: {col}")

        self._prepare_moment(pd)
        self.metadata["column_names"] = list(self.data.columns)

        temp = self.data[self.TEMPERATURE_COL].to_numpy(dtype=float, copy=True)
        field = self.data[self.FIELD_COL].to_numpy(dtype=float, copy=True)
        moment = self.data[self.COMBINED_MOMENT_COL].to_numpy(dtype=float, copy=True)

        finite = np.isfinite(temp) & np.isfinite(field) & np.isfinite(moment)
        self.temperature = temp[finite]
        self.field = field[finite]
        self.moment = moment[finite]
        self.measurement_type = self.detect_measurement_type(self.temperature, self.field)

        result: Dict[str, Any] = {
            "data": self.data,
            "metadata": self.metadata,
            "temperature": self.temperature,
            "field": self.field,
            "moment": self.moment,
            "measurement_type": self.measurement_type,
        }

        if self.measurement_type == "MT":
            result["zfc_fc"] = self.split_zfc_fc(self.temperature, self.field, self.moment)

        # For multi-field MT files: group by field value
        if self.measurement_type == "unknown" and self.field is not None:
            groups = self.group_by_field(self.temperature, self.field, self.moment)
            if groups:
                result["field_groups"] = groups
                result["measurement_type"] = "MT_multi"
                self.measurement_type = "MT_multi"

        return result

    # ------------------------------------------------------------------
    def detect_measurement_type(
        self,
        temperature: Optional[np.ndarray] = None,
        field: Optional[np.ndarray] = None,
    ) -> str:
        temperature = self.temperature if temperature is None else np.asarray(temperature, dtype=float)
        field = self.field if field is None else np.asarray(field, dtype=float)
        if temperature is None or field is None:
            return "unknown"

        fin = np.isfinite(temperature) & np.isfinite(field)
        if fin.sum() < 3:
            return "unknown"
        temperature, field = temperature[fin], field[fin]

        t_mean = max(abs(float(np.nanmean(temperature))), 1e-12)
        f_mean = max(float(np.nanmean(np.abs(field))), 1e-12)
        t_std = float(np.nanstd(temperature))
        f_std = float(np.nanstd(field))
        t_range = float(np.nanmax(temperature) - np.nanmin(temperature))
        f_range = float(np.nanmax(field) - np.nanmin(field))

        if t_std / t_mean < 0.01 and f_range > 1000:
            return "MH"
        if f_std / f_mean < 0.01 and t_range > 10:
            return "MT"
        return "unknown"

    def split_zfc_fc(
        self,
        temperature: Optional[np.ndarray] = None,
        field: Optional[np.ndarray] = None,
        moment: Optional[np.ndarray] = None,
    ) -> Optional[Dict[str, Any]]:
        temperature = self.temperature if temperature is None else np.asarray(temperature, dtype=float)
        field = self.field if field is None else np.asarray(field, dtype=float)
        moment = self.moment if moment is None else np.asarray(moment, dtype=float)
        if temperature is None or field is None or moment is None:
            return None

        fin = np.isfinite(temperature) & np.isfinite(field) & np.isfinite(moment)
        temperature, field, moment = temperature[fin], field[fin], moment[fin]
        if temperature.size < 10:
            return None

        smoothed = self._smooth(temperature)
        delta = np.diff(smoothed)
        if delta.size < 2:
            return None

        tol = max(float(np.ptp(smoothed)), 1.0) * 1e-4
        direction = np.sign(delta)
        direction[np.abs(delta) <= tol] = 0.0
        direction = self._fill_zero_signs(direction)

        changes = np.where(direction[:-1] * direction[1:] < 0)[0]
        if len(changes) == 0:
            return None

        split_idx = None
        for c in changes:
            cand = int(c + 1)
            if cand >= 5 and (temperature.size - cand) >= 5:
                split_idx = cand
                break
        if split_idx is None:
            split_idx = int(changes[0] + 1)

        before = delta[:max(split_idx, 1)]
        after = delta[max(split_idx - 1, 0):]
        d1 = "warming" if float(np.nanmean(before)) >= 0 else "cooling"
        d2 = "warming" if float(np.nanmean(after)) >= 0 else "cooling"

        return {
            "split_index": split_idx,
            "direction_change": f"{d1}_to_{d2}",
            "zfc": {"temperature": temperature[:split_idx], "field": field[:split_idx], "moment": moment[:split_idx]},
            "fc": {"temperature": temperature[split_idx:], "field": field[split_idx:], "moment": moment[split_idx:]},
        }

    def group_by_field(
        self,
        temperature: Optional[np.ndarray] = None,
        field: Optional[np.ndarray] = None,
        moment: Optional[np.ndarray] = None,
        tolerance_oe: float = 50.0,
    ) -> Optional[Dict[str, Any]]:
        temperature = self.temperature if temperature is None else np.asarray(temperature, dtype=float)
        field = self.field if field is None else np.asarray(field, dtype=float)
        moment = self.moment if moment is None else np.asarray(moment, dtype=float)
        if temperature is None or field is None or moment is None:
            return None

        rounded = np.round(field / tolerance_oe) * tolerance_oe
        unique_fields = np.unique(rounded)
        if len(unique_fields) < 2:
            return None

        groups = {}
        for uf in unique_fields:
            mask = np.abs(rounded - uf) < 1e-6
            t_sub = temperature[mask]
            if np.ptp(t_sub) < 10 or t_sub.size < 5:
                continue
            key = f"{uf:.0f}_Oe"
            groups[key] = {
                "temperature": temperature[mask],
                "field": field[mask],
                "moment": moment[mask],
                "nominal_field_oe": float(uf),
            }
        return groups if groups else None

    # ------------------------------------------------------------------
    def _read_dataframe(self, data_lines, pd):
        csv_text = "\n".join(data_lines)
        df = pd.read_csv(StringIO(csv_text), engine="python", on_bad_lines="skip",
                         na_values=["", " "], keep_default_na=True)
        df.columns = [str(c).strip() for c in df.columns]
        return df

    def _coerce_numeric(self, df, pd):
        for col in df.columns:
            if col != "Comment":
                df[col] = pd.to_numeric(df[col], errors="coerce")

    def _prepare_moment(self, pd):
        has_primary = self.MOMENT_COL in self.data.columns
        has_fallback = self.FALLBACK_MOMENT_COL in self.data.columns
        if not has_primary and not has_fallback:
            raise ValueError(f"Neither '{self.MOMENT_COL}' nor '{self.FALLBACK_MOMENT_COL}' found.")

        primary = self.data[self.MOMENT_COL].copy() if has_primary else pd.Series(np.nan, index=self.data.index, dtype=float)
        fallback = self.data[self.FALLBACK_MOMENT_COL].copy() if has_fallback else pd.Series(np.nan, index=self.data.index, dtype=float)
        combined = primary.where(primary.notna(), fallback)

        if combined.notna().sum() == 0:
            raise ValueError("Moment columns contain no numeric data.")

        self.data[self.COMBINED_MOMENT_COL] = combined
        self.metadata["moment_source"] = (
            "mixed" if primary.notna().any() and fallback.notna().any()
            else self.MOMENT_COL if primary.notna().any()
            else self.FALLBACK_MOMENT_COL
        )

    def _parse_header(self, header_lines) -> Dict[str, Any]:
        meta: Dict[str, Any] = {"comments": []}
        for raw in header_lines:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(";"):
                meta["comments"].append(line[1:].strip())
                continue
            parts = [p.strip() for p in line.split(",")]
            tag = parts[0]
            if tag == "INFO" and len(parts) >= 3:
                key = parts[-1]
                val = ", ".join(p for p in parts[1:-1] if p)
                self._store(meta, key, val)
            else:
                vals = parts[1:]
                self._store(meta, tag, vals[0] if len(vals) == 1 else (vals or ""))
        return meta

    def _store(self, meta: Dict[str, Any], key: str, value: Any):
        if key not in meta:
            meta[key] = value
            return
        rk = f"{key}_entries"
        if rk not in meta:
            meta[rk] = [meta[key]]
        meta[rk].append(value)

    def _find_section(self, lines, name: str) -> Optional[int]:
        needle = name.strip().lower()
        for i, line in enumerate(lines):
            if line.strip().lower() == needle:
                return i
        return None

    def _smooth(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        if values.size < 5:
            return values.copy()
        window = min(11, values.size if values.size % 2 == 1 else values.size - 1)
        if window < 3:
            return values.copy()
        try:
            from scipy.signal import savgol_filter
            return savgol_filter(values, window_length=window, polyorder=min(3, window - 1), mode="interp")
        except ImportError:
            k = np.ones(min(5, values.size), dtype=float)
            k /= k.sum()
            return np.convolve(values, k, mode="same")

    def _fill_zero_signs(self, signs: np.ndarray) -> np.ndarray:
        signs = np.asarray(signs, dtype=float).copy()
        nz = np.flatnonzero(signs)
        if nz.size == 0:
            return signs
        signs[:nz[0]] = signs[nz[0]]
        for i in range(nz[0] + 1, signs.size):
            if signs[i] == 0:
                signs[i] = signs[i - 1]
        return signs
