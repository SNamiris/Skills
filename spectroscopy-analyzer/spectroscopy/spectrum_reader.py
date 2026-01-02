"""
Spectrum Data Reader
Supports multiple file formats: CSV, TXT, Excel, and common spectroscopy formats
"""

import numpy as np
from typing import Tuple, Optional, Dict
from pathlib import Path

class SpectrumReader:
    SUPPORTED_FORMATS = ['.csv', '.txt', '.xlsx', '.xls', '.spc', '.jdx', '.dx']

    def __init__(self):
        self.x_data: Optional[np.ndarray] = None
        self.y_data: Optional[np.ndarray] = None
        self.metadata: Dict = {}

    def read(self, filepath: str, x_col: int = 0, y_col: int = 1,
             skip_rows: int = 0, delimiter: str = None) -> Tuple[np.ndarray, np.ndarray]:
        path = Path(filepath)
        suffix = path.suffix.lower()

        if suffix in ['.csv', '.txt']:
            return self._read_csv(filepath, x_col, y_col, skip_rows, delimiter)
        elif suffix in ['.xlsx', '.xls']:
            return self._read_excel(filepath, x_col, y_col, skip_rows)
        elif suffix == '.spc':
            return self._read_spc(filepath)
        elif suffix in ['.jdx', '.dx']:
            return self._read_jcamp(filepath)
        else:
            raise ValueError(f"Unsupported format: {suffix}")

    def _read_csv(self, filepath: str, x_col: int, y_col: int,
                  skip_rows: int, delimiter: str) -> Tuple[np.ndarray, np.ndarray]:
        if delimiter is None:
            with open(filepath, 'r') as f:
                first_line = f.readline()
                if '\t' in first_line:
                    delimiter = '\t'
                elif ';' in first_line:
                    delimiter = ';'
                else:
                    delimiter = ','

        try:
            data = np.genfromtxt(filepath, delimiter=delimiter, skip_header=skip_rows)
        except Exception:
            import csv
            with open(filepath, 'r') as f:
                reader = csv.reader(f, delimiter=delimiter)
                rows = list(reader)[skip_rows:]
                data = np.array([[float(x) for x in row] for row in rows if row])

        self.x_data = data[:, x_col]
        self.y_data = data[:, y_col]
        return self.x_data, self.y_data

    def _read_excel(self, filepath: str, x_col: int, y_col: int,
                    skip_rows: int) -> Tuple[np.ndarray, np.ndarray]:
        try:
            import pandas as pd
            df = pd.read_excel(filepath, skiprows=skip_rows)
            self.x_data = df.iloc[:, x_col].values.astype(float)
            self.y_data = df.iloc[:, y_col].values.astype(float)
            return self.x_data, self.y_data
        except ImportError:
            raise ImportError("pandas and openpyxl required: pip install pandas openpyxl")

    def _read_spc(self, filepath: str) -> Tuple[np.ndarray, np.ndarray]:
        try:
            import spc
            f = spc.File(filepath)
            self.x_data = f.x
            self.y_data = f.sub[0].y
            self.metadata = {'title': f.log_other}
            return self.x_data, self.y_data
        except ImportError:
            raise ImportError("spc package required: pip install spc")

    def _read_jcamp(self, filepath: str) -> Tuple[np.ndarray, np.ndarray]:
        x_data, y_data = [], []
        in_data = False

        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if line.startswith('##'):
                    key_val = line[2:].split('=', 1)
                    if len(key_val) == 2:
                        self.metadata[key_val[0].strip()] = key_val[1].strip()
                    if 'XYDATA' in line or 'XYPOINTS' in line:
                        in_data = True
                        continue
                    elif 'END' in line:
                        in_data = False
                elif in_data and line:
                    parts = line.replace(',', ' ').split()
                    try:
                        if len(parts) >= 2:
                            x_data.append(float(parts[0]))
                            y_data.append(float(parts[1]))
                    except ValueError:
                        continue

        self.x_data = np.array(x_data)
        self.y_data = np.array(y_data)
        return self.x_data, self.y_data

    def from_arrays(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        self.x_data = np.asarray(x)
        self.y_data = np.asarray(y)
        return self.x_data, self.y_data

    def from_string(self, data_string: str, delimiter: str = None) -> Tuple[np.ndarray, np.ndarray]:
        lines = data_string.strip().split('\n')
        x_data, y_data = [], []

        for line in lines:
            line = line.strip()
            if not line or line.startswith('#'):
                continue

            if delimiter is None:
                if '\t' in line:
                    parts = line.split('\t')
                elif ',' in line:
                    parts = line.split(',')
                else:
                    parts = line.split()
            else:
                parts = line.split(delimiter)

            try:
                if len(parts) >= 2:
                    x_data.append(float(parts[0].strip()))
                    y_data.append(float(parts[1].strip()))
            except ValueError:
                continue

        self.x_data = np.array(x_data)
        self.y_data = np.array(y_data)
        return self.x_data, self.y_data

    def preprocess(self, x: np.ndarray = None, y: np.ndarray = None,
                   baseline: bool = False, smooth: bool = False,
                   normalize: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        if x is None:
            x = self.x_data
        if y is None:
            y = self.y_data

        y_processed = y.copy()

        if smooth:
            try:
                from scipy.signal import savgol_filter
                y_processed = savgol_filter(y_processed, window_length=11, polyorder=3)
            except ImportError:
                window = 5
                y_processed = np.convolve(y_processed, np.ones(window)/window, mode='same')

        if baseline:
            y_processed = y_processed - np.min(y_processed)

        if normalize:
            y_min, y_max = y_processed.min(), y_processed.max()
            if y_max > y_min:
                y_processed = (y_processed - y_min) / (y_max - y_min)

        self.y_data = y_processed
        return x, y_processed

    def get_spectral_range(self) -> Dict:
        if self.x_data is None:
            return {}
        return {
            "x_min": float(self.x_data.min()),
            "x_max": float(self.x_data.max()),
            "x_range": float(self.x_data.max() - self.x_data.min()),
            "n_points": len(self.x_data),
            "resolution": float(np.mean(np.diff(self.x_data))) if len(self.x_data) > 1 else 0
        }
