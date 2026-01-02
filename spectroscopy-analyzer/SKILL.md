---
name: spectroscopy-analyzer
description: Analyze Raman and Fluorescence spectra with peak identification, database lookup, and origin interpretation. Use when user provides spectrum data files or images, asks about peak assignments, or needs spectroscopic interpretation.
---

# Spectroscopy Analyzer

Analyze Raman and Fluorescence spectra with peak identification, database lookup, and origin interpretation.

## When to Use

Use this skill when the user:
- Provides Raman or fluorescence spectrum data (image or file)
- Asks about spectral peak assignments or origins
- Wants to identify minerals, fluorophores, or chemical functional groups
- Needs help interpreting spectroscopic results

## Workflow

### For Image Analysis (Vision-First Approach)
When user provides a spectrum image:

**Step 1: Visual Analysis (REQUIRED FIRST)**
1. Read the image using Read tool
2. Use LLM vision capabilities to directly analyze the spectrum:
   - Identify spectrum type (Raman/Fluorescence/UV-Vis/IR)
   - Estimate peak positions from visual inspection
   - Assess baseline characteristics (flat, sloped, fluorescence background)
   - Note any anomalies (noise, artifacts, discontinuities)
3. Provide qualitative interpretation based on:
   - Domain knowledge of spectroscopy
   - Context provided by user (sample type, experimental conditions)
   - Visual pattern recognition

**Step 2: Ask User About Programmatic Analysis**
After completing visual analysis, ask the user:
> "是否需要对原始数据进行程序化分析？程序化分析可以提供：精确峰位置、定量强度、自动峰归属、数据库匹配等。如需要，请提供原始数据文件路径。"

**Step 3: Programmatic Analysis (If Requested)**
Only proceed with code-based analysis when:
- User explicitly requests it, OR
- User provides raw data file path

### For Data File Analysis
1. Load data using SpectrumReader
2. Preprocess if needed (baseline correction, smoothing)
3. Find peaks automatically
4. Assign peaks using RamanAnalyzer or FluorescenceAnalyzer
5. Generate visualization with peak annotations
6. Provide comprehensive interpretation

## Code Usage

```python
import sys
sys.path.insert(0, 'C:/Users/sgz/.claude/skills/spectroscopy-analyzer')

from spectroscopy import RamanAnalyzer, FluorescenceAnalyzer, SpectrumReader, SpectrumVisualizer

# For Raman spectrum
reader = SpectrumReader()
wavenumber, intensity = reader.read("spectrum.csv")

analyzer = RamanAnalyzer(tolerance=15)
result = analyzer.analyze(wavenumber, intensity)
print(result["summary"])

# For Fluorescence spectrum
fl_analyzer = FluorescenceAnalyzer(tolerance=15)
result = fl_analyzer.analyze_emission_spectrum(wavelength, intensity, excitation=488)
print(result["summary"])

# Visualization
viz = SpectrumVisualizer()
viz.plot_raman(wavenumber, intensity, peaks=result["peaks"])
```

## Databases Available

### Raman (Built-in, 33 entries)
- C-H, C-C, C=C, C=O vibrations
- Aromatic ring modes
- Amide bands (I, II, III)
- Carbon materials (D, G, 2D bands)
- Common minerals (Quartz, Calcite, Anatase, Rutile, etc.)
- Biological markers (proteins, lipids, DNA)

### Fluorescence (Built-in, 38 entries)
- Common fluorophores (DAPI, FITC, GFP, Cy dyes, etc.)
- Intrinsic fluorophores (Trp, Tyr, NADH, FAD)
- Quantum dots (QD525, QD605, QD655)
- Chlorophyll and plant pigments
- Semiconductor materials (ZnO, ZnS, CdS, CdSe)
- Rare earth ions (Eu3+, Tb3+, Ce3+, Nd3+)

### Online Query
- RRUFF database for mineral Raman spectra

## Output Format

Always provide:
1. Peak positions with assignments
2. Confidence scores for assignments
3. Possible mineral/fluorophore matches
4. Interpretation of spectrum origin
5. Visualization (if data available)

## File Location

All modules are located at:
\`C:/Users/sgz/.claude/skills/spectroscopy-analyzer/spectroscopy/\`
