---
name: mpms-analyzer
description: Analyze MPMS3 magnetic data (MH hysteresis loops, MT curves) with coercivity, remanence, saturation, Curie-Weiss fitting, transition detection, ZFC/FC analysis. Use when user provides QD .dat files or asks about magnetic properties.
---

# MPMS Analyzer

Analyze Quantum Design MPMS3 magnetic data with MH and MT measurement support.

## When to Use

Use this skill when the user:
- Provides Quantum Design MPMS3 `.dat` magnetometry files
- Provides images of M-H loops or M-T curves
- Asks for magnetic property analysis (coercivity, remanence, Curie-Weiss fit)
- Needs to identify magnetic transitions (Curie/Neel temperature, blocking temperature)
- Wants ZFC/FC (Zero-Field Cooled / Field Cooled) interpretation

## Workflow

### For Image Analysis (Vision-First Approach)
When user provides a magnetic data image:

**Step 1: Visual Analysis (REQUIRED FIRST)**
1. Read the image using Read tool
2. Use LLM vision capabilities to directly analyze the plot:
   - Identify measurement type (M vs H, M vs T, 1/chi vs T)
   - Estimate key parameters (Hc, Mr, transition temperatures)
   - Note magnetic behavior (ferromagnetic, paramagnetic, superparamagnetic)
   - Identify features like hysteresis, ZFC/FC splitting, or linear 1/chi
3. Provide qualitative interpretation based on domain knowledge and sample context.

**Step 2: Ask User About Programmatic Analysis**
After completing visual analysis, ask the user:
> "是否需要对原始数据进行程序化分析？程序化分析可以提供：精确矫顽力(Hc)、剩磁(Mr)、饱和磁化强度(Ms)、Curie-Weiss拟合参数(theta, C)以及转变温度的自动检测。如需要，请提供原始.dat文件路径。"

**Step 3: Programmatic Analysis (If Requested)**
Only proceed with code-based analysis when:
- User explicitly requests it, OR
- User provides raw .dat data file path

### For Data File Analysis
1. Load data using `MPMSReader`
2. Auto-detect measurement type (MH or MT)
3. Route to specialized analyzer:
   - **MHAnalyzer**: Hc, Mr, Ms, background subtraction, loop area, classification
   - **MTAnalyzer**: Curie-Weiss fitting, transition detection (dM/dT, d(chi*T)/dT), ZFC/FC comparison
4. Generate visualization with `MPMSVisualizer`
5. Provide comprehensive magnetic property report

## Code Usage

```python
import sys
sys.path.insert(0, 'C:/Users/sgz/.claude/skills/mpms-analyzer')

from mpms import MPMSReader, MHAnalyzer, MTAnalyzer, MPMSVisualizer

reader = MPMSReader()
viz = MPMSVisualizer()

# Load data
result = reader.read("sample.dat")

if result["measurement_type"] == "MH":
    analyzer = MHAnalyzer()
    mh = analyzer.analyze(result["field"], result["moment"])
    print(mh["summary"])
    viz.plot_mh(result["field"], result["moment"],
                corrected_moment=mh["corrected_moment"],
                branches=mh["branches"], metrics=mh["metrics"])

elif result["measurement_type"] == "MT":
    # measurement_type can also be "unknown" if data is ambiguous
    analyzer = MTAnalyzer()
    mt = analyzer.analyze(result["temperature"], result["field"], result["moment"])
    print(mt["summary"])

    # M-T curve
    viz.plot_mt(mt["temperature"], mt["moment"],
                chi=mt["susceptibility"], transitions=mt["transitions"])

    # 1/chi vs T with Curie-Weiss fit
    if mt["curie_weiss_fit"]:
        chi_inv = 1.0 / mt["susceptibility"]
        viz.plot_inverse_susceptibility(mt["temperature"], chi_inv,
                                        fit=mt["curie_weiss_fit_dict"])

    # ZFC/FC if available
    if mt["split_sweeps"]:
        zfc = mt["split_sweeps"]["zfc"]
        fc = mt["split_sweeps"]["fc"]
        viz.plot_zfc_fc(zfc["temperature"], zfc["moment"],
                        fc["temperature"], fc["moment"],
                        comparison=mt["zfc_fc_comparison"])
```

## Data Format

- **Quantum Design MPMS3 .dat**: `[Header]` metadata section + `[Data]` CSV section
- **Required columns**: `Temperature (K)`, `Magnetic Field (Oe)`, `Moment (emu)`
- **Fallback**: If `Moment (emu)` is empty, auto-uses `DC Moment Fixed Ctr (emu)`
- **File naming**: `MH_*.dat` (field sweep), `MT_*.dat` (temperature sweep)

## Important Notes

- **mu_eff normalization**: Curie-Weiss `mu_eff = sqrt(8C)` assumes molar susceptibility (emu·K/(mol·Oe)). If raw per-sample chi is used, divide C by n_mol before interpreting mu_eff.
- **measurement_type**: Reader may return `"unknown"` if temperature/field variability is ambiguous — handle this case in analysis routing.

## Output Format

Always provide:
1. Measurement type detected (MH, MT, or unknown)
2. Core magnetic parameters with units
3. Fit quality metrics (R-squared)
4. Magnetic phase classification and interpretation
5. Publication-ready visualizations

## File Location

All modules are located at:
`C:/Users/sgz/.claude/skills/mpms-analyzer/mpms/`
