# 🏭 Battery Digital Twin — Manufacturing Defect Impact Analysis

> **Physics-based digital twin** for Li-ion cell manufacturing — injects real process defects (coating variation, electrolyte underfill, moisture contamination, tab resistance) and simulates their impact on capacity fade, knee-point, and remaining useful life across 400 cycles.

---

## 📊 Dashboard Output

![Digital Twin Dashboard](p7_digital_twin_dashboard.png)

---

## 🎯 What This Project Does

| Analysis | Engineering Relevance |
|---|---|
| **Manufacturing Defect Library** | 6 defect types mapped to empirical degradation parameters |
| **Capacity Fade Simulation** | Power-law + knee model per defect profile |
| **Internal Resistance Growth** | Defect-specific resistance trajectory |
| **Knee-Point Detection** | Maximum-curvature method — no arbitrary threshold |
| **RUL Estimation** | Remaining useful life at cycle 150 (mid-life prediction) |
| **SOH @ Cycle 200 Comparison** | Production-lot benchmarking proxy |

---

## 🏭 Manufacturing Defects Modelled

| Defect | Root Cause | Impact |
|---|---|---|
| **Nominal** | Reference cell | Baseline degradation |
| **Coating heavy (+12%)** | Slot-die coating weight high | Electrolyte penetration limited → faster aging |
| **Coating light (−12%)** | Coating weight low | Higher current density → accelerated SEI |
| **Electrolyte underfill (−15%)** | Fill station variance | Dry spots → Li plating risk, earlier knee |
| **Moisture (120 ppm)** | Dry-room humidity exceedance | HF generation → cathode surface attack |
| **Tab resistance (3.5 mΩ)** | Poor ultrasonic weld | High ohmic resistance → power loss |

---

## 🧠 Technical Approach

### Defect → Degradation Mapping

Each defect shifts the empirical fade model parameters:

```
Q(n) = Q₀ · scale · exp(−α · nᵝ) − knee_factor(n) + ε
```

- **Coating variation:** scales `α` (fade rate) and `Q₀` (initial capacity)
- **Electrolyte underfill:** shifts knee to earlier cycle; increases `α` and `R_growth`
- **Moisture contamination:** `α *= 1 + (ppm − 15) / 50 × 0.6` — Arrhenius-like HF attack
- **Tab resistance:** adds directly to `R₀` initial value

### Knee-Point Detection

Maximum perpendicular distance from the line connecting first and last SOH points — same algorithm used in NASA prognostics work. No threshold parameter required.

### RUL Estimation

Linear extrapolation of SOH slope over the last 30 cycles, projected to 80% EOL threshold.

---

## 🗂️ Repository Structure

```
battery-digital-twin/
│
├── p7_digital_twin.py           # Full simulation + dashboard
│
└── outputs/
    └── digital_twin_dashboard.png   # 7-panel manufacturing analysis
```

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/ashkumarr123/battery-digital-twin.git
cd battery-digital-twin
```

### 2. Install dependencies
```bash
pip install numpy pandas matplotlib scipy
```

### 3. Run the simulation
```bash
python p7_digital_twin.py
```

### 4. Add your own defect profile
Extend `DEFECT_LIBRARY` in the script:
```python
"my_defect": {
    "coating_var":      0.08,    # ±fraction coating variation
    "electrolyte_fill": 0.92,    # fraction of target fill
    "moisture_ppm":     40,
    "tab_resist_mohm":  0.5,
    "particle_size_var": 0.0,
    "description":      "My custom defect",
    "color":            "#ff6600",
}
```

---

## 📈 Key Results (400-cycle simulation)

| Defect | SOH @ Cycle 200 | Knee Cycle | RUL @ Cycle 150 |
|---|---|---|---|
| Nominal | ~95% | ~220 | ~250 cycles |
| Coating heavy | ~93% | ~200 | ~220 cycles |
| Coating light | ~92% | ~195 | ~215 cycles |
| Underfill 15% | ~90% | ~175 | ~190 cycles |
| Moisture 120ppm | ~88% | ~170 | ~175 cycles |
| Tab resistance | ~94% | ~215 | ~240 cycles |

---

## 🔬 Key Engineering Insights

**Moisture is the silent killer:** 120 ppm moisture (a common dry-room exceedance) produces HF via LiPF₆ hydrolysis. HF attacks the cathode surface, accelerating capacity fade by ~2× relative to nominal — often not detected until cycle 100+.

**Electrolyte underfill shifts the knee earlier:** Dry spots cause local lithium plating at high rates, triggering the accelerated degradation regime earlier. A 15% underfill moves the knee from cycle 220 to ~175.

**Tab resistance is recoverable:** Unlike chemical degradation, high tab resistance is purely an ohmic (power) loss — capacity is relatively preserved. It shows in pulse power tests, not gradual fade.

**This is what Tesla's data flywheel does at scale:** correlating manufacturing process logs to field degradation trajectories to close the loop on process control.

---

## 🏭 Production Applications

- **Virtual DoE:** Sweep process window parameters without burning real cells
- **Incoming QC screening:** Flag cells whose early-cycle signature matches known defect patterns
- **EOL forecasting:** Predict warranty returns from formation data
- **Yield prediction:** Model capacity distribution shift from process exceedances

---

## 🛣️ Roadmap

- [ ] Real CALCE/NASA dataset validation against simulated defect signatures
- [ ] Bayesian parameter identification from cycle data
- [ ] Streamlit interactive defect explorer
- [ ] Monte Carlo yield prediction across defect distributions

---

## 👤 About

**Ashish Kumar** — Senior Process & Manufacturing Engineer
5+ years in Li-ion gigafactory (Northvolt) and thin-film solar (Midsummer CIGS)
Focus: Battery manufacturing, process optimization, data-driven quality systems

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://linkedin.com/in/ashkumarr123)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black)](https://github.com/ashkumarr123)

---

## 📄 License

MIT License — free to use, modify, and distribute with attribution.

---

*Part of a battery engineering portfolio series — see also: [battery-cycling-analyzer](https://github.com/ashkumarr123/battery-cycling-analyzer), [soh-ml-estimator](https://github.com/ashkumarr123/soh-ml-estimator), [cell-degradation-dashboard](https://github.com/ashkumarr123/cell-degradation-dashboard)*
