# 🌊 DakhlaWatch AI
### AI-Powered Coastal Risk Monitoring · Dakhla Atlantic Coast, Morocco

> *Submitted to **Let's Challenge 11.0** — International Competition on Innovation and Invention*
> *Theme: Artificial Intelligence for Climate Change · October 29, 2026 · EST Dakhla, Ibnou Zohr University*

---

![Python](https://img.shields.io/badge/Python-3.14-blue?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?style=flat-square&logo=streamlit)
![Data](https://img.shields.io/badge/Data-Copernicus%20Sentinel--2-003247?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![Status](https://img.shields.io/badge/Status-In%20Development-yellow?style=flat-square)

---

## 📌 Overview

**DakhlaWatch AI** is a deep learning system that monitors and predicts coastal erosion risk along the Dakhla peninsula on Morocco's Atlantic coast. It combines over 9 years of free satellite imagery (2017–2026) with a ConvLSTM neural network to generate shoreline change maps and project future erosion risk through 2050.

The system is designed as a decision-support tool for local authorities, specifically targeting the **Dakhla Atlantic Port** — a €1.2 billion infrastructure investment currently under construction — and the **Village de Pêche de Lassarga** fishing community, both of which face documented and growing coastal erosion risk.

### Why Dakhla?

Dakhla sits on a narrow peninsula fully exposed to Atlantic swell on three sides. The city is simultaneously:
- Home to Morocco's most ambitious port project (1.3km marine bridge, 650 hectares, opening 2027)
- A major fishing economy (sardines, octopus) dependent on stable shorelines
- Strategically positioned in the Dakhla-Oued Eddahab region, where climate resilience planning is urgent

---

## 🎯 What the System Does

```
Sentinel-2 L2A imagery (2017–2026) via Google Earth Engine Python API
        ↓
   NDWI composites — annual (Phase 1) or monthly (Phase 2)
        ↓
   Shoreline extraction (water/land boundary per timestep)
        ↓
   ConvLSTM model training (spatiotemporal prediction)
        ↓
   Future shoreline projections (2030 / 2040 / 2050)
        ↓
   Interactive risk dashboard + alert system
```

**Key outputs:**
- Animated shoreline change map for Dakhla (2015 → 2026)
- AI-predicted shoreline positions for 2030, 2040, and 2050
- Risk score per coastal zone (Atlantic Port / Village de Pêche de Lassarga)
- SHAP explainability maps showing which factors drive each prediction
- Traffic-light alert system (🟢 STABLE / 🟡 MODERATE / 🔴 HIGH)

---

## 🧠 Model Architecture

The core model is a **ConvLSTM encoder + convolutional decoder**, based on:

> *"Development of a ConvLSTM-Net Model for Coastal Erosion Hazard Prediction"*
> — Engineering, Technology & Applied Science Research (ETASR), Vol. 16, Issue 3, June 2026

Unlike standard LSTMs that process sequences of vectors, ConvLSTM replaces all linear operations with convolutions — allowing it to simultaneously capture **spatial patterns** (where the coastline is) and **temporal patterns** (how it moves over time).

Model capacity is scaled to match available training data:

| Phase | Data | Architecture | Params |
|---|---|---|---|
| Phase 1 — Annual | ~36 train samples (patch-augmented) | 2-layer, 16 hidden channels | ~75K |
| Phase 2 — Monthly | ~900+ train samples (patch-augmented) | Scale up incrementally (32→64 channels) based on val loss | TBD |

**Training strategy (all phases):**
- Chronological train / val / test split (never random)
- Loss: Binary Cross-Entropy
- Optimizer: AdamW with weight decay (1e-3)
- Dropout (0.3) between ConvLSTM layers
- Early stopping (patience=10) instead of fixed epochs

---

## 🗺️ Development Phases

### ✅ Phase 1 — Annual Composites (Pipeline Validation)
Train ConvLSTM on annual NDWI composites to validate the full pipeline end-to-end.

- Input: yearly `ndwi_YYYY.tif` files (2015–2025, 9 files)
- Patch augmentation: 9 overlapping 128×128 patches per image → ~36 train samples
- **Purpose:** smoke test, not final results — treat metrics from this phase accordingly

### 🔜 Phase 2 — Monthly Composites (Real Training Data)
Denser time series for a properly trained, evaluable model.

- Input: monthly `ndwi_YYYYMM.tif` files (~130 files, 2015–2026)
- Patch augmentation: 9 patches × ~105 sequences ≈ 900–1,000 train samples
- **Purpose:** headline reportable results, final projections, jury-facing metrics

### 🔜 Phase 3 — Multi-Variable (Planned)
Extend the model with additional environmental channels:

| Channel | Variable | Source |
|---|---|---|
| 1 | NDWI (water index) | Sentinel-2 via GEE |
| 2 | Max wave height | Copernicus Marine (CMEMS) |
| 3 | Wind speed | ERA5 (ECMWF) |
| 4 | Elevation (DEM) | SRTM via GEE |

---

## 📁 Project Structure

```
DakhlaWatch/
│
├── README.md
├── requirements.txt
├── config.yaml                          ← AOI, date ranges, model hyperparams
├── verify_setup.py                      ← checks environment + GPU before starting
├── dashboard.py                         ← Streamlit dashboard (streamlit run dashboard.py)
│
├── data/
│   ├── DakhlaWatch_yearly/              ← Phase 1 annual NDWI GeoTIFFs (GEE exports)
│   │   ├── ndwi_2017.tif
│   │   ├── ndwi_2018.tif
│   │   ├── ...
│   │   └── ndwi_2025.tif
│   │
│   ├── DakhlaWatch_monthly/             ← Phase 2 monthly NDWI GeoTIFFs (GEE exports)
│   │   ├── ndwi_201710.tif
│   │   ├── ndwi_201711.tif
│   │   ├── ...
│   │   └── ndwi_202606.tif
│   │
│   ├── auxiliary/                       ← Phase 3 environmental datasets
│   │   ├── cmems_waves.nc               ← wave height (CMEMS, 2017–2026)
│   │   ├── era5_wind.nc                 ← wind speed (ERA5, 2017–2026)
│   │   └── srtm_dakhla.tif              ← elevation DEM (SRTM 30m)
│   │
│   └── processed/                       ← generated outputs (do not edit manually)
│       ├── phase1_dataset.npz           ← preprocessed arrays for Phase 1
│       ├── phase2_dataset.npz           ← preprocessed arrays for Phase 2
│       ├── phase3_dataset.npz           ← preprocessed arrays for Phase 3
│       ├── best_model_p1.pth            ← best checkpoint — Phase 1
│       ├── best_model_p2.pth            ← best checkpoint — Phase 2
│       ├── best_model_p3.pth            ← best checkpoint — Phase 3
│       └── hero_shoreline_change.png    ← 2017→2026 change map (presentation visual)
│
├── gee/
│   ├── gee_data_yearly.py               ← GEE Python API: export annual NDWI composites
│   └── gee_data_monthly.py              ← GEE Python API: export monthly NDWI composites
│
├── notebooks/
│   ├── 00_data_exploration.ipynb        ← visualize raw GeoTIFFs, check AOI + tile coverage
│   │
│   ├── 01_yearly_composites/            ← Phase 1
│   │   ├── 01_preprocess.ipynb          ← yearly GeoTIFFs → phase1_dataset.npz
│   │   ├── 02_train.ipynb               ← train ConvLSTM on yearly data
│   │   └── 03_evaluate.ipynb            ← metrics, persistence baseline comparison
│   │
│   ├── 02_monthly_composites/           ← Phase 2
│   │   ├── 01_preprocess.ipynb          ← monthly GeoTIFFs → phase2_dataset.npz
│   │   ├── 02_train.ipynb               ← train scaled-up ConvLSTM on monthly data
│   │   └── 03_evaluate.ipynb            ← headline metrics, SHAP maps, projections
│   │
│   ├── 03_multivariate/                 ← Phase 3
│   │   ├── 01_preprocess.ipynb          ← merge NDWI + waves/wind/DEM → phase3_dataset.npz
│   │   ├── 02_train.ipynb               ← train multi-channel model
│   │   └── 03_evaluate.ipynb            ← does adding extra channels improve prediction?
│   │
│   └── 04_comparison/
│       └── results_comparison.ipynb     ← Phase 1 vs 2 vs 3 metrics side-by-side
│
└── docs/
    ├── technical_report.pdf             ← full written report (submitted to jury)
    └── presentation_slides.pdf          ← 10-slide jury presentation
```

---

## 🚀 Quickstart

### 1. Clone the repository

```bash
git clone https://github.com/abdelnahimy/DakhlaWatch.git
cd DakhlaWatch
```

### 2. Create and activate virtual environment

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Authenticate with Google Earth Engine

```bash
python -c "import ee; ee.Authenticate()"
```

Log in with your Google account when the browser opens.

### 5. Export NDWI composites to Google Drive

**Phase 1 — annual (run first, faster):**
```bash
python gee/gee_data_yearly.py
```

**Phase 2 — monthly (run after Phase 1 pipeline is validated):**
```bash
python gee/gee_data_monthly.py
```

Monitor export progress:
```python
import ee; ee.Initialize(project="dakhlawatch-ai")
for t in ee.batch.Task.list()[:20]:
    print(t.status()['description'], '->', t.status()['state'])
```

Once all tasks show `COMPLETED`, download the exported folders from Google Drive into `data/DakhlaWatch_yearly/` and `data/DakhlaWatch_monthly/` respectively.

### 6. Run notebooks in order

For each phase, run notebooks in sequence:
```
notebooks/01_yearly_composites/01_preprocess.ipynb
notebooks/01_yearly_composites/02_train.ipynb
notebooks/01_yearly_composites/03_evaluate.ipynb
```
Then repeat for `02_monthly_composites/` once Phase 1 is validated.

### 7. Launch the dashboard

```bash
streamlit run dashboard.py
```

Opens at `http://localhost:8501`

---

## 📊 Data Sources

| Source | What | Phase | Cost | Link |
|---|---|---|---|---|
| Copernicus / ESA | Sentinel-2 L2A (10m, 2017–2026) | 1 & 2 | Free | [dataspace.copernicus.eu](https://dataspace.copernicus.eu) |
| Google Earth Engine | Cloud processing + NDWI export | 1 & 2 | Free (academic) | [earthengine.google.com](https://earthengine.google.com) |
| Copernicus Marine (CMEMS) | Wave height, storm surge | 3 | Free | [marine.copernicus.eu](https://marine.copernicus.eu) |
| ERA5 (ECMWF) | Wind speed & pressure (1940–present) | 3 | Free | [cds.climate.copernicus.eu](https://cds.climate.copernicus.eu) |
| SRTM via GEE | 30m digital elevation model | 3 | Free | [earthengine.google.com](https://earthengine.google.com) |

**Total data cost: €0**

---

## 🛰️ Study Area

The Area of Interest (AOI) covers the full Dakhla peninsula:

```
Bounding box (WGS84):
  West:  -16.10°   East:  -15.60°
  South:  23.50°   North:  24.20°
```

> **Note:** the AOI spans two MGRS Sentinel-2 tiles. GEE's `.median()` compositor
> auto-mosaics these seamlessly — no manual tile merging needed.

Two priority coastal zones:

| Zone | Priority | Risk (2026) | Rationale |
|---|---|---|---|
| Atlantic Port (north tip) | 🔴 Highest | HIGH | €1.2B investment, direct Atlantic exposure |
| Village de Pêche de Lassarga (south tip) | 🟡 High | MODERATE | Low-lying, community livelihood |

---

## 📈 Results

### Phase 1 — Annual Composites (Pipeline Validation)

| Metric | Value | Note |
|---|---|---|
| Test IoU | TBD | n=9 test patches — treat as smoke test only |
| Test F1 | TBD | |
| Test MAE | TBD | |
| vs. Persistence baseline | TBD | Key sanity check — model must beat "copy last input" |

### Phase 2 — Monthly Composites (Reportable Results)

| Metric | Value |
|---|---|
| Test IoU | TBD after training |
| Test F1 | TBD |
| Test MAE | TBD (target: < 0.05) |
| vs. Persistence baseline | TBD |
| Projected shoreline retreat at Atlantic Port by 2040 | TBD |

> Update these tables after running `notebooks/02_monthly_composites/03_evaluate.ipynb`

---

## 🔬 Key References

1. **ConvLSTM methodology:**
   *Development of a ConvLSTM-Net Model for Coastal Erosion Hazard Prediction* — ETASR, Vol. 16, Issue 3, June 2026

2. **Shoreline change + ML (Louisiana study — methodological inspiration):**
   *Spatiotemporal Shoreline Change Assessment and Machine Learning Projections for Coastal Louisiana* — ScienceDirect, 2026

3. **Morocco shoreline precedent:**
   *Monitoring Shoreline Evolution on Morocco's Northern Atlantic Coast Using Remote Sensing and DSAS* — Sustainable Marine Structures, 2025

4. **Morocco + GEE flood paper:**
   *Leveraging Advanced Machine Learning Algorithms and GIS Powered by Google Earth Engine for Smart Biophysical Flood Vulnerability Assessment — Tangier-Assilah Prefecture, Morocco* — ScienceDirect, May 2026

5. **Multi-source remote sensing for coastal monitoring:**
   *Remote Sensing in Coastal Erosion Monitoring: Multi-Source Data Fusion and Deep Learning Approaches* — Frontiers in Marine Science, 2026

---

## 🌐 Live Dashboard

> 🚀 [dakhlawatch.streamlit.app](https://dakhlawatch.streamlit.app) ← deploy after Phase 2 training

---

## 👤 Author

**Abdel Nahimy**
Student — ENSIASD Taroudant, Ibnou Zohr University
Competing at Let's Challenge 11.0 · October 29, 2026 · Dakhla, Morocco

---

## 📄 License

This project is open source under the [MIT License](LICENSE).
Satellite data © ESA / Copernicus Programme — free for research and educational use.

---

## 🙏 Acknowledgements

- **ESA Copernicus Programme** for free Sentinel-2 data covering Morocco's Atlantic coast
- **Google Earth Engine** for free academic cloud processing via Python API
- **Let's Challenge** organizing committee — EST Dakhla & ENSA Kenitra
- The researchers behind the June 2026 ConvLSTM coastal erosion paper
- The Louisiana shoreline study authors for the NDWI + GEE + ML pipeline inspiration

---

<div align="center">

*Built for Let's Challenge 11.0 · "Artificial Intelligence for Climate Change"*
*Dakhla, Morocco · October 2026*

🌊

</div>
