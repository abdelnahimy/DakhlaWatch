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

**DakhlaWatch AI** is a deep learning system that monitors and predicts coastal erosion risk along the Dakhla peninsula on Morocco's Atlantic coast. It combines 11 years of free satellite imagery (2015–2025) with a ConvLSTM neural network to generate shoreline change maps and project future erosion risk through 2050.

The system is designed as a decision-support tool for local authorities, specifically targeting the **Dakhla Atlantic Port** — a €1.2 billion infrastructure investment currently under construction — whose perimeter faces documented and growing coastal erosion risk.

### Why Dakhla?

Dakhla sits on a narrow peninsula fully exposed to Atlantic swell on three sides. The city is simultaneously:
- Home to Morocco's most ambitious port project (1.3km marine bridge, 650 hectares, opening 2027)
- A major fishing economy (sardines, octopus) dependent on stable shorelines
- A fast-growing eco-tourism destination built around the lagoon
- Strategically positioned in the Dakhla-Oued Eddahab region, where climate resilience planning is urgent

---

## 🎯 What the System Does

```
Sentinel-2 L2A imagery (2015–2025) via Google Earth Engine Python API
        ↓
   Annual NDWI median composite (one GeoTIFF per year, ~1–2 GB total)
        ↓
   Annual shoreline extraction (water/land boundary per year)
        ↓
   ConvLSTM model training (spatiotemporal prediction — Phase 1)
        ↓
   Future shoreline projections (2030 / 2040 / 2050)
        ↓
   Interactive risk dashboard + alert system
```

**Key outputs:**
- 11-year animated shoreline change map for Dakhla (2015 → 2025)
- AI-predicted shoreline positions for 2030, 2040, and 2050
- Risk score per coastal zone (Atlantic Port / Village de Pêche de Lassarga)
- SHAP explainability maps showing which factors drive each prediction
- Traffic-light alert system (🟢 STABLE / 🟡 MODERATE / 🔴 HIGH)

---

## 🧠 Model Architecture

The core model is a **3-layer ConvLSTM encoder + convolutional decoder**, based on the methodology of:

> *"Development of a ConvLSTM-Net Model for Coastal Erosion Hazard Prediction"*
> — Engineering, Technology & Applied Science Research (ETASR), Vol. 16, Issue 3, June 2026

Unlike standard LSTMs that process sequences of vectors, ConvLSTM replaces all linear operations with convolutions — allowing it to simultaneously capture **spatial patterns** (where the coastline is) and **temporal patterns** (how it moves over time).

```
Input:  (Batch, T=5, Channels=1, H=256, W=256)   ← 1 channel = NDWI only (Phase 1)
        ↓
   ConvLSTMCell Layer 1  (64 hidden channels)
        ↓
   ConvLSTMCell Layer 2  (64 hidden channels)
        ↓
   ConvLSTMCell Layer 3  (64 hidden channels)
        ↓
   Conv2D Decoder  (64 → 32 → 1 channel)
        ↓
   Sigmoid activation
        ↓
Output: (Batch, 1, H=256, W=256)  — water probability map at T+1
```

**Training strategy:**
- Split: 2015–2022 train / 2023 validation / 2024–2025 test (chronological, never random)
- Loss: Binary Cross-Entropy
- Optimizer: AdamW (lr=1e-3)
- Epochs: 80, best checkpoint saved by validation loss

---

## 🗺️ Development Phases

### ✅ Phase 1 — NDWI Only (Current)
Train ConvLSTM using **annual NDWI composites** as the sole input channel. This establishes a strong baseline following the same methodology as the Louisiana shoreline study (Landsat + GEE + NDWI + ML).

- Input: 11 × `ndwi_YYYY.tif` (2015–2025)
- Channels: 1 (NDWI)
- Data size: ~1–2 GB total

### 🔜 Phase 2 — Multi-Variable (Planned)
Extend the model with additional environmental input channels stacked per year:

| Channel | Variable | Source |
|---|---|---|
| 1 | NDWI (water index) | Sentinel-2 via GEE |
| 2 | Max wave height | Copernicus Marine (CMEMS) |
| 3 | Wind speed | ERA5 (ECMWF) |
| 4 | Elevation (DEM) | SRTM via GEE |

- Input shape: `(11 years, 4 channels, 256, 256)`
- Expected improvement over Phase 1 baseline

---

## 📁 Project Structure

```
DakhlaWatch/
│
├── README.md
├── requirements.txt
├── config.yaml                        ← all settings (AOI, years, model params)
├── verify_setup.py                    ← checks environment + GPU before starting
├── dashboard.py                       ← Streamlit dashboard, run standalone (streamlit run dashboard.py)
│
├── data/
│   ├── DakhlaWatch_yearly/            ← Phase 1 — annual NDWI composites (GEE exports)
│   │   ├── ndwi_2017.tif
│   │   ├── ndwi_2018.tif
│   │   ├── ...
│   │   └── ndwi_2025.tif
│   │
│   ├── DakhlaWatch_monthly/           ← Phase 2 — monthly NDWI composites (GEE exports)
│   │   ├── dakhla_2017_01.tif
│   │   ├── dakhla_2017_02.tif
│   │   ├── ...
│   │   └── dakhla_2025_12.tif
│   │
│   ├── auxiliary/                     ← supporting environmental datasets (used in Phase 3)
│   │   ├── cmems_waves.nc             ← wave height (CMEMS, 2017–2025)
│   │   ├── era5_wind.nc               ← wind speed & pressure (ERA5, 2017–2026)
│   │   └── srtm_dakhla.tif            ← elevation DEM (SRTM 30m)
│   │
│   └── processed/                     ← generated by preprocessing notebooks
│       ├── phase1_dataset.npz
│       ├── phase2_dataset.npz
│       ├── phase3_dataset.npz
│       ├── best_model_p1.pth
│       ├── best_model_p2.pth
│       ├── best_model_p3.pth
│       └── hero_shoreline_change.png  ← 2017→2025 change map (presentation visual)
│
├── gee/
│   ├── 01_check_scenes.js             ← diagnostic: count clean scenes per month/year
│   ├── 02_export_yearly.js            ← export annual NDWI composites (Phase 1)
│   └── 03_export_monthly.js           ← export monthly NDWI composites (Phase 2)
│
├── notebooks/
│   ├── 00_shared/
│   │   ├── convlstm.ipynb             ← shared ConvLSTM architecture
│   │   └── data_exploration.ipynb     ← visualize raw GeoTIFFs, check AOI coverage
│   │
│   ├── 01_yearly_composites/          ← Phase 1
│   │   ├── 01_preprocess.ipynb        ← yearly GeoTIFFs → phase1_dataset.npz
│   │   ├── 02_train.ipynb             ← train ConvLSTM on yearly data
│   │   └── 03_evaluate.ipynb          ← metrics, SHAP maps, projections
│   │
│   ├── 02_monthly_composites/         ← Phase 2
│   │   ├── 01_preprocess.ipynb        ← monthly GeoTIFFs → phase2_dataset.npz
│   │   ├── 02_train.ipynb             ← train ConvLSTM on monthly data
│   │   └── 03_evaluate.ipynb          ← compare with Phase 1 results
│   │
│   ├── 03_multivariate/               ← Phase 3 — NDWI + waves/wind/DEM combined
│   │   ├── 01_preprocess.ipynb        ← merge NDWI with waves, wind, elevation → phase3_dataset.npz
│   │   ├── 02_train.ipynb             ← train model with extra input channels
│   │   └── 03_evaluate.ipynb          ← does adding waves/wind/elevation improve prediction?
│   │
│   └── 04_comparison/
│       └── results_comparison.ipynb   ← yearly vs monthly vs multivariate, side by side
│
└── docs/
    ├── technical_report.pdf           ← full written report (submitted to jury)
    └── presentation_slides.pdf        ← 10-slide jury presentation
```

---

## 🚀 Quickstart

### 1. Clone the repository

```bash
git clone https://github.com/abdelnahimy/DakhlaWatch.git
cd DakhlaWatch
```

### 2. Install dependencies

```bash
pip install earthengine-api rasterio numpy torch streamlit
```

> ⚠️ If you have multiple Python versions, use:
> `C:\Python314\python.exe -m pip install earthengine-api`

### 3. Authenticate with Google Earth Engine

```bash
python -c "import ee; ee.Authenticate()"
```

This opens a browser — log in with your Google account and paste the token back into the terminal.

### 4. Export annual NDWI composites to Google Drive

```bash
python gee/gee_data.py
```

This exports **11 GeoTIFF files** (one per year, 2015–2025) to a `DakhlaWatch/` folder in your Google Drive. Each file is an annual cloud-free median NDWI composite at 10m resolution covering the Dakhla AOI (~1–2 GB total).

> ⏱ Export runs on GEE servers — takes 20–40 minutes. Monitor progress with:
> ```python
> import ee; ee.Initialize(project="your-project-id")
> for t in ee.batch.Task.list()[:11]: print(t.status()['description'], '->', t.status()['state'])
> ```

Once all tasks show `COMPLETED`, download the `DakhlaWatch/` folder from Google Drive into `data/DakhlaWatch/`.

### 5. Preprocess the data

```bash
python src/01_preprocess.py
```

Outputs:
- `data/processed/dataset.npz` — ready-to-train NumPy arrays `(11, 1, 256, 256)`
- `data/processed/hero_shoreline_change.png` — your hero visualization

### 6. Train the model

```bash
python src/02_convlstm_model.py
```

Outputs:
- `data/processed/best_model.pth` — saved model checkpoint
- Training loss printed every 10 epochs (~15 minutes on CPU, ~3 min on GPU)

### 7. Run the dashboard

```bash
streamlit run src/dashboard.py
```

Opens at `http://localhost:8501`

---

## 📊 Data Sources

### Phase 1 (Active)

| Source | What | Cost | Link |
|---|---|---|---|
| Copernicus / ESA | Sentinel-2 L2A optical (10m, 2015–2025) | Free | [dataspace.copernicus.eu](https://dataspace.copernicus.eu) |
| Google Earth Engine | Cloud processing + annual NDWI export | Free (academic) | [earthengine.google.com](https://earthengine.google.com) |

### Phase 2 (Planned)

| Source | What | Cost | Link |
|---|---|---|---|
| Copernicus Marine (CMEMS) | Wave height, storm surge records | Free | [marine.copernicus.eu](https://marine.copernicus.eu) |
| ERA5 (ECMWF) | Historical wind & weather (1940–present) | Free | [cds.climate.copernicus.eu](https://cds.climate.copernicus.eu) |
| SRTM via GEE | 30m digital elevation model | Free | [earthengine.google.com](https://earthengine.google.com) |

**Total data cost: €0**

---

## 🛰️ Study Area

The Area of Interest (AOI) covers the full Dakhla peninsula:

```
Bounding box (WGS84):
  West:  -16.10°
  East:  -15.60°
  South:  23.50°
  North:  24.20°
```

Three focus zones within the AOI:

| Zone | Priority | Risk (2026) | Rationale |
|---|---|---|---|
| Atlantic Port (north tip) | 🔴 Highest | HIGH | €1.2B investment, direct Atlantic exposure |
| Village de Pêche de Lassarga (south tip) | 🟡 High | MODERATE | Low-lying, community livelihood |

---

## 📈 Results (placeholder — update after training)

| Metric | Value |
|---|---|
| Test IoU (2024–2025) | TBD after training |
| Mean Absolute Shoreline Error | TBD (target: < 25m) |
| F1 Score (water/land) | TBD |
| vs. Linear baseline improvement | TBD |
| Projected retreat at Port by 2040 | TBD |

> Replace this table with your actual results after running `src/03_evaluate.py`

---

## 🔬 Key References

1. **ConvLSTM methodology:**
   *Development of a ConvLSTM-Net Model for Coastal Erosion Hazard Prediction* — ETASR, Vol. 16, Issue 3, June 2026

2. **Shoreline change + ML (Louisiana study — methodological inspiration):**
   *Spatiotemporal Shoreline Change Assessment and Machine Learning Projections for Coastal Louisiana* — ScienceDirect, 2026
   *(Uses Landsat + GEE + NDWI + DSAS + ML — same pipeline adapted for Sentinel-2 and Dakhla)*

3. **Morocco shoreline precedent:**
   *Monitoring Shoreline Evolution on Morocco's Northern Atlantic Coast Using Remote Sensing and DSAS* — Sustainable Marine Structures, 2025

4. **Morocco + GEE flood paper:**
   *Leveraging Advanced Machine Learning Algorithms and GIS Powered by Google Earth Engine for Smart Biophysical Flood Vulnerability Assessment — Tangier-Assilah Prefecture, Morocco* — ScienceDirect, May 2026

5. **Multi-source remote sensing for coastal monitoring:**
   *Remote Sensing in Coastal Erosion Monitoring: Multi-Source Data Fusion and Deep Learning Approaches* — Frontiers in Marine Science, 2026

---

## 🌐 Live Dashboard

> 🚀 [dakhlawatch.streamlit.app](https://dakhlawatch.streamlit.app) ← deploy yours here after training

---

## 👤 Author

**[Your Name]**
Student — [Your University / Department]
Competing at Let's Challenge 11.0 · October 29, 2026
EST Dakhla, Ibnou Zohr University · Morocco

---

## 📄 License

This project is open source under the [MIT License](LICENSE).
Satellite data © ESA / Copernicus Programme — free for research and educational use.

---

## 🙏 Acknowledgements

- **ESA Copernicus Programme** for free Sentinel-2 data covering Morocco's Atlantic coast since 2014
- **Google Earth Engine** for free academic cloud processing via Python API
- **Let's Challenge** organizing committee — EST Dakhla & ENSA Kenitra — for creating this platform
- The researchers behind the June 2026 ConvLSTM coastal erosion paper for the methodological foundation
- The Louisiana shoreline study authors for the NDWI + GEE + ML pipeline inspiration

---

<div align="center">

*Built for Let's Challenge 11.0 · "Artificial Intelligence for Climate Change"*
*Dakhla, Morocco · October 2026*

🌊

</div>
