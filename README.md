# 🌊 DakhlaWatch AI
### AI-Powered 6-Month Coastal Erosion Forecasting · Dakhla Atlantic Coast, Morocco

> *Submitted to **Let's Challenge 11.0** — International Competition on Innovation and Invention*
> *Theme: Artificial Intelligence for Climate Change · October 29, 2026 · EST Dakhla, Ibnou Zohr University*

---

![Python](https://img.shields.io/badge/Python-3.14-blue?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?style=flat-square&logo=streamlit)
![Data](https://img.shields.io/badge/Data-Copernicus%20Sentinel--2-003247?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![Status](https://img.shields.io/badge/Phase%202-Trained%20%26%20Evaluated-brightgreen?style=flat-square)

---

## 📌 Overview

**DakhlaWatch AI** is a deep learning system that monitors and forecasts coastal erosion risk along the Dakhla peninsula on Morocco's Atlantic coast. It combines 9+ years of free Sentinel-2 satellite imagery (2015–2026) with a ConvLSTM neural network to generate shoreline change maps and predict shoreline position and erosion risk **6 months into the future, directly** — the model outputs all 6 future months in a single forward pass rather than compounding a step-by-step rollout.

The system is designed as a decision-support tool for local authorities, specifically targeting the **Dakhla Atlantic Port** — a €1.2 billion infrastructure investment currently under construction — and the **Village de Pêche de Lassarga** fishing community, both of which face documented and growing coastal erosion risk. Long-range projections (2030–2050) were deliberately scoped out of this submission — see [Known Limitations](#-known-limitations--honest-scope) for why.

### Why Dakhla?

Dakhla sits on a narrow peninsula fully exposed to Atlantic swell on three sides. The city is simultaneously:
- Home to Morocco's most ambitious port project (1.3km marine bridge, 650 hectares, opening 2027)
- A major fishing economy (sardines, octopus) dependent on stable shorelines
- Strategically positioned in the Dakhla-Oued Eddahab region, where climate resilience planning is urgent

---

## 🎯 What the System Does

```
Sentinel-2 L2A imagery (2015–2026) via Google Earth Engine Python API
        ↓
   Monthly NDWI composites + cloud-quality filtering
        ↓
   Water/land mask extraction per month
        ↓
   ConvLSTM encoder (6 input months) → multi-output decoder (6 target months)
        ↓
   6-month-ahead shoreline forecast, all months predicted in one pass
        ↓
   6-month erosion risk score per coastal zone
        ↓
   Interactive risk dashboard + alert system
```

**Key outputs:**
- Shoreline change map for Dakhla (2015 → 2026)
- AI-predicted shoreline position for each of the next 6 months, from one forward pass
- Erosion risk score for the next 6 months per coastal zone (Atlantic Port / Village de Pêche de Lassarga)
- Traffic-light alert system (🟢 STABLE / 🟡 MODERATE / 🔴 HIGH)
- *(Not yet implemented — see Roadmap)* SHAP explainability maps, long-range 2030/2040/2050 projections

---

## 🧠 Model Architecture

The core model is a **ConvLSTM encoder + multi-output convolutional decoder**, based on:

> *"Development of a ConvLSTM-Net Model for Coastal Erosion Hazard Prediction"*
> — Engineering, Technology & Applied Science Research (ETASR), Vol. 16, Issue 3, June 2026

Unlike standard LSTMs that process sequences of vectors, ConvLSTM replaces all linear operations with convolutions — allowing it to simultaneously capture **spatial patterns** (where the coastline is) and **temporal patterns** (how it moves over time).

The decoder outputs **6 channels in a single forward pass** — one probability map per future month — rather than predicting one month and feeding that prediction back in as input for the next. This avoids compounding errors over a multi-step rollout, at the cost of a fixed 6-month horizon.

| Phase | Data | Architecture | Params |
|---|---|---|---|
| Phase 1 — Annual | ~36 samples (patch-augmented) | 2-layer, 16 hidden channels | ~75K |
| Phase 2 — Monthly, 6-month forecast | 83 sequences (66 train / 8 val / 9 test), no patch augmentation | 2-layer ConvLSTM, 32 hidden channels + 6-channel multi-output decoder | 116,726 |
| Phase 2 — Monthly, 12-month test | 77 sequences (61 train / 7 val / 9 test), no patch augmentation | Identical architecture, 12-channel decoder | ~116,850 (est.) — rejected, see Known Limitations |

**Why no patch augmentation in Phase 2:** patch augmentation (splitting each 256×256 image into overlapping smaller tiles) was tested to increase sample count, but degraded results — most likely because many patches on this narrow peninsula land entirely in open ocean or entirely inland, with no shoreline in them at all, diluting the training signal. The full-image, non-augmented dataset (83 sequences) currently gives the best validated results. A shoreline-fraction filter for patch extraction is a planned follow-up (see Roadmap), not yet implemented.

**Training strategy:**
- Chronological train / val / test split by first target month (never random) — no leakage across folds
- Loss: **Dice + BCE combined**, averaged equally across all 6 predicted months (BCE alone lets the model collapse to predicting all-water or all-land under class imbalance; Dice directly penalizes that)
- Optimizer: AdamW, weight decay 1e-3
- Dropout 0.3 between ConvLSTM layers
- Early stopping (patience=15) instead of fixed epoch count
- Trained on Kaggle (T4/P100 GPU) — see `03_convlstm_model_monthly_6month_kaggle.ipynb`, which auto-detects the Kaggle environment and local paths alike

---

## 📈 Results — Phase 2 (Reportable, Jury-Facing)

Evaluated on 9 held-out test sequences (first target months 2025-05 through 2026-01), each covering 6 forecasted months. Compared against a **persistence baseline** (naively predicting "no change" — copying the last known month forward for all 6 steps), which is a deliberately strong baseline since month-to-month coastline change is naturally small.

| Horizon step | Model IoU | Persistence IoU | Model F1 | Persistence F1 |
|---|---|---|---|---|
| t+1 month | 0.971 | 0.966 | 0.985 | 0.982 |
| t+2 months | 0.971 | 0.966 | 0.985 | 0.982 |
| t+3 months | 0.971 | 0.965 | 0.985 | 0.981 |
| t+4 months | 0.986 | 0.980 | 0.993 | 0.989 |
| t+5 months | 0.987 | 0.978 | 0.993 | 0.989 |
| t+6 months | 0.985 | 0.978 | 0.992 | 0.989 |

**The model beats the persistence baseline on both IoU and F1 at all 6 horizon steps.** This is reported per-step rather than as a single averaged number deliberately, so that no individual weak step is hidden behind a favorable average.

> **Note on MAE:** an MAE comparison against persistence was also computed but isn't reported as a headline metric here — it compares the model's thresholded probability output against persistence's raw continuous NDWI value, which structurally favors the model and isn't an apples-to-apples comparison. IoU/F1 (binary mask vs. binary mask) are the fair comparison and are what's reported above.

> **Sample size caveat:** the test set is 9 sequences. The direction of the result (model beats persistence, consistently, across all 6 steps) is a real and repeatable finding, but exact margins should be treated as indicative rather than statistically precise given how few test months are available.

### Phase 1 — Annual Composites (Pipeline Validation)

| Metric | Value |
|---|---|
| Test IoU | 0.9888 |
| Test F1 | 0.9944 |
| Test MAE | 0.0239 |

> **Read these numbers as a pipeline smoke test, not a competing result to Phase 2 — for two specific reasons:**
> 1. **Test set size is 1 sample** (predicting the single held-out year, 2025, from a 5-year input window). A single test sample means these numbers confirm the pipeline runs end-to-end and produces sane output — they carry no statistical weight, and a different single test year could easily give a different score.
> 2. **No persistence baseline was computed for Phase 1.** Unlike Phase 2, there's no "does the model beat naively copying last year forward" check here, so on their own these numbers can't establish that the model learned anything beyond what a trivial baseline would get. This is a design gap in the Phase 1 notebook, not evidence the model is unskilled — it's simply unmeasured.
>
> Phase 1 also still uses the **autoregressive 2030/2040/2050 rollout** that was deliberately dropped from Phase 2 for the reasons in [Known Limitations](#-known-limitations--honest-scope) (compounding error over an unvalidated multi-decade horizon). Any 2030+ figures produced by the Phase 1 notebook inherit that same limitation and are not part of this submission's reported results.
>
> **Bottom line:** Phase 1's role in this project is what it was designed for — proving the GEE → preprocessing → ConvLSTM → evaluation pipeline works before committing to Phase 2's denser, better-validated monthly data. Phase 2 (with its persistence-baseline comparison, per-horizon-step evaluation, and 12-month test as a scope check) is the model this submission stands behind.

---

## ⚠️ Known Limitations & Honest Scope

Documented here deliberately, so the jury sees these as understood trade-offs rather than gaps discovered later:

1. **Fixed 6-month horizon, not decade-scale — and this was empirically tested, not just assumed.** An earlier version of this project attempted 2030/2040/2050 projections via autoregressive rollout (repeatedly feeding the model's own predictions back in as input for hundreds of steps). That approach was dropped: the underlying 1-month model didn't even reliably beat persistence at 1 step, so extrapolating it 20+ years compounded an unvalidated model over an enormous horizon.

   A 12-month direct multi-output variant (same architecture, same training recipe, retrained on 77 sequences with the target window doubled) was also built and evaluated as a direct test of whether the horizon could be safely extended. It could not: val loss roughly doubled (0.157 vs. 0.073), and the model **lost to the persistence baseline on IoU and F1 at all 12 horizon steps**, including t+1 — where the 6-month model wins. This is a genuine capacity/data limit, not a horizon-length technicality: doubling the output horizon with the same ~116K-parameter model and ~60-70 training sequences diluted what each step could learn, rather than simply degrading gracefully at longer horizons. The 6-month model remains the validated, reportable result; the 12-month test is retained here as evidence for why the horizon is scoped where it is, not extended further.
2. **Small dataset.** 83 usable sequences total after quality filtering — deep learning results on this scale should be read as a validated proof of concept, not a large-sample statistical guarantee.
3. **Residual cloud contamination.** The quality filter drops months below 55% detected water coverage, which catches severe cloud cover, but some months just above that threshold (observed in June–September) still show visible atmospheric streaking that likely adds some label noise the model has to learn around.
4. **Patch augmentation not currently used.** Tested, made results worse for the reason above — noted here so it doesn't look like an oversight.

---

## 🗺️ Development Phases

### ✅ Phase 1 — Annual Composites (Pipeline Validation)
Validated the full pipeline end-to-end on yearly NDWI composites.
- Input: yearly `ndwi_YYYY.tif` files (2015–2025)
- Patch augmentation: 9 overlapping 128×128 patches per image → ~36 samples
- **Status:** pipeline validated; not used for reportable metrics

### ✅ Phase 2 — Monthly Composites, 6-Month Direct Forecast (Reportable Results)
- Input: monthly `ndwi_YYYYMM.tif` files (129 files, 2015–2026; 121 pass quality filtering)
- 83 valid 6-input / 6-target sequences (no patch augmentation — see rationale above)
- Prediction target: **shoreline position + risk score for all 6 upcoming months, in one forward pass**
- **Status:** trained, evaluated, beats persistence baseline on all 6 steps — see Results

### 🔜 Phase 3 — Multi-Variable (Not Started)
Extend the model with additional environmental channels:

| Channel | Variable | Source |
|---|---|---|
| 1 | NDWI (water index) | Sentinel-2 via GEE |
| 2 | Max wave height | Copernicus Marine (CMEMS) |
| 3 | Wind speed | ERA5 (ECMWF) |
| 4 | Elevation (DEM) | SRTM via GEE |

**Status:** planned only, not implemented — not part of this submission's reported results.

---

## 🛣️ Roadmap (Post-Submission / If Time Allows)

- [ ] Shoreline-fraction filter for patch extraction, to retry patch augmentation without diluting training signal with shoreline-free patches
- [ ] SHAP explainability maps (currently referenced as a planned feature, not yet built)
- [ ] Sentinel-1 SAR fusion to recover the 8 cloud-dropped months and close remaining temporal gaps
- [ ] Phase 3 multi-variable model (wave height, wind, elevation) — likely a prerequisite for any horizon extension beyond 6 months, given the 12-month NDWI-only test below did not hold up
- [ ] Long-range (2030+) projection, once a longer-horizon architecture is separately validated rather than extrapolated from the 6-month model
- [x] ~~Test whether the forecast horizon can be safely extended past 6 months~~ — tested at 12 months; rejected (see Known Limitations). Revisit only alongside Phase 3 additional input channels, not with NDWI alone.
- [ ] Live Streamlit dashboard deployment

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
│   │   ├── ndwi_2015.tif
│   │   ├── ...
│   │   └── ndwi_2025.tif
│   │
│   ├── DakhlaWatch_monthly/             ← Phase 2 monthly NDWI GeoTIFFs (GEE exports)
│   │   ├── ndwi_201510.tif
│   │   ├── ...
│   │   └── ndwi_202606.tif
│   │
│   ├── auxiliary/                       ← Phase 3 environmental datasets (not yet used)
│   │   ├── cmems_waves.nc
│   │   ├── era5_wind.nc
│   │   └── srtm_dakhla.tif
│   │
│   └── processed/                       ← generated outputs (do not edit manually)
│       ├── phase2_dataset_6month.npz    ← preprocessed 6-in / 6-out sequences
│       ├── best_model_p2_6month.pth     ← best Phase 2 checkpoint
│       └── p2_6month_*.png              ← evaluation figures (metrics, forecasts, predictions)
│
├── gee/
│   ├── gee_data_yearly.py               ← GEE Python API: export annual NDWI composites
│   └── gee_data_monthly.py              ← GEE Python API: export monthly NDWI composites
│
├── notebooks/
│   ├── 00_data_exploration.ipynb                        ← visualize raw GeoTIFFs, check AOI + tile coverage
│   │
│   ├── 01_yearly_composites/                            ← Phase 1
│   │   ├── 01_preprocess.ipynb
│   │   ├── 02_train.ipynb
│   │   └── 03_evaluate.ipynb
│   │
│   ├── 02_monthly_composites/                           ← Phase 2 (reportable results)
│   │   ├── 02_preprocess_monthly.ipynb                  ← monthly GeoTIFFs → phase2_dataset_6month.npz
│   │   ├── 03_convlstm_model_monthly_6month_kaggle.ipynb← train on Kaggle GPU (or locally)
│   │   ├── 04_evaluate_monthly.ipynb                    ← per-horizon-step metrics vs. persistence, forecast, risk zones
│   │   │
│   │   ├── 02_preprocess_monthly_12month.ipynb          ← 12-month variant → phase2_dataset_12month.npz
│   │   ├── 03_convlstm_model_monthly_12month_kaggle.ipynb← train the 12-month test model
│   │   └── 04_evaluate_monthly_12month.ipynb            ← 12-month evaluation (rejected — see Known Limitations)
│   │
│   ├── 03_multivariate/                                 ← Phase 3 (not started)
│   │   ├── 01_preprocess.ipynb
│   │   ├── 02_train.ipynb
│   │   └── 03_evaluate.ipynb
│   │
│   └── 04_comparison/
│       └── results_comparison.ipynb                     ← Phase 1 vs. Phase 2 (6-month) vs. Phase 2 (12-month) side-by-side
│
└── docs/
    ├── technical_report.pdf             ← full written report (submitted to jury)
    └── presentation_slides.pdf          ← jury presentation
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

**Phase 2 — monthly:**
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

**Phase 2 (reportable results):**
```
notebooks/02_monthly_composites/02_preprocess_monthly.ipynb
notebooks/02_monthly_composites/03_convlstm_model_monthly_6month_kaggle.ipynb   ← run on Kaggle for free GPU
notebooks/02_monthly_composites/04_evaluate_monthly.ipynb
```

For step 2 specifically: upload `phase2_dataset_6month.npz` as a Kaggle Dataset ("Add Data"), set Settings → Accelerator → GPU (T4 x2 or P100), then run top to bottom. The notebook auto-detects the Kaggle environment and adjusts paths automatically — no manual editing needed.

### 7. Launch the dashboard

```bash
streamlit run dashboard.py
```

Opens at `http://localhost:8501`

> **Status:** dashboard not yet built against the Phase 2 6-month model — see Roadmap.

---

## 📊 Data Sources

| Source | What | Phase | Cost | Link |
|---|---|---|---|---|
| Copernicus / ESA | Sentinel-2 L2A (10m, 2015–2026) | 1 & 2 | Free | [dataspace.copernicus.eu](https://dataspace.copernicus.eu) |
| Google Earth Engine | Cloud processing + NDWI export | 1 & 2 | Free (academic) | [earthengine.google.com](https://earthengine.google.com) |
| Copernicus Marine (CMEMS) | Wave height, storm surge | 3 (not started) | Free | [marine.copernicus.eu](https://marine.copernicus.eu) |
| ERA5 (ECMWF) | Wind speed & pressure (1940–present) | 3 (not started) | Free | [cds.climate.copernicus.eu](https://cds.climate.copernicus.eu) |
| SRTM via GEE | 30m digital elevation model | 3 (not started) | Free | [earthengine.google.com](https://earthengine.google.com) |

**Total data cost: €0**

**Resolution note:** Phase 1 and 2 (the reportable results) use 10m Sentinel-2 imagery — meaningfully finer than the 30m Landsat resolution used in most comparable published coastal-monitoring studies. If Phase 3 later blends in SRTM (30m) for elevation, that resolution advantage claim should be scoped to the NDWI/shoreline data specifically, not the combined multi-variable dataset.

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

Two priority coastal zones, both included in the Phase 2 6-month risk assessment:

| Zone | Priority | Rationale |
|---|---|---|
| Atlantic Port (north tip) | 🔴 Highest | €1.2B investment, direct Atlantic exposure. Construction began July 2022 (visible in NDWI imagery) |
| Village de Pêche de Lassarga (south tip) | 🟡 High | Low-lying, community livelihood |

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

> Not yet deployed — planned once the Phase 2 model is wired into `dashboard.py` (see Roadmap).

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
