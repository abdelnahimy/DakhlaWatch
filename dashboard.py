# """
# DakhlaWatch AI — Streamlit Dashboard
# =====================================
# Run: streamlit run dashboard.py
# """

# import os
# import numpy as np
# import torch
# import torch.nn as nn
# import rasterio
# from skimage.transform import resize
# import matplotlib.pyplot as plt
# import matplotlib.patches as mpatches
# import streamlit as st
# from matplotlib.colors import LinearSegmentedColormap

# # ── Page config ───────────────────────────────────────────────────
# st.set_page_config(
#     page_title="DakhlaWatch AI",
#     page_icon="🌊",
#     layout="wide",
#     initial_sidebar_state="expanded",
# )

# # ── Custom CSS ────────────────────────────────────────────────────
# st.markdown("""
# <style>
#   @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=Space+Grotesk:wght@500;700&display=swap');

#   html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

#   .main { background: #0a1628; color: #e8edf5; }

#   .hero-title {
#     font-family: 'Space Grotesk', sans-serif;
#     font-size: 3rem;
#     font-weight: 700;
#     color: #38bdf8;
#     letter-spacing: -1px;
#     margin-bottom: 0;
#   }
#   .hero-sub {
#     font-size: 1.1rem;
#     color: #7fb3d3;
#     margin-top: 4px;
#   }
#   .metric-card {
#     background: #0f2137;
#     border: 1px solid #1e3a5f;
#     border-radius: 12px;
#     padding: 1.2rem 1.5rem;
#     text-align: center;
#   }
#   .metric-value {
#     font-family: 'Space Grotesk', sans-serif;
#     font-size: 2.2rem;
#     font-weight: 700;
#     color: #38bdf8;
#   }
#   .metric-label {
#     font-size: 0.8rem;
#     color: #7fb3d3;
#     text-transform: uppercase;
#     letter-spacing: 1px;
#     margin-top: 4px;
#   }
#   .risk-high     { color: #f87171; font-weight: 700; font-size: 1.1rem; }
#   .risk-moderate { color: #fbbf24; font-weight: 700; font-size: 1.1rem; }
#   .risk-stable   { color: #34d399; font-weight: 700; font-size: 1.1rem; }
#   .section-header {
#     font-family: 'Space Grotesk', sans-serif;
#     font-size: 1.4rem;
#     font-weight: 700;
#     color: #e8edf5;
#     border-left: 4px solid #38bdf8;
#     padding-left: 12px;
#     margin: 2rem 0 1rem 0;
#   }
#   .zone-card {
#     background: #0f2137;
#     border: 1px solid #1e3a5f;
#     border-radius: 10px;
#     padding: 1rem 1.2rem;
#     margin-bottom: 0.8rem;
#   }
#   .stSlider > div > div > div { background: #38bdf8 !important; }
#   footer { visibility: hidden; }
# </style>
# """, unsafe_allow_html=True)

# # ── Constants ─────────────────────────────────────────────────────
# DATA_DIR    = "data/DakhlaWatch"
# OUT_DIR     = "data/processed"
# YEARS       = list(range(2015, 2026))
# IMG_SIZE    = 256
# SEQ_LEN     = 5
# NDWI_THRESH = 0.0

# # ── ConvLSTM Model (must match training) ─────────────────────────
# class ConvLSTMCell(nn.Module):
#     def __init__(self, in_channels, hidden_channels, kernel_size=3):
#         super().__init__()
#         self.hidden_channels = hidden_channels
#         self.conv = nn.Conv2d(
#             in_channels + hidden_channels,
#             4 * hidden_channels,
#             kernel_size, padding=kernel_size // 2
#         )
#     def forward(self, x, h, c):
#         i, f, g, o = self.conv(torch.cat([x, h], 1)).chunk(4, 1)
#         c_ = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
#         return torch.sigmoid(o) * torch.tanh(c_), c_
#     def init_hidden(self, B, H, W, dev):
#         z = lambda: torch.zeros(B, self.hidden_channels, H, W, device=dev)
#         return z(), z()

# class DakhlaConvLSTM(nn.Module):
#     def __init__(self, in_channels=1, hidden=64):
#         super().__init__()
#         self.cell1 = ConvLSTMCell(in_channels, hidden)
#         self.cell2 = ConvLSTMCell(hidden, hidden)
#         self.cell3 = ConvLSTMCell(hidden, hidden)
#         self.decoder = nn.Sequential(
#             nn.Conv2d(hidden, 32, 3, padding=1), nn.ReLU(),
#             nn.Conv2d(32, 1, 1), nn.Sigmoid()
#         )
#     def forward(self, x):
#         B, T, C, H, W = x.shape
#         h1,c1 = self.cell1.init_hidden(B,H,W,x.device)
#         h2,c2 = self.cell2.init_hidden(B,H,W,x.device)
#         h3,c3 = self.cell3.init_hidden(B,H,W,x.device)
#         for t in range(T):
#             h1,c1 = self.cell1(x[:,t],h1,c1)
#             h2,c2 = self.cell2(h1,h2,c2)
#             h3,c3 = self.cell3(h2,h3,c3)
#         return self.decoder(h3)

# # ── Data loading (cached) ─────────────────────────────────────────
# @st.cache_data
# def load_ndwi_stack():
#     arrays = []
#     for year in YEARS:
#         path = os.path.join(DATA_DIR, f"ndwi_{year}.tif")
#         with rasterio.open(path) as src:
#             arr = src.read(1).astype(np.float32)
#         arr = np.nan_to_num(arr, nan=0.0)
#         arrays.append(resize(arr, (IMG_SIZE, IMG_SIZE), anti_aliasing=True).astype(np.float32))
#     stack = np.array(arrays)
#     ndwi_min, ndwi_max = stack.min(), stack.max()
#     norm = (stack - ndwi_min) / (ndwi_max - ndwi_min + 1e-8)
#     thresh = (NDWI_THRESH - ndwi_min) / (ndwi_max - ndwi_min + 1e-8)
#     binary = (norm > thresh).astype(np.float32)
#     water_pct = [b.mean() * 100 for b in binary]
#     return norm, binary, water_pct, ndwi_min, ndwi_max

# @st.cache_resource
# def load_model():
#     device = torch.device("cpu")
#     model  = DakhlaConvLSTM().to(device)
#     ckpt   = os.path.join(OUT_DIR, "best_model.pth")
#     if os.path.exists(ckpt):
#         model.load_state_dict(torch.load(ckpt, map_location=device))
#         model.eval()
#         return model, True
#     return model, False

# @st.cache_data
# def generate_projections(_model, ndwi_norm):
#     device = torch.device("cpu")
#     # Build initial sequence from last 5 years of data
#     seq_np = ndwi_norm[-SEQ_LEN:][:, np.newaxis, :, :]  # (5,1,256,256)
#     seq    = torch.tensor(seq_np, dtype=torch.float32).unsqueeze(0).to(device)  # (1,5,1,256,256)

#     projections = {}
#     save_years  = [2030, 2040, 2050]

#     with torch.no_grad():
#         for yr in range(2026, 2051):
#             pred = _model(seq)
#             if yr in save_years:
#                 projections[yr] = pred.cpu().squeeze().numpy()
#             seq = torch.cat([seq[:, 1:], pred.unsqueeze(1)], dim=1)

#     return projections

# @st.cache_data
# def compute_metrics():
#     data_path = os.path.join(OUT_DIR, "dataset.npz")
#     if not os.path.exists(data_path):
#         return None
#     return np.load(data_path)

# # ── Helper functions ──────────────────────────────────────────────
# def risk_info(loss_pct):
#     if loss_pct < 5:   return "🟢 STABLE",   "risk-stable"
#     if loss_pct < 15:  return "🟡 MODERATE",  "risk-moderate"
#     return                    "🔴 HIGH",      "risk-high"

# def zone_water_loss(zone_mask, baseline, projection):
#     base = baseline[zone_mask].mean()
#     proj = (projection > 0.5).astype(float)[zone_mask].mean()
#     if base == 0: return 0.0
#     return max(0.0, (base - proj) / base * 100)

# def make_ndwi_fig(arr, title, cmap='RdYlBu'):
#     fig, ax = plt.subplots(figsize=(5, 5), facecolor='#0a1628')
#     ax.imshow(arr, cmap=cmap, vmin=0, vmax=1)
#     ax.set_title(title, color='#e8edf5', fontsize=11, fontweight='bold', pad=8)
#     ax.axis('off')
#     fig.tight_layout(pad=0.5)
#     return fig

# def make_change_fig(baseline, current, title):
#     change = current.astype(float) - baseline.astype(float)
#     cmap   = LinearSegmentedColormap.from_list("erosion", ["#f87171","#fbbf24","#34d399"])
#     fig, ax = plt.subplots(figsize=(5, 5), facecolor='#0a1628')
#     ax.imshow(change, cmap=cmap, vmin=-1, vmax=1)
#     ax.set_title(title, color='#e8edf5', fontsize=11, fontweight='bold', pad=8)
#     ax.axis('off')
#     fig.tight_layout(pad=0.5)
#     return fig

# # ── Load data ─────────────────────────────────────────────────────
# data_ready  = all(os.path.exists(os.path.join(DATA_DIR, f"ndwi_{y}.tif")) for y in YEARS)
# model_ready = os.path.exists(os.path.join(OUT_DIR, "best_model.pth"))

# # ── SIDEBAR ───────────────────────────────────────────────────────
# with st.sidebar:
#     st.markdown("### 🌊 DakhlaWatch AI")
#     st.markdown("*Coastal Risk Monitoring · Dakhla, Morocco*")
#     st.divider()

#     st.markdown("**Navigation**")
#     page = st.radio("", [
#         "🏠 Overview",
#         "🗺️ Shoreline Explorer",
#         "🔮 Future Projections",
#         "🚦 Risk Alerts",
#         "📊 Model Metrics",
#     ], label_visibility="collapsed")

#     st.divider()
#     st.markdown("**System Status**")
#     st.markdown(f"{'✅' if data_ready  else '⏳'} Satellite data")
#     st.markdown(f"{'✅' if model_ready else '⏳'} Trained model")

#     st.divider()
#     st.markdown("**Study Area**")
#     st.markdown("📍 Dakhla Peninsula, Morocco")
#     st.markdown("📅 2015 – 2025")
#     st.markdown("🛰️ Sentinel-2 · 10m res.")
#     st.markdown("🧠 ConvLSTM · 3-layer")

#     st.divider()
#     st.caption("Built for Let's Challenge 11.0\nOctober 2026 · EST Dakhla")

# # ── HERO HEADER ───────────────────────────────────────────────────
# st.markdown('<p class="hero-title">🌊 DakhlaWatch AI</p>', unsafe_allow_html=True)
# st.markdown('<p class="hero-sub">AI-Powered Coastal Erosion Monitoring · Dakhla Atlantic Coast, Morocco</p>', unsafe_allow_html=True)
# st.divider()

# # ── PAGE: OVERVIEW ────────────────────────────────────────────────
# if page == "🏠 Overview":

#     col1, col2, col3, col4 = st.columns(4)
#     with col1:
#         st.markdown('<div class="metric-card"><div class="metric-value">11</div><div class="metric-label">Years of Data</div></div>', unsafe_allow_html=True)
#     with col2:
#         st.markdown('<div class="metric-card"><div class="metric-value">10m</div><div class="metric-label">Resolution</div></div>', unsafe_allow_html=True)
#     with col3:
#         st.markdown('<div class="metric-card"><div class="metric-value">2050</div><div class="metric-label">Projection Horizon</div></div>', unsafe_allow_html=True)
#     with col4:
#         st.markdown('<div class="metric-card"><div class="metric-value">€1.2B</div><div class="metric-label">Port at Risk</div></div>', unsafe_allow_html=True)

#     st.markdown('<p class="section-header">Project Overview</p>', unsafe_allow_html=True)
#     st.markdown("""
#     **DakhlaWatch AI** monitors and predicts coastal erosion risk along the Dakhla peninsula
#     using 11 years of Sentinel-2 satellite imagery processed through Google Earth Engine.

#     A **ConvLSTM neural network** learns spatiotemporal shoreline dynamics from annual NDWI composites
#     and projects future shoreline positions through **2030, 2040, and 2050**.

#     The system specifically monitors the **Dakhla Atlantic Port** — a €1.2 billion infrastructure
#     investment currently under construction — whose northern perimeter faces documented erosion risk.
#     """)

#     st.markdown('<p class="section-header">Pipeline</p>', unsafe_allow_html=True)
#     st.code("""
# Sentinel-2 imagery (2015–2025) via Google Earth Engine Python API
#         ↓
# Annual NDWI median composite  (11 GeoTIFFs, ~1–2 GB total)
#         ↓
# Shoreline extraction  (water/land boundary per year)
#         ↓
# ConvLSTM training  (spatiotemporal prediction — Phase 1)
#         ↓
# Future projections  (2030 / 2040 / 2050)
#         ↓
# Risk alerts per coastal zone  (🟢 STABLE / 🟡 MODERATE / 🔴 HIGH)
#     """, language="text")

#     st.markdown('<p class="section-header">Focus Zones</p>', unsafe_allow_html=True)
#     z1, z2, z3 = st.columns(3)
#     with z1:
#         st.markdown('<div class="zone-card"><b>🏗️ Atlantic Port (North)</b><br><small>Priority: 🔴 HIGHEST<br>€1.2B investment · Direct Atlantic exposure</small></div>', unsafe_allow_html=True)
#     with z2:
#         st.markdown('<div class="zone-card"><b>🌊 Bay Lagoon (East)</b><br><small>Priority: 🟡 HIGH<br>Tourism economy · Thin sandy barriers</small></div>', unsafe_allow_html=True)
#     with z3:
#         st.markdown('<div class="zone-card"><b>🐟 Fishing Port (South)</b><br><small>Priority: 🟡 HIGH<br>Low-lying · Community livelihood</small></div>', unsafe_allow_html=True)

# # ── PAGE: SHORELINE EXPLORER ──────────────────────────────────────
# elif page == "🗺️ Shoreline Explorer":
#     st.markdown('<p class="section-header">Shoreline Explorer (2015–2025)</p>', unsafe_allow_html=True)

#     if not data_ready:
#         st.warning("⏳ Waiting for GEE exports to complete. Place `ndwi_YYYY.tif` files in `data/DakhlaWatch/` to continue.")
#         st.stop()

#     ndwi_norm, binary, water_pct, _, _ = load_ndwi_stack()

#     # Year slider
#     year = st.slider("Select year", min_value=2015, max_value=2025, value=2020, step=1)
#     idx  = YEARS.index(year)

#     col1, col2 = st.columns(2)
#     with col1:
#         st.pyplot(make_ndwi_fig(ndwi_norm[idx], f"NDWI Composite {year}", cmap='RdYlBu'))
#     with col2:
#         st.pyplot(make_ndwi_fig(binary[idx], f"Water/Land Mask {year}", cmap='Blues'))

#     # Water coverage trend
#     st.markdown('<p class="section-header">Water Coverage Trend</p>', unsafe_allow_html=True)

#     fig, ax = plt.subplots(figsize=(12, 4), facecolor='#0a1628')
#     ax.set_facecolor('#0f2137')
#     ax.plot(YEARS, water_pct, marker='o', linewidth=2.5, color='#38bdf8', markersize=8, zorder=3)
#     ax.fill_between(YEARS, water_pct, alpha=0.15, color='#38bdf8')
#     ax.axvline(year, color='#fbbf24', linestyle='--', linewidth=1.5, label=f'Selected: {year}')
#     for yr, pct in zip(YEARS, water_pct):
#         ax.annotate(f"{pct:.1f}%", (yr, pct), textcoords="offset points",
#                     xytext=(0, 10), ha='center', fontsize=8, color='#7fb3d3')
#     ax.set_xlabel('Year', color='#7fb3d3', fontsize=11)
#     ax.set_ylabel('Water Coverage (%)', color='#7fb3d3', fontsize=11)
#     ax.tick_params(colors='#7fb3d3')
#     ax.set_xticks(YEARS)
#     for spine in ax.spines.values(): spine.set_color('#1e3a5f')
#     ax.grid(True, alpha=0.15, color='#38bdf8')
#     ax.legend(facecolor='#0f2137', labelcolor='#e8edf5')
#     fig.tight_layout()
#     st.pyplot(fig)

#     # 10-year change map
#     st.markdown('<p class="section-header">Shoreline Change vs 2015 Baseline</p>', unsafe_allow_html=True)
#     st.pyplot(make_change_fig(binary[0], binary[idx], f"Change 2015 → {year}  |  🔴 Erosion  ·  🟡 Stable  ·  🟢 Accretion"))

# # ── PAGE: FUTURE PROJECTIONS ──────────────────────────────────────
# elif page == "🔮 Future Projections":
#     st.markdown('<p class="section-header">AI Shoreline Projections (2030 / 2040 / 2050)</p>', unsafe_allow_html=True)

#     if not data_ready:
#         st.warning("⏳ Data not ready. Run the GEE export first.")
#         st.stop()
#     if not model_ready:
#         st.warning("⏳ Model not trained yet. Run `03_convlstm_model.ipynb` first.")
#         st.stop()

#     ndwi_norm, binary, water_pct, _, _ = load_ndwi_stack()
#     model, loaded = load_model()

#     if not loaded:
#         st.error("Could not load model checkpoint.")
#         st.stop()

#     with st.spinner("Generating projections..."):
#         projections = generate_projections(model, ndwi_norm)

#     proj_year = st.select_slider("Select projection year", options=[2030, 2040, 2050], value=2030)

#     col1, col2, col3 = st.columns(3)
#     with col1:
#         st.pyplot(make_ndwi_fig(binary[0],  "Baseline 2015", cmap='Blues'))
#     with col2:
#         proj_bin = (projections[proj_year] > 0.5).astype(float)
#         st.pyplot(make_ndwi_fig(proj_bin, f"Projected {proj_year}", cmap='Blues'))
#     with col3:
#         st.pyplot(make_change_fig(binary[0], proj_bin, f"Change 2015 → {proj_year}"))

#     # Water coverage comparison
#     st.markdown('<p class="section-header">Water Coverage: Historical vs Projected</p>', unsafe_allow_html=True)

#     all_years  = YEARS + [2030, 2040, 2050]
#     all_values = water_pct + [
#         (projections[2030] > 0.5).mean() * 100,
#         (projections[2040] > 0.5).mean() * 100,
#         (projections[2050] > 0.5).mean() * 100,
#     ]

#     fig, ax = plt.subplots(figsize=(13, 4), facecolor='#0a1628')
#     ax.set_facecolor('#0f2137')
#     ax.plot(YEARS,             water_pct,        marker='o', linewidth=2.5, color='#38bdf8',  markersize=7, label='Historical')
#     ax.plot([2025,2030,2040,2050],
#             [water_pct[-1]] + [all_values[-3], all_values[-2], all_values[-1]],
#             marker='s', linewidth=2, color='#f87171', linestyle='--', markersize=7, label='Projected')
#     ax.axvline(2025.5, color='#fbbf24', linestyle=':', linewidth=1.5, alpha=0.7)
#     ax.text(2025.7, max(all_values)*0.98, 'Projection →', color='#fbbf24', fontsize=9)
#     ax.set_xlabel('Year', color='#7fb3d3', fontsize=11)
#     ax.set_ylabel('Water Coverage (%)', color='#7fb3d3', fontsize=11)
#     ax.tick_params(colors='#7fb3d3')
#     for spine in ax.spines.values(): spine.set_color('#1e3a5f')
#     ax.grid(True, alpha=0.15, color='#38bdf8')
#     ax.legend(facecolor='#0f2137', labelcolor='#e8edf5', fontsize=11)
#     fig.tight_layout()
#     st.pyplot(fig)

# # ── PAGE: RISK ALERTS ─────────────────────────────────────────────
# elif page == "🚦 Risk Alerts":
#     st.markdown('<p class="section-header">Coastal Zone Risk Assessment</p>', unsafe_allow_html=True)

#     if not data_ready or not model_ready:
#         st.warning("⏳ Data or model not ready.")
#         st.stop()

#     ndwi_norm, binary, water_pct, _, _ = load_ndwi_stack()
#     model, loaded = load_model()
#     if not loaded:
#         st.error("Model checkpoint not found.")
#         st.stop()

#     with st.spinner("Computing risk scores..."):
#         projections = generate_projections(model, ndwi_norm)

#     H, W = IMG_SIZE, IMG_SIZE
#     zones = {
#         "🏗️ Atlantic Port (North)": np.zeros((H,W), dtype=bool),
#         "🌊 Bay Lagoon (East)"    : np.zeros((H,W), dtype=bool),
#         "🐟 Fishing Port (South)" : np.zeros((H,W), dtype=bool),
#     }
#     zones["🏗️ Atlantic Port (North)"][:60,  :]   = True
#     zones["🌊 Bay Lagoon (East)"]   [:, 180:]    = True
#     zones["🐟 Fishing Port (South)"][200:,  :]   = True

#     proj_yr = st.select_slider("Projection horizon", [2030, 2040, 2050], value=2040)

#     st.markdown(f"### Risk at {proj_yr} vs 2015 Baseline")
#     cols = st.columns(3)

#     for col, (zone_name, zone_mask) in zip(cols, zones.items()):
#         loss  = zone_water_loss(zone_mask, binary[0], projections[proj_yr])
#         label, css = risk_info(loss)
#         with col:
#             st.markdown(f"""
#             <div class="zone-card" style="text-align:center;">
#               <div style="font-size:1.1rem;font-weight:700;color:#e8edf5;margin-bottom:8px">{zone_name}</div>
#               <div class="{css}">{label}</div>
#               <div style="color:#7fb3d3;font-size:0.9rem;margin-top:6px">Water loss: <b>{loss:.1f}%</b></div>
#             </div>
#             """, unsafe_allow_html=True)

#     # Full timeline table
#     st.markdown('<p class="section-header">Risk Timeline</p>', unsafe_allow_html=True)

#     rows = []
#     for zone_name, zone_mask in zones.items():
#         row = {"Zone": zone_name}
#         for yr in [2030, 2040, 2050]:
#             loss = zone_water_loss(zone_mask, binary[0], projections[yr])
#             label, _ = risk_info(loss)
#             row[str(yr)] = f"{label} ({loss:.1f}%)"
#         rows.append(row)

#     import pandas as pd
#     df = pd.DataFrame(rows).set_index("Zone")
#     st.dataframe(df, use_container_width=True)

# # ── PAGE: MODEL METRICS ───────────────────────────────────────────
# elif page == "📊 Model Metrics":
#     st.markdown('<p class="section-header">Model Performance</p>', unsafe_allow_html=True)

#     dataset = compute_metrics()

#     if dataset is None:
#         st.warning("⏳ Run `02_preprocess.ipynb` and `03_convlstm_model.ipynb` first.")
#         st.stop()

#     if not model_ready:
#         st.warning("⏳ Model not trained yet.")
#         st.stop()

#     from sklearn.metrics import f1_score, jaccard_score

#     ndwi_norm, binary, _, _, _ = load_ndwi_stack()
#     model, loaded = load_model()

#     X_test = torch.tensor(dataset["X_test"], dtype=torch.float32)
#     y_test = dataset["y_test"].squeeze()

#     with torch.no_grad():
#         pred_prob = model(X_test).squeeze().numpy()

#     pred_mask  = (pred_prob > 0.5).astype(int)
#     true_flat  = y_test.flatten().astype(int)
#     pred_flat  = pred_mask.flatten()

#     iou = jaccard_score(true_flat, pred_flat, zero_division=0)
#     f1  = f1_score(true_flat, pred_flat, zero_division=0)
#     mae = float(np.mean(np.abs(y_test - pred_prob)))

#     col1, col2, col3 = st.columns(3)
#     with col1:
#         st.markdown(f'<div class="metric-card"><div class="metric-value">{iou:.3f}</div><div class="metric-label">IoU Score</div></div>', unsafe_allow_html=True)
#     with col2:
#         st.markdown(f'<div class="metric-card"><div class="metric-value">{f1:.3f}</div><div class="metric-label">F1 Score</div></div>', unsafe_allow_html=True)
#     with col3:
#         st.markdown(f'<div class="metric-card"><div class="metric-value">{mae:.3f}</div><div class="metric-label">MAE</div></div>', unsafe_allow_html=True)

#     st.markdown('<p class="section-header">Prediction vs Ground Truth (2025)</p>', unsafe_allow_html=True)

#     col1, col2, col3 = st.columns(3)
#     with col1:
#         st.pyplot(make_ndwi_fig(y_test.astype(float), "Ground Truth 2025", cmap='Blues'))
#     with col2:
#         st.pyplot(make_ndwi_fig(pred_mask.reshape(IMG_SIZE, IMG_SIZE).astype(float), "Predicted 2025", cmap='Blues'))
#     with col3:
#         diff = np.abs(y_test - pred_prob.reshape(IMG_SIZE, IMG_SIZE))
#         st.pyplot(make_ndwi_fig(diff, "Absolute Error", cmap='hot'))

#     st.markdown('<p class="section-header">Model Architecture</p>', unsafe_allow_html=True)
#     st.code("""
# Input:  (Batch, T=5, Channels=1, H=256, W=256)
#         ↓
#    ConvLSTMCell Layer 1  (64 hidden channels)
#         ↓
#    ConvLSTMCell Layer 2  (64 hidden channels)
#         ↓
#    ConvLSTMCell Layer 3  (64 hidden channels)
#         ↓
#    Conv2D Decoder  (64 → 32 → 1 channel)
#         ↓
#    Sigmoid activation
#         ↓
# Output: (Batch, 1, H=256, W=256)  — water probability map
#     """, language="text")

#     n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
#     st.markdown(f"**Trainable parameters:** `{n_params:,}`")
#     st.markdown("**Loss:** Binary Cross-Entropy &nbsp;|&nbsp; **Optimizer:** AdamW (lr=1e-3) &nbsp;|&nbsp; **Epochs:** 80")
#     st.markdown("**Split:** 2015–2022 train / 2023 val / 2024–2025 test *(chronological)*")

"""
DakhlaWatch AI — Coastal Risk Monitoring Dashboard
====================================================
Streamlit dashboard for the Phase 1 (annual composites) ConvLSTM model.

Run with:
    streamlit run dashboard.py

Expects (relative to this file, per project structure in README):
    data/processed/dataset_p1.npz
    data/processed/best_model_p1.pth
"""

import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.metrics import f1_score, jaccard_score

# ──────────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DakhlaWatch AI",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "processed")
DATASET_PATH = os.path.join(DATA_DIR, "dataset_p1.npz")
MODEL_PATH = os.path.join(DATA_DIR, "best_model_p1.pth")

TARGET_YEARS = list(range(2026, 2051))
SAVE_YEARS = [2030, 2040, 2050]

ZONE_DEFS = {
    "Atlantic Port (N)": dict(rows=(0, 60), cols=(0, 256), color="#e74c3c"),
    "Bay Lagoon (E)": dict(rows=(0, 256), cols=(180, 256), color="#3498db"),
    "Fishing Port (S)": dict(rows=(200, 256), cols=(0, 256), color="#2ecc71"),
}


# ──────────────────────────────────────────────────────────────────────────
# Model architecture — must match notebooks/02_train.ipynb exactly
# ──────────────────────────────────────────────────────────────────────────
class ConvLSTMCell(nn.Module):
    def __init__(self, in_channels, hidden_channels, kernel_size=3):
        super().__init__()
        self.hidden_channels = hidden_channels
        pad = kernel_size // 2
        self.conv = nn.Conv2d(in_channels + hidden_channels, 4 * hidden_channels, kernel_size, padding=pad)

    def forward(self, x, h, c):
        i, f, g, o = self.conv(torch.cat([x, h], dim=1)).chunk(4, dim=1)
        c_next = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h_next = torch.sigmoid(o) * torch.tanh(c_next)
        return h_next, c_next

    def init_hidden(self, B, H, W, device):
        return (
            torch.zeros(B, self.hidden_channels, H, W, device=device),
            torch.zeros(B, self.hidden_channels, H, W, device=device),
        )


class DakhlaConvLSTM(nn.Module):
    def __init__(self, in_channels=1, hidden=64):
        super().__init__()
        self.cell1 = ConvLSTMCell(in_channels, hidden)
        self.cell2 = ConvLSTMCell(hidden, hidden)
        self.cell3 = ConvLSTMCell(hidden, hidden)
        self.decoder = nn.Sequential(
            nn.Conv2d(hidden, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 1, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        B, T, C, H, W = x.shape
        h1, c1 = self.cell1.init_hidden(B, H, W, x.device)
        h2, c2 = self.cell2.init_hidden(B, H, W, x.device)
        h3, c3 = self.cell3.init_hidden(B, H, W, x.device)
        for t in range(T):
            h1, c1 = self.cell1(x[:, t], h1, c1)
            h2, c2 = self.cell2(h1, h2, c2)
            h3, c3 = self.cell3(h2, h3, c3)
        return self.decoder(h3)


# ──────────────────────────────────────────────────────────────────────────
# Cached loaders
# ──────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading ConvLSTM model...")
def load_model(model_path):
    if not os.path.exists(model_path):
        return None
    model = DakhlaConvLSTM().to(DEVICE)
    state = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    return model


@st.cache_data(show_spinner="Loading dataset...")
def load_dataset(dataset_path):
    if not os.path.exists(dataset_path):
        return None
    data = np.load(dataset_path)
    return {
        "X_train": data["X_train"],
        "y_train": data["y_train"],
        "X_test": data["X_test"],
        "y_test": data["y_test"],
    }


@st.cache_data(show_spinner="Computing test-set metrics...")
def compute_metrics(_model, X_test, y_test):
    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        pred_prob = _model(X_test_t).cpu().squeeze().numpy()
    true_mask = np.squeeze(y_test)
    pred_mask = (pred_prob > 0.5).astype(np.float32)

    y_true_flat = true_mask.flatten().astype(int)
    y_pred_flat = pred_mask.flatten().astype(int)

    iou = jaccard_score(y_true_flat, y_pred_flat, zero_division=0)
    f1 = f1_score(y_true_flat, y_pred_flat, zero_division=0)
    mae = float(np.mean(np.abs(true_mask - pred_prob)))
    return iou, f1, mae, pred_prob, true_mask


@st.cache_data(show_spinner="Generating shoreline projections to 2050...")
def run_projections(_model, X_test):
    current_seq = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
    projections = {}
    with torch.no_grad():
        for future_year in TARGET_YEARS:
            pred = _model(current_seq)
            if future_year in SAVE_YEARS:
                projections[future_year] = pred.cpu().squeeze().numpy()
            current_seq = torch.cat([current_seq[:, 1:], pred.unsqueeze(1)], dim=1)
    return projections


def zone_water_loss(zone_mask, baseline, projection):
    base_water = baseline[zone_mask].mean()
    proj_water = (projection > 0.5).astype(float)[zone_mask].mean()
    if base_water == 0:
        return 0.0
    return max(0.0, (base_water - proj_water) / base_water * 100)


def risk_label(loss_pct):
    if loss_pct < 5:
        return "🟢 STABLE", "#2ecc71"
    if loss_pct < 15:
        return "🟡 MODERATE", "#f1c40f"
    return "🔴 HIGH", "#e74c3c"


def build_zone_masks(H=256, W=256):
    masks = {}
    for name, d in ZONE_DEFS.items():
        m = np.zeros((H, W), dtype=bool)
        r0, r1 = d["rows"]
        c0, c1 = d["cols"]
        m[r0:r1, c0:c1] = True
        masks[name] = m
    return masks


# ──────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌊 DakhlaWatch AI")
    st.caption("Coastal Risk Monitoring — Dakhla Atlantic Coast, Morocco")
    st.markdown("---")
    st.markdown("**Phase 1 — Annual Composites**")
    st.caption("Pipeline validation model. Treat metrics as a smoke test, not final results — Phase 2 (monthly) will provide headline numbers.")
    st.markdown("---")
    st.markdown("**Data paths expected:**")
    st.code(f"{DATASET_PATH}\n{MODEL_PATH}", language="text")
    st.markdown("---")
    st.caption("Built for Let's Challenge 11.0 · Artificial Intelligence for Climate Change")


# ──────────────────────────────────────────────────────────────────────────
# Load everything
# ──────────────────────────────────────────────────────────────────────────
model = load_model(MODEL_PATH)
dataset = load_dataset(DATASET_PATH)

st.title("🌊 DakhlaWatch AI")
st.subheader("AI-Powered Coastal Risk Monitoring — Dakhla Atlantic Coast")

if model is None or dataset is None:
    st.error(
        "Model or dataset not found. Make sure the following files exist relative to `dashboard.py`:\n\n"
        f"- `{os.path.relpath(MODEL_PATH)}`\n"
        f"- `{os.path.relpath(DATASET_PATH)}`\n\n"
        "Run the Phase 1 preprocessing and training notebooks first "
        "(`01_preprocess.ipynb` → `02_train.ipynb`), then relaunch the dashboard."
    )
    st.stop()

iou, f1, mae, pred_prob, true_mask = compute_metrics(model, dataset["X_test"], dataset["y_test"])
projections = run_projections(model, dataset["X_test"])
baseline_2015 = dataset["X_train"][0, 0, 0]
baseline_bin = (baseline_2015 > 0.5).astype(np.float32)
zone_masks = build_zone_masks(*baseline_bin.shape)


# ──────────────────────────────────────────────────────────────────────────
# Tabs
# ──────────────────────────────────────────────────────────────────────────
tab_overview, tab_metrics, tab_projections, tab_risk = st.tabs(
    ["📌 Overview", "📊 Model Performance", "🗺️ Shoreline Projections", "🚨 Risk Zones"]
)

# ---- Overview -------------------------------------------------------------
with tab_overview:
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown(
            """
            **DakhlaWatch AI** monitors and predicts coastal erosion risk along the Dakhla
            peninsula using a ConvLSTM neural network trained on Sentinel-2 satellite imagery.

            This dashboard shows results from the **Phase 1 (annual composites)** model —
            trained on yearly NDWI composites (2017–2025) to validate the end-to-end pipeline.
            """
        )
        st.info(
            "Phase 1 uses ~36 patch-augmented training samples and is a **pipeline smoke test**. "
            "Phase 2 (monthly composites, ~900+ samples) will provide the reportable, jury-facing results."
        )
    with col2:
        st.metric("Test IoU", f"{iou:.3f}")
        st.metric("Test F1", f"{f1:.3f}")
        st.metric("Test MAE", f"{mae:.3f}")

    st.markdown("#### Priority Coastal Zones")
    zc1, zc2, zc3 = st.columns(3)
    zc1.markdown("🔴 **Atlantic Port (N)**\n\n€1.2B port investment, highest exposure")
    zc2.markdown("🔵 **Bay Lagoon (E)**\n\nSheltered, lower wave exposure")
    zc3.markdown("🟢 **Fishing Port (S)**\n\nVillage de Pêche de Lassarga, low-lying")

# ---- Metrics ---------------------------------------------------------------
with tab_metrics:
    st.markdown("### Test Set Performance (2025 prediction)")
    m1, m2, m3 = st.columns(3)
    m1.metric("IoU (Jaccard)", f"{iou:.4f}")
    m2.metric("F1 Score", f"{f1:.4f}")
    m3.metric("MAE (probability)", f"{mae:.4f}")

    st.markdown("### Predicted vs. Ground Truth (2025)")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(true_mask, cmap="Blues", vmin=0, vmax=1)
    axes[0].set_title("Ground Truth 2025")
    axes[1].imshow(pred_prob, cmap="Blues", vmin=0, vmax=1)
    axes[1].set_title("Predicted Probability")
    diff = np.abs(true_mask - pred_prob)
    axes[2].imshow(diff, cmap="Reds", vmin=0, vmax=1)
    axes[2].set_title(f"Absolute Error (MAE={mae:.3f})")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    st.pyplot(fig)

    st.caption(
        "⚠️ With only ~9 test patches, these metrics are indicative only. "
        "A persistence baseline (predicting 'no change') should be checked before trusting IoU/F1 gains."
    )

# ---- Projections ------------------------------------------------------------
with tab_projections:
    st.markdown("### Autoregressive Shoreline Projections")
    year = st.select_slider("Projection year", options=SAVE_YEARS, value=2030)

    proj_bin = (projections[year] > 0.5).astype(np.float32)
    water_pct = proj_bin.mean() * 100
    baseline_pct = baseline_bin.mean() * 100
    delta = water_pct - baseline_pct

    c1, c2, c3 = st.columns(3)
    c1.metric("Baseline water % (2015)", f"{baseline_pct:.1f}%")
    c2.metric(f"Projected water % ({year})", f"{water_pct:.1f}%", delta=f"{delta:.1f} pts")
    c3.metric("Years projected", f"{year - 2025}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(baseline_bin, cmap="Blues", vmin=0, vmax=1)
    axes[0].set_title(f"Baseline 2015\nWater: {baseline_pct:.1f}%", fontweight="bold")
    axes[1].imshow(proj_bin, cmap="Blues", vmin=0, vmax=1)
    axes[1].set_title(f"Projected {year}\nWater: {water_pct:.1f}%", fontweight="bold")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("### All Projections (2030 / 2040 / 2050)")
    fig2, axes2 = plt.subplots(1, 4, figsize=(20, 5))
    plots = {
        "Baseline 2015": baseline_bin,
        "Projected 2030": (projections[2030] > 0.5).astype(np.float32),
        "Projected 2040": (projections[2040] > 0.5).astype(np.float32),
        "Projected 2050": (projections[2050] > 0.5).astype(np.float32),
    }
    for ax, (title, img) in zip(axes2, plots.items()):
        ax.imshow(img, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(f"{title}\nWater: {img.mean()*100:.1f}%", fontweight="bold")
        ax.axis("off")
    plt.tight_layout()
    st.pyplot(fig2)

    st.caption(
        "Autoregressive projection: each year's prediction becomes input for the next, "
        "so uncertainty compounds — treat 2050 as directional, not precise."
    )

# ---- Risk Zones --------------------------------------------------------------
with tab_risk:
    st.markdown("### Coastal Risk Assessment by Zone")
    risk_year = st.select_slider("Assessment year", options=SAVE_YEARS, value=2030, key="risk_year")

    cols = st.columns(len(zone_masks))
    for col, (zone_name, mask) in zip(cols, zone_masks.items()):
        loss = zone_water_loss(mask, baseline_bin, projections[risk_year])
        label, color = risk_label(loss)
        with col:
            st.markdown(
                f"""
                <div style="border:2px solid {color}; border-radius:10px; padding:16px; text-align:center;">
                    <h4 style="margin:0;">{zone_name}</h4>
                    <p style="font-size:1.6em; margin:8px 0;">{label}</p>
                    <p style="margin:0; color:gray;">Water loss: {loss:.1f}%</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### Risk Evolution Across All Zones")
    rows = []
    for zone_name, mask in zone_masks.items():
        for yr in SAVE_YEARS:
            loss = zone_water_loss(mask, baseline_bin, projections[yr])
            label, _ = risk_label(loss)
            rows.append({"Zone": zone_name, "Year": yr, "Water Loss %": round(loss, 1), "Risk": label})
    st.dataframe(rows, use_container_width=True, hide_index=True)

    st.markdown(f"### Erosion / Accretion Map — {risk_year}")
    proj_bin = (projections[risk_year] > 0.5).astype(np.float32)
    change = proj_bin - baseline_bin

    fig3, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(change, cmap="RdYlGn", vmin=-1, vmax=1)
    ax.axhline(60, color="white", linestyle="--", linewidth=1.5, alpha=0.8)
    ax.axhline(200, color="white", linestyle="--", linewidth=1.5, alpha=0.8)
    ax.axvline(180, color="white", linestyle="--", linewidth=1.5, alpha=0.8)
    ax.text(128, 30, "Atlantic Port", color="white", ha="center", fontsize=10, fontweight="bold")
    ax.text(215, 130, "Lagoon", color="white", ha="center", fontsize=9, fontweight="bold", rotation=90)
    ax.text(128, 228, "Fishing Port", color="white", ha="center", fontsize=10, fontweight="bold")
    ax.set_title(f"Change vs. 2015 Baseline — {risk_year}", fontweight="bold")
    ax.axis("off")
    st.pyplot(fig3)
    st.caption("🔴 Red = erosion (water gained over land) · 🟢 Green = accretion (land gained) · Yellow = stable")