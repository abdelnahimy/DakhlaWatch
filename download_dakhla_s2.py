"""
DakhlaWatch AI — Copernicus Data Space Ecosystem (CDSE) Bulk Downloader
=========================================================================
Downloads Sentinel-2 L2A products directly from Copernicus (not Google
Earth Engine) for the Dakhla AOI, 2015-06 -> 2026-06.

SETUP (one-time):
  1. Create a free account: https://dataspace.copernicus.eu
  2. pip install requests

NOTE ON TILES:
  Unlike GEE, this downloads raw per-tile products — it does NOT
  auto-mosaic split tiles for you. Since Dakhla straddles a tile
  boundary, you'll get 2 files per date. Merge them afterward with
  rasterio (merge snippet included at the bottom, commented out).

Run:
  python download_dakhla_s2.py
"""

import requests
import time
import os

# ── 1. CREDENTIALS ────────────────────────────────────────────────
USERNAME = "abdeljalilnahimy0@gmail.com"   # <-- fill in
PASSWORD = "Abdeljalil@2026"            # <-- fill in

# ── 2. STUDY AREA & DATE RANGE ────────────────────────────────────
AOI_WKT = "POLYGON((-16.10 23.50, -15.60 23.50, -15.60 24.20, -16.10 24.20, -16.10 23.50))"
START_DATE = "2015-06-27"
END_DATE   = "2026-06-30"
MAX_CLOUD_COVER = 20  # percent

OUTPUT_DIR = "data/DakhlaWatch/raw"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 3. AUTHENTICATION ─────────────────────────────────────────────
def get_access_token(username, password):
    url = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
    data = {
        "client_id": "cdse-public",
        "username": username,
        "password": password,
        "grant_type": "password",
    }
    r = requests.post(url, data=data)
    r.raise_for_status()
    return r.json()["access_token"]


# ── 4. SEARCH CATALOGUE (OData API) ───────────────────────────────
def search_products(start_date, end_date, aoi_wkt, max_cloud):
    url = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
    filter_str = (
        f"Collection/Name eq 'SENTINEL-2' "
        f"and OData.CSC.Intersects(area=geography'SRID=4326;{aoi_wkt}') "
        f"and ContentDate/Start gt {start_date}T00:00:00.000Z "
        f"and ContentDate/Start lt {end_date}T00:00:00.000Z "
        f"and Attributes/OData.CSC.DoubleAttribute/any(att:att/Name eq 'cloudCover' "
        f"and att/OData.CSC.DoubleAttribute/Value le {max_cloud}) "
        f"and contains(Name,'MSIL2A')"  # L2A only
    )
    params = {"$filter": filter_str, "$orderby": "ContentDate/Start asc", "$top": 1000}

    products = []
    next_url, next_params = url, params
    while next_url:
        r = requests.get(next_url, params=next_params)
        r.raise_for_status()
        data = r.json()
        products.extend(data.get("value", []))
        next_url = data.get("@odata.nextLink")
        next_params = None  # nextLink already includes query params
        print(f"  fetched {len(products)} products so far...")

    return products


# ── 5. DOWNLOAD ────────────────────────────────────────────────────
def download_product(product_id, product_name, token, out_dir):
    url = f"https://zipper.dataspace.copernicus.eu/odata/v1/Products({product_id})/$value"
    headers = {"Authorization": f"Bearer {token}"}
    out_path = os.path.join(out_dir, f"{product_name}.zip")

    if os.path.exists(out_path):
        print(f"  already downloaded: {product_name}")
        return

    with requests.get(url, headers=headers, stream=True) as r:
        r.raise_for_status()
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
    print(f"  downloaded: {product_name}")


# ── 6. MAIN ────────────────────────────────────────────────────────
def main():
    print("Authenticating with Copernicus Data Space Ecosystem...")
    token = get_access_token(USERNAME, PASSWORD)
    token_time = time.time()

    print("Searching catalogue for Dakhla AOI...")
    products = search_products(START_DATE, END_DATE, AOI_WKT, MAX_CLOUD_COVER)
    print(f"Found {len(products)} products matching criteria.\n")

    for i, p in enumerate(products):
        # tokens expire after ~10 min — refresh if needed
        if time.time() - token_time > 540:
            token = get_access_token(USERNAME, PASSWORD)
            token_time = time.time()

        print(f"[{i+1}/{len(products)}] {p['Name']}")
        try:
            download_product(p["Id"], p["Name"], token, OUTPUT_DIR)
        except requests.HTTPError as e:
            print(f"  FAILED: {e}")
        time.sleep(1)  # be polite to the API

    print("\nDone. Files saved to:", OUTPUT_DIR)
    print("Reminder: your AOI spans 2 MGRS tiles — merge same-date pairs with rasterio.merge before NDWI extraction.")


if __name__ == "__main__":
    main()


# ── OPTIONAL: merge same-date tile pairs after download ────────────
# from rasterio.merge import merge
# import rasterio
#
# def merge_tiles(tile_paths, output_path):
#     srcs = [rasterio.open(p) for p in tile_paths]
#     mosaic, transform = merge(srcs)
#     meta = srcs[0].meta.copy()
#     meta.update({"height": mosaic.shape[1], "width": mosaic.shape[2], "transform": transform})
#     with rasterio.open(output_path, "w", **meta) as dst:
#         dst.write(mosaic)
