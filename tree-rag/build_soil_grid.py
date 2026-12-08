"""Build data/soil_grid.npz: topsoil (0-30 cm) of all Sindh from the ISRIC SoilGrids WCS, on a 0.01 degree grid.

Run from the tree-rag folder (venv active), once:
    py build_soil_grid.py

What it does
  1. Downloads, for 5 properties x 3 depths, 1 degree tiles of Sindh from the ISRIC WCS (about 450 small requests).
     Every tile is saved in data/soil_cache/, so a second run (after an interruption) skips what is already there.
  2. Averages the 250 m pixels that have data into 0.01 degree cells (about 1 km), then the three depths into one
     0-30 cm value (weighted by layer thickness: 5, 10 and 15 cm).
  3. Writes data/soil_grid.npz (a few MB) and prints a summary and three test points.

The WCS marks pixels without data (water, built-up land) with the value 0, so a pH below 3.0 is treated as
"no data" (a real pH is never that low here). The same mask is used for the other properties.
After the build the server reads only this file: soil no longer needs the ISRIC REST service.
Needs rasterio and numpy (both installed). No language model. Data: ISRIC SoilGrids, CC BY 4.0.
"""
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np
import rasterio
import requests

URL = "https://maps.isric.org/mapserv"
CRS = "http://www.opengis.net/def/crs/EPSG/0/4326"
FORMAT = "image/tiff"
PROPS = {"phh2o": "ph", "clay": "clay", "sand": "sand", "silt": "silt", "soc": "soc"}
DEPTHS = {"0-5cm": 5, "5-15cm": 10, "15-30cm": 15}  # label -> thickness in cm
PH_MIN_RAW = 30  # stored pH x 10: below this the pixel has no data

WEST, SOUTH, STEP = 66.5, 23.5, 0.01
LON_EDGES = [66.5, 67.5, 68.5, 69.5, 70.5, 71.5]
LAT_EDGES = [23.5, 24.5, 25.5, 26.5, 27.5, 28.5, 29.0]
NCOLS = round((LON_EDGES[-1] - WEST) / STEP)
NROWS = round((LAT_EDGES[-1] - SOUTH) / STEP)
CACHE = os.path.join("data", "soil_cache")
OUT = os.path.join("data", "soil_grid.npz")
WORKERS = 3
RETRIES = 4

TILES = [
    (LON_EDGES[i], LAT_EDGES[j], LON_EDGES[i + 1], LAT_EDGES[j + 1])
    for i in range(len(LON_EDGES) - 1) for j in range(len(LAT_EDGES) - 1)
]


def tile_path(prop, depth, tile):
    west, south, _east, _north = tile
    return os.path.join(CACHE, f"{prop}_{depth}_{west}_{south}.tif")


def download(job):
    prop, depth, tile = job
    path = tile_path(prop, depth, tile)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return job, None
    west, south, east, north = tile
    params = [
        ("map", f"/map/{prop}.map"), ("SERVICE", "WCS"), ("VERSION", "2.0.1"), ("REQUEST", "GetCoverage"),
        ("COVERAGEID", f"{prop}_{depth}_mean"), ("FORMAT", FORMAT),
        ("SUBSET", f"long({west},{east})"), ("SUBSET", f"lat({south},{north})"),
        ("SUBSETTINGCRS", CRS), ("OUTPUTCRS", CRS),
    ]
    last = None
    for attempt in range(RETRIES):
        if attempt:
            time.sleep(3 * attempt)
        try:
            response = requests.get(URL, params=params, timeout=(8, 120))
            kind = response.headers.get("Content-Type", "").lower()
            if response.ok and "tiff" in kind and response.content:
                with open(path + ".part", "wb") as file:
                    file.write(response.content)
                os.replace(path + ".part", path)
                return job, None
            last = f"HTTP {response.status_code} {kind}: {response.text[:150]!r}"
        except requests.RequestException as error:
            last = f"{type(error).__name__}: {error}"
    return job, last


def read_tile(prop, depth, tile):
    with rasterio.open(tile_path(prop, depth, tile)) as src:
        return src.read(1), src.transform


def combine_depths(per_depth):
    """Thickness-weighted mean of the depth layers, ignoring layers without data."""
    numerator = np.zeros((NROWS, NCOLS))
    denominator = np.zeros((NROWS, NCOLS))
    for depth, grid in per_depth.items():
        has = ~np.isnan(grid)
        numerator += np.where(has, grid, 0.0) * DEPTHS[depth]
        denominator += has * DEPTHS[depth]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denominator > 0, numerator / denominator, np.nan)


def to_int16(grid):
    return np.where(np.isnan(grid), -1, np.round(grid * 10)).astype(np.int16)


def main():
    os.makedirs(CACHE, exist_ok=True)
    jobs = [(prop, depth, tile) for prop in PROPS for depth in DEPTHS for tile in TILES]
    print(f"{len(jobs)} tiles to have in {CACHE} ({WORKERS} at a time). Tiles already there are skipped.")
    failed = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for done, (job, error) in enumerate(pool.map(download, jobs), 1):
            if error:
                failed.append((job, error))
                print(f"  FAILED {job[0]} {job[1]} tile {job[2][:2]}: {error}")
            if done % 25 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} done, {time.time() - started:.0f} s")
    if failed:
        sys.exit(f"{len(failed)} tile(s) failed. Run the script again: finished tiles are kept and only these are retried.")

    per_property = {key: {} for key in PROPS.values()}
    cells_with_data = None
    for depth in DEPTHS:
        count = np.zeros(NROWS * NCOLS)
        sums = {key: np.zeros(NROWS * NCOLS) for key in PROPS.values()}
        for tile in TILES:
            arrays, transform = {}, None
            for prop, key in PROPS.items():
                arrays[key], transform = read_tile(prop, depth, tile)
            shapes = {a.shape for a in arrays.values()}
            if len(shapes) != 1:
                sys.exit(f"Layers of tile {tile} have different sizes: {shapes}")
            mask = arrays["ph"] >= PH_MIN_RAW
            rows, cols = np.nonzero(mask)
            if not rows.size:
                continue
            x = transform.c + (cols + 0.5) * transform.a + (rows + 0.5) * transform.b
            y = transform.f + (cols + 0.5) * transform.d + (rows + 0.5) * transform.e
            cell_col = np.floor((x - WEST) / STEP).astype(int)
            cell_row = np.floor((y - SOUTH) / STEP).astype(int)
            inside = (cell_col >= 0) & (cell_col < NCOLS) & (cell_row >= 0) & (cell_row < NROWS)
            rows, cols, cell_col, cell_row = rows[inside], cols[inside], cell_col[inside], cell_row[inside]
            flat = cell_row * NCOLS + cell_col
            count += np.bincount(flat, minlength=NROWS * NCOLS)
            for key in PROPS.values():
                values = arrays[key][rows, cols].astype(float) / 10.0
                sums[key] += np.bincount(flat, weights=values, minlength=NROWS * NCOLS)
        with np.errstate(invalid="ignore", divide="ignore"):
            for key in PROPS.values():
                per_property[key][depth] = np.where(count > 0, sums[key] / count, np.nan).reshape(NROWS, NCOLS)
        print(f"  depth {depth}: {int((count > 0).sum())} cells with data")

    grids = {key: combine_depths(per_property[key]) for key in PROPS.values()}
    stored = {key: to_int16(grid) for key, grid in grids.items()}
    meta = {
        "west": WEST, "south": SOUTH, "step": STEP, "rows": NROWS, "cols": NCOLS,
        "built_on": date.today().isoformat(),
        "source": "ISRIC SoilGrids 2.0 (CC BY 4.0), WCS, 250 m pixels averaged to 0.01 degree cells, 0-30 cm",
        "scale": "values x 10: pH, clay %, sand %, silt %, organic carbon g/kg. -1 = no data",
    }
    np.savez_compressed(OUT, ph=stored["ph"], clay=stored["clay"], sand=stored["sand"], silt=stored["silt"],
                        soc=stored["soc"], meta=np.array(json.dumps(meta)))
    print(f"\nWrote {OUT}: {os.path.getsize(OUT) / 1024:.0f} KB, grid {NROWS} x {NCOLS} cells of {STEP} degrees")

    ph = grids["ph"]
    have = ~np.isnan(ph)
    print(f"Cells with data: {int(have.sum())} of {ph.size}. pH min {np.nanmin(ph):.1f}, mean {np.nanmean(ph):.1f}, max {np.nanmax(ph):.1f}")
    print("\nTest points (pH of the cell; 'no data' means the cell is empty, the server then looks at the nearest cell):")
    for name, lon, lat in [("Sukkur", 68.8574, 27.7052), ("Karachi", 67.0011, 24.8607), ("Thatta", 67.9236, 24.7476),
                           ("Hyderabad", 68.3578, 25.3960), ("Jacobabad", 68.4514, 28.2769), ("Mithi", 69.7972, 24.7370)]:
        row, col = math.floor((lat - SOUTH) / STEP), math.floor((lon - WEST) / STEP)
        value = ph[row, col]
        print(f"  {name:10} pH {value:.1f}" if not math.isnan(value) else f"  {name:10} no data")
    print("\nNext: restart the server. The soil label will say 'precomputed'.")


if __name__ == "__main__":
    main()