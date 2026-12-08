"""Topsoil (0-30 cm) properties for one point from ISRIC SoilGrids.

Order of sources:
  1. data/soil_grid.npz, built once by build_soil_grid.py from the ISRIC WCS (250 m pixels averaged to 0.01 degree
     cells, about 1 km). No network, answers at once. If the cell of the point has no data (water, built-up land),
     the nearest cell with data within about 4 km is used and its distance is reported.
  2. The ISRIC REST API, only when the grid file is missing or the point is outside the grid. ISRIC documents
     that this service is in beta and can be paused.

SOILGRIDS_SOURCE=auto (default) | rest. SOIL_GRID_FILE changes the grid file path.
The returned dict has these keys: ph, clay_pct, sand_pct, silt_pct, organic_carbon_g_kg, label, and
nearest_valid_pixel_m when the point itself had no data.
"""
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
from nasa_power import ProviderError

SOURCE = os.getenv("SOILGRIDS_SOURCE", "auto").strip().lower()
GRID_FILE = os.getenv("SOIL_GRID_FILE", os.path.join("data", "soil_grid.npz"))
GRID_KEYS = (("ph", "ph"), ("clay", "clay_pct"), ("sand", "sand_pct"), ("silt", "silt_pct"), ("soc", "organic_carbon_g_kg"))
SEARCH_CELLS = 4            # how many cells around the point are searched (4 x 0.01 degree = about 4 km)
MAX_SEARCH_TEXT = "about 4 km"
NEAR_M = 1500               # up to this distance the label does not warn about the distance (the cell is ~1 km wide)
_GRID = {"mtime": None, "data": None}

PROPERTIES = {"phh2o": "ph", "clay": "clay_pct", "sand": "sand_pct", "silt": "silt_pct", "soc": "organic_carbon_g_kg"}
DEPTHS = {"0-5cm": 5, "5-15cm": 10, "15-30cm": 15}  # label -> thickness in cm; the average covers 0-30 cm

# ---- REST service (fallback) ----
URL = "https://rest.isric.org/soilgrids/v2.0/properties/query"
TIMEOUT = (5, 18)          # (connect, read) seconds for the exact point
NEARBY_TIMEOUT = (5, 15)   # (connect, read) seconds for each nearby-pixel attempt
ATTEMPTS = 2
RETRY_PAUSE = 1.0
TOTAL_BUDGET = 40          # seconds after which no wider search ring is started
RING_STEPS = (0.003, 0.009, 0.022)  # degrees: about 300 m, 1 km, 2.4 km. Each ring looks E, N, W and S
OFFSETS = [(0, 1), (1, 0), (0, -1), (-1, 0)]  # E, N, W, S (lon, lat) multipliers


def _transient(message, cause=None):
    """A ProviderError that marks a temporary problem (slow gateway, rate limit), not missing data."""
    error = ProviderError(message)
    error.transient = True
    if cause is not None:
        error.__cause__ = cause
    return error


def _distance_m(lat1, lon1, lat2, lon2):
    """Haversine distance in metres."""
    radius = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def _distance_text(metres):
    return f"{metres / 1000:.1f} km" if metres >= 1000 else f"{metres} m"


# ======================================================================================
# 1. Precomputed grid
# ======================================================================================
def _load_grid():
    """The grid file, re-read only when it changes. None when the file does not exist."""
    if not os.path.exists(GRID_FILE):
        return None
    modified = os.path.getmtime(GRID_FILE)
    if _GRID["mtime"] != modified:
        with np.load(GRID_FILE) as file:
            data = {key: file[key] for key, _name in GRID_KEYS}
            data["meta"] = json.loads(str(file["meta"]))
        _GRID.update(mtime=modified, data=data)
    return _GRID["data"]


def _from_grid(lat, lon):
    """Soil of the cell of the point (or of the nearest cell with data). None when the point is outside the grid."""
    grid = _load_grid()
    if grid is None:
        return None
    meta = grid["meta"]
    west, south, step = meta["west"], meta["south"], meta["step"]
    ph = grid["ph"]
    rows, cols = ph.shape
    row, col = math.floor((lat - south) / step), math.floor((lon - west) / step)
    if not (0 <= row < rows and 0 <= col < cols):
        return None

    def has_data(r, c):
        return 0 <= r < rows and 0 <= c < cols and ph[r, c] >= 0

    metres = 0
    target = (row, col)
    if not has_data(row, col):
        best = None
        for dr in range(-SEARCH_CELLS, SEARCH_CELLS + 1):
            for dc in range(-SEARCH_CELLS, SEARCH_CELLS + 1):
                if has_data(row + dr, col + dc):
                    centre_lat = south + (row + dr + 0.5) * step
                    centre_lon = west + (col + dc + 0.5) * step
                    distance = round(_distance_m(lat, lon, centre_lat, centre_lon))
                    if best is None or distance < best[0]:
                        best = (distance, (row + dr, col + dc))
        if best is None:
            raise ProviderError(
                f"SoilGrids has no soil data for this point or within {MAX_SEARCH_TEXT} of it (for example water or built-up land)."
            )
        metres, target = best

    result = {}
    for key, name in GRID_KEYS:
        value = grid[key][target]
        if value >= 0:
            result[name] = round(float(value) / 10.0, 1)
    source = f"ISRIC SoilGrids 250 m maps averaged to about 1 km cells (precomputed {meta.get('built_on', '')})"
    if metres == 0:
        result["label"] = f"Topsoil (0-30 cm) estimate from {source}. Not a field measurement"
    else:
        result["nearest_valid_pixel_m"] = metres
        warning = " Soil can change over this distance." if metres > NEAR_M else ""
        result["label"] = (
            f"Topsoil (0-30 cm) estimate from {source}, taken from the nearest cell with data, about "
            f"{_distance_text(metres)} from the selected point (this cell has no data, for example built-up land "
            f"or water).{warning} Not a field measurement"
        )
    return result


# ======================================================================================
# 2. REST service (fallback)
# ======================================================================================
def _request(params, timeout=TIMEOUT, attempts=ATTEMPTS):
    """One GET with a retry on timeouts and connection errors. Returns the response."""
    last_error = None
    for attempt in range(attempts):
        if attempt:
            time.sleep(RETRY_PAUSE)
        try:
            return requests.get(URL, params=params, timeout=timeout)
        except requests.RequestException as error:
            last_error = error
    raise _transient(
        "SoilGrids is too slow or could not be reached right now (its REST service is in beta and can be paused).",
        last_error,
    )


def _params(lat, lon):
    params = [("lon", lon), ("lat", lat), ("value", "mean")]
    params += [("property", p) for p in PROPERTIES]
    params += [("depth", d) for d in DEPTHS]
    return params


def _parse(response):
    """Return a dict of topsoil values, or an empty dict if every value is null at this point."""
    if response.status_code == 429:
        raise _transient("SoilGrids is limiting requests right now. Try again in a few minutes.")
    if not response.ok:
        raise _transient(f"SoilGrids returned HTTP {response.status_code} (its REST service can be paused).")
    try:
        layers = response.json()["properties"]["layers"]
    except (ValueError, KeyError, TypeError):
        raise ProviderError("SoilGrids sent an unexpected response.")

    result = {}
    for layer in layers:
        key = PROPERTIES.get(layer.get("name"))
        if not key:
            continue
        factor = (layer.get("unit_measure") or {}).get("d_factor") or 1
        total = weight = 0.0
        for depth in layer.get("depths", []):
            thickness = DEPTHS.get(depth.get("label"))
            mean = (depth.get("values") or {}).get("mean")
            if thickness and mean is not None:
                total += (mean / factor) * thickness
                weight += thickness
        if weight:
            result[key] = round(total / weight, 1)
    return result


def _try_nearby(lat, lon, dlon, dlat, step):
    """Fetch one nearby pixel. Returns (lat, lon, values_or_empty, error_or_None). One attempt only."""
    near_lat, near_lon = lat + dlat * step, lon + dlon * step
    try:
        values = _parse(_request(_params(near_lat, near_lon), timeout=NEARBY_TIMEOUT, attempts=1))
    except ProviderError as error:
        return near_lat, near_lon, {}, error
    return near_lat, near_lon, values, None


def _fetch_rest(lat, lon):
    started = time.time()
    result = _parse(_request(_params(lat, lon)))
    if result:
        result["label"] = "SoilGrids 250 m topsoil (0-30 cm) estimate, not a field measurement"
        return result

    for step in RING_STEPS:
        if time.time() - started > TOTAL_BUDGET:
            raise _transient("SoilGrids is too slow right now to check the pixels around this point. Try again in a minute.")
        with ThreadPoolExecutor(max_workers=len(OFFSETS)) as pool:
            attempts = list(pool.map(lambda off: _try_nearby(lat, lon, off[0], off[1], step), OFFSETS))

        found = [
            (round(_distance_m(lat, lon, near_lat, near_lon)), values)
            for near_lat, near_lon, values, _error in attempts if values
        ]
        if found:
            metres, values = min(found, key=lambda item: item[0])
            values["nearest_valid_pixel_m"] = metres
            values["label"] = (
                f"SoilGrids 250 m topsoil (0-30 cm) estimate from the nearest valid pixel, about "
                f"{_distance_text(metres)} from the selected point (the exact point has no data, for example "
                f"built-up land or water). Not a field measurement"
            )
            return values

        if any(error is not None for *_rest, error in attempts):
            raise _transient("SoilGrids is too slow right now to check the pixels around this point. Try again in a minute.")

    raise ProviderError(
        "SoilGrids has no soil data for this point or within about 2.5 km of it (for example water or built-up land)."
    )


# ======================================================================================
def fetch(lat, lon):
    """Topsoil (0-30 cm) properties for one point: the precomputed grid first, the REST service as the fallback.
    A "no data" answer from the grid is final (the REST service reads the same maps)."""
    if SOURCE != "rest":
        result = _from_grid(lat, lon)
        if result is not None:
            return result
    return _fetch_rest(lat, lon)