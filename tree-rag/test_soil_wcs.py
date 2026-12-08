"""Check that the ISRIC SoilGrids WCS service answers from this computer, with a very small request.

Run from the tree-rag folder (venv active):
    py test_soil_wcs.py

It asks for the topsoil pH (0-5 cm) of a 0.2 degree box around Sukkur and around Karachi, prints the HTTP status,
the size and what the file contains, and the pH value at the town. Nothing is saved on disk.
Needs rasterio (already installed for the earlier test).
"""
import time

import requests
import rasterio
from rasterio.io import MemoryFile

URL = "https://maps.isric.org/mapserv"
CRS = "http://www.opengis.net/def/crs/EPSG/0/4326"
FORMATS = ["image/tiff", "GEOTIFF_INT16"]  # the first one that works is used
PLACES = [
    ("Sukkur", 68.8574, 27.7052),
    ("Karachi", 67.0011, 24.8607),
]
BOX = 0.1  # degrees on each side of the place


def request(prop, depth, west, south, east, north, fmt):
    params = [
        ("map", f"/map/{prop}.map"), ("SERVICE", "WCS"), ("VERSION", "2.0.1"), ("REQUEST", "GetCoverage"),
        ("COVERAGEID", f"{prop}_{depth}_mean"), ("FORMAT", fmt),
        ("SUBSET", f"long({west},{east})"), ("SUBSET", f"lat({south},{north})"),
        ("SUBSETTINGCRS", CRS), ("OUTPUTCRS", CRS),
    ]
    return requests.get(URL, params=params, timeout=(8, 90))


def main():
    for name, lon, lat in PLACES:
        print("=" * 70)
        print(f"{name} ({lat}, {lon})")
        for fmt in FORMATS:
            started = time.time()
            try:
                response = request("phh2o", "0-5cm", lon - BOX, lat - BOX, lon + BOX, lat + BOX, fmt)
            except requests.RequestException as error:
                print(f"  format {fmt}: FAILED to connect after {time.time() - started:.1f} s: {type(error).__name__}: {error}")
                continue
            kind = response.headers.get("Content-Type", "")
            print(f"  format {fmt}: HTTP {response.status_code}, {len(response.content)} bytes, {kind}, {time.time() - started:.1f} s")
            if not response.ok or "xml" in kind.lower() or "html" in kind.lower():
                print("  reply starts with:", response.text[:400].replace("\n", " "))
                continue
            try:
                with MemoryFile(response.content) as memory, memory.open() as src:
                    print(f"  raster: {src.width} x {src.height} pixels, crs={src.crs}, dtype={src.dtypes[0]}, nodata={src.nodata}")
                    print(f"  bounds: {tuple(round(v, 4) for v in src.bounds)}")
                    data = src.read(1, masked=True)
                    valid = (~data.mask) & (data.data > -1000)
                    print(f"  valid pixels: {int(valid.sum())} of {data.size}")
                    row, col = src.index(lon, lat)
                    value = data.data[row, col]
                    ok = bool(valid[row, col])
                    print(f"  pixel at {name}: raw={value} -> pH {value / 10:.1f}" if ok else f"  pixel at {name}: no data (built-up land or water)")
                    if valid.any():
                        print(f"  mean pH in this box: {float(data.data[valid].mean()) / 10:.2f}")
            except Exception as error:
                print(f"  could not read the answer as a raster: {type(error).__name__}: {error}")
                continue
            break  # this format works: no need to try the next one


if __name__ == "__main__":
    main()