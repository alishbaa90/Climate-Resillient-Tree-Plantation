"""Live test of GET /recommend at eight places across Sindh. Needs the backend running and a fresh token.

Run from the tree-rag folder (venv active):
    py get_token.py
    py test_sindh_points.py

For every place it asks for a rain-fed and an irrigated check and prints the site numbers, how many land species
are within limits, and the first five of them. At the end it tells you whether the lists differ between places.
Soil can be slow: the first request for a new place may take up to about a minute (the irrigated request that
follows reuses the cached data). Mangrove species are left out of the counts because the numbers cannot show
whether a point is tidal.
"""
import os
import sys
import time

import requests

BASE_URL = os.getenv("TREE_API", "http://127.0.0.1:8000")
PLACES = [
    ("Karachi", 24.8607, 67.0011),
    ("Thatta", 24.7476, 67.9236),
    ("Badin", 24.6558, 68.8372),
    ("Mithi (Thar)", 24.7370, 69.7972),
    ("Hyderabad", 25.3960, 68.3578),
    ("Dadu", 26.7319, 67.7750),
    ("Sukkur", 27.7052, 68.8574),
    ("Jacobabad", 28.2769, 68.4514),
]
FIT = ("all_optimal", "within_limits")


def token():
    if not os.path.exists(".token"):
        sys.exit("No .token file. Run: py get_token.py")
    with open(".token", encoding="utf-8") as file:
        return file.read().strip()


def fetch(lat, lon, irrigated, headers):
    """Returns (body, error text). One retry after a gateway error or timeout (a slow soil service)."""
    params = {"lat": lat, "lon": lon, "irrigated": "true" if irrigated else "false"}
    for attempt in (1, 2):
        try:
            response = requests.get(f"{BASE_URL}/recommend", params=params, headers=headers, timeout=120)
        except requests.RequestException as error:
            if attempt == 1:
                time.sleep(20)
                continue
            return None, str(error)[:200]
        if response.status_code == 200:
            return response.json(), None
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = response.text[:200]
        if response.status_code in (502, 504) and attempt == 1:
            time.sleep(25)
            continue
        return None, f"HTTP {response.status_code}: {detail}"
    return None, "failed"


def fit_names(body):
    return [r["species"] for r in body["results"] if r["verdict"] in FIT and r.get("habitat") != "coastal_mangrove"]


def land_total(body):
    return sum(1 for r in body["results"] if r.get("habitat") != "coastal_mangrove")


def main():
    headers = {"Authorization": "Bearer " + token()}
    table = []
    for name, lat, lon in PLACES:
        print("=" * 78)
        print(f"{name}  ({lat}, {lon})")
        row = {"name": name}
        for label, irrigated in (("rain-fed", False), ("irrigated", True)):
            body, error = fetch(lat, lon, irrigated, headers)
            if error:
                print(f"  {label:10} ERROR {error}")
                row[label] = None
                continue
            if label == "rain-fed":
                site = body["inputs"]
                print(f"  site: temp={site['temperature_mean_c']} C  rain={site['rainfall_annual_mm']} mm  "
                      f"pH={site['soil_ph']}  missing={site['missing']}  errors={site['errors']}")
                if not body.get("complete", True):
                    print("  *** INCOMPLETE CHECK: counts below only use the inputs that were available ***")
                row["site"] = site
            names = fit_names(body)
            print(f"  {label:10} {len(names)} of {land_total(body)} land species within limits")
            print(f"             first five: {', '.join(names[:5]) or '-'}")
            row[label] = names
        table.append(row)

    print("=" * 78)
    print(f"{'place':14}{'temp':>7}{'rain':>8}{'pH':>6}{'rain-fed':>10}{'irrigated':>11}")
    for row in table:
        site = row.get("site") or {}
        rain, irr = row.get("rain-fed"), row.get("irrigated")
        print(f"{row['name']:14}{str(site.get('temperature_mean_c')):>7}{str(site.get('rainfall_annual_mm')):>8}"
              f"{str(site.get('soil_ph')):>6}{(len(rain) if rain is not None else 'err'):>10}"
              f"{(len(irr) if irr is not None else 'err'):>11}")

    for label in ("rain-fed", "irrigated"):
        lists = [tuple(r[label][:5]) for r in table if r.get(label) is not None]
        print(f"\n{label}: {len(set(lists))} different top-five list(s) across {len(lists)} places.")
    print("\nIf both lines say 1 different list, the weather grid is too coarse to separate these places: send me this output.")


if __name__ == "__main__":
    main()