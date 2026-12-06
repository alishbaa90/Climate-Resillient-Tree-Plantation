"""Live test of GET /recommend. Needs the backend running and a fresh token (py get_token.py).

Run from the tree-rag folder (venv active):  py test_recommend_api.py
Expected: without a token 401; Thatta 200 for the three cases; Lahore 422 (outside coverage);
a bad salinity value 422. Soil can be slow: the request may take up to about a minute.
"""
import os
import sys

import requests

BASE_URL = os.getenv("TREE_API", "http://127.0.0.1:8000")
THATTA = {"lat": 24.7476, "lon": 67.9236}
LAHORE = {"lat": 31.5204, "lon": 74.3587}


def token():
    if not os.path.exists(".token"):
        sys.exit("No .token file. Run: py get_token.py")
    with open(".token", encoding="utf-8") as file:
        return file.read().strip()


def call(params, headers=None):
    return requests.get(f"{BASE_URL}/recommend", params=params, headers=headers or {}, timeout=90)


def show(title, response):
    print("=" * 78)
    print(title, "-> HTTP", response.status_code)
    try:
        body = response.json()
    except ValueError:
        print(response.text[:300])
        return
    if response.status_code != 200:
        print(body.get("detail"))
        return
    print(body["summary"])
    inputs = body["inputs"]
    print(f"inputs: temp={inputs['temperature_mean_c']} rain={inputs['rainfall_annual_mm']} pH={inputs['soil_ph']} "
          f"missing={inputs['missing']} errors={inputs['errors']}")
    for row in body["results"]:
        docs = row["documents"]
        zones = ",".join(z["zone"].split(".")[0] for z in docs["sindh_zones"]) if docs else "-"
        annex = ",".join(x["level"] for x in docs["annex3_salinity"]) if docs else "-"
        print(f"  {row['species']:26}{row['verdict']:16} zones={zones or '-':8} annex3={annex or '-':7} conflicts={len(row['source_conflicts'])}")
    print("  not assessed:", [n["species"] for n in body["not_assessed"]])


def main():
    headers = {"Authorization": "Bearer " + token()}
    print("without a token: HTTP", call(THATTA).status_code, "(expected 401)")
    show("Thatta, rain-fed", call({**THATTA, "irrigated": "false"}, headers))
    show("Thatta, irrigated", call({**THATTA, "irrigated": "true"}, headers))
    show("Thatta, rain-fed, salinity high", call({**THATTA, "irrigated": "false", "salinity": "high"}, headers))
    show("Lahore (expected 422)", call(LAHORE, headers))
    show("Bad salinity value (expected 422)", call({**THATTA, "salinity": "extreme"}, headers))


if __name__ == "__main__":
    main()