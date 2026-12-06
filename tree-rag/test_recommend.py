"""Offline test for recommend.py. No server, no login and no internet needed.

It uses the Thatta numbers printed by test_env.py (mean temperature 27.4 C, annual rainfall 226 mm,
topsoil pH 8.0) and runs three cases. Run from the tree-rag folder: py test_recommend.py

Legend: OK = optimal, ~ = marginal (inside the absolute range only), X = outside the absolute range,
? = unknown, - = not applied. (near) = within a small distance of an absolute limit.
"""
import recommend

SAMPLE = {
    "point": {"lat": 24.7476, "lon": 67.9236},
    "climate": {
        "temperature_mean_c": 27.4,
        "rainfall_annual_mm": 226,
        "label": "NASA POWER long-term monthly averages (sample copied from test_env.py)",
    },
    "soil": {
        "ph": 8.0,
        "label": "SoilGrids topsoil estimate (sample copied from test_env.py)",
    },
    "errors": {},
}

SYMBOL = {"optimal": "OK", "marginal": "~", "outside": "X", "unknown": "?", "not_applied": "-"}


def cell(check):
    text = SYMBOL[check["status"]]
    return text + (" (near)" if check["near_limit"] else "")


def show(title, **options):
    traits = recommend.load_traits()
    out = recommend.recommend(SAMPLE, traits, **options)
    print("=" * 96)
    print(title)
    print(out["summary"])
    print()
    print(f"{'species':27}{'verdict':16}{'temp':10}{'rain':10}{'pH':10}{'salinity':10}")
    for row in out["results"]:
        c = row["checks"]
        print(
            f"{row['species']:27}{row['verdict']:16}{cell(c['temperature']):10}"
            f"{cell(c['rainfall']):10}{cell(c['ph']):10}{cell(c['salinity']):10}"
        )
    print()
    for item in out["not_assessed"]:
        print(f"Not assessed: {item['species']}")
    for row in out["results"]:
        if row["data_issue"]:
            print(f"Data issue ({row['species']}): {row['data_issue']}")
    print()


if __name__ == "__main__":
    show("CASE 1: rain-fed, salinity not given", irrigated=False, salinity=None)
    show("CASE 2: irrigated (rainfall check off), salinity not given", irrigated=True, salinity=None)
    show("CASE 3: rain-fed, user says the land is highly saline", irrigated=False, salinity="high")