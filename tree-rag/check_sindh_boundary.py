"""Compare the raw geoBoundaries Sindh outline with the simplified one that make_sindh_boundary.py writes.

Run from the tree-rag folder (venv active):
    py check_sindh_boundary.py "C:\\Users\\sonu computers\\Downloads\\geoBoundaries-PAK-ADM1-all.zip"

It prints, for several Sindh places (approximate coordinates), whether each is inside the raw outline and inside
the simplified outline, and how far the place is from the nearest edge of the raw outline.
Nothing is written to disk.
"""
import sys

import make_sindh_boundary as m

# (name, lon, lat): approximate coordinates, good enough to see which side of the outline a place falls on.
POINTS = [
    ("Jacobabad", 68.4514, 28.2769),
    ("Jacobabad +0.1E", 68.5514, 28.2769),
    ("Thul", 67.7700, 28.2400),
    ("Kashmore", 69.5800, 28.4300),
    ("Ghotki", 69.3200, 28.0000),
    ("Shikarpur", 68.6400, 27.9556),
    ("Larkana", 68.2120, 27.5580),
    ("Khairpur", 68.7600, 27.5300),
    ("Sukkur", 68.8574, 27.7052),
    ("Dadu", 67.7750, 26.7319),
    ("Hyderabad", 68.3578, 25.3960),
    ("Mithi", 69.7972, 24.7370),
    ("Badin", 68.8372, 24.6558),
    ("Thatta", 67.9236, 24.7476),
    ("Karachi", 67.0011, 24.8607),
]


def as_multi(geometry):
    if geometry["type"] == "Polygon":
        return {"type": "MultiPolygon", "coordinates": [geometry["coordinates"]]}
    return geometry


def vertices(geometry):
    return sum(len(ring) for polygon in geometry["coordinates"] for ring in polygon)


def edge_km(lon, lat, geometry):
    """Rough distance (km) from a point to the nearest edge of any ring."""
    best = None
    for polygon in geometry["coordinates"]:
        for ring in polygon:
            for a, b in zip(ring, ring[1:]):
                d = m.dist2((lon, lat), tuple(a[:2]), tuple(b[:2]))
                if best is None or d < best:
                    best = d
    return (best ** 0.5) * 111.0


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: py check_sindh_boundary.py path\\to\\geoBoundaries-PAK-ADM1-all.zip")
    feature = m.pick_sindh(m.load(sys.argv[1]))
    properties = feature.get("properties") or {}
    print("properties:", {k: properties[k] for k in list(properties)[:6]})
    raw = as_multi(feature["geometry"])
    simple = m.simplify(feature["geometry"])
    print(f"raw: {len(raw['coordinates'])} polygon(s), {vertices(raw)} vertices | "
          f"simplified: {len(simple['coordinates'])} polygon(s), {vertices(simple)} vertices")
    print()
    print(f"{'place':18}{'raw':>6}{'simplified':>12}{'km to raw edge':>16}")
    for name, lon, lat in POINTS:
        in_raw = m.inside(lon, lat, raw)
        in_simple = m.inside(lon, lat, simple)
        print(f"{name:18}{'IN' if in_raw else 'OUT':>6}{'IN' if in_simple else 'OUT':>12}{edge_km(lon, lat, raw):>16.1f}")
    print("\nRaw IN but simplified OUT = simplification problem. Raw OUT too = the source outline itself puts the place outside.")


if __name__ == "__main__":
    main()