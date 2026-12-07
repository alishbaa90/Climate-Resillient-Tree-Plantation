"""Cut Sindh out of the geoBoundaries Pakistan ADM1 file and write data/sindh_boundary.geojson.

Run from the tree-rag folder:
    py make_sindh_boundary.py path\\to\\geoBoundaries-PAK-ADM1.geojson     (the .zip you downloaded also works)

Pure Python, no extra packages. The outline is simplified (about 400 m) so that the file stays small, because the map
downloads it every time the page opens. After writing, the script checks a few places: the ones that must be inside
Sindh are marked IN, and Lahore, Quetta and Gwadar must be OUT.
"""
import json
import os
import sys
import zipfile

OUT = os.path.join("data", "sindh_boundary.geojson")
TOLERANCE = 0.004  # degrees, about 400 m
MIN_AREA = 1e-5    # square degrees: smaller rings (tiny islands, slivers) are dropped
CHECKS = [("Thatta", 67.9236, 24.7476, True), ("Karachi", 67.0011, 24.8607, True), ("Hyderabad", 68.3578, 25.3960, True),
          ("Sukkur", 68.8574, 27.7052, True), ("Mithi (Thar)", 69.7972, 24.7370, True), ("Jacobabad", 68.4514, 28.2769, True),
          ("Lahore", 74.3587, 31.5204, False), ("Quetta", 66.9900, 30.1798, False), ("Gwadar", 62.3225, 25.1216, False)]


def load(path):
    if path.lower().endswith(".zip"):
        with zipfile.ZipFile(path) as archive:
            files = [n for n in archive.namelist() if n.lower().endswith(".geojson")]
            full = [n for n in files if "simplified" not in n.lower()] or files
            if not full:
                sys.exit("No .geojson file inside the zip.")
            print("Reading", full[0])
            return json.loads(archive.read(full[0]).decode("utf-8"))
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def pick_sindh(geo):
    features = geo["features"] if geo.get("type") == "FeatureCollection" else [geo]
    for feature in features:
        if "sind" in str((feature.get("properties") or {}).get("shapeName", "")).lower():
            return feature
    names = sorted({str((f.get("properties") or {}).get("shapeName", "")) for f in features})
    sys.exit("Sindh not found. Names in the file: " + ", ".join(names))


def dist2(p, a, b):
    (x, y), (x1, y1), (x2, y2) = p, a, b
    dx, dy = x2 - x1, y2 - y1
    if dx == 0 and dy == 0:
        return (x - x1) ** 2 + (y - y1) ** 2
    t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy)))
    return (x - (x1 + t * dx)) ** 2 + (y - (y1 + t * dy)) ** 2


def rdp(points, tolerance):
    keep = [False] * len(points)
    keep[0] = keep[-1] = True
    stack = [(0, len(points) - 1)]
    while stack:
        i, j = stack.pop()
        far, index = 0.0, None
        for k in range(i + 1, j):
            d = dist2(points[k], points[i], points[j])
            if d > far:
                far, index = d, k
        if index is not None and far > tolerance ** 2:
            keep[index] = True
            stack += [(i, index), (index, j)]
    return [p for p, flag in zip(points, keep) if flag]


def area(ring):
    return abs(sum(ring[i][0] * ring[i + 1][1] - ring[i + 1][0] * ring[i][1] for i in range(len(ring) - 1))) / 2


def simplify_ring(ring):
    points = [(round(p[0], 4), round(p[1], 4)) for p in ring]
    if points[0] != points[-1]:
        points.append(points[0])
    out = rdp(points, TOLERANCE)
    return out if len(out) >= 4 and area(out) >= MIN_AREA else None


def simplify(geometry):
    polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
    result = []
    for rings in polygons:
        shell = simplify_ring(rings[0])
        if shell is None:
            continue
        holes = [h for h in (simplify_ring(r) for r in rings[1:]) if h]
        result.append([[list(p) for p in shell]] + [[list(p) for p in h] for h in holes])
    return {"type": "MultiPolygon", "coordinates": result}


def inside_ring(lon, lat, ring):
    inside, j = False, len(ring) - 1
    for i in range(len(ring)):
        xi, yi, xj, yj = ring[i][0], ring[i][1], ring[j][0], ring[j][1]
        if (yi > lat) != (yj > lat) and lon < (xj - xi) * (lat - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def inside(lon, lat, geometry):
    return any(inside_ring(lon, lat, p[0]) and not any(inside_ring(lon, lat, h) for h in p[1:]) for p in geometry["coordinates"])


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: py make_sindh_boundary.py path\\to\\geoBoundaries-PAK-ADM1.geojson (or .zip)")
    feature = pick_sindh(load(sys.argv[1]))
    geometry = simplify(feature["geometry"])
    output = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"name": "Sindh", "source": "geoBoundaries ADM1 (Pakistan), simplified"}, "geometry": geometry}]}
    os.makedirs("data", exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as file:
        json.dump(output, file, separators=(",", ":"))
    xs = [p[0] for poly in geometry["coordinates"] for p in poly[0]]
    ys = [p[1] for poly in geometry["coordinates"] for p in poly[0]]
    print(f"Wrote {OUT}: {os.path.getsize(OUT) / 1024:.0f} KB, {len(geometry['coordinates'])} polygon(s)")
    print(f"Bounding box: lon {min(xs):.2f} to {max(xs):.2f}, lat {min(ys):.2f} to {max(ys):.2f}")
    bad = 0
    for name, lon, lat, expected in CHECKS:
        got = inside(lon, lat, geometry)
        bad += got != expected
        print(f"  {name:14}{'IN ' if got else 'OUT'}  {'ok' if got == expected else 'UNEXPECTED'}")
    print("All checks passed." if not bad else f"{bad} check(s) unexpected: look at the boundary before using it.")
    if os.path.getsize(OUT) > 1_500_000:
        print("The file is bigger than 1.5 MB: raise TOLERANCE in this script (for example 0.01) and run again.")


if __name__ == "__main__":
    main()