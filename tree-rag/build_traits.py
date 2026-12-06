"""Build data/species_traits_new.json from the EcoCrop CSV and data/species.json.

Run from the tree-rag folder:   py build_traits.py
Optional CSV path:              py build_traits.py path\\to\\EcoCrop_DB.csv

No network and no language model. It reads data/EcoCrop_DB.csv, data/species.json and (if present) the current
data/species_traits.json, and writes two files: data/species_traits_new.json and data/traits_report.txt.
The current species_traits.json is never overwritten: read the report first, then replace it yourself.
"""
import csv
import io
import json
import os
import re
import sys
from datetime import date

CSV_FILE = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "EcoCrop_DB.csv")
SPECIES_FILE = os.path.join("data", "species.json")
OLD_TRAITS = os.path.join("data", "species_traits.json")
NEW_TRAITS = os.path.join("data", "species_traits_new.json")
REPORT = os.path.join("data", "traits_report.txt")

SALINITY_ORDER = {"low": 0, "medium": 1, "high": 2}
CSV_CAVEAT = (
    "Ranges come from a CSV copy of the database (OpenCLIM/ecocrop repository), which may be older than the "
    "current GAEZ portal. Check the species you rely on against the portal."
)


def read_rows(path):
    text = None
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            with open(path, encoding=encoding, newline="") as file:
                text = file.read()
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        sys.exit(f"Could not read {path} as UTF-8 or Windows-1252.")
    first = text.split("\n", 1)[0]
    delimiter = "\t" if first.count("\t") > first.count(",") else ","
    return list(csv.DictReader(io.StringIO(text), delimiter=delimiter))


def clean(value):
    text = str(value or "").strip()
    return "" if text.upper() == "NA" else text


def num(value):
    try:
        number = float(str(value).strip())
    except ValueError:
        return None  # "NA", "", "-"
    return int(number) if number == int(number) else number


def binomial(name):
    return " ".join(name.split()[:2]).lower()


def fmt(value):
    return "n/a" if value is None else str(value)


def build_range(row, optimal_cols, absolute_cols, label, issues):
    """[optimal min, max] and [absolute min, max]. Source values that contradict each other are dropped and reported."""
    low_o, high_o = (num(row.get(c)) for c in optimal_cols)
    low_a, high_a = (num(row.get(c)) for c in absolute_cols)
    if low_o is None or high_o is None:
        return None
    if low_o > high_o:
        issues.append(f"{label}: optimal min is above optimal max in the source, so this range is not used.")
        return None
    if low_a is not None and low_a > low_o:
        issues.append(f"{label}: absolute min ({fmt(low_a)}) is above optimal min ({fmt(low_o)}) in the source, so the absolute min is not used.")
        low_a = None
    if high_a is not None and high_a < high_o:
        issues.append(f"{label}: absolute max ({fmt(high_a)}) is below optimal max ({fmt(high_o)}) in the source, so the absolute max is not used.")
        high_a = None
    if low_a is None and high_a is None:
        return None
    return {"optimal": [low_o, high_o], "absolute": [low_a, high_a]}


def salinity_class(value):
    text = clean(value).lower()
    return next((name for name in SALINITY_ORDER if text.startswith(name)), None)


def drainage_list(value):
    text = clean(value).lower()
    return [word for word in ("poorly", "well", "excessive") if word in text]


def split_list(value):
    return [part.strip() for part in clean(value).split(",") if part.strip()]


def build_entry(row, doc_name, basis, old_entry):
    issues = []
    name = clean(row.get("ScientificName"))
    entry = {"ecocrop_name": name}
    code = num(row.get("EcoPortCode"))
    if code is not None:
        entry["ecocrop_code"] = code
    if doc_name != name:
        entry["document_name"] = doc_name
    entry["match_basis"] = basis

    for key, opt, absolute, label in (
        ("temperature_c", ("TOPMN", "TOPMX"), ("TMIN", "TMAX"), "temperature"),
        ("rainfall_mm", ("ROPMN", "ROPMX"), ("RMIN", "RMAX"), "rainfall"),
        ("ph", ("PHOPMN", "PHOPMX"), ("PHMIN", "PHMAX"), "pH"),
    ):
        result = build_range(row, opt, absolute, label, issues)
        if result:
            entry[key] = result

    sal_opt, sal_abs = salinity_class(row.get("SAL")), salinity_class(row.get("SALR"))
    if sal_opt and sal_abs and SALINITY_ORDER[sal_abs] < SALINITY_ORDER[sal_opt]:
        issues.append(f"salinity: absolute class ({sal_abs}) is lower than optimal class ({sal_opt}) in the source, so it is not used.")
        sal_abs = None
    if sal_opt and sal_abs:
        entry["salinity"] = {"optimal": sal_opt, "absolute": sal_abs}

    drain_opt, drain_abs = drainage_list(row.get("DRA")), drainage_list(row.get("DRAR"))
    if drain_opt or drain_abs:
        entry["drainage"] = {"optimal": drain_opt, "absolute": drain_abs}
    if split_list(row.get("ABITOL")):
        entry["abiotic_tolerance"] = split_list(row.get("ABITOL"))
    if split_list(row.get("ABISUS")):
        entry["abiotic_susceptibility"] = split_list(row.get("ABISUS"))

    notes = ""
    old_notes = (old_entry or {}).get("notes") or ""
    if old_notes and "screenshot" not in old_notes.lower():
        notes = old_notes  # hand-written notes (for example the portal's own remarks) are kept
    intro = clean(row.get("INTRI"))
    if intro and intro.lower() not in notes.lower():
        notes = (notes + " " if notes else "") + f"EcoCrop introduction risk: {intro}."
    entry["notes"] = notes
    if issues:
        entry["data_issue"] = " ".join(issues)
    return entry, issues


def main():
    for path in (CSV_FILE, SPECIES_FILE):
        if not os.path.exists(path):
            sys.exit(f"Missing file: {path}")
    rows = read_rows(CSV_FILE)
    species = json.load(open(SPECIES_FILE, encoding="utf-8"))["species"]
    old = json.load(open(OLD_TRAITS, encoding="utf-8")) if os.path.exists(OLD_TRAITS) else {}
    old_species = old.get("species", {})
    old_doc_names = {v.get("document_name", k) for k, v in old_species.items()}
    alias_file = os.path.join("data", "species_aliases.json")  # {"guideline name": "EcoCrop name"}, approved by you
    aliases = {}
    if os.path.exists(alias_file):
        with open(alias_file, encoding="utf-8") as file:
            aliases = {k.lower(): v for k, v in json.load(file).items() if not k.startswith("_")}

    exact, by_binomial, by_synonym = {}, {}, {}
    duplicates = []
    for row in rows:
        name = clean(row.get("ScientificName"))
        if not name:
            continue
        if name.lower() in exact:
            duplicates.append(name)
            continue
        exact[name.lower()] = row
        by_binomial.setdefault(binomial(name), row)
        for synonym in re.split(r"[,;]", clean(row.get("SYNO"))):
            if len(synonym.split()) >= 2:
                by_synonym.setdefault(binomial(synonym), []).append(row)

    table2 = {}
    pattern = re.compile(r"Table 2 lists (.+?) as a synonym of (.+?)\.?\s*$")
    for entry in species:
        for note in entry.get("table2_notes", []):
            found = pattern.match(note["text"])
            if found:
                table2.setdefault(entry["scientific_name"], []).append(found.group(1).strip())

    def match(doc_name):
        if doc_name.lower() in exact:
            return exact[doc_name.lower()], "scientific name"
        for synonym in table2.get(doc_name, []):
            row = exact.get(synonym.lower()) or by_binomial.get(binomial(synonym))
            if row:
                return row, f"guideline Table 2 synonym ({synonym})"
        alias = aliases.get(doc_name.lower())
        if alias and alias.lower() in exact:
            return exact[alias.lower()], f"alias approved in species_aliases.json ({alias})"
        candidates = by_synonym.get(binomial(doc_name), [])
        if len(candidates) == 1:
            return candidates[0], "EcoCrop synonym list (review this match)"
        return None, None

    def relevant(entry):
        live_zones = [z for z in entry.get("sindh_zones", []) if z.get("status") != "Extinct"]
        return bool(live_zones) or bool(entry.get("salinity")) or entry["scientific_name"] in old_doc_names

    result, unmatched, no_ranges, all_issues, bases = {}, [], [], [], {}
    candidates = [e for e in species if relevant(e)]
    for entry in candidates:
        doc_name = entry["scientific_name"]
        row, basis = match(doc_name)
        if row is None:
            unmatched.append(doc_name)
            continue
        key = clean(row.get("ScientificName"))
        built, issues = build_entry(row, doc_name, basis, old_species.get(key))
        live_zones = {z["zone"].split(".")[0] for z in entry.get("sindh_zones", []) if z.get("status") != "Extinct"}
        if live_zones == {"5"}:  # the guideline lists only mangrove species under zone 5
            built["habitat"] = "coastal_mangrove"
            built["notes"] = (built["notes"] + " " if built["notes"] else "") + (
                "Listed in the guideline only under zone 5 (mangrove species). Climate and soil numbers cannot show "
                "whether a point is a tidal site."
            )
        if not any(k in built for k in ("temperature_c", "rainfall_mm", "ph", "salinity")):
            no_ranges.append(key)
            continue
        result[key] = built
        bases[basis.split(" (")[0]] = bases.get(basis.split(" (")[0], 0) + 1
        all_issues += [f"{key}: {text}" for text in issues]

    meta = dict(old.get("_meta", {}))
    meta.pop("transcribed_by", None)
    meta["source"] = "FAO EcoCrop database, CSV copy (EcoCrop_DB.csv) from the OpenCLIM/ecocrop repository"
    meta["built_by"] = "build_traits.py"
    meta["built_on"] = date.today().isoformat()
    meta.setdefault("range_format", "[min, max]. optimal = best range, absolute = outer limit the species can tolerate.")
    caveats = [c for c in meta.get("caveats", []) if "CSV copy" not in c]
    caveats.append(CSV_CAVEAT)
    meta["caveats"] = caveats
    output = {
        "_meta": meta,
        "not_in_ecocrop": [
            {"species": name, "note": "No EcoCrop record found by scientific name, guideline Table 2 synonym or EcoCrop synonym list."}
            for name in unmatched
        ],
        "species": dict(sorted(result.items())),
    }
    with open(NEW_TRAITS, "w", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=2)

    lines = [
        f"EcoCrop CSV rows read: {len(rows)} ({CSV_FILE})",
        f"Guideline species considered (listed in Sindh zone tables, or Annex 3, or already in the current traits file): {len(candidates)}",
        f"Written: {len(result)} species with ranges -> {NEW_TRAITS}",
        "Matched by: " + ", ".join(f"{k} = {v}" for k, v in sorted(bases.items())),
        f"Not found in EcoCrop ({len(unmatched)}): " + (", ".join(unmatched) or "none"),
        f"Found but no usable ranges ({len(no_ranges)}): " + (", ".join(no_ranges) or "none"),
        f"Duplicate EcoCrop names ignored (first row used): {len(duplicates)}",
        "",
        "SOURCE VALUES THAT CONTRADICT THEMSELVES (those parts are not used):",
    ] + (["  " + t for t in all_issues] or ["  none"])
    reviews = [f"  {k}: {v['match_basis']}" for k, v in result.items() if "review" in v["match_basis"]]
    lines += ["", "MATCHES TO REVIEW (found only through EcoCrop's synonym list):"] + (reviews or ["  none"])

    genus_index = {}
    for row in rows:
        full = clean(row.get("ScientificName"))
        if full:
            genus_index.setdefault(full.split()[0].lower(), []).append(full)
    lines += ["", "NOT FOUND: SAME-GENUS NAMES IN ECOCROP (hints for you to check, nothing here is used automatically):"]
    for name in unmatched:
        genera = {name.split()[0].lower()} | {syn.split()[0].lower() for syn in table2.get(name, [])}
        if name.split()[0].lower() in ("vachellia", "senegalia"):
            genera.add("acacia")  # these genera were split out of Acacia, so EcoCrop may list the old name
        names = sorted({n for g in genera for n in genus_index.get(g, [])})
        shown = ", ".join(names[:15]) + (" ..." if len(names) > 15 else "")
        lines.append(f"  {name}: " + (shown if names else "no species of this genus in EcoCrop"))

    lines += ["", "COMPARISON WITH THE CURRENT species_traits.json (values typed from portal screenshots):"]
    differences = 0
    for name, previous in old_species.items():
        new = result.get(name)
        if new is None:
            lines.append(f"  {name}: NOT in the new file")
            differences += 1
            continue
        for field in ("temperature_c", "rainfall_mm", "ph", "salinity"):
            if previous.get(field) != new.get(field):
                differences += 1
                lines.append(f"  {name} / {field}: current {json.dumps(previous.get(field))} | CSV {json.dumps(new.get(field))}")
    lines.append(f"  {len(old_species)} species compared, {differences} difference(s)." if old_species else "  no current file to compare.")
    text = "\n".join(lines)
    with open(REPORT, "w", encoding="utf-8") as file:
        file.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()