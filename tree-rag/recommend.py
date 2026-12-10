"""Rule-based species check for one point: site numbers against FAO EcoCrop ranges.

No language model and no network access in this file. It only compares numbers, so the frozen
RAG files (ingest.py, retrieval.py, answer.py) and their configuration hash are not touched.

Status of one checked value:
  optimal      inside the optimal range
  marginal     outside optimal, but inside the absolute range (the species can tolerate it)
  outside      outside the absolute range
  unknown      no site value, or the species range is missing on that side
  not_applied  the check was switched off (rainfall when irrigation is assumed)

Verdict of one species (a statement about reference ranges, NOT a planting recommendation):
  all_optimal     every checked value is optimal
  within_limits   no checked value is outside the absolute range, at least one is marginal
  outside_limits  at least one checked value is outside the absolute range
  no_data         nothing could be checked

When a site input is missing (for example the soil service gave no pH), the check is INCOMPLETE: the verdicts
only use the inputs that were available. The result says so ("complete": false) so the page does not present
a partial check as a full one.

The optional guideline zone (1 to 6) changes only the ORDER of species that have the same verdict: species the
guideline lists for that zone come first. It never changes a verdict.
"""
import json
import os

TRAITS_FILE = os.getenv("SPECIES_TRAITS_JSON", os.path.join("data", "species_traits.json"))
SPECIES_FILE = os.getenv("SPECIES_JSON", os.path.join("data", "species.json"))  # built by build_species.py
_DOC_CACHE = {}  # path -> (file modified time, {scientific name: entry})

SALINITY_ORDER = {"low": 0, "medium": 1, "high": 2}
SALINITY_TEXT = {
    "low": "low (< 4 dS/m)",
    "medium": "medium (4 to 10 dS/m)",
    "high": "high (> 10 dS/m)",
}
ZONES = ("1", "2", "3", "4", "5", "6")  # the six Sindh zones of the national guideline
# A value closer than this to an absolute limit is flagged near_limit (same units as the value).
NEAR_LIMIT = {"temperature_c": 1.0, "rainfall_mm": 25.0, "ph": 0.3}
VERDICT_ORDER = {"all_optimal": 0, "within_limits": 1, "outside_limits": 2, "no_data": 3}

SOURCE_LABEL = "Reference database (FAO EcoCrop). Global ranges, not specific to Sindh and not document evidence."
TEMPERATURE_NOTE = (
    "Temperature is compared as the annual mean from NASA POWER. The exact meaning of the EcoCrop "
    "temperature range is not confirmed, so treat this check as approximate."
)
SALINITY_NOTE = (
    "Soil salinity cannot be measured from the gridded data, so it was not checked. Ask the assistant "
    "about salinity: it answers only from the project documents."
)
SALINITY_USER_NOTE = (
    "Salinity was set by the user, not measured. EcoCrop classes are read as the highest salinity a "
    "species tolerates. They are not the same scale as Low/Medium/High in the guideline."
)
ZONE_NOTE = (
    "The guideline does not say which zone a point belongs to, so the zone was chosen by the user. It only "
    "changes the order of the list (species the guideline lists for that zone come first), not any check."
)
DISCLAIMER = (
    "District-level screening from gridded data and reference ranges. Confirm with a local forestry or "
    "agriculture expert before planting."
)


def load_traits(path=TRAITS_FILE):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def load_documents(path=SPECIES_FILE):
    """species.json (built from the knowledge-base tables) indexed by scientific name. {} when the file is missing."""
    if not os.path.exists(path):
        return {}
    modified = os.path.getmtime(path)
    hit = _DOC_CACHE.get(path)
    if hit is None or hit[0] != modified:
        with open(path, encoding="utf-8") as file:
            entries = json.load(file).get("species", [])
        hit = (modified, {e["scientific_name"]: e for e in entries})
        _DOC_CACHE[path] = hit
    return hit[1]


def _document_info(entry):
    """What the guideline tables say about one species (Sindh zones, Annex 3 salinity). Facts with pages only."""
    if not entry:
        return None
    names = []
    for item in sorted(entry.get("local_names", []), key=lambda n: n.get("section") != "Sindh zone tables"):
        if item["text"] not in names:
            names.append(item["text"])
    return {
        "sindh_zones": [
            {"zone": z["zone"], "category": z["category"], "status": z["status"], "page": z["page"]}
            for z in entry.get("sindh_zones", [])
        ],
        "annex3_salinity": [{"level": x["level"], "page": x["page"]} for x in entry.get("salinity", [])],
        "local_names": names[:3],
    }


def _zone_number(item):
    """'2. Irrigated Plains (Perennial)' -> '2' (the page code reads the number the same way)."""
    return str(item.get("zone", "")).split(".")[0].strip()


def _live_zones(info):
    """Sindh zone listings of a species, without the rows the guideline marks as Extinct."""
    return [z for z in (info or {}).get("sindh_zones", []) if z.get("status") != "Extinct"]


def _is_main(listing):
    return str(listing.get("category", "")).lower().startswith("main")


def _guideline_rank(info, zone):
    """Order key for species with the same verdict (0 comes first):
    0 main species of the chosen zone, 1 other listing in the chosen zone, 2 main species of any Sindh zone,
    3 any other live listing, 4 not listed in the Sindh zone tables."""
    zones = _live_zones(info)
    if zone:
        chosen = [z for z in zones if _zone_number(z) == zone]
        if any(_is_main(z) for z in chosen):
            return 0
        if chosen:
            return 1
    if any(_is_main(z) for z in zones):
        return 2
    return 3 if zones else 4


def _zone_listing(info, zone):
    """The guideline rows (with pages) for the chosen zone. [] when no zone was chosen or the species is not listed."""
    if not zone:
        return []
    return [
        {"zone": _zone_number(z), "category": z["category"], "page": z["page"]}
        for z in _live_zones(info)
        if _zone_number(z) == zone
    ]


def _near_limit(value, absolute, tolerance):
    return any(edge is not None and abs(value - edge) <= tolerance for edge in absolute)


def _range_check(value, ranges, tolerance):
    """Compare one number with the optimal and absolute [min, max] ranges of a species."""
    check = {"status": "unknown", "value": value, "optimal": None, "absolute": None, "near_limit": False}
    if not ranges:
        return check
    optimal = ranges.get("optimal")
    absolute = ranges.get("absolute")
    check["optimal"], check["absolute"] = optimal, absolute
    if value is None or not optimal or not absolute:
        return check

    low_opt, high_opt = optimal
    low_abs, high_abs = absolute  # either may be None when the source value is unusable
    if low_opt <= value <= high_opt:
        status = "optimal"
    elif low_abs is not None and value < low_abs:
        status = "outside"
    elif high_abs is not None and value > high_abs:
        status = "outside"
    elif value < low_opt:
        status = "marginal" if low_abs is not None else "unknown"
    else:
        status = "marginal" if high_abs is not None else "unknown"

    check["status"] = status
    check["near_limit"] = status != "unknown" and _near_limit(value, absolute, tolerance)
    return check


def _salinity_check(site_class, species_salinity):
    """Compare the salinity class the user gave with the species' optimal and absolute classes."""
    species_salinity = species_salinity or {}
    optimal = species_salinity.get("optimal")
    absolute = species_salinity.get("absolute")
    check = {
        "status": "unknown",
        "value": site_class,
        "optimal": SALINITY_TEXT.get(optimal),
        "absolute": SALINITY_TEXT.get(absolute),
        "near_limit": False,
    }
    if site_class not in SALINITY_ORDER or optimal not in SALINITY_ORDER or absolute not in SALINITY_ORDER:
        return check
    level = SALINITY_ORDER[site_class]
    if level <= SALINITY_ORDER[optimal]:
        check["status"] = "optimal"
    elif level <= SALINITY_ORDER[absolute]:
        check["status"] = "marginal"
    else:
        check["status"] = "outside"
    return check


def _verdict(checks):
    known = [c["status"] for c in checks.values() if c["status"] not in ("unknown", "not_applied")]
    if not known:
        return "no_data"
    if "outside" in known:
        return "outside_limits"
    if "marginal" in known:
        return "within_limits"
    return "all_optimal"


def _summary(results, irrigated, salinity, missing):
    total = len(results)
    optimal = sum(1 for r in results if r["verdict"] == "all_optimal")
    within = sum(1 for r in results if r["verdict"] in ("all_optimal", "within_limits"))
    water = "irrigation assumed, rainfall not checked" if irrigated else "rain-fed, rainfall checked"
    text = (
        f"At this point, {within} of {total} reference species have no checked value outside their "
        f"EcoCrop limits ({water}). {optimal} of them have every checked value in the optimal range."
    )
    if salinity is None:
        text += " Salinity was not checked."
    if missing:
        text = (
            "INCOMPLETE CHECK (missing: " + ", ".join(missing) + "). Only the inputs that were available were "
            "compared, so these counts are not a full result. " + text
        )
    return text


def recommend(environment_result, traits, irrigated=False, salinity=None, documents=None, zone=None):
    """Check every species in `traits` against one point.

    environment_result: the dict returned by environment.get_environment (climate and/or soil may be None).
    traits: parsed species_traits.json.
    irrigated: True switches the rainfall check off (water is supplied).
    salinity: 'low', 'medium', 'high' or None. Only what the user states: it is never measured here.
    zone: '1' to '6' or None. The guideline zone the user says the land is in. Only changes the order.
    """
    documents = load_documents() if documents is None else documents
    zone = str(zone) if zone else None
    climate = environment_result.get("climate") or {}
    soil = environment_result.get("soil") or {}
    site = {
        "temperature_c": climate.get("temperature_mean_c"),
        "rainfall_mm": climate.get("rainfall_annual_mm"),
        "ph": soil.get("ph"),
    }
    needed = [("temperature", site["temperature_c"]), ("soil pH", site["ph"])]
    if not irrigated:
        needed.insert(1, ("rainfall", site["rainfall_mm"]))
    missing = [name for name, value in needed if value is None]

    results = []
    for name, data in traits.get("species", {}).items():
        if irrigated:
            rainfall = {
                "status": "not_applied",
                "value": site["rainfall_mm"],
                "optimal": (data.get("rainfall_mm") or {}).get("optimal"),
                "absolute": (data.get("rainfall_mm") or {}).get("absolute"),
                "near_limit": False,
            }
        else:
            rainfall = _range_check(site["rainfall_mm"], data.get("rainfall_mm"), NEAR_LIMIT["rainfall_mm"])
        checks = {
            "temperature": _range_check(site["temperature_c"], data.get("temperature_c"), NEAR_LIMIT["temperature_c"]),
            "rainfall": rainfall,
            "ph": _range_check(site["ph"], data.get("ph"), NEAR_LIMIT["ph"]),
            "salinity": _salinity_check(salinity, data.get("salinity")),
        }
        statuses = [c["status"] for c in checks.values()]
        counts = {s: statuses.count(s) for s in ("optimal", "marginal", "outside", "unknown", "not_applied")}
        doc_name = data.get("document_name", name)
        info = _document_info(documents.get(doc_name))
        conflicts = []
        if (salinity == "high" and checks["salinity"]["status"] == "outside" and info
                and any(x["level"] == "High" for x in info["annex3_salinity"])):
            conflicts.append(
                "Guideline Annex 3 lists this species as High salinity tolerance, which differs from the EcoCrop "
                "limit used here. The two scales are not the same."
            )
        results.append({
            "species": name,
            "document_name": doc_name if doc_name != name else None,
            "documents": info,
            "verdict": _verdict(checks),
            "checks": checks,
            "not_checked": [k for k, c in checks.items() if c["status"] == "unknown"],
            "counts": counts,
            "abiotic_tolerance": data.get("abiotic_tolerance", []),
            "notes": data.get("notes") or "",
            "data_issue": data.get("data_issue"),
            "habitat": data.get("habitat"),
            "source_conflicts": conflicts,
            "zone_listing": _zone_listing(info, zone),
            "_rank": _guideline_rank(info, zone),
        })

    # Same verdict: species the guideline lists (chosen zone first, main species first) come before the others.
    # The alphabet is only the last tie-break.
    results.sort(key=lambda r: (VERDICT_ORDER[r["verdict"]], r["_rank"], r["counts"]["outside"], r["counts"]["marginal"], r["species"]))
    for r in results:
        del r["_rank"]

    notes = [SOURCE_LABEL, TEMPERATURE_NOTE,
             "Sindh zone listings and Annex 3 salinity come from the project documents (page numbers shown). "
             "They sit beside the EcoCrop check and are not part of it."]
    if irrigated:
        notes.append(
            "Rainfall was not checked because irrigation was assumed. Species that need more rain than this "
            "site receives depend on reliable irrigation."
        )
    else:
        notes.append(
            "Rainfall limits describe rain-fed growth. If water will be supplied, ask again with irrigation turned on."
        )
    notes.append(SALINITY_USER_NOTE if salinity else SALINITY_NOTE)
    if zone:
        notes.append(ZONE_NOTE)
    distance = soil.get("nearest_valid_pixel_m")
    if distance and distance > 300:
        notes.append(
            f"Soil pH comes from the nearest valid soil pixel, about {distance} m from the point (the exact point "
            "has no data, for example built-up land or water). Soil can change over this distance."
        )
    if missing:
        notes.append(
            "This check is incomplete because " + ", ".join(missing) + " could not be read for this point. "
            "Try again in a minute before relying on the list."
        )
    notes.append(DISCLAIMER)

    not_assessed = [
        {
            "species": item.get("species"),
            "reason": "No EcoCrop record, so no range check was possible. " + (item.get("note") or ""),
            "documents": _document_info(documents.get(item.get("species"))),
        }
        for item in traits.get("not_in_ecocrop", [])
    ]

    return {
        "point": environment_result.get("point"),
        "complete": not missing,
        "inputs": {
            "temperature_mean_c": site["temperature_c"],
            "rainfall_annual_mm": site["rainfall_mm"],
            "soil_ph": site["ph"],
            "labels": {"climate": climate.get("label"), "soil": soil.get("label")},
            "missing": missing,
            "errors": environment_result.get("errors") or {},
        },
        "assumptions": {"irrigated": bool(irrigated), "salinity": salinity, "zone": zone},
        "summary": _summary(results, irrigated, salinity, missing),
        "results": results,
        "not_assessed": not_assessed,
        "notes": notes,
        "source": (traits.get("_meta") or {}).get("citation"),
    }