"""Reference answers about one named tree, from the FAO EcoCrop ranges in data/species_traits.json.

No language model, no network. main.py calls lookup(question) BEFORE the document pipeline. It answers only when
  - the question names a tree from the reference list (scientific name, or a local name from the guideline tables), AND
  - the question asks about a growing condition (rainfall, temperature, soil pH, salinity, drainage, tolerance),
    or asks in general for the growing conditions, AND
  - the question does not ask what a document says (guideline, annex, paper, study, zone, page ...).
Otherwise it returns None and the normal document search runs. It never touches answer.py, so the configuration
hash and the evaluation numbers of the document pipeline do not change.

If a name can mean several trees it asks which one is meant instead of choosing.
The answer always says that it comes from a reference database, not from the project documents.
"""
import os
import re

import recommend

MAX_SPECIES = 3  # a question naming more trees than this goes to the document search

DOC_WORDS = re.compile(
    r"\b(guideline|guidelines|annex|zone|zones|paper|papers|study|studies|survey|experiment|experiments|"
    r"document|documents|table|page|pages|kaleri|rajpar|sirohi|evidence|cited|citation|according to)\b", re.I)
INTENTS = {
    "rainfall": re.compile(r"rain|barish|baarish|barsat|precipitation|water requirement|irrigat", re.I),
    "temperature": re.compile(r"temperature|garmi|sardi|thand|\bheat\b|frost|\bcold\b|\bhot\b", re.I),
    "ph": re.compile(r"\bph\b|acid|alkalin|soil reaction", re.I),
    "salinity": re.compile(r"salin|\bsalt|khari|khaari|namak|sodic", re.I),
    "drainage": re.compile(r"drainage|waterlog|well[- ]drained|poorly drained", re.I),
    "tolerance": re.compile(r"drought|\bfire\b|flood|\bwind\b|graz|browsing|salt spray", re.I),
}
GENERAL = re.compile(r"requirement|conditions|\bneeds?\b|\branges?\b|climate|ecolog|growing", re.I)
ALL_INTENTS = ["rainfall", "temperature", "ph", "salinity", "drainage", "tolerance"]

# Common names that are not in the guideline tables. Only used when the tree is in the reference list.
COMMON = {
    "shisham": "Dalbergia sissoo", "sheesham": "Dalbergia sissoo",
    "neem": "Azadirachta indica",
    "mango": "Mangifera indica",
    "date palm": "Phoenix dactylifera", "khajoor": "Phoenix dactylifera", "khajur": "Phoenix dactylifera",
    "jamun": "Syzygium cumini",
    "tamarind": "Tamarindus indica", "imli": "Tamarindus indica",
    "moringa": "Moringa oleifera", "sohanjna": "Moringa oleifera",
    "banyan": "Ficus benghalensis", "bargad": "Ficus benghalensis",
    "arjun": "Terminalia arjuna",
    "karanj": "Pongamia pinnata",
}
STOP = {"tree", "trees", "none", "other", "blank", "shrub", "native", "exotic", "main", "species"}

_CACHE = {}


def _traits():
    path = recommend.TRAITS_FILE
    if not os.path.exists(path):
        return None
    modified = os.path.getmtime(path)
    hit = _CACHE.get("traits")
    if hit is None or hit[0] != modified:
        hit = (modified, recommend.load_traits(path))
        _CACHE["traits"] = hit
    return hit[1]


def _norm(text):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(text).lower()).split())


def _build_index(traits, documents):
    """normalised name -> set of keys of traits['species']."""
    species = traits.get("species", {})
    by_doc, index = {}, {}

    def add(name, key):
        norm = _norm(name)
        if len(norm) >= 4 and norm not in STOP:
            index.setdefault(norm, set()).add(key)

    for key, data in species.items():
        by_doc[data.get("document_name", key)] = key
        for name in (key, data.get("document_name"), data.get("ecocrop_name")):
            if name:
                add(name, key)
    for doc_name, entry in documents.items():
        key = by_doc.get(doc_name)
        if not key:
            continue
        for item in entry.get("local_names", []):
            for part in re.split(r"[,;/()]", item.get("text", "")):
                add(part, key)
    for name, target in COMMON.items():
        if target in species:
            add(name, target)
    return index


def _find(question, index):
    """Trees named in the question. Returns (keys found, [(name, keys)] that are ambiguous, text left over)."""
    text = " " + _norm(question) + " "
    found, ambiguous = [], []
    for name in sorted(index, key=len, reverse=True):
        pattern = f" {name} "
        if pattern not in text:
            continue
        text = text.replace(pattern, " ")
        keys = index[name]
        if len(keys) == 1:
            key = next(iter(keys))
            if key not in found:
                found.append(key)
        else:
            ambiguous.append((name, sorted(keys)))
    return found, ambiguous, text


def _genus_ambiguity(species, found, rest):
    """A genus word alone (for example 'eucalyptus') when the reference list has several species of it."""
    genera = {}
    for key in species:
        genera.setdefault(key.split()[0].lower(), []).append(key)
    out = []
    for genus, keys in genera.items():
        if len(keys) >= 2 and f" {genus} " in rest and not any(k.lower().startswith(genus + " ") for k in found):
            out.append((genus, sorted(keys)))
    return out


def _n(value):
    return str(int(value)) if float(value).is_integer() else str(value)


def _range_text(ranges, unit):
    if not ranges:
        return None
    parts = []
    for label, pair in (("best", ranges.get("optimal")), ("tolerated", ranges.get("absolute"))):
        if not pair:
            continue
        low, high = pair
        if low is not None and high is not None:
            parts.append(f"{label} {_n(low)} to {_n(high)}{unit}")
        elif low is not None:
            parts.append(f"{label} from {_n(low)}{unit} (the upper limit is not available)")
        elif high is not None:
            parts.append(f"{label} up to {_n(high)}{unit} (the lower limit is not available)")
    return ", ".join(parts) or None


def _title(key, data, info):
    names = []
    for text in (info or {}).get("local_names", [])[:3]:
        first = re.split(r"[,;]", text)[0].strip()
        if first and first.lower() not in ("(blank)", "blank") and first not in names:
            names.append(first)
    doc_name = data.get("document_name")
    title = key
    if doc_name and doc_name != key:
        title += f" (guideline name: {doc_name})"
    return title + (f", local name: {', '.join(names[:2])}" if names else "")


def _species_block(key, data, info, intents):
    lines = [_title(key, data, info)]
    if data.get("habitat") == "coastal_mangrove":
        lines.append("- This is a mangrove species: it grows only in tidal (sea-water) areas.")
    for intent in intents:
        if intent == "rainfall":
            text = _range_text(data.get("rainfall_mm"), " mm per year")
            lines.append(
                f"- Rainfall: {text}. These ranges describe rain-fed growth; with irrigation less rain can work."
                if text else "- Rainfall: no range stored.")
        elif intent == "temperature":
            text = _range_text(data.get("temperature_c"), " °C")
            lines.append(
                f"- Temperature: {text}. EcoCrop's exact definition (growing period or annual mean) is not confirmed."
                if text else "- Temperature: no range stored.")
        elif intent == "ph":
            text = _range_text(data.get("ph"), "")
            lines.append(f"- Soil pH: {text}." if text else "- Soil pH: no range stored.")
        elif intent == "salinity":
            sal = data.get("salinity") or {}
            if sal.get("optimal") and sal.get("absolute"):
                line = (f"- Salinity (EcoCrop class): best {recommend.SALINITY_TEXT[sal['optimal']]}, tolerated up to "
                        f"{recommend.SALINITY_TEXT[sal['absolute']]}. This is EcoCrop's scale, not the Low/Medium/High of the guideline.")
            else:
                line = "- Salinity: no EcoCrop class stored."
            annex = [x for x in (info or {}).get("annex3_salinity", [])]
            if annex:
                line += " The guideline's Annex 3 lists it as " + ", ".join(f"{x['level']} (p.{x['page']})" for x in annex) + \
                        ". The two scales are different and are not converted."
            lines.append(line)
        elif intent == "drainage":
            drainage = data.get("drainage") or {}
            if drainage:
                lines.append(f"- Drainage: best {', '.join(drainage.get('optimal') or ['not stored'])}; "
                             f"tolerated {', '.join(drainage.get('absolute') or ['not stored'])}.")
            else:
                lines.append("- Drainage: no entry stored.")
        elif intent == "tolerance":
            tolerates = data.get("abiotic_tolerance") or []
            susceptible = data.get("abiotic_susceptibility") or []
            if tolerates or susceptible:
                bits = []
                if tolerates:
                    bits.append("tolerates " + ", ".join(tolerates))
                if susceptible:
                    bits.append("is susceptible to " + ", ".join(susceptible))
                lines.append("- EcoCrop says it " + " and ".join(bits) + ".")
            else:
                lines.append("- EcoCrop lists no tolerance or susceptibility for this tree.")
    zones = recommend._live_zones(info)
    if zones:
        lines.append("- Guideline (a project document, shown beside the reference ranges): Sindh zones: " + "; ".join(
            f"zone {recommend._zone_number(z)}, {z['category'].replace(' Species', '').lower()} (p.{z['page']})" for z in zones) + ".")
    if data.get("data_issue"):
        lines.append("- Data note: " + data["data_issue"])
    if data.get("notes"):
        lines.append("- EcoCrop note: " + data["notes"])
    return "\n".join(lines)


def _ask_which(items):
    parts = [f"\"{name}\" can mean more than one tree in the reference list: {', '.join(keys)}." for name, keys in items]
    return (" ".join(parts) + " Which one do you mean? Ask again with the scientific name.")


def lookup(question):
    """The reference answer as text, or None when the question should go to the document search."""
    if DOC_WORDS.search(question):
        return None
    intents = [name for name, rx in INTENTS.items() if rx.search(question)]
    general = bool(GENERAL.search(question))
    if not intents and not general:
        return None
    traits = _traits()
    if not traits:
        return None
    species = traits.get("species", {})
    documents = recommend.load_documents()
    index = _build_index(traits, documents)
    found, ambiguous, rest = _find(question, index)
    ambiguous += _genus_ambiguity(species, found, rest)
    if not found and not ambiguous:
        return None
    if not found:
        return _ask_which(ambiguous)
    if len(found) > MAX_SPECIES:
        return None
    if not intents:
        intents = ALL_INTENTS

    blocks = []
    for key in found:
        data = species[key]
        info = recommend._document_info(documents.get(data.get("document_name", key)))
        blocks.append(_species_block(key, data, info, intents))
    text = "Reference database (FAO EcoCrop), not document evidence.\n\n" + "\n\n".join(blocks)
    if ambiguous:
        text += "\n\nNote: " + _ask_which(ambiguous)
    text += (
        "\n\nThese are global reference ranges, not measured in Sindh. This is not a planting recommendation: "
        "use the Map Explorer for a check at a point, and confirm with a local forestry or agriculture expert."
    )
    return text