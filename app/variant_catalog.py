"""Variant lists for the vehicle-options index, derived from used-car listings.

The training data has no variant column, so variants and their specifications come
from two public listing datasets (see README, "Data sources").  Only make/model/year
combinations the model was trained on are kept, and a variant is listed only when
enough listings agree on it.  Nothing here changes the valuation model.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Literal

import pandas as pd

from .data import clean_dataframe

MIN_VARIANT_LISTINGS = 3
MIN_SPEC_SHARE = 0.20
MIN_FIXED_SHARE = 0.80
MIN_VALUE_LISTINGS = 2
# A variant whose name states its engine ("TX 4.0") is offered only engine sizes within this distance of it;
# some listings carry a wrong engine size and would otherwise lock the variant to it.
ENGINE_NAME_TOLERANCE = 0.15
# Engine sizes this close are one engine written two ways (1798 / 1800 cc); they are offered once.
SAME_ENGINE_TOLERANCE = 0.01

_GENERATION = re.compile(r"\b\d+(st|nd|rd|th)\s*(\([^)]*\))?\s*generation\b", re.IGNORECASE)
_INTERIOR = re.compile(r"\b(black|beige|grey|gray|red|brown|white)\s+interior\b", re.IGNORECASE)
_SYNONYMS = (
    (r"\bauto gear shift\b", "ags"),
    (r"\bcvt-i\b", "cvt"),
    (r"\bvvt-i\b", "vvti"),
    (r"\bi-vtec\b", "ivtec"),
    (r"\bi-dsi\b", "idsi"),
    (r"\bprosmetic\b", "prosmatec"),
    (r"\bautomatic\b", "at"),
    (r"\bmanual\b", "mt"),
)
_RENAMES = {
    "v2021": {"Version": "variant", "Make_Year": "year", "Registered City": "registrationCity"},
    "v2026": {"price_pkr": "price", "mileage_km": "mileage"},
}
_UNKNOWN = {"", "Unknown"}
# Pakistani trim names state the fuel when it is not petrol ("Axio Hybrid 1.5").  When no
# listing of the variant records its fuel, the name is better evidence than the
# model-year majority, which would label a minority hybrid as petrol.
_FUEL_WORDS = (("hybrid", "Hybrid"), ("diesel", "Diesel"), ("cng", "CNG"), ("electric", "Electric"))


def _fuel_named_in(name: str) -> str | None:
    words = set(re.sub(r"[^a-z0-9 ]", " ", str(name).lower()).split())
    return next((fuel for word, fuel in _FUEL_WORDS if word in words), None)


def _without_noise(name: str) -> str:
    return _INTERIOR.sub(" ", _GENERATION.sub(" ", str(name)))


def normalise_variant_key(name: str) -> str:
    text = _without_noise(name).lower()
    for pattern, replacement in _SYNONYMS:
        text = re.sub(pattern, replacement, text)
    text = re.sub(r"[^a-z0-9. ]", " ", text)
    return " ".join(sorted(set(text.split())))


def display_variant_name(name: str) -> str:
    return " ".join(_without_noise(name).split())


def _flagged(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().ne("")


def load_variant_source(path: str | Path, kind: Literal["v2021", "v2026"]) -> pd.DataFrame:
    raw = pd.read_csv(path)
    if kind == "v2026":
        outlier = raw["price_outlier_flag"].astype(str).str.strip().str.lower().eq("true")
        raw = raw[~outlier & ~_flagged(raw["mileage_flag"]) & ~_flagged(raw["engine_cc_flag"])]
    raw = raw.rename(columns=_RENAMES[kind]).reset_index(drop=True)
    # clean_dataframe title-cases variants ("GLi" -> "Gli"), so the original spelling is
    # carried through its untouched sourceUrl column and restored afterwards.
    tokens = [f"{kind}:{index}" for index in range(len(raw))]
    original = dict(zip(tokens, raw["variant"].fillna("").astype(str)))
    raw = raw.assign(sourceUrl=tokens)
    cleaned, _ = clean_dataframe(raw)
    cleaned["variant"] = cleaned["sourceUrl"].map(original).map(display_variant_name)
    cleaned = cleaned[cleaned["variant"].ne("")]
    cleaned = cleaned.assign(source=kind, modelYear=cleaned["modelYear"].astype(int))
    columns = ["make", "model", "modelYear", "variant", "engineCapacity", "transmission", "fuelType", "assemblyType", "source"]
    return cleaned[columns].reset_index(drop=True)


def align_models(frame: pd.DataFrame, known: set[tuple[str, str]]) -> pd.DataFrame:
    """Rename models to the training data's names, dropping models it does not have.

    The training data, and the 2021 source, keep only the first word of a multi-word model and write the rest in
    front of the variant ("Wagon" + "R VXL").  A source that keeps the full name ("Wagon R" + "VXL") is rewritten the
    same way, and the moved words are kept in `modelRemainder`.
    """
    def training_name(make: str, model: str) -> tuple[str | None, str]:
        if (make, model) in known:
            return model, ""
        first, _, rest = str(model).partition(" ")
        if (make, first) in known:
            return first, rest.strip()
        return None, ""

    names = [training_name(make, model) for make, model in zip(frame["make"], frame["model"])]
    remainders = [rest for _, rest in names]
    variants = [f"{rest} {variant}".strip() if rest else variant for rest, variant in zip(remainders, frame["variant"])]
    aligned = frame.assign(model=[name for name, _ in names], variant=variants, modelRemainder=remainders)
    return aligned[aligned["model"].notna()].reset_index(drop=True)


def _shares(series: pd.Series, minimum: float, numeric: bool = False) -> list[dict]:
    """Values with at least `minimum` share of the known values and at least MIN_VALUE_LISTINGS listings."""
    known = series.dropna()
    known = known[~known.astype(str).isin(_UNKNOWN)]
    if known.empty:
        return []
    counts = known.astype(int).value_counts() if numeric else known.astype(str).value_counts()
    total = int(counts.sum())
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [
        {"value": int(value) if numeric else value, "count": int(count)}
        for value, count in ordered if count / total >= minimum and count >= MIN_VALUE_LISTINGS
    ]


def _engine_in_name(name: str) -> int | None:
    match = re.search(r"(?<![\d.])(\d\.\d)(?![\d.])", str(name))
    return round(float(match.group(1)) * 1000) if match else None


def _merge_spellings(engines: pd.Series) -> pd.Series:
    """Map every engine size to the most common size within SAME_ENGINE_TOLERANCE of it."""
    counts = engines.dropna().astype(int).value_counts()
    canonical: dict[int, int] = {}
    for value in sorted(counts.index, key=lambda size: (-counts[size], size)):
        canonical[value] = next((kept for kept in canonical.values() if abs(value - kept) <= kept * SAME_ENGINE_TOLERANCE), value)
    return engines.dropna().astype(int).map(canonical)


def _engines(group: pd.DataFrame, name: str) -> list[dict]:
    engines = _shares(_merge_spellings(group["engineCapacity"]), MIN_SPEC_SHARE, numeric=True)
    stated = _engine_in_name(name)
    if stated:
        engines = [engine for engine in engines if abs(engine["value"] - stated) <= stated * ENGINE_NAME_TOLERANCE]
    return engines


def _best_name(names: pd.Series) -> str:
    return min(Counter(names).items(), key=lambda item: (-item[1], item[0]))[0]


def build_variants(sources: list[pd.DataFrame], training: pd.DataFrame, last_year: int) -> dict[tuple[str, str, int], list[dict]]:
    if not sources:
        return {}
    rows = pd.concat(sources, ignore_index=True)
    rows = rows[rows["modelYear"] <= last_year]
    training_years = {key: group for key, group in training.groupby(["make", "model", "modelYear"])}
    known_year = [(make, model, year) in training_years for make, model, year in zip(rows["make"], rows["model"], rows["modelYear"])]
    rows = rows[pd.Series(known_year, index=rows.index, dtype=bool)]
    rows = rows.assign(key=rows["variant"].map(normalise_variant_key))
    # A "variant" that is only the rest of a shortened model name ("R" for Wagon R) names no trim.
    remainder_keys = set()
    if "modelRemainder" in rows:
        named = rows[rows["modelRemainder"].fillna("").ne("")]
        remainder_keys = {(make, model, normalise_variant_key(rest)) for make, model, rest in zip(named["make"], named["model"], named["modelRemainder"])}
    names_no_trim = [(make, model, key) in remainder_keys for make, model, key in zip(rows["make"], rows["model"], rows["key"])]
    rows = rows[rows["key"].ne("") & ~pd.Series(names_no_trim, index=rows.index, dtype=bool)]

    model_fuels = set(training["fuelType"].dropna().astype(str)) - _UNKNOWN
    result: dict[tuple[str, str, int], list[dict]] = {}
    for (make, model, year, _), group in rows.groupby(["make", "model", "modelYear", "key"]):
        if len(group) < MIN_VARIANT_LISTINGS:
            continue
        trained = training_years[(make, model, year)]
        from_2026 = group[group["source"] == "v2026"]
        from_2021 = group[group["source"] == "v2021"]
        name = _best_name(group["variant"])
        named_fuel = _fuel_named_in(name)
        # Only fuels the model was trained on may be offered ("Phev" or "Lpg" would be unknown to it).
        fuels = [fuel for fuel in _shares(from_2026["fuelType"], MIN_SPEC_SHARE) if fuel["value"] in model_fuels]
        if not fuels and named_fuel in model_fuels:
            fuels = [{"value": named_fuel, "count": int(len(group))}]
        elif not fuels:
            # The model year's fuel says nothing about how many of this variant's listings had it.
            fuels = [{**fuel, "count": int(len(group))} for fuel in _shares(trained["fuelType"], MIN_FIXED_SHARE)]
        # A body type is fixed only when the model year has a single one: the listings name no body per variant,
        # and a year with sedans and wagons (Corolla and Corolla Fielder) cannot say which this variant is.
        bodies = _shares(trained["bodyType"], 0)
        result.setdefault((make, model, int(year)), []).append({
            "name": name,
            "count": int(len(group)),
            "sources": {"v2021": int(len(from_2021)), "v2026": int(len(from_2026))},
            "engineCapacities": _engines(group, name),
            "transmissions": _shares(group["transmission"], MIN_SPEC_SHARE),
            "fuelTypes": fuels,
            "assemblyTypes": _shares(from_2021["assemblyType"], MIN_SPEC_SHARE),
            "bodyType": bodies[0]["value"] if len(bodies) == 1 else None,
        })
    for variants in result.values():
        variants.sort(key=lambda item: (-item["count"], item["name"]))
    return result
