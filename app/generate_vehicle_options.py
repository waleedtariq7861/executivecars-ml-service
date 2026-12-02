"""Build the runtime vehicle-options index from the same cleaned data used for ML.

This does not train or change the valuation model.  It creates a compact lookup
asset so dropdowns never need to read the source CSV at runtime.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .data import clean_dataframe
from .variant_catalog import (
    ENGINE_NAME_TOLERANCE,
    MIN_FIXED_SHARE,
    MIN_VALUE_LISTINGS,
    MIN_SPEC_SHARE,
    MIN_VARIANT_LISTINGS,
    align_models,
    build_variants,
    load_variant_source,
)


MIN_MODEL_ROWS = 3
MIN_SPEC_ROWS = 2
SPEC_COLUMNS = {
    "engines": "engineCapacity",
    "transmissions": "transmission",
    "fuels": "fuelType",
    "bodyTypes": "bodyType",
    "assemblies": "assemblyType",
}


def options(series: pd.Series, numeric: bool = False) -> list[dict]:
    counts = series.dropna().value_counts()
    result = []
    for value, count in counts.items():
        if int(count) < MIN_SPEC_ROWS:
            continue
        value = int(value) if numeric else str(value)
        if value in ("", "Unknown"):
            continue
        result.append({"value": value, "count": int(count)})
    return result


SOURCES = (
    {"key": "training", "name": "Pakistan Used Car Prices 2023 (pakwheels_used_car_data_v02.csv)", "author": "Talha Barkaat Ahmad",
     "url": "https://www.kaggle.com/datasets/talhabarkaatahmad/pakistan-used-car-prices-2023", "licence": "CC BY-SA 4.0"},
    {"key": "v2021", "name": "Used car prices in Pakistan 2021", "author": "Syed Mustafa Imam",
     "url": "https://www.kaggle.com/datasets/mustafaimam/used-car-prices-in-pakistan-2021", "licence": "CC0"},
    {"key": "v2026", "name": "Pakistan Used Cars Dataset: Prices & Specs 2026", "author": "Danish Javaid Meo",
     "url": "https://www.kaggle.com/datasets/danishjmeo/pakistan-used-cars-dataset-prices-and-specs-2026",
     "licence": "Other: research and educational use only"},
)


def build(frame: pd.DataFrame, variant_sources: list[pd.DataFrame] | None = None) -> dict:
    known_models = set(zip(frame["make"], frame["model"]))
    aligned = [align_models(source, known_models) for source in variant_sources or []]
    variants = build_variants(aligned, frame, last_year=int(frame["modelYear"].max()))
    used = {"v2021": 0, "v2026": 0}
    for listed in variants.values():
        for variant in listed:
            for key, count in variant["sources"].items():
                used[key] += count
    models = []
    for (make, model), group in frame.groupby(["make", "model"], sort=True):
        if len(group) < MIN_MODEL_ROWS:
            continue
        years = []
        for year, year_group in group.groupby("modelYear", sort=False):
            if not pd.notna(year):
                continue
            item = {"year": int(year), "count": int(len(year_group))}
            for name, column in SPEC_COLUMNS.items():
                series = year_group[column]
                if column == "assemblyType":
                    # The training CSV marks only imported cars; a blank (cleaned to "Unknown") is a local car.
                    series = series.replace("Unknown", "Local")
                item[name] = options(series, numeric=column == "engineCapacity")
            item["variants"] = variants.get((str(make), str(model), int(year)), [])
            years.append(item)
        if not years:
            continue
        models.append({"make": str(make), "model": str(model), "count": int(len(group)), "years": sorted(years, key=lambda item: item["year"], reverse=True)})

    makes = []
    for make, group in pd.DataFrame(models).groupby("make", sort=True):
        listed = group.drop(columns="make").to_dict("records")
        makes.append({"make": str(make), "count": sum(item["count"] for item in listed), "models": sorted(listed, key=lambda item: (-item["count"], item["model"]))})
    rows_used = {"training": int(len(frame)), **used}
    return {
        "version": 2,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "source": "cleaned_ml_training_dataset",
        "sources": [{**{k: v for k, v in source.items() if k != "key"}, "rowsUsed": rows_used[source["key"]]} for source in SOURCES],
        "filtering": {
            "minimumModelRows": MIN_MODEL_ROWS, "minimumSpecificationRowsPerModelYear": MIN_SPEC_ROWS, "excludedValues": ["Unknown", ""],
            "minimumVariantListings": MIN_VARIANT_LISTINGS, "minimumVariantSpecificationShare": MIN_SPEC_SHARE,
            "minimumFixedValueShare": MIN_FIXED_SHARE, "minimumListingsPerValue": MIN_VALUE_LISTINGS,
            "engineNameTolerance": ENGINE_NAME_TOLERANCE,
        },
        "makes": sorted(makes, key=lambda item: (-item["count"], item["make"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(Path(__file__).resolve().parents[1] / "pakwheels_used_car_data_v02.csv"))
    parser.add_argument("--output", default=str(Path(__file__).resolve().parent / "reference" / "vehicle_options.json"))
    parser.add_argument("--variants-2021", help="Kaggle 'Used car prices in Pakistan 2021' cleaned CSV (not kept in Git)")
    parser.add_argument("--variants-2026", help="Kaggle 'Pakistan Used Cars Dataset: Prices & Specs 2026' CSV (not kept in Git)")
    args = parser.parse_args()
    raw = pd.read_csv(args.dataset)
    cleaned, _ = clean_dataframe(raw)
    sources = []
    if args.variants_2021:
        sources.append(load_variant_source(args.variants_2021, "v2021"))
    if args.variants_2026:
        sources.append(load_variant_source(args.variants_2026, "v2026"))
    result = build(cleaned, variant_sources=sources)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Compact: the backend fetches this file from the service every hour.
    output.write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {output}: {len(result['makes'])} makes")


if __name__ == "__main__":
    main()
