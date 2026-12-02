import pandas as pd

from app.variant_catalog import (
    align_models,
    build_variants,
    display_variant_name,
    load_variant_source,
    normalise_variant_key,
)


def listing(make, model, year, variant, source, engine=998, transmission="Manual", fuel="Petrol", assembly="Unknown"):
    return {
        "make": make, "model": model, "modelYear": year, "variant": variant, "source": source,
        "engineCapacity": engine, "transmission": transmission, "fuelType": fuel, "assemblyType": assembly,
    }


def training(make, model, year, body="Hatchback", fuel="Petrol", copies=1):
    return [{"make": make, "model": model, "modelYear": year, "bodyType": body, "fuelType": fuel}] * copies


def values(items):
    return [item["value"] for item in items]


def variant_of(result, make, model, year, name=None):
    entries = result[(make, model, year)]
    return entries[0] if name is None else next(item for item in entries if item["name"] == name)


def frame_of(*pairs):
    return pd.DataFrame([{"make": make, "model": model, "modelYear": 2020, "variant": "X"} for make, model in pairs])


def test_normalise_variant_key_groups_spellings():
    assert normalise_variant_key("Auto Gear Shift") == "ags"
    assert normalise_variant_key("Altis Grande X CVT-i 1.8 Black Interior") == normalise_variant_key("Altis Grande X CVT-i 1.8 Beige Interior")
    assert normalise_variant_key("11th (FE) Generation Oriel") == normalise_variant_key("Oriel")
    assert normalise_variant_key("Altis 1.6 X CVT-i") == normalise_variant_key("Altis X CVT-i 1.6")


def test_display_name_drops_generation_and_interior():
    assert display_variant_name("Altis Grande X CVT-i 1.8 Black Interior") == "Altis Grande X CVT-i 1.8"
    assert display_variant_name("11th (FE) Generation Oriel") == "Oriel"
    assert display_variant_name("  GLi   1.3 VVTi ") == "GLi 1.3 VVTi"


def test_align_models_uses_training_names():
    known = {("Suzuki", "Wagon"), ("Toyota", "Corolla"), ("Toyota", "Land")}
    out = align_models(frame_of(("Suzuki", "Wagon R"), ("Toyota", "Land Cruiser"), ("Toyota", "Corolla Fielder"), ("Audi", "E-Tron"), ("Toyota", "Corolla")), known)
    assert list(zip(out.make, out.model)) == [("Suzuki", "Wagon"), ("Toyota", "Land"), ("Toyota", "Corolla"), ("Toyota", "Corolla")]
    # The rest of a shortened model name moves to the front of the variant, as the training-style sources write it
    # (the 2021 file and the training data both keep a Corolla Fielder as model "Corolla", variant "Fielder ...").
    assert list(out.variant) == ["R X", "Cruiser X", "Fielder X", "X"]
    assert list(out.modelRemainder) == ["R", "Cruiser", "Fielder", ""]


def test_a_variant_that_is_only_the_rest_of_the_model_name_is_not_listed():
    known = {("Suzuki", "Wagon")}
    from_2026 = align_models(pd.DataFrame([listing("Suzuki", "Wagon R", 2021, "VXL", "v2026")]), known)
    from_2021 = pd.DataFrame([listing("Suzuki", "Wagon", 2021, "R VXL", "v2021")] * 2 + [listing("Suzuki", "Wagon", 2021, "R", "v2021")] * 3)
    result = build_variants([from_2021, from_2026], pd.DataFrame(training("Suzuki", "Wagon", 2021)), last_year=2022)
    assert [(item["name"], item["count"]) for item in result[("Suzuki", "Wagon", 2021)]] == [("R VXL", 3)]


def test_variant_needs_three_listings_and_year_cut():
    rows = (
        [listing("Suzuki", "Cultus", 2021, "VXR", "v2021")] * 3
        + [listing("Suzuki", "Cultus", 2021, "VXL", "v2021")] * 2
        + [listing("Suzuki", "Cultus", 2023, "VXR", "v2026")] * 5
    )
    result = build_variants([pd.DataFrame(rows)], pd.DataFrame(training("Suzuki", "Cultus", 2021) + training("Suzuki", "Cultus", 2023)), last_year=2022)
    assert [item["name"] for item in result[("Suzuki", "Cultus", 2021)]] == ["VXR"]
    assert ("Suzuki", "Cultus", 2023) not in result


def test_variants_only_for_years_the_model_knows():
    rows = [listing("Suzuki", "Cultus", 2019, "VXR", "v2021")] * 3
    result = build_variants([pd.DataFrame(rows)], pd.DataFrame(training("Suzuki", "Cultus", 2021)), last_year=2022)
    assert result == {}


def test_spec_values_need_twenty_percent_share():
    rows = (
        [listing("Suzuki", "Cultus", 2021, "VXR", "v2021", engine=998, transmission="Manual")] * 6
        + [listing("Suzuki", "Cultus", 2021, "VXR", "v2021", engine=998, transmission="Auto")] * 3
        + [listing("Suzuki", "Cultus", 2021, "VXR", "v2021", engine=1300, transmission="Auto")]
    )
    result = build_variants([pd.DataFrame(rows)], pd.DataFrame(training("Suzuki", "Cultus", 2021)), last_year=2022)
    variant = variant_of(result, "Suzuki", "Cultus", 2021)
    assert variant["count"] == 10
    assert values(variant["engineCapacities"]) == [998]
    assert values(variant["transmissions"]) == ["Manual", "Auto"]


def test_body_type_fixed_only_with_eighty_percent_in_training():
    rows = [listing("Suzuki", "Cultus", 2021, "VXR", "v2021")] * 3 + [listing("Suzuki", "Alto", 2021, "VXR", "v2021")] * 3
    train = (
        training("Suzuki", "Cultus", 2021, copies=9) + training("Suzuki", "Cultus", 2021, body="Sedan")
        + training("Suzuki", "Alto", 2021, copies=7) + training("Suzuki", "Alto", 2021, body="Sedan", copies=3)
    )
    result = build_variants([pd.DataFrame(rows)], pd.DataFrame(train), last_year=2022)
    assert variant_of(result, "Suzuki", "Cultus", 2021)["bodyType"] == "Hatchback"
    assert variant_of(result, "Suzuki", "Alto", 2021)["bodyType"] is None


def test_fuel_from_v2026_rows_else_clear_training_majority():
    rows = (
        [listing("Suzuki", "Cultus", 2021, "VXR", "v2026", fuel="Petrol")] * 3
        + [listing("Suzuki", "Alto", 2021, "VXR", "v2021", fuel="Unknown")] * 3
        + [listing("Suzuki", "Mehran", 2019, "VX", "v2021", fuel="Unknown")] * 3
    )
    train = (
        training("Suzuki", "Cultus", 2021, fuel="CNG", copies=10)
        + training("Suzuki", "Alto", 2021, copies=9) + training("Suzuki", "Alto", 2021, fuel="CNG")
        + training("Suzuki", "Mehran", 2019, copies=6) + training("Suzuki", "Mehran", 2019, fuel="CNG", copies=4)
    )
    result = build_variants([pd.DataFrame(rows)], pd.DataFrame(train), last_year=2022)
    assert values(variant_of(result, "Suzuki", "Cultus", 2021)["fuelTypes"]) == ["Petrol"]
    assert values(variant_of(result, "Suzuki", "Alto", 2021)["fuelTypes"]) == ["Petrol"]
    assert values(variant_of(result, "Suzuki", "Mehran", 2019)["fuelTypes"]) == []


def test_fuel_named_in_the_variant_wins_over_the_year_majority():
    rows = [listing("Toyota", "Corolla", 2018, "Axio Hybrid 1.5", "v2021", fuel="Unknown")] * 3
    train = training("Toyota", "Corolla", 2018, body="Sedan", copies=19) + training("Toyota", "Corolla", 2018, body="Sedan", fuel="Hybrid")
    result = build_variants([pd.DataFrame(rows)], pd.DataFrame(train), last_year=2022)
    assert values(variant_of(result, "Toyota", "Corolla", 2018)["fuelTypes"]) == ["Hybrid"]


def test_fuel_the_model_never_saw_is_not_offered():
    rows = [listing("Toyota", "Prius", 2018, "PHV (Plug In Hybrid)", "v2026", fuel="Phev")] * 3
    train = training("Toyota", "Prius", 2018, body="Hatchback", fuel="Hybrid", copies=5)
    result = build_variants([pd.DataFrame(rows)], pd.DataFrame(train), last_year=2022)
    assert values(variant_of(result, "Toyota", "Prius", 2018)["fuelTypes"]) == ["Hybrid"]


def test_assembly_only_from_v2021_rows():
    rows = (
        [listing("Suzuki", "Cultus", 2021, "VXR", "v2021", assembly="Local")] * 3
        + [listing("Suzuki", "Swift", 2022, "GL", "v2026", assembly="Imported")] * 3
    )
    train = training("Suzuki", "Cultus", 2021) + training("Suzuki", "Swift", 2022)
    result = build_variants([pd.DataFrame(rows)], pd.DataFrame(train), last_year=2022)
    assert values(variant_of(result, "Suzuki", "Cultus", 2021)["assemblyTypes"]) == ["Local"]
    assert values(variant_of(result, "Suzuki", "Swift", 2022)["assemblyTypes"]) == []


def test_spellings_that_clean_to_one_name_are_one_entry():
    rows = [listing("Suzuki", "Cultus", 2021, "VXL AGS", "v2021")] * 2 + [listing("Suzuki", "Cultus", 2021, "vxl  ags", "v2026")] * 2
    result = build_variants([pd.DataFrame(rows)], pd.DataFrame(training("Suzuki", "Cultus", 2021)), last_year=2022)
    assert [(item["name"], item["count"], item["sources"]) for item in result[("Suzuki", "Cultus", 2021)]] == [("VXL AGS", 4, {"v2021": 2, "v2026": 2})]


def test_load_2021_source_keeps_original_variant_spelling(tmp_path):
    path = tmp_path / "2021.csv"
    pd.DataFrame([
        {"Make": "Toyota", "Model": "Corolla", "Version": "GLi 1.3 VVTi", "Price": 2_500_000, "Make_Year": 2018, "CC": 1300, "Assembly": "Local", "Mileage": 40_000, "Registered City": "Lahore", "Transmission": "Manual"},
        {"Make": "Toyota", "Model": "Corolla", "Version": "", "Price": 2_400_000, "Make_Year": 2018, "CC": 1300, "Assembly": "Local", "Mileage": 50_000, "Registered City": "Lahore", "Transmission": "Manual"},
    ]).to_csv(path, index=False)
    frame = load_variant_source(path, "v2021")
    assert list(frame.variant) == ["GLi 1.3 VVTi"]
    assert list(frame.source) == ["v2021"]
    assert list(frame.modelYear) == [2018] and list(frame.assemblyType) == ["Local"]


def test_load_2026_source_drops_flagged_rows(tmp_path):
    path = tmp_path / "2026.csv"
    base = {"brand": "Suzuki", "model": "Cultus", "variant": "VXL", "year": 2021, "price_pkr": 3_000_000, "price_outlier_flag": False,
            "mileage_km": 30_000, "mileage_flag": "", "fuel_type": "Petrol", "transmission": "Manual", "engine_cc": 1000,
            "engine_cc_flag": "", "city": "Lahore", "link": "https://example.test/1", "scraped_at": "2026-09-28"}
    pd.DataFrame([
        base,
        {**base, "mileage_km": 31_000, "price_outlier_flag": True},
        {**base, "mileage_km": 32_000, "mileage_flag": "implausible"},
        {**base, "mileage_km": 33_000, "engine_cc_flag": "impossible"},
    ]).to_csv(path, index=False)
    frame = load_variant_source(path, "v2026")
    assert len(frame) == 1 and frame.iloc[0].variant == "VXL" and frame.iloc[0].fuelType == "Petrol"


# --- the vehicle-options build -------------------------------------------------------------

import json
from pathlib import Path

from app.generate_vehicle_options import build


def training_frame():
    rows = []
    for index in range(6):
        rows.append({"make": "Suzuki", "model": "Cultus", "modelYear": 2021, "engineCapacity": 998, "transmission": "Manual",
                     "fuelType": "Petrol", "bodyType": "Hatchback", "assemblyType": "Local", "mileage": 10_000 + index})
    return pd.DataFrame(rows)


def all_years(index):
    return [year for make in index["makes"] for model in make["models"] for year in model["years"]]


def test_build_adds_variants_to_year_items():
    cultus = pd.DataFrame([listing("Suzuki", "Cultus", 2021, "VXR", "v2021", assembly="Local")] * 3)
    index = build(training_frame(), variant_sources=[cultus])
    year = all_years(index)[0]
    assert index["version"] == 2
    assert year["variants"][0]["name"] == "VXR"
    assert [source["licence"] for source in index["sources"]] == ["CC BY-SA 4.0", "CC0", "Other: research and educational use only"]


def test_build_without_sources_has_empty_variant_lists():
    index = build(training_frame())
    assert all(year["variants"] == [] for year in all_years(index))


def test_committed_index_is_consistent():
    index = json.loads((Path(__file__).resolve().parents[1] / "app" / "reference" / "vehicle_options.json").read_text(encoding="utf-8"))
    years = all_years(index)
    assert index["version"] == 2
    assert max(year["year"] for year in years) <= 2022
    assert sum(len(year["variants"]) for year in years) > 0
    for year in years:
        # The backend matches variants without regard to case or spacing, so names must differ in that sense too.
        names = [" ".join(variant["name"].lower().split()) for variant in year["variants"]]
        assert len(names) == len(set(names))


def test_committed_index_is_compact():
    text = (Path(__file__).resolve().parents[1] / "app" / "reference" / "vehicle_options.json").read_text(encoding="utf-8")
    assert "\n" not in text.strip() and ": " not in text[:200]


# --- assembly: the training CSV leaves local cars blank ("Unknown" after cleaning) -------------

from app.schemas import PredictionInput


def test_year_choices_call_a_blank_training_assembly_local():
    frame = training_frame().assign(assemblyType=["Unknown"] * 5 + ["Imported"])
    year = all_years(build(frame))[0]
    assert values(year["assemblies"]) == ["Local"]  # 5 local listings; 1 imported is below the 2-row minimum


def test_a_local_car_reaches_the_model_as_it_was_trained():
    base = {"make": "Toyota", "model": "Hilux", "year": 2022, "mileage": 30_000, "engineCapacity": 2800}
    assert PredictionInput(**base, assemblyType="Local").assemblyType == "Unknown"
    assert PredictionInput(**base, assemblyType="local ").assemblyType == "Unknown"
    assert PredictionInput(**base, assemblyType="Imported").assemblyType == "Imported"


# --- review fixes: specifications must be ones the model knows and the variant really has -----------------


def test_fuel_named_in_the_variant_but_unknown_to_the_model_is_not_offered():
    rows = [listing("Suzuki", "Mehran", 2007, "VX (CNG)", "v2021", engine=800, fuel="Unknown")] * 3
    train = training("Suzuki", "Mehran", 2007, copies=10)  # the training data has no CNG cars at all
    result = build_variants([pd.DataFrame(rows)], pd.DataFrame(train), last_year=2022)
    assert values(variant_of(result, "Suzuki", "Mehran", 2007)["fuelTypes"]) == ["Petrol"]


def test_engine_far_from_the_size_in_the_name_is_not_offered():
    rows = (
        [listing("Toyota", "Prado", 2008, "TX 4.0", "v2021", engine=2000)] * 7
        + [listing("Toyota", "Corolla", 2021, "Altis 1.8", "v2021", engine=1798)] * 4
        + [listing("Toyota", "Corolla", 2021, "Altis 1.8", "v2021", engine=1800)] * 4
        + [listing("Toyota", "Corolla", 2021, "Altis 1.8", "v2021", engine=1000)] * 2
    )
    train = training("Toyota", "Prado", 2008, body="SUV") + training("Toyota", "Corolla", 2021, body="Sedan")
    result = build_variants([pd.DataFrame(rows)], pd.DataFrame(train), last_year=2022)
    assert values(variant_of(result, "Toyota", "Prado", 2008)["engineCapacities"]) == []
    # 1798 and 1800 are one engine written two ways: offered once, as the more common spelling.
    assert variant_of(result, "Toyota", "Corolla", 2021)["engineCapacities"] == [{"value": 1798, "count": 8}]


def test_a_specification_value_needs_two_listings():
    rows = [listing("Suzuki", "Cultus", 2021, "VXR", "v2021", engine=998)] * 4 + [listing("Suzuki", "Cultus", 2021, "VXR", "v2021", engine=1300)]
    result = build_variants([pd.DataFrame(rows)], pd.DataFrame(training("Suzuki", "Cultus", 2021)), last_year=2022)
    assert values(variant_of(result, "Suzuki", "Cultus", 2021)["engineCapacities"]) == [998]


def test_body_type_is_fixed_only_when_the_model_year_has_one():
    rows = [listing("Toyota", "Corolla", 2017, "Fielder Hybrid G", "v2021", engine=1500)] * 3
    train = training("Toyota", "Corolla", 2017, body="Sedan", copies=9) + training("Toyota", "Corolla", 2017, body="Station Wagon", copies=2)
    result = build_variants([pd.DataFrame(rows)], pd.DataFrame(train), last_year=2022)
    assert variant_of(result, "Toyota", "Corolla", 2017)["bodyType"] is None


def test_fuel_from_the_model_year_majority_counts_the_variant_listings():
    rows = [listing("Suzuki", "Alto", 2021, "VXR", "v2021", fuel="Unknown")] * 3
    train = training("Suzuki", "Alto", 2021, copies=40)
    result = build_variants([pd.DataFrame(rows)], pd.DataFrame(train), last_year=2022)
    assert variant_of(result, "Suzuki", "Alto", 2021)["fuelTypes"] == [{"value": "Petrol", "count": 3}]


def test_sources_with_no_usable_year_give_no_variants():
    rows = [listing("Suzuki", "Cultus", 2024, "VXR", "v2026")] * 3
    assert build_variants([pd.DataFrame(rows)], pd.DataFrame(training("Suzuki", "Cultus", 2021)), last_year=2022) == {}
