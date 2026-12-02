# Predictor Variant Catalogue Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every car the model knows gets a data-derived variant list whose choice fills the specifications, with no free-text variant, enforced by the server.

**Architecture:** The `ml` repo's vehicle-options build gains a variant step that reads two external Kaggle files and writes variants into `app/reference/vehicle_options.json` (index `version: 2`). The backend serves those variants through the existing `/api/vehicle-options` and validates predictions against them; the curated `vehicleCatalog.js` is retired. The frontend form switches to the new contract.

**Tech Stack:** Python 3 / pandas / pytest (`ml`), Node 22 / Express / `node:test` + Supertest (`backend`), React 18 / Vitest / Testing Library (`frontend`).

**Spec:** `ml/docs/superpowers/specs/2026-11-22-predictor-variant-catalog-design.md`

## Global Constraints

- Work only in `repos-split/ml`, `repos-split/backend`, `repos-split/frontend`; never in `executive-cars-fyp-upstream`.
- Branches: `feat/variant-catalog` in `ml` and `backend`, `feat/variant-dropdown` in `frontend`, each from up-to-date `main`. The frontend has 2 uncommitted files (`README.md`, `.env.example`) that are not ours: leave them untouched and unstaged.
- No commits, pushes or PRs until the owner asks; the final task stops there.
- No model retraining; no change to `app/training.py`, `app/prediction.py`, prices, ranges or factors.
- Model years offered stop at the training data's last year (2022); variant rows after it are ignored.
- The Kaggle CSVs are never committed. They live outside the repos in `C:\Users\user\Desktop\Executive Cars\datasets\` (create it; unzip `archive.zip` → `datasets\kaggle-2021\`, `archive (1).zip` → `datasets\kaggle-2026\`).
- Thresholds (named constants): `MIN_VARIANT_LISTINGS = 3`, `MIN_SPEC_SHARE = 0.20`, `MIN_FIXED_SHARE = 0.80`.
- Vocabulary is the model's: transmission `Auto`/`Manual`; fuel `Petrol`/`Diesel`/`CNG`/`Hybrid`/`Electric`; assembly `Local`/`Imported` (as produced by `app.data.clean_dataframe`).
- Exact customer copy: dropdown last option `My variant is not listed`; no-list field text `No variant list is available for this car.`; missing-choice error `Select your variant, or choose "My variant is not listed".`; unknown-variant error `This variant is not listed for the selected model year.`
- Backend tests need `--test-concurrency=1` and the local Docker Mongo (`npm test` already does this).

## Review Focus

1. A request whose variant differs from the list only in case or spacing (`"vxr "` vs `VXR`) must be accepted as that variant — Task 4 adds the test.
2. A backend still receiving an old `version: 1` index (rollout order) must treat every car as `dataset`, not crash — Task 3 adds the test.
3. A variant whose specification lists are empty for a field must fall back to the year-level choices for that field, not show an empty select — Task 5 adds the test.
4. Two source spellings that clean up to the same display name in one year must end up as one entry, never two identical options — Task 1 adds the test.
5. A car with a list in one year and none in another (Cultus 2022 vs 2017) must switch between the required dropdown and the disabled no-list field when the year changes — Task 5 adds the test.

---

### Task 1: Variant catalogue builder (`ml`)

**Files:**
- Create: `ml/app/variant_catalog.py`
- Test: `ml/tests/test_variant_catalog.py`

**Interfaces:**
- Consumes: `app.data.clean_dataframe(frame) -> (DataFrame, report)`.
- Produces:
  - `MIN_VARIANT_LISTINGS: int = 3`, `MIN_SPEC_SHARE: float = 0.20`, `MIN_FIXED_SHARE: float = 0.80`
  - `FIRST_WORD_EXCLUSIONS: set[tuple[str, str]] = {("Toyota", "Corolla Fielder")}`
  - `normalise_variant_key(name: str) -> str`
  - `display_variant_name(name: str) -> str`
  - `load_variant_source(path: str | Path, kind: Literal["v2021", "v2026"]) -> pd.DataFrame` — cleaned rows with an added `source` column equal to `kind`.
  - `align_models(frame: pd.DataFrame, known: set[tuple[str, str]]) -> pd.DataFrame`
  - `build_variants(sources: list[pd.DataFrame], training: pd.DataFrame, last_year: int) -> dict[tuple[str, str, int], list[dict]]` — key `(make, model, year)`; each dict `{"name": str, "count": int, "sources": {"v2021": int, "v2026": int}, "engineCapacities": [{"value": int, "count": int}], "transmissions": [...], "fuelTypes": [...], "assemblyTypes": [...], "bodyType": str | None}`; lists sorted by count desc; variants sorted by count desc.

- [ ] **Step 1: Write the failing tests** (`tests/test_variant_catalog.py`, small in-memory frames, no CSV files)

```python
def test_normalise_variant_key_groups_spellings():
    assert normalise_variant_key("Auto Gear Shift") == "ags"
    assert normalise_variant_key("Altis Grande X CVT-i 1.8 Black Interior") == normalise_variant_key("Altis Grande X CVT-i 1.8 Beige Interior")
    assert normalise_variant_key("11th (FE) Generation Oriel") == normalise_variant_key("Oriel")
    assert normalise_variant_key("Altis 1.6 X CVT-i") == normalise_variant_key("Altis X CVT-i 1.6")

def test_display_name_drops_generation_and_interior():
    assert display_variant_name("Altis Grande X CVT-i 1.8 Black Interior") == "Altis Grande X CVT-i 1.8"
    assert display_variant_name("11th (FE) Generation Oriel") == "Oriel"

def test_align_models_uses_training_names():
    known = {("Suzuki", "Wagon"), ("Toyota", "Corolla"), ("Toyota", "Land")}
    out = align_models(frame_of(("Suzuki", "Wagon R"), ("Toyota", "Land Cruiser"), ("Toyota", "Corolla Fielder"), ("Audi", "E-Tron")), known)
    assert list(zip(out.make, out.model)) == [("Suzuki", "Wagon"), ("Toyota", "Land")]

def test_variant_needs_three_listings_and_year_cut():
    # VXR x3 in 2021, VXL x2 in 2021, VXR x5 in 2023 (after last_year=2022)
    result = build_variants([rows(...)], training_rows(...), last_year=2022)
    assert [v["name"] for v in result[("Suzuki", "Cultus", 2021)]] == ["VXR"]
    assert ("Suzuki", "Cultus", 2023) not in result

def test_spec_values_need_twenty_percent_share():
    # 9 listings 998 cc + 1 listing 1300 cc → only 998; 6 Manual + 4 Auto → both
    v = only_variant(result)
    assert [e["value"] for e in v["engineCapacities"]] == [998]
    assert [t["value"] for t in v["transmissions"]] == ["Manual", "Auto"]

def test_body_type_fixed_only_with_eighty_percent_in_training():
    # training Cultus 2021: 9 Hatchback + 1 Sedan; training Alto 2021: 7 Hatchback + 3 Sedan
    assert variant_of(result, "Suzuki", "Cultus", 2021)["bodyType"] == "Hatchback"
    assert variant_of(result, "Suzuki", "Alto", 2021)["bodyType"] is None

def test_fuel_from_v2026_rows_else_clear_training_majority():
    # Cultus VXR has v2026 rows (3 Petrol); Alto VXR has only v2021 rows and training Alto 2021 is 9 Petrol + 1 CNG;
    # Mehran VX has only v2021 rows and training Mehran 2019 is 6 Petrol + 4 CNG
    assert values(variant_of(result, "Suzuki", "Cultus", 2021)["fuelTypes"]) == ["Petrol"]
    assert values(variant_of(result, "Suzuki", "Alto", 2021)["fuelTypes"]) == ["Petrol"]
    assert values(variant_of(result, "Suzuki", "Mehran", 2019)["fuelTypes"]) == []

def test_assembly_only_from_v2021_rows():
    # Cultus VXR: 3 v2021 rows Local; a variant with only v2026 rows has no assembly
    assert values(variant_of(result, "Suzuki", "Cultus", 2021)["assemblyTypes"]) == ["Local"]
    assert values(variant_of(result, "Suzuki", "Swift", 2022)["assemblyTypes"]) == []

def test_spellings_that_clean_to_one_name_are_one_entry():  # Review Focus 4
    # "VXL AGS" x2 and "vxl  ags" x2 in one year
    entries = result[("Suzuki", "Cultus", 2021)]
    assert [(v["name"], v["count"]) for v in entries if "AGS" in v["name"].upper()] == [("VXL AGS", 4)]
```

- [ ] **Step 2: Run tests to verify they fail**

Run (in `ml`): `python -m pytest tests/test_variant_catalog.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'app.variant_catalog'`.

- [ ] **Step 3: Implement `app/variant_catalog.py`**

- `normalise_variant_key`: lower-case; remove `\b\d+(st|nd|rd|th)\s*(\([^)]*\))?\s*generation\b` and `\b(black|beige|grey|gray|red|brown|white)\s+interior\b`; synonyms `auto gear shift→ags`, `cvt-i→cvt`, `vvt-i→vvti`, `i-vtec→ivtec`, `i-dsi→idsi`, `prosmetic→prosmatec`, `automatic→at`, `manual→mt`; replace `[^a-z0-9. ]` with space; return sorted unique tokens joined by one space.
- `display_variant_name`: the same two removals on the original text, whitespace collapsed, original casing kept.
- `load_variant_source` renames before `clean_dataframe` (its aliases do not cover these headers):
  - `v2021`: `Version→variant`, `Make_Year→year`, `Registered City→registrationCity`.
  - `v2026`: `price_pkr→price`, `mileage_km→mileage`; first drop rows where `price_outlier_flag` is true or `mileage_flag`/`engine_cc_flag` is non-blank.
  - Then drop rows whose cleaned `variant` is `"Unknown"` or blank.
- `align_models`: keep `(make, model)` if in `known`; else if `(make, first word of model)` is in `known` and `(make, model)` is not in `FIRST_WORD_EXCLUSIONS`, rewrite `model` to that first word (the training CSV stores the first word of multi-word models); else drop the row.
- `build_variants`: concatenate sources, keep `modelYear <= last_year` and `(make, model, modelYear)` present in `training`; group by `(make, model, modelYear, normalise_variant_key(variant))`; keep groups with `>= MIN_VARIANT_LISTINGS` rows; `name` = most frequent `display_variant_name` in the group (ties → the ASCII-first spelling, so `VXL AGS` beats `vxl ags`); engine/transmission from all rows, fuel per the test above, assembly from `v2021` rows, each keeping values with share `>= MIN_SPEC_SHARE` (shares exclude `"Unknown"`); `bodyType` = training's most common non-`Unknown` body for that make/model/year if its share `>= MIN_FIXED_SHARE`, else `None`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_variant_catalog.py -v` → all PASS. Then `python -m pytest -q` → whole `ml` suite PASS.

### Task 2: Wire the builder into the vehicle-options build and regenerate (`ml`)

**Files:**
- Modify: `ml/app/generate_vehicle_options.py` (`build`, `main`)
- Modify: `ml/app/reference/vehicle_options.json` (regenerated)
- Modify: `ml/README.md` (new "Data sources" section + rebuild command)
- Test: `ml/tests/test_variant_catalog.py` (append)

**Interfaces:**
- Consumes: Task 1's `load_variant_source`, `align_models`, `build_variants`.
- Produces: `build(frame, variant_sources: list[pd.DataFrame] | None = None) -> dict` returning `version: 2`; each `years[]` item gains `"variants": [...]` (empty list when none); top-level `"sources": [{"name", "author", "url", "licence", "rowsUsed"}]` for the training CSV, `v2021`, `v2026`. CLI: `--variants-2021 PATH`, `--variants-2026 PATH` (both optional; without them every `variants` is `[]`).

- [ ] **Step 1: Write the failing tests**

```python
def test_build_adds_variants_to_year_items():
    index = build(training_frame, variant_sources=[cultus_rows])
    year = find_year(index, "Suzuki", "Cultus", 2021)
    assert index["version"] == 2 and year["variants"][0]["name"] == "VXR"

def test_build_without_sources_has_empty_variant_lists():
    assert all(y["variants"] == [] for y in all_years(build(training_frame)))

def test_committed_index_is_consistent():
    index = json.loads(Path("app/reference/vehicle_options.json").read_text(encoding="utf-8"))
    assert index["version"] == 2 and max(y["year"] for y in all_years(index)) <= 2022
    for y in all_years(index):
        names = [v["name"] for v in y["variants"]]
        assert len(names) == len(set(names))
```

- [ ] **Step 2: Run to verify they fail**

Run: `python -m pytest tests/test_variant_catalog.py -v` → the three new tests FAIL (`version` is 1 / no `variants` key).

- [ ] **Step 3: Implement** `build`/`main` changes. `last_year` = max `modelYear` of the cleaned training frame. Licence strings: training `CC BY-SA 4.0`, `v2021` `CC0`, `v2026` `Other: research and educational use only`. README "Data sources" names all three (title, author, Kaggle URL, licence), states the 2026 file must be replaced before any commercial use, and gives the rebuild command below.

- [ ] **Step 4: Regenerate the index**

Run (in `ml`):
`python -m app.generate_vehicle_options --variants-2021 "..\..\datasets\kaggle-2021\Used_car_prices_in_Pakistan_cleaned.csv" --variants-2026 "..\..\datasets\kaggle-2026\pakwheels_used_cars_2026_clean.csv"`
Expected: `Wrote ...vehicle_options.json: <N> makes`. Then print and record for the report: number of make/model/year items with ≥1 variant, total variants, and the Corolla 2018 and Cultus 2021 variant names (sanity check that they read like real Pakistani trims).

- [ ] **Step 5: Run the whole `ml` suite** — `python -m pytest -q` → PASS.

### Task 3: Serve data-derived variants (`backend`)

**Files:**
- Modify: `backend/src/services/vehicleOptionsService.js` (`optionsFrom`, `catalogModelsFor`, `displayModel` removed)
- Modify: `backend/test/fixtures/vehicleOptions.json` (`version: 2`; add `variants` to Suzuki Cultus 2021 and Toyota Corolla 2022; leave Cultus 2017 and Hyundai Tucson 2021 without)
- Test: `backend/test/vehicleOptionsService.test.js` (new `describe('variants from the model service')`)

**Interfaces:**
- Produces (response of `GET /api/vehicle-options?make&model&year`): `variants: [{ name: string, engineCapacities: number[], transmissions: string[], fuelTypes: string[], assemblyTypes: string[], bodyType: string | null }]` (values only, counts dropped, order kept); `coverageLevel: 'variants' | 'dataset' | 'unsupported'`; `makes`, `models`, `years` from the index only. Other fields unchanged.

- [ ] **Step 1: Write the failing tests**

```js
test('a year with a list returns its variants and coverageLevel "variants"', async () => {
  const cultus = await loaded.service.vehicleOptions({ make: 'Suzuki', model: 'Cultus', year: 2021 })
  assert.equal(cultus.coverageLevel, 'variants')
  assert.deepEqual(cultus.variants.map(v => v.name), ['VXR', 'VXL', 'VXL AGS'])
  assert.deepEqual(cultus.variants[0].engineCapacities, [998])
})
test('a year without a list is "dataset" with no variants', async () => { /* Cultus 2017 */ })
test('years and models come only from the index', async () => { /* no 2023+; no curated-only model */ })
test('an old version 1 index (no variants key) serves every car as "dataset"', async () => { // Review Focus 2
  modelService.answerWith(stripVariants(fixture))
  ...
})
```

- [ ] **Step 2: Run to verify they fail** — `node --test --test-concurrency=1 test/vehicleOptionsService.test.js` → new tests FAIL.
- [ ] **Step 3: Implement** in `optionsFrom`: drop every use of `catalog`/`findVehicle`; take `variants` from the selected dataset year item (`?? []`), mapped to the produced shape.
- [ ] **Step 4: Run to verify they pass** — same command → PASS.

### Task 4: Validate against the variant list and retire the curated catalogue (`backend`)

**Files:**
- Modify: `backend/src/services/vehicleOptionsService.js` (`validateDatasetConfiguration`)
- Modify: `backend/src/services/valuationService.js` (`normalizeInput` adds `variantNotListed`)
- Modify: `backend/src/routes/predict.js` (drop `normalizeForMl`, `validateConfiguration`)
- Modify: `backend/server/app.js:57` (remove `/api/vehicle-catalog` mount)
- Delete: `backend/src/data/vehicleCatalog.js`, `backend/src/routes/vehicleCatalog.js`, `backend/test/vehicleCatalog.test.js`
- Test: `backend/test/vehicleOptionsService.test.js` (new `describe('valuation requests are checked against the variant list')`)

**Interfaces:**
- Consumes: Task 3's variant shape.
- Produces: request contract `POST /api/predict-price` accepts `variantNotListed: boolean` (normalised to `true` only for literal `true`); when `true`, `variant` is sent to the model as `''`. Error keys/messages per Global Constraints.

- [ ] **Step 1: Write the failing tests** (over HTTP with `appWith(loaded)`; the fake model service has no `/predict`, so an accepted request is recognised by not being 400 — assert `status !== 400`)

```js
// list exists (Cultus 2021)
test('no variant and not "not listed" → 400 errors.variant (exact copy)')
test('unknown variant "VXZ" → 400 errors.variant "This variant is not listed for the selected model year."')
test('variant " vxr " matches VXR (case/space-insensitive)')            // Review Focus 1
test('VXR with engineCapacity 1300 → 400 errors.engineCapacity')
test('VXL AGS with transmission Manual → 400 errors.transmission')
test('variantNotListed: true with year-level values → not 400')
// no list (Cultus 2017, Tucson 2021)
test('free-standing variant text is ignored and year-level checks still apply')
test('GET /api/vehicle-catalog is 404')
```

- [ ] **Step 2: Run to verify they fail** — `node --test --test-concurrency=1 test/vehicleOptionsService.test.js` → new tests FAIL.
- [ ] **Step 3: Implement.** Variant list present: require `variant` matching a listed name (trimmed, case-insensitive, then replaced by the listed spelling) unless `variantNotListed`; for a listed variant every non-empty spec list must contain the request's value (engine numerically; others case-insensitive; `bodyType` only when non-null), blank values rejected. `variantNotListed` or no list: existing year-level checks. Remove the curated files, route, mount and test; `grep -rn "vehicleCatalog\|vehicle-catalog" backend` must return nothing outside Git history (update `backend/README.md` if it mentions them).
- [ ] **Step 4: Run the whole backend suite** — `npm test` (Docker Mongo `executive-cars-test-mongo` running) → PASS.

### Task 5: Variant dropdown and locked specifications (`frontend`)

**Files:**
- Modify: `frontend/src/pages/PricePredictorPage.jsx`
- Test: `frontend/src/pages/PricePredictorPage.test.jsx` (fixture `optionsFor` rewritten to the Task 3 contract; curated-catalogue tests replaced)

**Interfaces:**
- Consumes: Task 3 response, Task 4 request contract (`variantNotListed`).
- Produces: none.

- [ ] **Step 1: Write the failing tests**

```jsx
it('requires a listed variant and offers "My variant is not listed" last')
it('fills and locks single-valued specs when a variant is chosen')            // Cultus VXR: engine 998 disabled, Manual disabled
it('limits a multi-valued spec to the variant values')                         // Corolla 2022 variant with engineCapacities [1598, 1798]
it('falls back to year-level choices for a spec the variant leaves empty')     // Review Focus 3
it('"My variant is not listed" unlocks year-level choices and posts variantNotListed: true, variant: ""')
it('shows the disabled no-list field and no text input when a year has no list')  // asserts no textbox labelled Variant
it('switches between dropdown and no-list field when the year changes')       // Review Focus 5: Cultus 2021 → 2017
it('blocks submission until a multi-valued spec is chosen')
```

Keep the existing tests for late responses, clearing dependent fields, unavailable options and server field-error focus, adapted to the new fixture.

- [ ] **Step 2: Run to verify they fail** — `npx vitest run src/pages/PricePredictorPage.test.jsx` → new tests FAIL.
- [ ] **Step 3: Implement.** `variantRequired = coverageLevel === 'variants' && variants.length > 0`; a module constant `NOT_LISTED` is the select value for the last option and never sent as `variant`; remove the `<Input id="predict-variant">` branch; per spec field, a variant list with one value → that value, field disabled; several → select limited to them, required in `clientValidate`; empty → year-level options. The existing auto-fill effect for single year-level values applies only when no variant is chosen or `NOT_LISTED` is chosen.
- [ ] **Step 4: Run to verify they pass** — same command → PASS; then `npm test` and `npm run lint:a11y` → PASS.

### Task 6: End-to-end check and hand-over

**Files:**
- Modify: `C:\Users\user\Desktop\Executive Cars\PROJECT_KNOWLEDGE_BASE.md` (predictor section: data-derived variants, sources, licences)
- Modify: memory `project_predictor_variant_field.md` + `MEMORY.md` line

- [ ] **Step 1:** Start ML service (with the regenerated index), backend and frontend locally; in Chrome open the predictor and check: Suzuki Cultus 2021 (list, single values locked), a Corolla 2022 variant with more than one engine (limited select), Suzuki Cultus 2017 or a rare model (no-list field), "My variant is not listed" path, and one real valuation for each. Record what was seen.
- [ ] **Step 2:** Run all three suites once more (`python -m pytest -q`, backend `npm test`, frontend `npm test` + `npm run lint:a11y`) and record the counts.
- [ ] **Step 3:** Update the knowledge base and memory.
- [ ] **Step 4:** Report to the owner with the numbers from Task 2 Step 4 and Steps 1–2, and stop: commits, pushes and PRs (one per repo, ml → backend → frontend order) wait for the owner's instruction.
