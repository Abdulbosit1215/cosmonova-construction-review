# Construction Change Review Queue — New Tashkent Sentinel-2 Pilot

By team **COSMONOVA** for Uzspace Challenge 2.

**[Explore the public map](https://frontend-amber-beta-80.vercel.app/)** · Search the ranked sites, filter by tier and compare four locations in August 2023 and August 2025. These are candidates for human review. The public map shows a saved result and does not run the model.

<details>
<summary>Rebuild the public map</summary>

Run `python tools/public_map.py` from the repository root to refresh the map from `outputs/review_queue.csv`. In `frontend`, run `npm ci`, `npm run build -- --mode public-demo`, then `npm run preview`. Vercel uses this build mode. The standard build still uses the Python API for live analysis.

The four image pairs are from the [profile gallery](https://github.com/Abdulbosit1215/Abdulbosit1215/tree/e1a588ffbacab919854a2205d705182e9bcd4576/assets/src/sites) and contain modified Copernicus Sentinel data (2023 and 2025).

</details>

| Team member | Role |
|---|---|
| To‘lqunov Abdulbosit | Team leader |
| Anvarov Ibrohim | Video maker |
| Ismoilov Anvarjon | Speaker, PPT maker |
| Muminova Nargiza | Speaker, PPT maker |

An end-to-end, locally runnable geospatial web application and deep-learning change-detection pipeline for **Uzspace Challenge 2 (New Tashkent / Yangi Toshkent)**. Built for municipal planning, cadastral, and construction oversight officers to prioritize substantial physical construction-related changes between **17 August 2023** and **16 August 2025** across the ~527.0 km² Eastern Perimeter of Tashkent (`01_aoi/pilot_boundary.gpkg`, `EPSG:32642`).

> **Legal & Methodological Guardrail:** Every flagged alert uses `status = requires_review`; analyst triage is a separate column. Satellite imagery detects physical surface alteration only and never establishes legal approval, permitting status, or ownership. All candidate sites represent physical locations only, and OpenStreetMap layers are provided strictly for spatial context.

---

## Install and set up

The app is a FastAPI backend that serves a React map frontend. It needs three things that are **not in this repository** because of their size:

| What | Size | Where it comes from |
|---|---|---|
| Uzspace Challenge 2 data pack (`uzspace_ch2_new_tashkent_pack`) | ~115 MB | The challenge organisers' download |
| `cache/` (preprocessed rasters and model probabilities) | ~1.1 GB | Built by the pipeline (step 4), or copied from a team member |
| `weights/` (pretrained models) | ~470 MB | Downloaded automatically by the pipeline |

### 1. Get the code

```powershell
git clone https://github.com/Abdulbosit1215/cosmonova-construction-review.git
cd cosmonova-construction-review
```

### 2. Get the data pack

Unzip `uzspace_ch2_new_tashkent_pack.zip` anywhere. Note the folder that directly contains `01_aoi/`, `04_validation/` and `05_templates/`; that is your **data pack folder**. Never commit it.

If a team member already has a built `cache/` folder, copy it into the repo root now and skip step 4.

### 3a. Run with Docker (simplest)

Needs [Docker Desktop](https://www.docker.com/products/docker-desktop/).

```powershell
# Tell Compose where the data pack is (use forward slashes)
"DATA_PACK_HOST=C:/path/to/uzspace_ch2_new_tashkent_pack/uzspace_ch2_new_tashkent_pack" | Out-File -Encoding utf8 .env

# Only if cache\ is empty: build it (CPU only, slow; downloads the weights)
docker compose --profile pipeline run --rm pipeline

# Start the app
docker compose up --build -d
```

Open http://localhost:8000. Stop it with `docker compose down`.

### 3b. Run without Docker

Needs Python 3.12 and Node.js 20 or newer. [`uv`](https://docs.astral.sh/uv/) is recommended but plain `pip` works.

```powershell
# Python environment for the web app
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

# Build the frontend (served by the backend from frontend/dist)
cd frontend
npm install
npm run build
cd ..

# Point the app at the data pack
$env:DATA_PACK_DIR = "C:\path\to\uzspace_ch2_new_tashkent_pack\uzspace_ch2_new_tashkent_pack"
$env:PYTHONPATH = (Get-Location).Path
```

### 4. Build the cache (only if you do not have `cache/`)

The pipeline needs PyTorch. Use the CUDA build if you have an NVIDIA GPU, otherwise the CPU build:

```powershell
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv\Scripts\python.exe -r requirements-pipeline.txt
.venv\Scripts\python.exe -m backend.pipeline.run_pipeline
```

This downloads the weights into `weights/`, writes `cache/`, tunes the defaults on the 8 development points only, and writes the deliverables to `outputs/`. To rebuild only `outputs/` from an existing cache: `python -m backend.pipeline.run_pipeline --outputs-only --skip-tune`.

### 5. Start the app

```powershell
.venv\Scripts\uvicorn.exe backend.app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. If the page says setup is required, open http://127.0.0.1:8000/api/health: it reports whether the data pack and the cache were found.

### 6. Run the tests

```powershell
.venv\Scripts\python.exe -m pip install pytest
.venv\Scripts\python.exe -m pytest -q
```

### Configuration

| Variable | Default | Meaning |
|---|---|---|
| `DATA_PACK_DIR` | none | Data pack folder (required) |
| `CACHE_DIR` | `cache` | Preprocessed rasters |
| `WEIGHTS_DIR` | `weights` | Pretrained model weights |
| `OUTPUTS_DIR` | `outputs` | Challenge deliverables (CSV, GeoJSON, GPKG) |
| `RASTER_MMAP` | `0` | `1` memory-maps the cached rasters instead of reading them into RAM (same results, for hosts with about 512 MB) |
| `ANALYZE_CACHE_SIZE` | `8` | How many recent analysis results the server keeps in memory |

`Dockerfile.render` builds the app for a small host such as Render's free plan. It downloads `cache/` and the data pack at build time from a private Hugging Face dataset using an `HF_TOKEN` build variable, and that build has no cadastre layer.

Relative paths are resolved from the repo root. `.env.example` lists them. The detailed setup notes are under [Local Setup & Execution](#local-setup--execution) and [Run with Docker](#4-run-with-docker).

---

## What the tool does

1. **Imagery.** Detections are computed from the native 10 m Copernicus Sentinel-2B L2A pair (`B02, B03, B04, B08, B11, B12`, `reflectance = DN / 10000`, `NoData = 65535`, SCL masking). The map opens on this observed 10 m imagery. The 2.5 m layer is **AI-enhanced** (ESA OpenSR `SEN2SRLite`): fine detail is model output, not an observation, so it is labelled that way and is never used as evidence. Esri Wayback sub-meter tiles are an optional visual reference only; their capture dates are looked up live and the 2025 capture (Sep-Nov 2025) is later than the Sentinel-2 date, so differences between them and the polygons are expected.
2. **Fusion.** Two sources are fused with a noisy-OR / linear blend: `blaz-r/BTC-B_oscd96` (pretrained Swin-B change model) and a deterministic SWIR spectral score (`dNDBI, dBSI, dNDVI, dBrightness, CVA`). Strong spectral evidence can pass on its own: on the development points the BTC network is ~0 on three of the four true changes, so requiring BTC would miss them. The Siamese U-Net on SEN2SR output is **demoted to weight 0** (its output is ~0 everywhere on this pair); its raster and slider remain for transparency.
3. **Field-likeness (new).** The dominant false positive in this AOI is crop rotation (green crop in Aug 2023, tan stubble / fallow / plowed ground in Aug 2025). Three signals are combined into `field_pixel` (per pixel) and `ag_likelihood` (per site): a dry-stubble signature (`NDTI = (B11-B12)/(B11+B12)` and soil redness `(B04-B02)/(B04+B02)`), dark freshly plowed ground, and low local texture (3x3 brightness std; fields are homogeneous, building and earthwork sites are not). A spring-2025 scene (see below) adds the strongest crop signal: fields are green in spring, construction is not. Rectangularity (`area / minimum rotated rectangle area`) is computed per site in the engine but is **not** in the score: on audit set B it separated construction from non-construction sites barely above chance (AUC 0.57, 25 vs 20 sites).
4. **Review tiers.** Each site gets tier **A** (`ag_likelihood < 0.40`, non-field signature, review first), **B** (mixed) or **C** (`>= 0.60`, probable harvest / fallow / plowing, review last). Tiers order the work; they do not remove sites, so recall stays visible.
5. **Priority score (v3, used in the outputs).** `0.27*evidence + 0.18*size + 0.20*(1-ag_likelihood) + 0.13*OSM adjacency + 0.07*texture + 0.15*cadastre` (cadastre term: see the cadastre section). Without `cache/cadastre_aoi.gpkg` the engine falls back to v2: `0.30*evidence + 0.20*size + 0.25*(1-ag_likelihood) + 0.15*OSM adjacency + 0.10*texture`. The size term saturates at about 10 ha (`log10(1 + 10*ha)/2`, capped at 1), so a 700 ha blob cannot outrank a compact 5 ha building site by area alone. OSM adjacency is context only and is never evidence of change.
6. **Sub-zones for very large sites.** The 32 sites of 20 ha or more get review sub-zones (watershed on the distance transform, about 200 m seed spacing) in `outputs/review_zones.gpkg`. The official 8-connected sites in `candidate_sites.gpkg` are **unchanged** so `site_id`s still match across files.
7. **Monday-morning path.** The **Top 20** tab shows one card per site: a before | after 10 m thumbnail with the outline, tier badge, site-specific reason, and a three-way **triage** (`Pending`, `Change confirmed`, `Not construction`). Triage is stored in the browser and exported with **Export top 20 + triage (CSV)**. It lives in its own `triage` column; the official `status` stays `requires_review` for every site. Full-queue exports (CSV, GeoJSON, GPKG, summary, validation, sub-zones) are one click each.
8. **Live re-segmentation.** Threshold, bare-soil filter, field-likeness penalty, MMU, model mode and weights re-run thresholding, 8-connected polygonization in `EPSG:32642`, MMU filtering, ranking, KPIs and the 26-point check from cached rasters. Measured here: about 2-3 s per full analysis (1,985 sites), not sub-second.

---

## Results

### Review queue (defaults from the 8 development points, spring scene included)

- **Defaults:** `hybrid`, `prob_threshold = 0.70`, `soil_suppression = 0.50`, `field_penalty = 0.15`, `mmu_m2 = 1000`, weights `(BTC 0.40, Siamese 0.00, spectral 0.60)`. Chosen by `backend/pipeline/tune_dev.py` on `04_validation/dev_examples.gpkg` only (3x2x3x5 = 90-cell grid, objective `TP - 1.5 FP - queue-size penalty`). Eight points cannot discriminate between many settings: the selected cell flags 2 of 4 dev changes and 0 of 3 unchanged; the other two score about 0.3 at the marked pixel and are missed.
- **Queue:** `1,985` sites, `4,643.87 ha`. Tier A `597`, B `577`, C `811` (after the cadastre term moved registered farmland parcels from A to B). The top 100 are all tier A.
- **MMU sensitivity** (same defaults): `1,000 m2 -> 1,985 sites`, `2,000 m2 -> 1,339`, `5,000 m2 -> 837`; total area `4,644 -> 4,558 -> 4,398 ha`. `1,000 m2` is kept because it is the challenge's stated minimum mapping unit; raise it in the UI if the queue is too long for the team.

### 26-point self-diagnostic (report-only, never used for tuning)

`7` supported detections, `0` false positives, `3` missed changes, `10` correctly unchanged, `6` uncertain (sum `26`). This is a small, stratified, image-derived label set (10 positives): it is a sanity check, not an accuracy estimate, and the labels come from the same Sentinel-2 pair (with Sentinel-1 QA) rather than from field visits. The result was identical before and after adding the spring scene. Per-point results: `outputs/validation_results.csv`.

| Category | Count | Points | Example location and notes |
|---|---|---|---|
| Supported detections | 7 | VAL-01, 04, 05, 07, 08, 09, 10 | **VAL-05** falls inside `CHG-0041` (rank 41, tier A, 659 ha earthworks; BTC 1.00, spectral 1.00, dNDVI -0.69). **VAL-01** is inside `CHG-0319` (0.6 ha building footprint, tier A). Caveat: **VAL-04, 07, 08, 09 are flagged but sit in tier C** (ranks 409-1181): these are earthworks on former cropland that was green in the 3 May 2025 spring scene (spring NDVI 0.32-0.95), so the field-likeness feature pushes them to the end of the queue. |
| False positives | 0 | none | No unchanged point lies inside or within 10 m of a site. |
| Missed changes | 3 | VAL-02, 03, 06 | **VAL-02** (70 m from `CHG-0951`) and **VAL-03** (123 m from `CHG-0240`): BTC is 0.00 and the spectral score (0.66-0.68) is cut by the field-likeness penalty (field 0.65-0.73, spring NDVI 0.58-0.77), the same post-May cropland case as above; VAL-03's reference patch is only 1,700 m2. **VAL-06**: weak optical signal (spectral 0.08, dNDVI -0.11, dBright +0.04) although Sentinel-1 VV rose +4.1 dB, i.e. a vertical structure that Sentinel-2 alone does not see. |
| Correctly unchanged | 10 | VAL-11 to VAL-20 | Vegetated and urban controls, 47-664 m from the nearest site. Closest: **VAL-14**, 47 m from the edge of `CHG-0041` (spectral 0.16 at the point). |
| Uncertain cases | 6 | VAL-21 to VAL-26 | All six have `suggested_label = uncertain` (ambiguous bare soil or very small patches, reference patch 0-300 m2). **VAL-21** is 15 m from `CHG-0783` (spectral 0.70, dNDBI -0.34), just outside the 10 m rule; **VAL-24** has a +5.4 dB VV rise but almost no optical change. |

The sample had ten unchanged controls and no false positives. Of the three missed changes, VAL-02 and VAL-03 had strong field signatures in spring. VAL-06 had a weak optical signal despite a change in radar backscatter. The values above come from the cached rasters at each point (`prob_btc_oscd`, `spectral_score`, `field_pixel`, `ndvi_spring`) and the data pack’s `s1_vv_diff_db` column. The detector uses optical imagery only.

### Precision audit of the ranked queue (`audit/`)

The 26 points say little about the queue as a whole, so ranked sites were inspected on 10 m before | after sheets (`tools/audit_sheets.py`; sheets in `audit/sheets_B/` and `audit/sheets_C/`). Labels for the **current** queue are in `audit/audit_labels_C.csv` (new sites) plus labels carried over by location from `audit_labels_A/B.csv`; summary: `audit/precision_at_k_spring.json`.

| Top-k | construction | uncertain | not construction | strict precision (95% Wilson) | excluding uncertain | strict, before spring scene |
|---|---|---|---|---|---|---|
| 10 | 8 | 2 | 0 | 0.80 (0.49-0.94) | 1.00 | 0.80 |
| 20 | 15 | 3 | 2 | 0.75 (0.53-0.89) | 0.88 | 0.65 |
| 30 | 20 | 6 | 4 | 0.67 (0.49-0.81) | 0.83 | 0.53 |
| 50 | 30 | 16 | 4 | 0.60 (0.46-0.72) | 0.88 | 0.48 |

- **By tier (all 141 labelled sites of the current queue, not a random sample):** tier A: 38 construction, 14 not construction, 34 uncertain; tier B: 0 / 9 / 3; tier C: 1 / 38 / 4. Tier C (811 sites) is overwhelmingly harvested or fallow fields, which is why it is ranked last.
- **Construction after spring planting can be overlooked.** [VAL-02 and VAL-03](outputs/validation_results.csv#L3-L4) were labelled as changes and were both missed. The field penalty reduced the spectral evidence at these validation points. A check confined to tier C cannot recover a point the detector never flagged. Review spring-green areas independently when completeness matters. The [current review queue](outputs/review_queue.csv#L461) lists `CHG-0460` as tier A, 2,400 m² (0.24 ha). The earlier 3.6 ha tier C example cannot be matched to this export by ID.
- **Beyond rank 50:** a stratified draw of 12 sites (3 each from ranks 51-100, 101-300, 301-800, 801-end) gave 2 construction, 3 uncertain and 7 not construction (harvested fields, tiny specks near buildings). The long tail is mostly agriculture and small noise; work the queue from the top.
- **Before the upgrade** (`audit/audit_labels_A.csv`, old queue): of the top 20, 1 was construction, 17 not construction, 2 uncertain. Same labeler, different rank list, so read it as a rough before/after, not a controlled test.
- **Top-50 uncertain sites** (16) are mostly airport aprons, riverbed excavation and cleared lots at 10 m. Three top-50 sites are 20 ha or more (up to hundreds of ha); for those, review the sub-zone layer rather than the single blob.
- **Caveats you should weigh:** (1) labels were assigned by an AI model (Claude) looking at 10 m imagery, not by a surveyor or a planner; "uncertain" is used liberally and at 10 m many small buildings are not resolvable. (2) The audit sets influenced the feature design (the field-likeness constants were set after looking at audit set A), so the numbers are a fresh look at a frozen method but not an untouched test. (3) Labels for the current top 50 were partly carried over by location from earlier sets and partly new; the labeler saw the queue order. (4) This measures precision only; recall is not estimated beyond the 26-point check. (5) 20-50 labels give wide intervals, as shown.

---

## Where each constant comes from

| Constant | Value | Origin |
|---|---|---|
| Reflectance scale, nodata | `DN/10000`, `65535` | Sentinel-2 L2A product spec / data pack |
| Period dates, CRS | `2023-08-17`, `2025-08-16`, `EPSG:32642` | Challenge brief |
| MMU | `1,000 m2` (10 pixels) | Challenge template notes; sensitivity above |
| Match rule for the 26 points | inside polygon or `<= 10 m` | Challenge diagnostic rule |
| `prob_threshold`, `soil_suppression`, `field_penalty`, blend weights | `0.70, 0.50, 0.15, 0.4/0/0.6` | Grid-searched on the 8 dev points only (re-run after the spring scene was added) |
| Noisy-OR gain `1.6`, linear/noisy-OR blend `0.4 / 0.6` | hand-set | Inherited from the first version; not tuned or validated |
| Pre-existing `ag_soil_score` sigmoids (`preprocess.py`) | hand-set | Crop-physics heuristics from the first version; not validated |
| `NDTI` centre `0.09` / scale `0.03`, redness centre `0.28` / scale `0.04`, dark-ground brightness `0.165`, texture centre `0.022` / scale `0.006`, prior-crop NDVI `0.45` | hand-set | Chosen by inspecting audit set A (50 sites, `audit/`) against typical post-harvest stubble signatures; **not fitted** and not cross-validated |
| Spring NDVI centre `0.40` / scale `0.08` | hand-set | Typical NDVI of green cropland in Apr-May; sanity-checked on pixels that are green in 2023 and dry in 2025 (62% of them have spring NDVI above 0.40) but not fitted |
| Site tier cut-offs `0.40` / `0.60` | hand-set | Set after looking at audit set A (before the spring scene existed); not re-tuned |
| Priority weights v3 `0.27/0.18/0.20/0.13/0.07` + cadastre `0.15` (v2 fallback `0.30/0.20/0.25/0.15/0.10`), size saturation at about 10 ha | hand-set | Judgement about what a reviewer should see first; no sensitivity study beyond the audit |
| Cadastre term values `0 / 0.6 / 1`, class cut-off `50 %` of footprint, farmland floor `ag_likelihood >= 0.50` | hand-set | See the cadastre section; not fitted |
| Sub-zone threshold `20 ha`, seed spacing `~200 m`, min zone `1,000 m2` | hand-set | Chosen so a zone fits one screen at 10 m |

---

## Spring-2025 scene (fields are green in spring, construction is not)

The spring scene **is used** in the current results (`spring_used = true` in `cache/extra_features_meta.json`): Sentinel-2 L2A `S2C_MSIL2A_20250503T061651_R034_T42TWL_20250503T093214` (2025-05-03, 0.06% cloud), fetched from the Microsoft Planetary Computer STAC API and resampled to the pack grid (`cache/ndvi_spring.npy`, `cache/spring_scene.json`). The pipeline still runs without it. To reproduce, from the project folder:

```powershell
uv pip install --python .venv\Scripts\python.exe pystac-client planetary-computer
.\.venv\Scripts\python.exe -m backend.pipeline.fetch_spring_scene
.\.venv\Scripts\python.exe -c "from backend.config.settings import get_paths; from backend.pipeline.extra_features import run_extra_features; run_extra_features(get_paths(), force=True)"
.\.venv\Scripts\python.exe -m backend.pipeline.run_pipeline --outputs-only
```

Spring NDVI enters `ag_likelihood` and each site's `priority_reason`. It moved the audit precision as shown above, at the cost described for tier C: anything that was cropland in early May and became built-up between May and mid-August 2025 can look like a field. The fetcher took the least-cloudy scene in the Apr-May window over the AOI; check `cache/spring_scene.json` if you change the window.

---

## National cadastre cross-check (optional layer)

Each site is compared with the national UZKAD cadastre (parcels of residential houses, non-residential buildings, plain
plots and agricultural land) to add context to the review card. It is a **context and triage aid, never a legal finding**.

| Item | Detail |
|---|---|
| Source | National cadastre parcels from the public ArcGIS REST services of the national geoportal (`db.ngis.uz`, folder `UZKAD`), downloaded 5 Dec 2026. The raw national files (1.3 GB) are **not** in this repository, and the portal's terms of use should be checked before any redistribution. |
| AOI subset | `backend/pipeline/extract_cadastre_aoi.py` (needs `duckdb`) writes `cache/cadastre_aoi.gpkg`: 32,967 building parcels, 3,620 plain plots, 3,658 agricultural parcels. `backend/pipeline/cadastre_rasters.py` rasterises them onto the 10 m grid. Without the file the engine runs unchanged. |
| Per-site fields | `cad_class` (`registered_building`, `registered_plot`, `agricultural_parcel`, `mixed`, `no_parcel`), `cad_built_frac`, `cad_agr_frac`. Thresholds: a class needs at least 50 % of the footprint (hand-set). |
| Effect on ranking | Priority v3 adds a cadastre term (15 %): registered farmland parcel with no building record scores 0, registered building 0.6, no registered parcel 1. A registered farmland parcel lifts `ag_likelihood` to at least 0.50 (tier A becomes B); it never forces tier C, because building on farmland is itself a review target. Hand-set, not fitted. |

**Important limits.**
1. The cadastre snapshot (Dec 2026) is **newer** than the 2025-08-16 image. "Registered building" means a parcel with a building was registered by Dec 2026, not that the construction was legal when it was built, and not that it was unregistered at the time.
2. "No parcel" means no parcel in the downloaded layers; it does not prove that anything was built without permission (roads, public land, data gaps and unregistered legacy plots also appear this way).
3. Measured effect (AI visual labels, same method as the audit above): on 102 labelled sites, 0 of 17 sites on registered farmland were construction, and 13 of 34 sites with no parcel were. On the ranked queue the cadastre-aware version scored **14/20 construction in the top 20 (0.70, Wilson 95 % 0.48-0.85)** and 29/50 in the top 50 (0.58), against 15/20 (0.75) and 30/50 (0.60) before. That difference is one site and is **not** an improvement at the top of the queue; the cadastre mainly adds explanation and pushes farmland parcels further down. Details: `audit/precision_at_k_cadastre.json`, labels `audit/audit_labels_D.csv`.

## AI disclosure

- **Detection models are pretrained, not trained by us:** `BTC-B_oscd96` (MIT), `SiamUnet_diff` (demoted), and ESA `SEN2SRLite` (CC0-1.0). No model was fine-tuned on the 26 validation points.
- **Code and analysis were produced with AI assistance.** The first version of the pipeline and the research notes were produced with Gemini tools (deep research, coding agent) under the team's direction; the review, the field-likeness / tiering / sub-zone upgrade, the audit sheets, the audit labels and this README update were produced with Claude (Anthropic). A team member ran and checked the results; treat all numbers here as reproducible from the commands below, not as independently certified.
- **Audit labels are AI-assigned** (see caveats above). They should be replaced or confirmed by a domain expert before any operational use.

---

## Limitations

- **Crop rotation is the main false-positive class.** Tiering reduces the burden but does not eliminate it: tier A still contains harvested fields and riverbeds, and tier C may hide some real construction on former farmland. The spring scene helps but is one date: it cannot separate new construction after May 2025 from farmland, and it was chosen once (least cloud) rather than validated against alternatives.
- **10 m resolution.** Small or dense buildings, thin roads and anything under about 0.1 ha are poorly resolved; sub-1,000 m2 changes are excluded by the MMU. Confirm on sub-meter imagery before any dispatch.
- **Physical change is not a legal finding.** The tool never states that anything is unauthorised; every site is `requires_review`. OSM adjacency is context, and OSM is incomplete.
- **Bright-roof bias.** New white roofs are easy; earthworks, foundations and dark roofs are harder and appear as `uncertain`.
- **Mega-blobs.** 8-connected components merge adjacent changes (airports, riverbeds, industrial zones). Sub-zones help review but the official site geometry is still one polygon.
- **Seasonal and illumination effects.** One date per year; irrigation, snow-free vs. wet soil, and sun angle can change brightness and indices.
- **Weights/tuning evidence is thin:** 8 dev points for the numeric defaults, 50-70 AI-labelled sites for the feature design. The 26-point check is report-only and small.
- **Field-likeness hides some real construction.** In the 26-point check, 4 of the 7 supported detections are tier C and 2 of the 3 misses were suppressed by the same feature (land green in spring 2025). Review tier C when completeness matters.
- **Front-end testing is manual.** The map compare, side panels and top-20 cards were clicked through in a browser; the exports were checked through the API. There are no automated UI tests.

---

## Project Structure

```text
new-tashkent-change-queue/
├── backend/
│   ├── app.py                     # FastAPI REST API, live tile server & static SPA mount
│   ├── config/
│   │   ├── settings.py            # Path config, CRS/radiometry constants, Wayback releases
│   │   └── defaults.json          # 8-dev-point calibrated default parameters
│   ├── models/
│   │   ├── sen2sr_lite.py         # ESAOpenSR SEN2SRLite 4x RGBN SR (10m -> 2.5m, CC0-1.0)
│   │   ├── siam_unet_diff.py      # Daudt et al. SiamUnet_diff loader (LEVIR-CD weights)
│   │   └── btc_oscd.py            # Rolih et al. BTC-B_oscd96 loader (Sentinel-2 OSCD, MIT)
│   ├── pipeline/
│   │   ├── fetch_weights.py       # Downloads & verifies pretrained weights from Hugging Face
│   │   ├── preprocess.py          # AOI clipping, DN/10000 scaling, SWIR indices, 10m RGB pyramids
│   │   ├── inference.py           # GPU/CPU tiled 2.5m SR + SiamUnet_diff + BTC-B_oscd96
│   │   ├── extra_features.py      # NDTI, redness, texture, field_pixel, OSM adjacency (+ optional spring NDVI)
│   │   ├── fetch_spring_scene.py  # Optional spring-2025 scene via STAC (needs internet; untested here)
│   │   ├── tune_dev.py            # Strict 8-dev-point parameter calibration
│   │   └── run_pipeline.py        # Single-command reproducible pipeline runner
│   └── engine/
│       ├── segmenter.py           # Live segmentation, fusion, ranking, 26-pt diagnostics & exports
│       ├── site_features.py       # ag_likelihood, tiers, priority v2, reasons, sub-zones
│       ├── thumbnails.py          # before | after 10 m thumbnails for the Top 20 cards
│       └── tile_server.py         # Slippy XYZ PNG tile renderer (2.5m SR, 10m S2, heatmap, mask, OSM)
├── frontend/                      # React + TypeScript + Vite + Tailwind + Leaflet Web GIS app
├── outputs/                       # Required Stage 1 deliverables (CSV, GeoJSON, GPKG)
├── audit/                         # Hand-labelled audit sets A/B, contact sheets, precision@k
├── tools/audit_sheets.py          # before | after contact-sheet generator for visual audits
└── tests/                         # test_end_to_end.py + test_upgrade.py (schema, CRS, API, tiers, guardrails)
```

---

## Local Setup & Execution

### Prerequisites
- Python 3.12 (`uv` recommended) and Node.js 20+
- Optional NVIDIA CUDA GPU (tested on NVIDIA GeForce GTX 1650 4 GB VRAM; runs cleanly on CPU as well)
- Download and unpack `uzspace_ch2_new_tashkent_pack.zip` from the Uzspace Challenge 2 data pack folder (**do not commit the raw data pack to Git**).

### 1. Environment Setup

```powershell
# Python 3.12 virtual environment
uv venv .venv --python 3.12
# Install PyTorch (CUDA 12.6 on NVIDIA GPU, or drop --index-url for CPU-only)
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv\Scripts\python.exe "fastapi[standard]" uvicorn pydantic "numpy<2.3" scipy scikit-image rasterio geopandas shapely pyproj pyogrio Pillow transformers safetensors huggingface-hub httpx pytest mercantile

# Frontend build
cd frontend
npm install
npm run build
cd ..
```

### 2. Run Full Reproducible Pipeline (Weights + 2.5 m SR + Segmentation + Outputs)

```powershell
$env:DATA_PACK_DIR = "C:\path\to\uzspace_ch2_new_tashkent_pack"
.\.venv\Scripts\python.exe -m backend.pipeline.run_pipeline
```

The review queue and summary CSVs carry extra columns (`review_tier`, `ag_likelihood`, `n_subzones`, `priority_score`) **after** the template columns, so the required schema is intact. This downloads the pretrained weights into `weights/` (gitignored), builds the cached 2.5 m ESA `SEN2SRLite` pyramids and neural probability rasters in `cache/` (gitignored), calibrates defaults strictly on `04_validation/dev_examples.gpkg`, and writes all Stage 1 deliverables to `outputs/`:
- `outputs/summary_metrics.csv`
- `outputs/validation_results.csv`
- `outputs/review_queue.csv` & `outputs/review_queue.geojson`
- `outputs/candidate_sites.gpkg` (`EPSG:32642`, matching `site_id`)
- `outputs/review_zones.gpkg` (extra: sub-zones of sites of 20 ha or more)

To rebuild only `outputs/` from an existing `cache/` (no model inference): `python -m backend.pipeline.run_pipeline --skip-tune --outputs-only`.

### 3. Launch Web Application & Run Automated Tests

```powershell
# Start unified backend + built Web GIS frontend on http://127.0.0.1:8000
.\.venv\Scripts\uvicorn.exe backend.app:app --host 127.0.0.1 --port 8000

# Run end-to-end verification tests
.\.venv\Scripts\pytest.exe -v
```

### 4. Run with Docker

The image has two targets. `serve` (the default) is the web app on port 8000. It reads the precomputed rasters, so it has no PyTorch and stays small. `pipeline` adds CPU-only PyTorch and runs the full pipeline.

The data pack, `cache/` (about 1.1 GB) and `weights/` are not in Git, so they are mounted as volumes:

| Host folder | In the container | Needed by |
|---|---|---|
| unpacked data pack (`DATA_PACK_HOST`, default `./data/uzspace_ch2_new_tashkent_pack`) | `/data/pack` (read-only) | both |
| `./cache` | `/app/cache` | both (the pipeline writes it) |
| `./outputs` | `/app/outputs` | both (the pipeline writes it) |
| `./weights` | `/app/weights` | pipeline |

```powershell
# 1. Point at the unpacked data pack (or copy it to .\data\uzspace_ch2_new_tashkent_pack)
"DATA_PACK_HOST=C:/path/to/uzspace_ch2_new_tashkent_pack/uzspace_ch2_new_tashkent_pack" | Out-File -Encoding utf8 .env

# 2. Only if cache\ is empty: build cache\ and outputs\ (CPU, slow; downloads the weights)
docker compose --profile pipeline run --rm pipeline

# 3. Start the web app on http://localhost:8000
docker compose up --build -d
```

Without Compose: `docker build -t cosmonova-ccr .`, then `docker run -p 8000:8000 -v <pack>:/data/pack:ro -v ${PWD}/cache:/app/cache cosmonova-ccr`. If the data pack or cache is missing, `GET /api/health` reports `setup_required` with the reason. Runtime dependencies are in `requirements.txt`; the pipeline adds `requirements-pipeline.txt`.

---

## 60-Second Live Demo Walkthrough

1. **0-15 s (queue and imagery):** Open the app (map starts on observed 10 m Sentinel-2). Show the KPI strip (`1,985` sites, `4,643.87 ha`), then drag the swipe divider across `2023-08-17` vs `2025-08-16`.
2. **15-35 s (Monday-morning path):** Open **Top 20**. Each card shows the before | after crop with the outline, tier, and a site-specific reason. Click a card to fly to it; mark two as `Change confirmed` and one as `Not construction`.
3. **35-50 s (crop false positives):** In **Queue**, filter by **Tier C** to show the harvested-field class that is deliberately ranked last; move the **Field-likeness Penalty** or **Bare-Soil / Ag Filter** sliders and watch the polygons and KPIs update (about 2-3 s).
4. **50-60 s (deliverables):** Click **Export top 20 + triage (CSV)** (`status` stays `requires_review`, triage has its own column), then show the one-click full exports and the **26-Pt** tab (`7 / 0 / 3 / 10 / 6`, report-only).

---

## Open-Source Models, Data & Attribution

| Component | Source | License |
|---|---|---|
| Sentinel-2B L2A Imagery | Copernicus Sentinel data [2023, 2025], Uzspace Challenge 2 Data Pack | Copernicus Open Access |
| Contextual Roads & Buildings | OpenStreetMap contributors (`03_context/`) | ODbL |
| 4× Super-Resolution (`SEN2SRLite`) | [ESAOpenSR/SEN2SR](https://github.com/ESAOpenSR/SEN2SR) · [tacofoundation/SEN2SR](https://huggingface.co/tacofoundation/SEN2SR) | CC0-1.0 |
| Sentinel-2 OSCD Change Detector | [blaz-r/BTC-change-detection](https://github.com/blaz-r/BTC-change-detection) · [blaz-r/BTC-B_oscd96](https://huggingface.co/blaz-r/BTC-B_oscd96) | MIT |
| Siamese U-Net Difference (`SiamUnet_diff`) | [rcdaudt/fully_convolutional_change_detection](https://github.com/rcdaudt/fully_convolutional_change_detection) · [HZDR-FWGEL/UCD-LEVIRCD256-SiamUDiff](https://huggingface.co/HZDR-FWGEL/UCD-LEVIRCD256-SiamUDiff) | Research / Open-source |
| Sub-Meter Visual Reference Tiles | Esri World Imagery Wayback (WMTS public reference layer) | Esri Master License (visual audit only) |
