"""FastAPI backend for Construction Change Review Queue (New Tashkent Sentinel-2 Pilot).

Serves:
- Live re-segmentation and prioritization API (/api/analyze)
- Dynamic & pyramidal Slippy XYZ map tiles (/api/tiles/{layer}/{z}/{x}/{y}.png)
- Dynamic & default challenge artifact exports (/api/export/{artifact})
- Built React Web GIS frontend (frontend/dist)
"""

from __future__ import annotations

import io
import json
import os
import tempfile
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import httpx
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.config.settings import (
    ESRI_WAYBACK_RELEASES,
    GEOGRAPHIC_CRS,
    PERIOD_1_DATE,
    PERIOD_2_DATE,
    PROJECTED_CRS,
    get_paths,
    load_tuned_defaults,
)
from backend.engine.segmenter import ChangeDetectionEngine, ModelMode, SegmentationParams, write_challenge_outputs
from backend.engine.thumbnails import render_site_thumbnail
from backend.engine.tile_server import TileRenderer


class AppState:
    engine: ChangeDetectionEngine | None = None
    tiles: TileRenderer | None = None
    ready: bool = False
    startup_error: str | None = None
    defaults: dict = {}
    last_geoms: dict = {}


state = AppState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    paths = get_paths()
    state.defaults = load_tuned_defaults()
    try:
        if not paths.data_pack_dir.exists():
            state.startup_error = (
                f"Local data pack not found at '{paths.data_pack_dir}'. "
                "Set DATA_PACK_DIR to your unpacked uzspace_ch2_new_tashkent_pack folder and run the pipeline."
            )
            state.ready = False
        elif not (paths.cache_dir / "preprocess_meta.json").exists() or not (paths.cache_dir / "prob_btc_oscd.npy").exists():
            state.startup_error = (
                "Pipeline cache not found. Run `python -m backend.pipeline.run_pipeline` to compute "
                "ESA SEN2SR 2.5m super-resolution, pretrained segmentation probabilities, and outputs/."
            )
            state.ready = False
        else:
            state.engine = ChangeDetectionEngine(paths)
            state.tiles = TileRenderer(paths, state.engine)
            state.ready = True
            state.startup_error = None
    except Exception as exc:
        state.startup_error = f"Failed to initialize geospatial engine: {exc}"
        state.ready = False
    yield


app = FastAPI(
    title="Construction Change Review Queue",
    description="New Tashkent Sentinel-2 + ESA OpenSR 2.5m + Pretrained Bi-Temporal Segmentation Dashboard",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=4)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


_D = {"prob_threshold": 0.60, "soil_suppression": 0.35, "field_penalty": 0.15, "mmu_m2": 1000.0,
      "weight_btc": 0.5, "weight_siamunet_sr": 0.0, "weight_spectral": 0.5}
_D.update({k: float(v) for k, v in load_tuned_defaults().items() if k in _D})   # single source of truth: defaults.json


class AnalyzeRequest(BaseModel):
    model_mode: ModelMode = "hybrid"
    prob_threshold: float = Field(default=_D["prob_threshold"], ge=0.05, le=0.95)
    soil_suppression: float = Field(default=_D["soil_suppression"], ge=0.0, le=1.0)
    field_penalty: float = Field(default=_D["field_penalty"], ge=0.0, le=0.6)
    mmu_m2: float = Field(default=_D["mmu_m2"], ge=200.0, le=50000.0)
    weight_btc: float = Field(default=_D["weight_btc"], ge=0.0, le=1.0)
    weight_siamunet_sr: float = Field(default=_D["weight_siamunet_sr"], ge=0.0, le=1.0)
    weight_spectral: float = Field(default=_D["weight_spectral"], ge=0.0, le=1.0)
    include_geojson: bool = True
    smooth_display: bool = False


def _query_esri_capture_metadata(metadata_url: str, lat: float, lon: float) -> dict | None:
    """Query Esri World_Imagery_Metadata MapServer identify endpoint for exact capture date and resolution."""
    params = {
        "geometry": f"{lon:.5f},{lat:.5f}",
        "geometryType": "esriGeometryPoint",
        "sr": "4326",
        "layers": "all",
        "tolerance": "1",
        "mapExtent": "69.34,41.16,69.62,41.36",
        "imageDisplay": "512,512,96",
        "returnGeometry": "false",
        "f": "json",
    }
    try:
        with httpx.Client(timeout=4.5) as client:
            resp = client.get(f"{metadata_url}/identify", params=params)
            resp.raise_for_status()
            data = resp.json()
        for item in data.get("results", []):
            attrs = item.get("attributes", {})
            if "SRC_DATE2" in attrs or "SRC_RES" in attrs:
                raw_res = attrs.get("SRC_RES")
                res_m = float(raw_res) if raw_res not in (None, "", "Null") else None
                return {
                    "capture_date": str(attrs.get("SRC_DATE2") or attrs.get("SRC_DATE") or "Unknown"),
                    "resolution_m": res_m,
                    "source": str(attrs.get("NICE_NAME") or attrs.get("SRC_DESC") or "Maxar Vivid"),
                    "layer_name": str(item.get("layerName", "")),
                    "verified_live": True,
                }
    except Exception:
        return None
    return None


@lru_cache(maxsize=256)
def _cached_wayback_metadata(lat_grid: float, lon_grid: float) -> dict:
    out: dict[str, dict] = {}
    for key in ("period_1", "period_2"):
        rel = ESRI_WAYBACK_RELEASES[key]
        live = _query_esri_capture_metadata(rel["metadata_url"], lat_grid, lon_grid)
        if live is not None:
            out[key] = {
                "release_num": rel["release_num"],
                "release_date": rel["release_date"],
                **live,
            }
        else:
            out[key] = {
                "release_num": rel["release_num"],
                "release_date": rel["release_date"],
                "capture_date": rel["verified_capture_range"],
                "resolution_m": rel["default_resolution_m"],
                "source": "Esri World Imagery Wayback",
                "layer_name": "Cached AOI fallback",
                "verified_live": False,
            }
    return {"lat": lat_grid, "lon": lon_grid, **out}


def _require_ready() -> tuple[ChangeDetectionEngine, TileRenderer]:
    if not state.ready or state.engine is None or state.tiles is None:
        raise HTTPException(
            status_code=503,
            detail=state.startup_error or "Engine not initialized. Run backend.pipeline.run_pipeline first.",
        )
    return state.engine, state.tiles


@app.get("/api/health")
def health() -> dict:
    paths = get_paths()
    return {
        "status": "ok" if state.ready else "setup_required",
        "ready": state.ready,
        "startup_error": state.startup_error,
        "data_pack_exists": paths.data_pack_dir.exists(),
        "cache_ready": (paths.cache_dir / "prob_btc_oscd.npy").exists(),
        "sen2sr_2_5m_ready": (paths.cache_dir / "sen2sr_2025_2_5m_rgb.tif").exists(),
    }


@app.get("/api/audit")
def audit_summary() -> dict:
    """Precision-at-k of the default ranked queue from audit/ (AI visual labels, not expert labels)."""
    path = get_paths().project_root / "audit" / "precision_at_k_spring.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="audit/precision_at_k_spring.json not found")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/config")
def get_config() -> dict:
    engine, _ = _require_ready()
    defaults = load_tuned_defaults()
    return {
        "app_title": "Construction Change Review Queue",
        "pilot_area": 'Eastern Perimeter of Tashkent ("New Tashkent" / Yangi Toshkent)',
        "period_1": PERIOD_1_DATE,
        "period_2": PERIOD_2_DATE,
        "projected_crs": PROJECTED_CRS,
        "geographic_crs": GEOGRAPHIC_CRS,
        "aoi_meta": engine.meta,
        "aoi_geojson": engine.aoi_geojson,
        "defaults": {
            "model_mode": defaults.get("model_mode", "hybrid"),
            "prob_threshold": float(defaults.get("prob_threshold", _D["prob_threshold"])),
            "soil_suppression": float(defaults.get("soil_suppression", _D["soil_suppression"])),
            "field_penalty": float(defaults.get("field_penalty", _D["field_penalty"])),
            "mmu_m2": float(defaults.get("mmu_m2", _D["mmu_m2"])),
            "weight_btc": float(defaults.get("weight_btc", _D["weight_btc"])),
            "weight_siamunet_sr": float(defaults.get("weight_siamunet_sr", _D["weight_siamunet_sr"])),
            "weight_spectral": float(defaults.get("weight_spectral", _D["weight_spectral"])),
            "tuned_on": defaults.get("tuned_on", "04_validation/dev_examples.gpkg"),
        },
        "models": [
            {
                "id": "hybrid",
                "name": "Hybrid Ensemble (BTC-OSCD 10m + SiamUNet 2.5m SEN2SR + SWIR Spectral)",
                "description": "Combines Copernicus Sentinel-2 OSCD Swin-UperNet, ESA OpenSR 2.5m Siamese U-Net, and 6-band SWIR bare-soil filtering.",
            },
            {
                "id": "btc_oscd",
                "name": "BTC-B OSCD (10m Sentinel-2 Swin-Base + UperNet)",
                "description": "Pretrained directly on Copernicus Sentinel-2 OSCD (Rolih et al., IEEE TGRS 2025, MIT).",
            },
            {
                "id": "siamunet_sr",
                "name": "SiamUNet-Diff on ESA SEN2SR (2.5m Super-Resolved RGB)",
                "description": "Pretrained LEVIR-CD Siamese U-Net applied to 4x super-resolved 2.5m Sentinel-2 imagery.",
            },
            {
                "id": "spectral",
                "name": "Sentinel-2 6-Band SWIR Spectral Physics",
                "description": "Deterministic delta-NDBI, delta-BSI, delta-NDVI, brightness, and CVA multispectral change score.",
            },
        ],
        "imagery_modes": {
            "esri_wayback": {
                "label": "Sub-Meter Esri Wayback (0.31-0.50 m · Verified 2023 vs 2025)",
                "releases": ESRI_WAYBACK_RELEASES,
                "note": "Free public 0.31 m - 0.50 m sub-meter historical imagery verified via Esri capture-date metadata for visual site auditing; detection polygons remain computed strictly from Copernicus Sentinel-2B L2A (2023-08-17 vs 2025-08-16).",
            },
            "sen2sr_2_5m": {
                "label": "ESA OpenSR SEN2SR (2.5 m, AI-enhanced, not observed)",
                "p1_layer": "sen2sr_2023_2_5m",
                "p2_layer": "sen2sr_2025_2_5m",
                "note": "AI-generated 4x super-resolution; fine detail is model output, not an observation. Derived from Copernicus Sentinel-2B L2A (2023-08-17 vs 2025-08-16) via ESAOpenSR SEN2SRLite (CC0-1.0).",
            },
            "s2_10m": {
                "label": "Copernicus Sentinel-2B L2A (10 m Native)",
                "p1_layer": "s2_2023_10m",
                "p2_layer": "s2_2025_10m",
                "note": "Original 10 m cloud-free Sentinel-2B Level-2A true-color observations (2023-08-17 vs 2025-08-16).",
            },
        },
        "legal_notice": (
            "Every flagged location carries status = requires_review. Satellite change detection identifies "
            "physical surface alteration only and never establishes legal approval or ownership. All sites "
            "represent physical locations only."
        ),
    }


@app.get("/api/wayback/metadata")
def get_wayback_metadata(
    lat: Annotated[float, Query(ge=41.0, le=41.6)] = 41.26,
    lon: Annotated[float, Query(ge=69.1, le=69.9)] = 69.48,
) -> dict:
    """Return verified satellite capture dates and ground resolution for Esri Wayback releases at (lat, lon)."""
    return _cached_wayback_metadata(round(lat, 2), round(lon, 2))


_ANALYZE_CACHE: dict = {}
_ANALYZE_CACHE_SIZE = int(os.environ.get("ANALYZE_CACHE_SIZE", "8"))  # lower on small hosts


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest) -> dict:
    engine, _ = _require_ready()
    params = SegmentationParams(
        model_mode=req.model_mode,
        prob_threshold=req.prob_threshold,
        soil_suppression=req.soil_suppression,
        field_penalty=req.field_penalty,
        mmu_m2=req.mmu_m2,
        weight_btc=req.weight_btc,
        weight_siamunet_sr=req.weight_siamunet_sr,
        weight_spectral=req.weight_spectral,
    )
    key = req.model_dump_json()
    hit = _ANALYZE_CACHE.get(key)
    if hit is not None:
        state.last_geoms = hit[0]
        return hit[1]
    res = engine.analyze(
        params,
        include_geojson=req.include_geojson,
        smooth_display_geojson=req.smooth_display,
    )
    geoms = {r["site_id"]: g for r, g in zip(res["review_queue"], res["gdf_utm"].geometry)}
    state.last_geoms = geoms
    out = {
        "params": res["params"],
        "summary": res["summary"],
        "review_queue": res["review_queue"],
        "validation_results": res["validation_results"],
        "histogram": res["histogram"],
        "geojson": res["geojson"],
    }
    _ANALYZE_CACHE[key] = (geoms, out)
    while len(_ANALYZE_CACHE) > _ANALYZE_CACHE_SIZE:
        _ANALYZE_CACHE.pop(next(iter(_ANALYZE_CACHE)))
    return out


@app.get("/api/tiles/{layer}/{z}/{x}/{y}.png")
def get_tile(
    layer: str,
    z: int,
    x: int,
    y: int,
    model_mode: Annotated[ModelMode, Query()] = "hybrid",
    prob_threshold: Annotated[float, Query(ge=0.05, le=0.95)] = _D["prob_threshold"],
    soil_suppression: Annotated[float, Query(ge=0.0, le=1.0)] = _D["soil_suppression"],
    field_penalty: Annotated[float, Query(ge=0.0, le=0.6)] = _D["field_penalty"],
    mmu_m2: Annotated[float, Query(ge=200.0, le=50000.0)] = _D["mmu_m2"],
    weight_btc: Annotated[float, Query(ge=0.0, le=1.0)] = _D["weight_btc"],
    weight_siamunet_sr: Annotated[float, Query(ge=0.0, le=1.0)] = _D["weight_siamunet_sr"],
    weight_spectral: Annotated[float, Query(ge=0.0, le=1.0)] = _D["weight_spectral"],
) -> Response:
    _, tiles = _require_ready()
    params = SegmentationParams(
        model_mode=model_mode,
        prob_threshold=prob_threshold,
        soil_suppression=soil_suppression,
        field_penalty=field_penalty,
        mmu_m2=mmu_m2,
        weight_btc=weight_btc,
        weight_siamunet_sr=weight_siamunet_sr,
        weight_spectral=weight_spectral,
    )
    png_bytes = tiles.render_tile(layer, z, x, y, params=params)
    cache_hdr = "public, max-age=3600" if layer in tiles.geotiff_layers else "no-cache"
    return Response(content=png_bytes, media_type="image/png", headers={"Cache-Control": cache_hdr})


@app.get("/api/thumb/{site_id}.png")
def site_thumbnail(site_id: str, size: Annotated[int, Query(ge=120, le=480)] = 260) -> Response:
    """Before | after Sentinel-2 10 m true-colour crop (2023 | 2025) with the site outline on the 2025 panel.

    Uses the cached Copernicus Sentinel-2 composites (observed pixels, not AI-enhanced). The site geometry comes
    from the most recent /api/analyze call, so the thumbnail always matches the queue the user is looking at.
    """
    engine, _ = _require_ready()
    geom = state.last_geoms.get(site_id)
    if geom is None:
        raise HTTPException(status_code=404, detail="Unknown site_id; call /api/analyze first.")
    png = render_site_thumbnail(engine.paths.cache_dir, geom, site_id, size)
    return Response(content=png, media_type="image/png", headers={"Cache-Control": "private, max-age=600"})


ExportArtifact = Literal[
    "review_queue.csv",
    "review_queue.geojson",
    "summary_metrics.csv",
    "validation_results.csv",
    "candidate_sites.gpkg",
    "review_zones.gpkg",
]


@app.get("/api/export/{artifact}")
def export_artifact(
    artifact: ExportArtifact,
    model_mode: Annotated[ModelMode, Query()] = "hybrid",
    prob_threshold: Annotated[float, Query(ge=0.05, le=0.95)] = _D["prob_threshold"],
    soil_suppression: Annotated[float, Query(ge=0.0, le=1.0)] = _D["soil_suppression"],
    field_penalty: Annotated[float, Query(ge=0.0, le=0.6)] = _D["field_penalty"],
    mmu_m2: Annotated[float, Query(ge=200.0, le=50000.0)] = _D["mmu_m2"],
    weight_btc: Annotated[float, Query(ge=0.0, le=1.0)] = _D["weight_btc"],
    weight_siamunet_sr: Annotated[float, Query(ge=0.0, le=1.0)] = _D["weight_siamunet_sr"],
    weight_spectral: Annotated[float, Query(ge=0.0, le=1.0)] = _D["weight_spectral"],
):
    engine, _ = _require_ready()
    params = SegmentationParams(
        model_mode=model_mode,
        prob_threshold=prob_threshold,
        soil_suppression=soil_suppression,
        field_penalty=field_penalty,
        mmu_m2=mmu_m2,
        weight_btc=weight_btc,
        weight_siamunet_sr=weight_siamunet_sr,
        weight_spectral=weight_spectral,
    )
    res = engine.analyze(params, include_geojson=False)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        write_challenge_outputs(res, tmp_dir)
        target = tmp_dir / artifact
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"{artifact} is empty for these parameters (no sites large enough to split).")
        data = target.read_bytes()

    media_types = {
        "review_queue.csv": "text/csv; charset=utf-8",
        "review_queue.geojson": "application/geo+json",
        "summary_metrics.csv": "text/csv; charset=utf-8",
        "validation_results.csv": "text/csv; charset=utf-8",
        "candidate_sites.gpkg": "application/geopackage+sqlite3",
        "review_zones.gpkg": "application/geopackage+sqlite3",
    }
    return StreamingResponse(
        io.BytesIO(data),
        media_type=media_types[artifact],
        headers={"Content-Disposition": f'attachment; filename="{artifact}"'},
    )


# Mount built frontend SPA when available (keeping /api/* routes matched first)
_frontend_dist = get_paths().frontend_dist_dir
if _frontend_dist.exists() and (_frontend_dist / "index.html").exists():
    if (_frontend_dist / "assets").exists():
        app.mount("/assets", StaticFiles(directory=str(_frontend_dist / "assets")), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        candidate = _frontend_dist / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(_frontend_dist / "index.html"))
