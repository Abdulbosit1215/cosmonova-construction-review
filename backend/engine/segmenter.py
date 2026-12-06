"""Fast live re-segmentation, site prioritization, and 26-point diagnostic evaluation engine.

Uses cached neural change-probability rasters (BTC-B OSCD 10m + SiamUnet_diff on 2.5m SEN2SR)
and Sentinel-2 multispectral rasters to run real-time binary segmentation, 8-connected
polygonization in EPSG:32642, MMU filtering, EPSG:4326 representative points, explainable
priority ranking, and 26-point self-diagnostic checks on every parameter change.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.features import shapes
from rasterio.transform import Affine
from scipy import ndimage
from shapely.geometry import MultiPolygon, Point, Polygon, shape
from shapely.strtree import STRtree

from backend.engine.site_features import (
    ag_likelihood,
    build_site_texts,
    build_subzones,
    priority_score as priority_score_v2,
    cadastre_class,
    cadastre_adjust_ag,
    cadastre_term,
    tier_of,
)


def _chaikin_ring(coords: list[tuple[float, float]], iterations: int = 2) -> list[tuple[float, float]]:
    """Corner-cutting smoothing for display-only polygon outlines (closed ring)."""
    pts = list(coords[:-1]) if len(coords) > 1 and coords[0] == coords[-1] else list(coords)
    if len(pts) < 4:
        return list(coords)
    for _ in range(iterations):
        nxt: list[tuple[float, float]] = []
        n = len(pts)
        for i in range(n):
            x0, y0 = pts[i]
            x1, y1 = pts[(i + 1) % n]
            nxt.append((0.75 * x0 + 0.25 * x1, 0.75 * y0 + 0.25 * y1))
            nxt.append((0.25 * x0 + 0.75 * x1, 0.25 * y0 + 0.75 * y1))
        pts = nxt
    pts.append(pts[0])
    return pts


def _smooth_display_geometry(geom, iterations: int = 2):
    """Apply visual-only Chaikin smoothing to a Polygon or MultiPolygon without touching metrics."""
    if geom is None or geom.is_empty:
        return geom
    if isinstance(geom, Polygon):
        ext = _chaikin_ring(list(geom.exterior.coords), iterations=iterations)
        holes = [_chaikin_ring(list(r.coords), iterations=iterations) for r in geom.interiors]
        smoothed = Polygon(ext, holes)
        return smoothed if smoothed.is_valid else geom
    if isinstance(geom, MultiPolygon):
        parts = [_smooth_display_geometry(p, iterations=iterations) for p in geom.geoms]
        mp = MultiPolygon([p for p in parts if isinstance(p, Polygon) and not p.is_empty])
        return mp if mp.is_valid else geom
    return geom

from backend.config.settings import (
    AppPaths,
    DEFAULT_MMU_M2,
    GEOGRAPHIC_CRS,
    PERIOD_1_DATE,
    PERIOD_2_DATE,
    PROJECTED_CRS,
    VALIDATION_MATCH_TOLERANCE_M,
)

ModelMode = Literal["hybrid", "btc_oscd", "siamunet_sr", "spectral"]

DIAG_CATEGORIES = (
    "Supported detections",
    "False positives",
    "Missed changes",
    "Correctly unchanged",
    "Uncertain cases",
)


@dataclass(frozen=True)
class SegmentationParams:
    model_mode: ModelMode = "hybrid"
    prob_threshold: float = 0.60
    soil_suppression: float = 0.35
    mmu_m2: float = DEFAULT_MMU_M2
    weight_btc: float = 0.50
    weight_siamunet_sr: float = 0.0   # demoted: output is ~0 everywhere on this pair (see README)
    weight_spectral: float = 0.50
    field_penalty: float = 0.15       # pixel-level damping by field_pixel (site-level tiering does the rest)


def fuse_score(prob_btc, prob_siam_sr, spectral_score, ag_soil_score, field_pixel, valid_mask,
               params: SegmentationParams) -> np.ndarray:
    """Pure fusion function (also used by tune_dev.py, which must not touch the validation points)."""
    siam_cal = np.power(np.clip(prob_siam_sr, 0.0, 1.0), 0.55)
    if params.model_mode == "btc_oscd":
        base = prob_btc
    elif params.model_mode == "siamunet_sr":
        base = siam_cal
    elif params.model_mode == "spectral":
        base = spectral_score
    else:
        w_sum = max(params.weight_btc + params.weight_siamunet_sr + params.weight_spectral, 1e-6)
        wb = params.weight_btc / w_sum
        ws = params.weight_siamunet_sr / w_sum
        wsp = params.weight_spectral / w_sum
        linear_mix = wb * prob_btc + ws * siam_cal + wsp * spectral_score
        # Noisy-OR lets one confident source pass (the Dice-trained BTC is ~0 on most real changes here),
        # while the 0.4/0.6 blend stops a single weak source from dominating. A source with weight 0 is skipped.
        comp = np.ones_like(linear_mix)
        for w, arr in ((wb, prob_btc), (ws, siam_cal), (wsp, spectral_score)):
            if w > 0:
                comp = comp * (1.0 - np.clip(w * 1.6, 0.0, 0.95) * arr)
        noisy_or = 1.0 - comp
        base = 0.40 * linear_mix + 0.60 * np.maximum(linear_mix, noisy_or)
    out = base * (1.0 - float(params.soil_suppression) * ag_soil_score)
    out = out * (1.0 - float(params.field_penalty) * field_pixel)
    score = np.clip(out, 0.0, 1.0).astype(np.float32)
    score[~valid_mask] = 0.0
    return score


# RASTER_MMAP=1 memory-maps the cached rasters instead of reading them into RAM. Pages are then
# file-backed and reclaimable, so the app fits small hosts (about 512 MB). Results are identical.
_RASTER_MMAP = os.environ.get("RASTER_MMAP", "0") == "1"


def _load_raster(path: Path) -> np.ndarray:
    return np.load(path, mmap_mode="r" if _RASTER_MMAP else None)


class ChangeDetectionEngine:
    """In-memory raster cache + real-time vectorization & diagnostic engine."""

    def __init__(self, paths: AppPaths) -> None:
        self.paths = paths
        cache = paths.cache_dir
        self.meta = json.loads((cache / "preprocess_meta.json").read_text(encoding="utf-8"))
        self.transform = Affine(*self.meta["transform"])
        self.height = int(self.meta["height"])
        self.width = int(self.meta["width"])

        self.valid_mask: np.ndarray = _load_raster(cache / "valid_mask.npy")
        self.prob_btc: np.ndarray = _load_raster(cache / "prob_btc_oscd.npy")
        self.prob_siam_sr: np.ndarray = _load_raster(cache / "prob_siamunet_sr.npy")
        self.spectral_score: np.ndarray = _load_raster(cache / "spectral_score.npy")
        self.ag_soil_score: np.ndarray = _load_raster(cache / "ag_soil_score.npy")
        self.delta_ndbi: np.ndarray = _load_raster(cache / "delta_ndbi.npy")
        self.delta_bsi: np.ndarray = _load_raster(cache / "delta_bsi.npy")
        self.delta_ndvi: np.ndarray = _load_raster(cache / "delta_ndvi.npy")
        self.delta_bright: np.ndarray = _load_raster(cache / "delta_bright.npy")
        self.cva_mag: np.ndarray = _load_raster(cache / "cva_mag.npy")
        self.ndvi_p1: np.ndarray = _load_raster(cache / "ndvi_p1.npy")
        self.bright_p2: np.ndarray = _load_raster(cache / "bright_p2.npy")
        self.dist_to_road_m: np.ndarray = _load_raster(cache / "dist_to_road_m.npy")

        def _opt(name: str) -> np.ndarray | None:
            f = cache / f"{name}.npy"
            return _load_raster(f) if f.exists() else None

        # Extra features (backend/pipeline/extra_features.py). The engine still works without them.
        self.field_pixel: np.ndarray = _opt("field_pixel")
        if self.field_pixel is None:
            self.field_pixel = np.zeros_like(self.prob_btc)
        self.has_extra = _opt("ndti_p2") is not None
        z = np.zeros_like(self.prob_btc)
        self.ndti_p2: np.ndarray = _opt("ndti_p2") if self.has_extra else z
        self.red_p2: np.ndarray = _opt("red_p2") if self.has_extra else z
        self.tex_p2: np.ndarray = _opt("tex_p2") if self.has_extra else z
        self.ndvi_p2: np.ndarray = _opt("ndvi_p2") if self.has_extra else z
        ctx = _opt("ctx_adjacency")
        self.ctx_adjacency: np.ndarray = ctx if ctx is not None else z
        self.ndvi_spring: np.ndarray | None = _opt("ndvi_spring")  # optional spring-2025 scene
        # Optional national-cadastre rasters (backend/pipeline/cadastre_rasters.py)
        self.cad_built: np.ndarray | None = _opt("cad_built")
        self.has_cadastre = self.cad_built is not None
        self.cad_land: np.ndarray | None = _opt("cad_land")
        self.cad_agr: np.ndarray | None = _opt("cad_agr")
        self.cad_cat: np.ndarray | None = _opt("cad_cat")

        self._to_wgs84 = Transformer.from_crs(PROJECTED_CRS, GEOGRAPHIC_CRS, always_xy=True)
        self._to_utm = Transformer.from_crs(GEOGRAPHIC_CRS, PROJECTED_CRS, always_xy=True)

        # Load the 26 validation points strictly for read-only self-diagnostic reporting
        self.val_df = pd.read_csv(paths.validation_csv)
        val_xs, val_ys = self._to_utm.transform(self.val_df["lon"].to_numpy(), self.val_df["lat"].to_numpy())
        self.val_points_utm = [Point(x, y) for x, y in zip(val_xs, val_ys)]

        # Precompute AOI boundary GeoJSON for map rendering
        self.aoi_geojson = json.loads(paths.aoi_geojson.read_text(encoding="utf-8"))

    def compute_score_map(self, params: SegmentationParams) -> np.ndarray:
        """Continuous [0, 1] change score with bare-soil suppression and field-likeness damping."""
        return fuse_score(self.prob_btc, self.prob_siam_sr, self.spectral_score, self.ag_soil_score,
                          self.field_pixel, self.valid_mask, params)

    def compute_binary_mask(self, params: SegmentationParams) -> tuple[np.ndarray, np.ndarray]:
        """Return (score_map, binary_mask) after thresholding and MMU filtering."""
        score = self.compute_score_map(params)
        raw_bin = (score >= float(params.prob_threshold)) & self.valid_mask
        # Clean isolated 1-pixel noise via 8-connected labeling & MMU pixel filter
        structure = np.ones((3, 3), dtype=np.int8)
        labeled, n_comp = ndimage.label(raw_bin, structure=structure)
        if n_comp == 0:
            return score, np.zeros_like(raw_bin)
        min_pixels = max(1, int(math.ceil(float(params.mmu_m2) / 100.0)))
        counts = np.bincount(labeled.ravel())
        counts[0] = 0
        keep_lut = counts >= min_pixels
        filtered_bin = keep_lut[labeled]
        return score, filtered_bin

    def _classify_change_type(
        self,
        area_m2: float,
        aspect_ratio: float,
        compactness: float,
        mean_dbright: float,
        mean_dndbi: float,
        mean_dbsi: float,
        mean_bright_p2: float,
    ) -> str:
        if aspect_ratio >= 4.2 and compactness < 0.35:
            return "road"
        if mean_bright_p2 >= 0.165 and mean_dbright >= 0.045 and area_m2 <= 60000:
            return "building_footprint"
        if mean_dndbi >= 0.08 and mean_dbright >= 0.025 and compactness >= 0.32:
            return "paved_surface"
        if area_m2 >= 15000 or (mean_dbsi >= 0.06 and mean_dndbi >= 0.03):
            return "earthworks"
        if mean_dbright >= 0.035:
            return "building_footprint"
        return "other"

    def analyze(
        self,
        params: SegmentationParams,
        include_geojson: bool = True,
        smooth_display_geojson: bool = False,
    ) -> dict:
        """Run full real-time segmentation, vectorization, ranking, and 26-point diagnostic check."""
        score = self.compute_score_map(params)
        raw_bin = (score >= float(params.prob_threshold)) & self.valid_mask
        structure = np.ones((3, 3), dtype=np.int8)
        labeled, n_comp = ndimage.label(raw_bin, structure=structure)
        min_pixels = max(1, int(math.ceil(float(params.mmu_m2) / 100.0)))

        # Score histogram inside valid AOI (32 bins in [0, 1]) for live threshold diagnostics
        valid_scores = score[self.valid_mask]
        hist_counts, hist_edges = np.histogram(valid_scores, bins=32, range=(0.0, 1.0))
        histogram = [
            {
                "bin_start": round(float(hist_edges[i]), 4),
                "bin_end": round(float(hist_edges[i + 1]), 4),
                "count": int(hist_counts[i]),
            }
            for i in range(len(hist_counts))
        ]

        records: list[dict] = []
        geoms_utm: list = []
        subzones_gdf = None

        if n_comp > 0:
            counts = np.bincount(labeled.ravel())
            counts[0] = 0
            keep_ids = np.flatnonzero(counts >= min_pixels)

            if len(keep_ids) > 0:
                # Remap kept components to compact 1..K integers so rasterio.features.shapes only traces kept sites
                remap = np.zeros(n_comp + 1, dtype=np.int32)
                remap[keep_ids] = np.arange(1, len(keep_ids) + 1, dtype=np.int32)
                kept_labels = remap[labeled]
                k_indices = np.arange(1, len(keep_ids) + 1, dtype=np.int32)

                # Fast per-site means: one pass over labelled pixels only (replaces repeated ndimage.mean over the full raster)
                _lab_mask = kept_labels > 0
                _lab_flat = kept_labels[_lab_mask].astype(np.int64)
                _lab_cnt = np.maximum(np.bincount(_lab_flat, minlength=len(keep_ids) + 1)[1:], 1)

                def _lmean(arr, _m=_lab_mask, _l=_lab_flat, _c=_lab_cnt, _n=len(keep_ids)):
                    w = np.asarray(arr, dtype=np.float64)[_m]
                    return np.bincount(_l, weights=w, minlength=_n + 1)[1:] / _c

                # Vectorized per-component statistics (very fast via scipy.ndimage)
                m_prob = _lmean(score)
                m_btc = _lmean(self.prob_btc)
                m_siam = _lmean(self.prob_siam_sr)
                m_spec = _lmean(self.spectral_score)
                m_dndbi = _lmean(self.delta_ndbi)
                m_dbsi = _lmean(self.delta_bsi)
                m_dndvi = _lmean(self.delta_ndvi)
                m_dbright = _lmean(self.delta_bright)
                m_bright2 = _lmean(self.bright_p2)
                min_road = ndimage.minimum(self.dist_to_road_m, kept_labels, k_indices)
                pre_veg = _lmean((self.ndvi_p1 >= 0.30).astype(np.float32))
                m_ndti = _lmean(self.ndti_p2)
                m_red = _lmean(self.red_p2)
                m_tex = _lmean(self.tex_p2)
                m_ndvi1 = _lmean(self.ndvi_p1)
                m_ndvi2 = _lmean(self.ndvi_p2)
                m_ctx = _lmean(self.ctx_adjacency)
                m_fp = _lmean(self.field_pixel)
                m_spring = (_lmean(self.ndvi_spring)
                            if self.ndvi_spring is not None else None)
                near_ctx = _lmean((self.dist_to_road_m <= 100.0).astype(np.float32))
                if self.has_cadastre:
                    c_built, c_land, c_agr = _lmean(self.cad_built), _lmean(self.cad_land), _lmean(self.cad_agr)
                    c_on_agri = _lmean((self.cad_cat == 2) & ((self.cad_built > 0) | (self.cad_land > 0)))
                site_cids: list[int] = []

                # Polygonize 8-connected components in EPSG:32642
                poly_by_id: dict[int, list] = {}
                for geom_dict, val in shapes(kept_labels, mask=(kept_labels > 0), connectivity=8, transform=self.transform):
                    cid = int(val)
                    poly_by_id.setdefault(cid, []).append(shape(geom_dict))

                raw_sites: list[tuple[float, dict, object]] = []
                for idx_zero, cid in enumerate(k_indices):
                    cid_int = int(cid)
                    polys = poly_by_id.get(cid_int)
                    if not polys:
                        continue
                    geom = polys[0] if len(polys) == 1 else gpd.GeoSeries(polys).union_all()
                    if not geom.is_valid:
                        geom = geom.buffer(0)
                    area_m2 = float(geom.area)
                    if area_m2 < float(params.mmu_m2):
                        continue

                    # Geometry shape metrics for change_type heuristic
                    minx, miny, maxx, maxy = geom.bounds
                    dx, dy = max(maxx - minx, 10.0), max(maxy - miny, 10.0)
                    aspect = max(dx / dy, dy / dx)
                    perim = max(float(geom.length), 1.0)
                    compactness = float(4.0 * math.pi * area_m2 / (perim * perim))

                    rp_utm = geom.representative_point()
                    lon, lat = self._to_wgs84.transform(rp_utm.x, rp_utm.y)

                    mp = float(m_prob[idx_zero])
                    mb = float(m_btc[idx_zero])
                    ms = float(m_siam[idx_zero])
                    msp = float(m_spec[idx_zero])
                    dndbi = float(m_dndbi[idx_zero])
                    dbsi = float(m_dbsi[idx_zero])
                    dndvi = float(m_dndvi[idx_zero])
                    dbright = float(m_dbright[idx_zero])
                    br2 = float(m_bright2[idx_zero])
                    road_m = float(min_road[idx_zero])
                    veg_f = float(pre_veg[idx_zero])

                    change_type = self._classify_change_type(area_m2, aspect, compactness, dbright, dndbi, dbsi, br2)

                    msp_tex = float(m_tex[idx_zero])
                    ndti_s, red_s = float(m_ndti[idx_zero]), float(m_red[idx_zero])
                    spring_s = float(m_spring[idx_zero]) if m_spring is not None else None
                    ag = ag_likelihood(ndti_s, red_s, msp_tex, float(m_ndvi1[idx_zero]), float(m_ndvi2[idx_zero]),
                                       br2, spring_s) if self.has_extra else 0.5
                    cad_b = cad_l = cad_a = cad_agri = 0.0
                    cad_cls = None
                    cad_t = None
                    if self.has_cadastre:
                        cad_b, cad_l, cad_a = float(c_built[idx_zero]), float(c_land[idx_zero]), float(c_agr[idx_zero])
                        cad_agri = float(c_on_agri[idx_zero])
                        cad_cls = cadastre_class(cad_b, cad_l, cad_a)
                        ag = cadastre_adjust_ag(ag, cad_b, cad_l, cad_a)
                        cad_t = cadastre_term(cad_b, cad_a)
                    tier = tier_of(ag)
                    ctx_s = float(m_ctx[idx_zero])
                    pscore = priority_score_v2(mp, area_m2, ag, ctx_s, msp_tex, cad_t)
                    site_cids.append(cid_int)
                    raw_sites.append(
                        (
                            pscore,
                            {
                                "lat": round(float(lat), 6),
                                "lon": round(float(lon), 6),
                                "area_m2": round(area_m2, 1),
                                "period_1": PERIOD_1_DATE,
                                "period_2": PERIOD_2_DATE,
                                "status": "requires_review",
                                "change_type": change_type,
                                "sensors_used": "S2",
                                "review_tier": tier,
                                "ag_likelihood": round(ag, 3),
                                "n_subzones": 0,
                                "cad_class": cad_cls,
                                "cad_built_frac": round(cad_b, 3),
                                "cad_land_frac": round(cad_l, 3),
                                "cad_agr_frac": round(cad_a, 3),
                                "cad_on_agri_land_frac": round(cad_agri, 3),
                                "mean_prob": round(mp, 4),
                                "mean_btc": round(mb, 4),
                                "mean_siam_sr": round(ms, 4),
                                "mean_spectral": round(msp, 4),
                                "mean_ndti": round(ndti_s, 4),
                                "mean_red": round(red_s, 4),
                                "mean_tex": round(msp_tex, 4),
                                "mean_field_pixel": round(float(m_fp[idx_zero]), 3),
                                "spring_ndvi": None if spring_s is None else round(spring_s, 3),
                                "near_ctx_frac": round(float(near_ctx[idx_zero]), 3),
                                "delta_ndbi": round(dndbi, 4),
                                "delta_ndvi": round(dndvi, 4),
                                "delta_bright": round(dbright, 4),
                                "delta_bsi": round(dbsi, 4),
                                "road_dist_m": round(road_m, 1),
                                "pre_veg_fraction": round(veg_f, 3),
                                "priority_score": round(pscore, 4),
                                "_cid": cid_int,
                            },
                            geom,
                        )
                    )

                # Sort highest priority first (deterministic tie-break by area_m2 desc, lat, lon)
                raw_sites.sort(key=lambda t: (-t[0], -t[1]["area_m2"], t[1]["lat"], t[1]["lon"]))

                site_ids_by_cid: dict[int, str] = {}
                for rank, (_, rec, geom) in enumerate(raw_sites, start=1):
                    site_id = f"CHG-{rank:04d}" if len(raw_sites) >= 1000 else f"CHG-{rank:03d}"
                    site_ids_by_cid[rec["_cid"]] = site_id
                    mrr = geom.minimum_rotated_rectangle.area
                    rec["rectangularity"] = round(float(geom.area / mrr), 3) if mrr > 0 else 0.0
                    rec["site_id"] = site_id
                    rec["priority_rank"] = rank
                records_tmp = [r for _, r, _ in raw_sites]
                geoms_tmp = [g for _, _, g in raw_sites]

                # Review sub-zones for very large sites (extra layer; official sites unchanged)
                if params.mmu_m2 is not None:
                    cids = [r["_cid"] for r in records_tmp]
                    sids = [r["site_id"] for r in records_tmp]
                    areas = [r["area_m2"] for r in records_tmp]
                    subz = build_subzones(kept_labels, cids, sids, areas, self.transform, score,
                                          self.field_pixel, self._to_wgs84, PROJECTED_CRS)
                    if len(subz):
                        counts_z = subz.groupby("site_id").size().to_dict()
                        for r in records_tmp:
                            r["n_subzones"] = int(counts_z.get(r["site_id"], 0))
                    subzones_gdf = subz

                for (_, rec, geom) in raw_sites:
                    rank = rec["priority_rank"]
                    priority_reason, evidence_note, confidence = build_site_texts(rank, rec)
                    rec["priority_reason"] = priority_reason
                    rec["evidence_note"] = evidence_note
                    rec["confidence"] = confidence
                    rec.pop("_cid", None)
                    records.append(rec)
                    geoms_utm.append(geom)

        # Evaluate all 26 validation points strictly using inside-polygon or <= 10m rule
        diag_counts = {cat: 0 for cat in DIAG_CATEGORIES}
        validation_rows: list[dict] = []

        tree = STRtree(geoms_utm) if geoms_utm else None
        for idx, row in self.val_df.iterrows():
            pt = self.val_points_utm[idx]
            matched_site_id: str | None = None
            min_dist_m: float | None = None
            flagged = False
            if tree is not None:
                cand_idxs = tree.query(pt.buffer(VALIDATION_MATCH_TOLERANCE_M))
                best_d = float("inf")
                for ci in cand_idxs:
                    d = float(geoms_utm[ci].distance(pt))
                    if d <= VALIDATION_MATCH_TOLERANCE_M and d < best_d:
                        best_d = d
                        flagged = True
                        matched_site_id = records[ci]["site_id"]
                        min_dist_m = round(d, 2)

            ref_label = str(row["suggested_label"]).strip().lower()
            model_out = "requires_review" if flagged else "not_flagged"

            if ref_label == "uncertain":
                cat = "Uncertain cases"
            elif ref_label == "construction_change":
                cat = "Supported detections" if flagged else "Missed changes"
            else:
                cat = "False positives" if flagged else "Correctly unchanged"

            diag_counts[cat] += 1
            validation_rows.append(
                {
                    "point_id": str(row["point_id"]),
                    "suggested_label": ref_label,
                    "model_output": model_out,
                    "category": cat,
                    "stratum": str(row.get("stratum", "")),
                    "lat": round(float(row["lat"]), 6),
                    "lon": round(float(row["lon"]), 6),
                    "matched_site_id": matched_site_id,
                    "match_distance_m": min_dist_m,
                }
            )

        assert sum(diag_counts.values()) == len(self.val_df) == 26, (
            f"Validation counts must sum to 26, got {sum(diag_counts.values())}"
        )

        total_area_m2 = round(sum(r["area_m2"] for r in records), 1)
        total_area_ha = round(total_area_m2 / 10000.0, 2)

        gdf_utm = (
            gpd.GeoDataFrame(records, geometry=geoms_utm, crs=PROJECTED_CRS)
            if records
            else gpd.GeoDataFrame(
                columns=[
                    "site_id", "lat", "lon", "area_m2", "period_1", "period_2",
                    "priority_rank", "priority_reason", "status", "evidence_note",
                    "change_type", "confidence", "sensors_used", "geometry",
                ],
                geometry="geometry",
                crs=PROJECTED_CRS,
            )
        )

        geojson_payload = None
        if include_geojson:
            if len(gdf_utm) > 0:
                if smooth_display_geojson:
                    gdf_disp_utm = gdf_utm.copy()
                    gdf_disp_utm["geometry"] = gdf_disp_utm["geometry"].apply(
                        lambda g: _smooth_display_geometry(g.simplify(3.0, preserve_topology=True), iterations=2)
                    )
                    gdf_wgs = gdf_disp_utm.to_crs(GEOGRAPHIC_CRS)
                else:
                    gdf_wgs = gdf_utm.to_crs(GEOGRAPHIC_CRS)
                geojson_payload = json.loads(gdf_wgs.to_json())
            else:
                geojson_payload = {"type": "FeatureCollection", "features": []}

        summary = {
            "candidate_change_sites_count": len(records),
            "candidate_change_total_area_m2": total_area_m2,
            "candidate_change_total_area_ha": total_area_ha,
            "diag_supported_detections": diag_counts["Supported detections"],
            "diag_false_positives": diag_counts["False positives"],
            "diag_missed_changes": diag_counts["Missed changes"],
            "diag_correctly_unchanged": diag_counts["Correctly unchanged"],
            "diag_uncertain_cases": diag_counts["Uncertain cases"],
            "diag_total": sum(diag_counts.values()),
            "tier_counts": {t: int(sum(1 for r in records if r["review_tier"] == t)) for t in ("A", "B", "C")},
            "cadastre_counts": {c: int(sum(1 for r in records if r.get("cad_class") == c)) for c in
                                ("registered_building", "registered_plot", "agricultural_parcel", "mixed", "no_parcel")},
        }

        return {
            "params": {
                "model_mode": params.model_mode,
                "prob_threshold": params.prob_threshold,
                "soil_suppression": params.soil_suppression,
                "mmu_m2": params.mmu_m2,
                "weight_btc": params.weight_btc,
                "weight_siamunet_sr": params.weight_siamunet_sr,
                "weight_spectral": params.weight_spectral,
                "field_penalty": params.field_penalty,
            },
            "summary": summary,
            "review_queue": records,
            "validation_results": validation_rows,
            "histogram": histogram,
            "geojson": geojson_payload,
            "gdf_utm": gdf_utm,
            "review_zones": subzones_gdf,
        }


def write_challenge_outputs(result: dict, outputs_dir: Path) -> dict[str, str]:
    """Persist all required Stage 1 deliverables under outputs/ matching 05_templates/."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    summary = result["summary"]
    mmu_m2 = result["params"]["mmu_m2"]

    # 1. outputs/summary_metrics.csv (exact template columns and row keys)
    summary_rows = [
        {
            "metric": "candidate_change_sites_count",
            "value": summary["candidate_change_sites_count"],
            "unit": "count",
            "notes": f"Minimum Mapping Unit >= {int(round(mmu_m2))} m2; 8-connected sites inside pilot_boundary.gpkg",
        },
        {
            "metric": "candidate_change_total_area_m2",
            "value": summary["candidate_change_total_area_m2"],
            "unit": "m2",
            "notes": "Computed in EPSG:32642 (WGS 84 / UTM Zone 42N)",
        },
        {
            "metric": "candidate_change_total_area_ha",
            "value": summary["candidate_change_total_area_ha"],
            "unit": "ha",
            "notes": "Total area divided by 10000",
        },
        {
            "metric": "diag_supported_detections",
            "value": summary["diag_supported_detections"],
            "unit": "count",
            "notes": "Reference=construction_change / Queue=requires_review (inside polygon or <=10m)",
        },
        {
            "metric": "diag_false_positives",
            "value": summary["diag_false_positives"],
            "unit": "count",
            "notes": "Reference=unchanged / Queue=requires_review (inside polygon or <=10m)",
        },
        {
            "metric": "diag_missed_changes",
            "value": summary["diag_missed_changes"],
            "unit": "count",
            "notes": "Reference=construction_change / Not flagged",
        },
        {
            "metric": "diag_correctly_unchanged",
            "value": summary["diag_correctly_unchanged"],
            "unit": "count",
            "notes": "Reference=unchanged / Not flagged",
        },
        {
            "metric": "diag_uncertain_cases",
            "value": summary["diag_uncertain_cases"],
            "unit": "count",
            "notes": "Reference=uncertain (strictly the 6 points with suggested_label=uncertain)",
        },
    ]
    tc = summary.get("tier_counts", {})
    for tier, desc in (("A", "non-field signature (review first)"), ("B", "mixed signature"),
                       ("C", "probable harvested/fallow/plowed field (review last)")):
        summary_rows.append({
            "metric": f"extra_sites_tier_{tier}",
            "value": tc.get(tier, 0),
            "unit": "count",
            "notes": f"Extra (not in template): review tier {tier}, {desc}; physical-signal triage only",
        })
    for cls_, n_ in (summary.get("cadastre_counts") or {}).items():
        summary_rows.append({
            "metric": f"extra_sites_cadastre_{cls_}",
            "value": n_,
            "unit": "count",
            "notes": "Extra (not in template): cadastre context (Dec-2026 national cadastre snapshot); context only, not a legal finding",
        })
    summary_path = outputs_dir / "summary_metrics.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)

    # 2. outputs/validation_results.csv (26 rows: point_id, suggested_label, model_output, category)
    val_cols = ["point_id", "suggested_label", "model_output", "category"]
    val_path = outputs_dir / "validation_results.csv"
    pd.DataFrame(result["validation_results"])[val_cols].to_csv(val_path, index=False)

    # 3. outputs/review_queue.csv & outputs/review_queue.geojson (ALL post-MMU sites)
    core_cols = [
        "site_id",
        "lat",
        "lon",
        "area_m2",
        "period_1",
        "period_2",
        "priority_rank",
        "priority_reason",
        "status",
        "evidence_note",
        "change_type",
        "confidence",
        "sensors_used",
    ]
    # Extra columns are appended AFTER the template columns so the required schema is intact.
    extra_cols = ["review_tier", "ag_likelihood", "n_subzones", "priority_score", "cad_class", "cad_built_frac", "cad_agr_frac"]
    queue_df = pd.DataFrame(result["review_queue"])
    if len(queue_df) == 0:
        queue_df = pd.DataFrame(columns=core_cols + extra_cols)
    else:
        queue_df = queue_df[core_cols + [c for c in extra_cols if c in queue_df.columns]]
    queue_csv_path = outputs_dir / "review_queue.csv"
    queue_df.to_csv(queue_csv_path, index=False)

    gdf_utm: gpd.GeoDataFrame = result["gdf_utm"]
    export_cols = [c for c in core_cols + extra_cols if c in gdf_utm.columns] + ["geometry"]
    gdf_export_utm = gdf_utm[export_cols].copy()

    queue_geojson_path = outputs_dir / "review_queue.geojson"
    gdf_export_utm.to_crs(GEOGRAPHIC_CRS).to_file(queue_geojson_path, driver="GeoJSON")

    # 4. outputs/candidate_sites.gpkg (EPSG:32642, sharing identical site_id values)
    gpkg_path = outputs_dir / "candidate_sites.gpkg"
    if gpkg_path.exists():
        gpkg_path.unlink()
    gdf_export_utm.to_file(gpkg_path, layer="candidate_sites", driver="GPKG")

    zones = result.get("review_zones")
    zones_path = outputs_dir / "review_zones.gpkg"
    if zones_path.exists():
        zones_path.unlink()
    if zones is not None and len(zones) > 0:
        zones.to_file(zones_path, layer="review_zones", driver="GPKG")

    return {
        "review_zones_gpkg": str(zones_path) if zones is not None and len(zones) > 0 else "",
        "summary_metrics_csv": str(summary_path),
        "validation_results_csv": str(val_path),
        "review_queue_csv": str(queue_csv_path),
        "review_queue_geojson": str(queue_geojson_path),
        "candidate_sites_gpkg": str(gpkg_path),
    }
