"""Create the small public map dataset from the published review queue only."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build():
    with (ROOT / "outputs/review_queue.csv").open(encoding="utf-8-sig", newline="") as stream:
        sites = [
            dict(id=r["site_id"], lat=float(r["lat"]), lon=float(r["lon"]),
                 ha=float(r["area_m2"]) / 10000, tier=r["review_tier"],
                 kind=r["change_type"].replace("_", " "), rank=int(r["priority_rank"]))
            for r in csv.DictReader(stream)
        ]
    sites.sort(key=lambda s: s["rank"])
    if len(set(s["id"] for s in sites)) != len(sites) or not sites:
        raise ValueError("Expected unique, non-empty review records")
    if not all(s["tier"] in ("A", "B", "C") for s in sites):
        raise ValueError("Unexpected review tier")
    text = "[\n" + ",\n".join(json.dumps(s, separators=(",", ":")) for s in sites) + "\n]\n"
    (ROOT / "frontend/src/sites.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    build()
