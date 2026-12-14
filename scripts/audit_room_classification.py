"""Exercise real uploads; report label coverage separately from semantic accuracy.

python scripts/audit_room_classification.py PATH_TO_PLANS --output outputs/room-audit
Optional --baseline-dir compares saved <stem>-before.json API responses.
"""

import argparse
from collections import Counter
import hashlib
import json
import mimetypes
from pathlib import Path
import time

import httpx


def geometry_signature(response):
    return {
        "rooms": [(r["id"], r["polygon_points"], r["surface_m2"]) for r in response["rooms"]],
        "walls": [{k: v for k, v in wall.items() if k != "facade_texture"} for wall in response["walls"]],
        "doors": response["doors"],
        "windows": response["windows"], "envelope": response["envelope"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plans", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, default=Path("outputs/room-classification-audit"))
    parser.add_argument("--baseline-dir", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    with httpx.Client(timeout=120) as client:
        for path in sorted(args.plans.iterdir()):
            if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                continue
            started = time.perf_counter()
            image_bytes = path.read_bytes()
            response = client.post(
                args.url + "/predict/floorplan",
                files={"file": (path.name, image_bytes, mimetypes.guess_type(path)[0])},
                data={"style": "", "front_only": "true"},
            )
            response.raise_for_status()
            data = response.json()
            (args.output / (path.stem + "-after.json")).write_text(json.dumps(data, indent=2), encoding="utf-8")
            row = {
                "file": path.name, "sha256": hashlib.sha256(image_bytes).hexdigest(),
                "rooms": len(data["rooms"]),
                "unclassified_after": sum(r["room_type"] == "Unclassified Room" for r in data["rooms"]),
                "classification_sources": dict(Counter(r.get("classification_source") for r in data["rooms"])),
                "model_labels_below_50pct": sum(
                    r.get("classification_source") in {"model", "adapted_model"}
                    and r.get("confidence") is not None and r["confidence"] < .5 for r in data["rooms"]
                ),
                "seconds": round(time.perf_counter() - started, 3),
            }
            if args.baseline_dir:
                baseline = json.loads((args.baseline_dir / (path.stem + "-before.json")).read_text(encoding="utf-8"))
                row["unclassified_before"] = sum(r["room_type"] == "Unclassified Room" for r in baseline["rooms"])
                row["geometry_unchanged"] = geometry_signature(baseline) == geometry_signature(data)
            rows.append(row)
            print(json.dumps(row), flush=True)
    report = {"note": "Coverage audit on user-supplied plans, not a labelled accuracy benchmark.", "plans": rows}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.baseline_dir and any(not row["geometry_unchanged"] for row in rows):
        raise SystemExit("Geometry changed: inspect the saved responses before accepting this audit.")


if __name__ == "__main__":
    main()
