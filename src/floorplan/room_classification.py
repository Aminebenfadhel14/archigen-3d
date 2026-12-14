"""Recover room semantics from probability maps and labels printed on a plan."""

import csv
import io
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import unicodedata

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon, box


ROOM_NAMES = {
    0: "Background", 1: "Living Room", 2: "Bedroom", 3: "Kitchen",
    4: "Bathroom", 5: "Entry / Hall", 6: "Balcony / Terrace",
    7: "Storage", 8: "Closet", 9: "Garage", 10: "Office", 11: "Other",
}

# Match explicit room names. Dimensions and arbitrary OCR strings are ignored.
ROOM_LABELS = {
    "LIVING ROOM": 1, "LIVING": 1, "FAMILY": 1, "FAMILY ROOM": 1,
    "GAME ROOM": 1, "RECREATION": 1, "DEN": 1, "SALON": 1, "SEJOUR": 1,
    "BEDROOM": 2, "BED ROOM": 2, "MASTER": 2, "CHAMBRE": 2,
    "KITCHEN": 3, "CUISINE": 3,
    "BATHROOM": 4, "BATH": 4, "WC": 4, "TOILET": 4, "SDB": 4,
    "SALLE DE BAIN": 4, "SALLE DE BAINS": 4,
    "HALL": 5, "HALLWAY": 5, "ENTRY": 5, "FOYER": 5, "STAIR": 5,
    "STAIRS": 5, "ENTREE": 5, "COULOIR": 5,
    "BALCONY": 6, "TERRACE": 6, "TERRASSE": 6, "BALCON": 6,
    "STORAGE": 7, "MECHANICAL": 7, "UTILITY": 7, "LAUNDRY": 7,
    "BUANDERIE": 7, "CHAUFFERIE": 7,
    "CLOSET": 8, "DRESSING": 8, "PLACARD": 8,
    "GARAGE": 9, "OFFICE": 10, "BUREAU": 10,
}


def room_probability_scores(probabilities, polygon_px):
    region = np.zeros(probabilities.shape[1:], dtype=np.uint8)
    cv2.fillPoly(region, [np.rint(polygon_px).astype(np.int32)], 1)
    values = probabilities[:, region > 0]
    if not values.size or not np.isfinite(values).all():
        return None
    return values.mean(axis=1)


def score_room_polygon(probabilities, class_id, polygon_px):
    """Return the unconditioned model probability, including its background mass."""
    scores = room_probability_scores(probabilities, polygon_px)
    if scores is None or not 0 <= class_id < len(scores):
        return None
    return round(float(scores[class_id]), 4)


def select_room_class(scores):
    """Condition type selection on a geometrically established room interior.

    Require foreground evidence and a separation from the next class. The
    returned label's displayed confidence remains its original model probability.
    """
    if scores is None or len(scores) < 3 or not np.isfinite(scores).all():
        return 0
    foreground = scores[1:len(ROOM_NAMES)]
    mass = float(foreground.sum())
    ranked = np.argsort(foreground)
    best, runner_up = float(foreground[ranked[-1]]), float(foreground[ranked[-2]])
    if mass < .1 or best < .1 or best / mass < .4 or (best - runner_up) / mass < .1:
        return 0
    return int(ranked[-1]) + 1


def read_plan_room_labels(image):
    """Read explicit labels using bounded CPU OCR, when Tesseract is installed."""
    command = os.getenv("ARCHIGEN_TESSERACT_COMMAND") or shutil.which("tesseract")
    if not command and os.name == "nt":
        candidate = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Tesseract-OCR/tesseract.exe"
        if candidate.is_file():
            command = str(candidate)
    if not command:
        return []

    scale = min(2400 / max(image.size), max(1.0, 1500 / max(image.size)))
    labels = _read_labels_at_scale(image, command, scale)
    # A second raster scale can recover small printed labels missed in the first
    # pass. It cannot restore lettering lost in tiny thumbnails. Prefer the first
    # pass within each room, so extra OCR cannot overturn an established label.
    if 1000 <= max(image.size) < 2400:
        for label in _read_labels_at_scale(image, command, 2400 / max(image.size)):
            labels.append({**label, "ocr_pass": 1})
    return labels


def _read_labels_at_scale(image, command, scale):
    resized = image.resize(tuple(max(1, round(n * scale)) for n in image.size), Image.Resampling.LANCZOS)
    encoded = io.BytesIO()
    resized.convert("RGB").save(encoded, format="PNG")
    try:
        result = subprocess.run(
            [command, "stdin", "stdout", "-l", "eng", "--psm", "11", "tsv"],
            input=encoded.getvalue(), capture_output=True, timeout=12, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        logging.getLogger(__name__).warning("Plan label OCR unavailable; retaining model classifications")
        return []

    lines = {}
    for row in csv.DictReader(io.StringIO(result.stdout.decode("utf-8", errors="replace")), delimiter="\t"):
        if not row.get("text", "").strip():
            continue
        try:
            confidence = float(row["conf"]) / 100
            bounds = [float(row[key]) / scale for key in ("left", "top", "width", "height")]
        except (KeyError, ValueError):
            continue
        if confidence < .6:
            continue
        text = unicodedata.normalize("NFKD", row["text"]).encode("ascii", "ignore").decode().upper()
        text = re.sub(r"[^A-Z]+", " ", text).strip()
        key = tuple(row.get(k) for k in ("block_num", "par_num", "line_num"))
        lines.setdefault(key, []).append((text, confidence, bounds))

    detections = []
    for words in lines.values():
        for start in range(len(words)):
            for length in (3, 2, 1):
                phrase = words[start:start + length]
                text = " ".join(word[0] for word in phrase)
                if len(phrase) != length or text not in ROOM_LABELS:
                    continue
                x0 = min(word[2][0] for word in phrase)
                y0 = min(word[2][1] for word in phrase)
                x1 = max(word[2][0] + word[2][2] for word in phrase)
                y1 = max(word[2][1] + word[2][3] for word in phrase)
                detections.append({
                    "class_id": ROOM_LABELS[text], "text": text,
                    "confidence": min(word[1] for word in phrase), "box": [x0, y0, x1, y1],
                })
                break
    return detections


def refine_room_classifications(layout, probabilities, adapted_probabilities=None, text_labels=(), image_transform=None):
    """Update labels without moving room boundaries, walls, openings or floors."""
    scale = layout["metadata"]["scale_meters_per_pixel"]
    for room in layout.get("rooms", []):
        polygon_px = np.asarray(room["polygon_meters"]) / scale
        if room.get("classification_method") == "regional_probability" or room["room_type"] == "Unclassified Room":
            candidates = []
            for source, prediction in (("model", probabilities), ("adapted_model", adapted_probabilities)):
                if prediction is None:
                    continue
                scores = room_probability_scores(prediction, polygon_px)
                class_id = select_room_class(scores)
                if class_id:
                    candidates.append((float(scores[class_id]), class_id, source))
            if candidates:
                confidence, class_id, source = max(candidates)
                room.update(room_type=ROOM_NAMES[class_id], confidence=round(confidence, 4),
                            classification_source=source, classification_method="regional_probability")

        matches = {}
        matched_pass = None
        if image_transform is not None:
            ratio, pad_x, pad_y = image_transform
            polygon = Polygon(polygon_px)
            for label in text_labels:
                x0, y0, x1, y1 = label["box"]
                bounds = box(x0 * ratio + pad_x, y0 * ratio + pad_y, x1 * ratio + pad_x, y1 * ratio + pad_y)
                if not polygon.is_valid or bounds.area <= 0 or not polygon.covers(bounds.centroid):
                    continue
                if polygon.intersection(bounds).area / bounds.area < .7:
                    continue
                label_pass = label.get("ocr_pass", 0)
                if matched_pass is not None and label_pass > matched_pass:
                    continue
                if matched_pass is None or label_pass < matched_pass:
                    matches.clear()
                    matched_pass = label_pass
                previous = matches.get(label["class_id"])
                if previous is None or label["confidence"] > previous["confidence"]:
                    matches[label["class_id"]] = label
        ranked = sorted(matches.values(), key=lambda item: item["confidence"], reverse=True)
        if ranked and (len(ranked) == 1 or ranked[0]["confidence"] - ranked[1]["confidence"] >= .15):
            label = ranked[0]
            confidence = score_room_polygon(probabilities, label["class_id"], polygon_px) if probabilities is not None else None
            room.update(room_type=ROOM_NAMES[label["class_id"]], confidence=confidence,
                        classification_source="plan_text", text_confidence=round(label["confidence"], 4),
                        recognized_text=label["text"], classification_method="printed_label")
