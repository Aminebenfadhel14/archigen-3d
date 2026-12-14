"""Room semantics must survive background-dominant predictions without guessing."""

from copy import deepcopy
import subprocess

import cv2
import numpy as np
from PIL import Image
import pytest

from src.floorplan import room_classification as classifier
from src.floorplan.vectorizer import FloorplanVectorizer


def probabilities(class_id=2, score=.2, size=100):
    result = np.zeros((12, size, size), dtype=np.float32)
    result[0] = 1 - score
    result[class_id] = score
    return result


def room(room_type="Unclassified Room", polygon=None):
    return {"id": "room_0", "room_type": room_type, "confidence": None,
            "polygon_meters": polygon or [[1, 1], [4, 1], [4, 4], [1, 4]]}


def layout(*rooms):
    return {"metadata": {"scale_meters_per_pixel": .1}, "rooms": list(rooms)}


def test_enclosed_room_recovers_background_dominant_semantics_without_moving_boundaries():
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(mask, (20, 20), (180, 180), 1, 5)
    cv2.line(mask, (100, 20), (100, 180), 1, 5)
    options = {"room_mask": np.zeros_like(mask), "scale_override_m_per_px": .05}
    vectorizer = FloorplanVectorizer()
    original = vectorizer.vectorize(mask, **options)["rooms"]
    recovered = vectorizer.vectorize(mask, room_probabilities=probabilities(size=200), **options)["rooms"]
    assert len(original) == len(recovered) == 2
    assert original[0]["room_type"] == "Unclassified Room"
    assert recovered[0]["room_type"] == "Bedroom"
    assert recovered[0]["confidence"] == pytest.approx(.2)
    assert recovered[0]["polygon_meters"] == original[0]["polygon_meters"]


@pytest.mark.parametrize("scores", [
    [1] + [0] * 11, [.989] + [.001] * 11,
    [.89, .06, .05] + [0] * 9, [.5, .25, .25] + [0] * 9,
])
def test_weak_or_ambiguous_probabilities_remain_unclassified(scores):
    assert classifier.select_room_class(np.asarray(scores)) == 0


def test_adapted_model_rescues_only_uncertain_rooms_and_preserves_geometry():
    uncertain, established = room(), room("Kitchen")
    established["id"] = "room_1"
    scene = layout(uncertain, established)
    geometry = deepcopy([r["polygon_meters"] for r in scene["rooms"]])
    classifier.refine_room_classifications(scene, probabilities(score=.01), probabilities(score=.3))
    assert uncertain["room_type"] == "Bedroom"
    assert uncertain["confidence"] == pytest.approx(.3)
    assert uncertain["classification_source"] == "adapted_model"
    assert established["room_type"] == "Kitchen"
    assert [r["polygon_meters"] for r in scene["rooms"]] == geometry


def test_printed_label_uses_letterbox_coordinates_and_separate_text_confidence():
    target = room()
    neighbor = room(polygon=[[4.1, 1], [7, 1], [7, 4], [4.1, 4]])
    label = {"class_id": 10, "text": "OFFICE", "confidence": .94, "box": [10, 10, 20, 20]}
    classifier.refine_room_classifications(layout(target, neighbor), probabilities(10, .02),
                                          text_labels=[label], image_transform=(.5, 10, 10))
    assert target["room_type"] == "Office"
    assert target["classification_source"] == "plan_text"
    assert target["text_confidence"] == .94
    assert target["confidence"] == .02
    assert target["recognized_text"] == "OFFICE"
    assert neighbor["room_type"] == "Unclassified Room"


def test_text_spanning_two_rooms_and_conflicting_labels_do_not_override():
    target = room("Kitchen")
    across_wall = {"class_id": 2, "text": "BEDROOM", "confidence": .99, "box": [35, 15, 48, 20]}
    classifier.refine_room_classifications(layout(target), None, text_labels=[across_wall], image_transform=(1, 0, 0))
    assert target["room_type"] == "Kitchen"
    conflicting = [{"class_id": c, "text": text, "confidence": .9, "box": [15, 15, 20, 20]}
                   for c, text in [(2, "BEDROOM"), (10, "OFFICE")]]
    classifier.refine_room_classifications(layout(target), None, text_labels=conflicting, image_transform=(1, 0, 0))
    assert target["room_type"] == "Kitchen"


def test_secondary_ocr_fills_missing_labels_without_overriding_primary_pass():
    target = room()
    labels = [{"class_id": 10, "text": "OFFICE", "confidence": .9, "box": [15, 15, 20, 20]},
              {"class_id": 8, "text": "CLOSET", "confidence": .99, "box": [15, 15, 20, 20], "ocr_pass": 1}]
    classifier.refine_room_classifications(layout(target), None, text_labels=labels, image_transform=(1, 0, 0))
    assert target["room_type"] == "Office"
    target = room()
    classifier.refine_room_classifications(layout(target), None, text_labels=labels[1:], image_transform=(1, 0, 0))
    assert target["room_type"] == "Closet"


def test_ocr_reads_room_names_and_preserves_original_image_coordinates(monkeypatch):
    monkeypatch.setenv("ARCHIGEN_TESSERACT_COMMAND", "test-tesseract")
    tsv = "level\tblock_num\tpar_num\tline_num\tleft\ttop\twidth\theight\tconf\ttext\n"
    tsv += "5\t1\t1\t1\t150\t300\t75\t30\t94\tGAME\n"
    tsv += "5\t1\t1\t1\t240\t300\t75\t30\t92\tROOM\n"
    tsv += "5\t2\t1\t1\t0\t0\t40\t20\t20\tBEDROOM\n"
    tsv += "5\t3\t1\t1\t0\t0\t40\t20\t99\tDIMENSION\n"
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, tsv.encode(), b"")

    monkeypatch.setattr(classifier.subprocess, "run", run)
    labels = classifier.read_plan_room_labels(Image.new("RGB", (1000, 500)))
    assert labels[0] == {"class_id": 1, "text": "GAME ROOM", "confidence": .92, "box": [100, 200, 210, 220]}
    assert labels[1]["ocr_pass"] == 1
    assert calls[0][1]["timeout"] == 12
    assert calls[0][0][0] == "test-tesseract"


@pytest.mark.parametrize("error", [FileNotFoundError(), subprocess.TimeoutExpired("tesseract", 12)])
def test_unavailable_ocr_keeps_model_path_operational(monkeypatch, error):
    monkeypatch.setenv("ARCHIGEN_TESSERACT_COMMAND", "test-tesseract")

    def unavailable(*args, **kwargs):
        raise error

    monkeypatch.setattr(classifier.subprocess, "run", unavailable)
    assert classifier.read_plan_room_labels(Image.new("RGB", (100, 100))) == []
