import numpy as np

from tools.segment import CLASSES, class_of, segment

SKIN, GREY = (200, 140, 120), (90, 90, 90)
NAMES = {0: "wall", 1: "sky", 2: "person;individual", 3: "tree"}


def test_labels_are_grouped_by_name():
    assert CLASSES[class_of("sea")] == "water"
    assert CLASSES[class_of("skyscraper")] == "buildings"
    assert CLASSES[class_of("bed ")] == "other"


def test_skin_needs_the_person_label_and_a_skin_colour(tmp_path):
    image = np.array([[SKIN, GREY, SKIN, GREY]], np.uint8)
    calls = []

    def labeller(_):
        calls.append(1)
        return np.array([[2, 2, 1, 3]]), NAMES

    first = segment(image, labeller=labeller, cache_dir=tmp_path)
    again = segment(image, labeller=labeller, cache_dir=tmp_path)

    assert [CLASSES[i] for i in first[0]] == ["skin", "other", "sky", "foliage"]
    assert np.array_equal(first, again) and len(calls) == 1
