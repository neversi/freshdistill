import json

import numpy as np
import pandas as pd
import pytest

from freshdistill.data import box_iou, box_pixels, fruit_mask, infer_groups, make_splits, parse_boxes, synthetic_crops


def test_parse_boxes_skips_empty_boxes_and_rejects_bad_lines():
    boxes = list(parse_boxes("3 .5 .5 .2 .2\n\n1 .1 .1 0 .3\n"))
    assert boxes == [(3, (0.5, 0.5, 0.2, 0.2))]
    with pytest.raises(ValueError):
        list(parse_boxes("9 .5 .5 .2 .2"))
    with pytest.raises(ValueError):
        list(parse_boxes("1 .5 .5 .2"))


def test_box_pixels_adds_margin_and_clips():
    assert box_pixels((0.5, 0.5, 0.5, 0.5), 100, 100) == (20, 20, 80, 80)
    assert box_pixels((0.125, 0.875, 0.25, 0.25), 64, 64) == (0, 46, 18, 64)


def test_box_iou():
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1)
    assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0
    assert box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_fruit_mask_on_solid_and_busy_backgrounds():
    arr = np.full((128, 128, 3), 200, np.uint8)
    yy, xx = np.mgrid[:128, :128]
    blob = (yy - 64) ** 2 + (xx - 64) ** 2 < 35**2
    arr[blob] = (180, 20, 30)
    mask = fruit_mask(arr)
    assert mask is not None and (mask == blob).mean() > 0.98
    noise = np.random.default_rng(0).integers(0, 256, (128, 128, 3)).astype(np.uint8)
    assert fruit_mask(noise) is None


def test_infer_groups_merges_duplicates_and_near_neighbours():
    frame = pd.DataFrame(dict(image_id=[1, 2, 3, 20], fruit=[0, 0, 0, 0], image_hash=["a", "a", "b", "c"]))
    features = np.array([[1, 0], [1, 0], [0.95, 0.312], [1, 0]], float)
    features /= np.linalg.norm(features, axis=1, keepdims=True)
    groups = infer_groups(frame, features)
    assert groups[0] == groups[1] == groups[2]  # identical hash, then cosine >= 0.9 within the window
    assert groups[3] != groups[0]  # same look, but too far away in ID


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic")
    frame = synthetic_crops(root)
    make_splits(frame, root, seeds=(0, 1))
    return root, frame


def test_splits_are_group_disjoint_and_cover_all_classes(synthetic):
    root, frame = synthetic
    group_of = frame.set_index("crop_id").session_group
    class_of = frame.set_index("crop_id").class8
    for seed in (0, 1):
        split = json.loads((root / "splits" / f"session_s{seed}.json").read_text())
        groups = [set(group_of[split[p]]) for p in ("train", "val", "cal", "test")]
        assert sum(map(len, groups)) == len(set.union(*groups))
        assert sorted(sum(split.values(), [])) == sorted(frame.crop_id)
        for part in ("val", "cal"):
            assert set(class_of[split[part]]) == set(range(8))


def test_crossfit_folds_partition_the_training_set(synthetic):
    root, frame = synthetic
    split = json.loads((root / "splits" / "session_s0.json").read_text())
    folds = json.loads((root / "splits" / "crossfit_s0.json").read_text())
    assert sorted(sum(folds.values(), [])) == sorted(split["train"])
