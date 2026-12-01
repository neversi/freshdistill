import numpy as np
import pytest
import torch
from PIL import Image

from freshdistill.config import load_config
from freshdistill.dataset import SHORT_SIDE, SIZE, letterbox, resize_short, to_input
from freshdistill.hpo import candidates
from freshdistill.losses import dkd_loss, mix_batch
from freshdistill.models import family
from freshdistill.train import part_ids

SPACES = load_config("full")["search_spaces"]


def test_smoke_config_inherits_from_full():
    full, smoke = load_config("full"), load_config("smoke")
    assert smoke["profile"] == "smoke" and smoke["seeds"] == [0, 1]
    assert smoke["search_spaces"] == full["search_spaces"]
    assert smoke["campaign"]["min_gain"] == full["campaign"]["min_gain"]
    assert smoke["campaign"]["use_recipes"] == ["base", "ls+mix+ema"]


def test_part_ids_train_minus_fold():
    split = {"train": [1, 2, 3, 4, 5, 6], "val": [7]}
    folds = {"fold0": [1, 2], "fold1": [3, 4], "fold2": [5, 6]}
    assert part_ids("val", split, folds) == [7]
    assert part_ids("fold1", split, folds) == [3, 4]
    assert part_ids("train-fold1", split, folds) == [1, 2, 5, 6]
    with pytest.raises(KeyError):
        part_ids("nope", split, folds)


@pytest.mark.parametrize("model", ["mnv3_small", "deit_tiny", "dinov2_vitb14"])
def test_candidates_start_with_anchor_and_stay_in_range(model):
    space = SPACES[family(model)]
    trials = candidates(model, 8, SPACES)
    assert len(trials) == 8 and trials[0] == space["anchor"]
    for hp in trials[1:]:
        for dim in ("lr", "wd", "smin"):
            assert space[dim][0] <= hp[dim] <= space[dim][1]
        if space["layer_decay"] is None:
            assert hp["layer_decay"] == 1.0
    assert candidates(model, 8, SPACES) == trials  # deterministic


def test_dkd_loss_is_zero_for_identical_logits_and_positive_otherwise():
    torch.manual_seed(0)
    logits, y = torch.randn(16, 8), torch.randint(0, 8, (16,))
    assert dkd_loss(logits, logits, y, 4.0, 1.0, 8.0).item() == pytest.approx(0, abs=1e-5)
    assert dkd_loss(logits, torch.randn(16, 8), y, 4.0, 1.0, 8.0).item() > 0


def test_mix_batch_keeps_shapes_and_valid_targets():
    torch.manual_seed(0)
    np.random.seed(0)
    x, y = torch.randn(8, 3, 32, 32), torch.randint(0, 8, (8,))
    onehot = torch.nn.functional.one_hot(y, 8).float()
    soft = torch.softmax(torch.randn(8, 8), 1)
    for _ in range(4):  # both mixup and CutMix branches
        mx, targets, msoft = mix_batch(x, y, onehot, soft)
        assert mx.shape == x.shape and targets.shape == onehot.shape
        assert torch.allclose(targets.sum(1), torch.ones(8)) and torch.allclose(msoft.sum(1), torch.ones(8))


def test_to_input_normalises_without_jitter():
    x = torch.full((2, 3, 4, 4), 255, dtype=torch.uint8)
    out = to_input(x, torch.device("cpu"))
    expected = (1 - torch.tensor((0.485, 0.456, 0.406))) / torch.tensor((0.229, 0.224, 0.225))
    assert torch.allclose(out[0, :, 0, 0], expected)


def test_resize_and_letterbox_sizes():
    image = Image.new("RGB", (400, 300), (10, 200, 10))
    assert min(resize_short(image).size) == SHORT_SIDE
    boxed = letterbox(image)
    assert boxed.size == (SIZE, SIZE)
    assert boxed.getpixel((0, 0)) == (10, 200, 10)  # padding uses the border colour
