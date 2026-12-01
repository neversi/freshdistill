"""End-to-end run of the whole pipeline on synthetic data (CPU, ~30 min). Run with `pytest -m slow`."""

import pandas as pd
import pytest

from freshdistill.cli import main


@pytest.mark.slow
def test_smoke_pipeline(tmp_path):
    main(["train", "--config", "smoke", "--root", str(tmp_path)])
    main(["report", "--config", "smoke", "--root", str(tmp_path)])
    results = tmp_path / "smoke" / "results"
    for name in ("main.csv", "paired_effects.csv", "campaign_final_students.csv", "summary.md", "campaign_summary.md"):
        assert (results / name).exists(), name
    final = pd.read_csv(results / "campaign_final_students.csv")
    assert set(final.model) == {"mnv3_small", "mnv3_large", "effnet_b0", "deit_tiny"}
