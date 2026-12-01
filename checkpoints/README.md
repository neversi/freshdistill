# Checkpoints

The weights are published as assets of the `v1.0` GitHub release, not committed. To download them and check
their SHA-256:

```bash
make checkpoints        # or: python scripts/download_checkpoints.py --repo OWNER/freshdistill --tag v1.0
```

`manifest.csv` lists every file with its model, arm (`ce-base`, `ce-best`, `kd-ens`), recipe, original run
name, split, recorded test macro-F1 (plain and flip-TTA) and SHA-256. Load a checkpoint with:

```python
import torch
from freshdistill.models import build_model

model = build_model("mnv3_small", pretrained=False)
model.load_state_dict(torch.load("checkpoints/mnv3_small_kd-ens_s0.pt", map_location="cpu", weights_only=True))
```

Input: RGB, short side resized to 256 px, centre crop 224 px, ImageNet mean/std normalisation. Output: 8 logits
in the order of `freshdistill.data.LABELS`.
