# Data

The full datasets are not stored here. `make data` downloads and prepares them (see the main README).

`sample/` holds 32 crops (4 per class) from the split-0 test set of Kamat et al., *Comprehensive dataset on
ripening stages of strawberries and avocados*, Mendeley Data, doi:10.17632/zysvgmxcyz.1, licensed CC BY 4.0.
The crops are cut from the original photos with a 20% margin around each YOLO box (EXIF orientation applied) and
resized to at most 320 px. `sample/manifest.csv` gives each crop's label and source photo.

```bash
python -m freshdistill evaluate --model mnv3_small --checkpoint checkpoints/mnv3_small_kd-ens_s0.pt \
    --data-root data/sample --split all
```
