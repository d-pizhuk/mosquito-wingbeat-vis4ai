# Dataset Storage and Local Preparation

We use the public [WINGBEATS dataset](https://www.kaggle.com/datasets/potamitis/wingbeats) (`potamitis/wingbeats` on Kaggle).

Because the prepared waveform array is ~11.63 GB, `data/manifest.csv` and `data/waveforms.npy` are excluded from Git via `.gitignore`. All committed notebooks, figures, findings, and JSON summaries in `results/`, `phase1/`, and `phase2/` can be inspected without downloading these files. You only need local audio files if you want to rerun waveform-level cells, regenerate caches, or re-execute the audio-reading notebooks.

## Local Data Requirements by Analysis

| Analysis | Required local data |
|---|---|
| Phase I AI-aided, `analysis.ipynb` | Generated feature/probe caches and `data/prepared/phase1_test_waveforms.npy` |
| Phase I AI-aided, `analysis_paul.ipynb` | Original ZIP for the audio and spectrogram cells |
| Phase I human-only | `data/manifest.csv` and `data/waveforms.npy` for waveform-level analysis |
| Phase II AI-aided | `data/manifest.csv`, `data/waveforms.npy` and generated Phase II caches |
| Phase II human-only | Original extracted WAV files under `data/raw/Wingbeats/` |

Recommended local directory layout (all local dataset files and folders under `data/`, except `data/README.md`, are ignored by Git):

```text
data/
  README.md
  downloads/
    wingbeats.zip
  raw/
    Wingbeats/
      ...
  prepared/
    wingbeats-v1/
      ...
    phase1_test_waveforms.npy
  manifest.csv
  waveforms.npy
```

## Required Local Paths

When placed in `data/`, the prepared files used by checkpoint `r50-cbam-full-001` (`preparation_id = "wingbeats-v1"`) are:

- `data/manifest.csv` — 279,566 retained recordings (70% train / 10% validation / 20% test).
- `data/waveforms.npy` — shape `(559132, 5200)`, dtype `float32`, 11,629,945,728 bytes.

`results/runs/r50-cbam-full-001/dataset_metadata.json` is the authoritative source for the expected `manifest_sha256`, `waveform_file_sha256`, and `dataset_fingerprint`. An independently ordered waveform array or a different split is **not** compatible with `best.pt` or `results/predictions.csv`.

## How to Obtain `data/manifest.csv` and `data/waveforms.npy`

### Option 1 — Local CPU preparation from the Kaggle archive

1. Download and extract the original [WINGBEATS dataset](https://www.kaggle.com/datasets/potamitis/wingbeats) so that `data/raw/Wingbeats/` exists (keep the downloaded archive at `data/downloads/wingbeats.zip` if you also want to rerun `phase1/ai_aided/analysis_paul.ipynb` or `phase1/ai_aided/recompute_f0.py`).
2. Install the Python analysis dependencies, including `scikit-learn`:

```bash
python -m pip install -r requirements.txt -r phase1/ai_aided/requirements.txt
```

3. Run `common.prepare.prepare_dataset` from the repository root and verify the generated hashes against `dataset_metadata.json`:

```bash
.venv/bin/python -c '
import json, shutil
from pathlib import Path
from common.config import DataConfig
from common.prepare import prepare_dataset

raw_root = Path("data/raw")  # must contain Wingbeats/
cfg = DataConfig.from_dict(json.loads(Path("configs/data.json").read_text()))
out_dir = Path("data/prepared/wingbeats-v1")
meta = prepare_dataset(raw_root, out_dir, cfg)
expected = json.loads(Path("results/runs/r50-cbam-full-001/dataset_metadata.json").read_text())
for key in ("dataset_fingerprint", "manifest_sha256", "waveform_file_sha256"):
    assert meta[key] == expected[key], f"Mismatch on {key}: {meta[key]} != {expected[key]}"
shutil.copy2(out_dir / "manifest.csv", Path("data/manifest.csv"))
shutil.copy2(out_dir / "waveforms.npy", Path("data/waveforms.npy"))
print("Verified against dataset_metadata.json")
'
```

Note: local preparation on a different platform or with different package versions is not guaranteed to produce identical files. If hash verification fails, the original prepared artifacts are required.

### Option 2 — Download from the team's Modal Volume (private workspace only)

During training, `prepare_data` in `modal_jobs/data.py` saved the prepared artifacts in the persistent Modal Volume `wingbeat-data` under `prepared/wingbeats-v1/`. Access requires permissions to the team's private Modal workspace:

```bash
.venv/bin/python -c '
from modal_jobs.runtime import data_volume
from modal_jobs.client import download_volume_file

download_volume_file(data_volume, "prepared/wingbeats-v1/manifest.csv", "data/manifest.csv")
download_volume_file(data_volume, "prepared/wingbeats-v1/waveforms.npy", "data/waveforms.npy")
'
```
