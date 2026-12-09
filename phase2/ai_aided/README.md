# Phase II (AI-Aided Pair) — Opening the Black Box on *Anopheles* Confusions

This directory contains the **Phase II AI-aided pair's** (Davyd Pizhuk & Daria Kuklina) internal model investigation of our frozen ResNet-50 + CBAM mosquito wingbeat classifier (`results/runs/r50-cbam-full-001/best.pt`, epoch 9).

Per course rules, roles switched after Phase I: the former Phase I designated human-only pair conducted this Phase II AI-aided investigation, while the other pair's (Andrei Vasiliuk & Paul Poschenreither) independent human-only Phase II analysis is available in [`phase2/human_only/`](../human_only/analysis.ipynb).

## Inspecting Results Without Downloading the Dataset

All executed notebook outputs, figures, findings, and numerical verification/experiment summaries are already committed in this repository:
- Executed notebook: [`analysis.ipynb`](analysis.ipynb)
- Summary of findings & caveats: [`findings.md`](findings.md)
- Saved figures: [`figures/`](figures/) (`01_representation_projections.png` – `07_cam_input_occlusion.png`)
- Tracked JSON summaries: [`summaries/`](summaries/)

Reviewers can read and verify these outputs directly **without** downloading the 11.63 GB waveform array or rerunning extraction.

## Research Questions Investigated

- **Overarching Question:** *Why does our mosquito classifier struggle to distinguish closely related mosquito species, especially An. arabiensis and An. gambiae, and what learned representations and acoustic features are associated with these mistakes?*
- **P2-RQ1 — Learned Representations:** How does the separation between *An. arabiensis* and *An. gambiae* change across the layers of the trained model, and how do incorrectly classified recordings differ from correctly classified recordings in representation space (including after accounting for acoustic frequency, class imbalance, and recording sessions)?
- **P2-RQ2 — Class-Specific Evidence & Attention:** Which internal feature-map regions contribute to the model preferring *An. gambiae* over *An. arabiensis*, and what role does CBAM attention (spatial vs. channel gating) play in our trained model?
- **P2-RQ3 — Connection to Phase I & Input Sensitivity:** How are the recording characteristics investigated in Phase I — particularly session-estimated SNR and wingbeat frequency descriptors — related to internal representations and model evidence, and how does the model respond to controlled spectrogram masking?

## Full Reproduction Instructions (Without Retraining)

### 1. Committed Checkpoint & Prediction Files
The trained checkpoint and Phase I evaluation tables are already included in the repository (read-only, never modified):
- `results/runs/r50-cbam-full-001/best.pt` (SHA-256 `602984fbe3cffb177334e32312977dc69c4b07218d29900a23d9874b746dc7df`)
- `results/runs/r50-cbam-full-001/dataset_metadata.json`
- `results/predictions.csv` (55,914 test predictions)
- `results/f0_band_peak.csv` (55,914 test band-limited spectral peaks, 200–1,500 Hz)

Only if `results/runs/r50-cbam-full-001/best.pt` is missing locally (and you have team Modal workspace permissions), fetch it directly from the `wingbeat-runs` Volume without launching a remote job:

```python
from modal_jobs.runtime import run_volume
from modal_jobs.client import download_volume_file

download_volume_file(
    run_volume,
    "runs/r50-cbam-full-001/best.pt",
    "results/runs/r50-cbam-full-001/best.pt",
)
```

### 2. Install Python Environment & Phase II Dependencies
Tested with **Python 3.11.15** on macOS arm64 (Apple Silicon CPU, `float32`; no paid Modal GPU jobs needed). From the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r phase2/ai_aided/requirements.txt
```

### 3. Obtain or Regenerate `data/manifest.csv` and `data/waveforms.npy`
The prepared dataset files (`data/manifest.csv`, 279,566 rows; `data/waveforms.npy`, shape `(559132, 5200)` `float32`, 11.63 GB) are git-ignored. Follow [`../../data/README.md`](../../data/README.md) to either:
1. **Regenerate locally on CPU** from the public Kaggle dataset [`potamitis/wingbeats`](https://www.kaggle.com/datasets/potamitis/wingbeats) using `common.prepare.prepare_dataset` and `configs/data.json` (the root directory passed to `prepare_dataset` must contain `Wingbeats/...` so relative paths, `row_idx`, and `dataset_fingerprint == e4a8d99bb8297a7a41e134d0a8be16c786dad677999c62ab8bc6663ac6a6d491` match `results/runs/r50-cbam-full-001/dataset_metadata.json`; an independently ordered array or different split will not match `results/predictions.csv`), or
2. **Download from the private `wingbeat-data` Modal Volume** (team members with Modal workspace access only).

### 4. Generate Phase II Caches and Run the Analysis Scripts
Run from the **repository root** (`mosquito-wingbeat-vis4ai/`):

```bash
# 1. Step 0 pilot verification (data alignment, hashes, CAM reconstruction, CBAM bounds, determinism)
.venv/bin/python -m phase2.ai_aided.pilot_verify

# 2. Full 13,754-clip Anopheles extraction, acoustic descriptors & deterministic cohort matching (~12 min on CPU)
#    Populates git-ignored phase2/ai_aided/cache/ and verifies SHA-256 hashes against dataset_metadata.json
.venv/bin/python -m phase2.ai_aided.extract_internals --batch-size 64 --seed 42 --device cpu

# 3. P2-RQ1: Multi-stage high-D cosine k-NN (ordinary, session-excluded, balanced+session-excluded) & 2D PCA/UMAP
.venv/bin/python -m phase2.ai_aided.analyze_representations

# 4. P2-RQ2: Exact 4x6 Stage-4 contrastive CAM, signed 8x11 Stage-3 Grad-CAM, full-cohort CBAM & 7-condition gate ablation
.venv/bin/python -m phase2.ai_aided.analyze_cam_cbam

# 5. P2-RQ3: Phase I estimated-SNR internal link (within-session & frequency-controlled) & equal-area log-Mel CAM occlusion
.venv/bin/python -m phase2.ai_aided.analyze_snr_and_occlusion

# 6. Build the two standalone interactive HTML explorers from existing Phase II caches
.venv/bin/python -m phase2.ai_aided.build_interactive
```

### 5. Open or Re-Execute the Narrative Notebook
Once `phase2/ai_aided/cache/` is populated, the notebook runs in ~15 seconds from verified cached arrays:

```bash
# Interactive exploration:
.venv/bin/jupyter lab phase2/ai_aided/analysis.ipynb

# Or headless re-execution from the repository root:
.venv/bin/jupyter nbconvert --to notebook --execute --inplace phase2/ai_aided/analysis.ipynb
```

## Interactive visualizations

- [Representation explorer](interactive/representation_explorer.html): compare the same recording across all five model stages (UMAP) and inspect its high-dimensional 15-nearest-neighbor composition (`P2-RQ1`).
- [Matched recording explorer](interactive/matched_recording_explorer.html): compare all 507 same-session matched recording pairs (`A->A` vs. `A->G`), inspect their spectrograms and exact Stage-4 contrastive CAMs, and explore the measured effects of input masking (`P2-RQ2` & `P2-RQ3`).

Both visualizations are embedded directly in [`analysis.ipynb`](analysis.ipynb) (open the notebook in JupyterLab from the repository root and trust the notebook or run the display cells) and include an **Open in full window ↗** link to open each visualization in a full-size browser tab. Because both files are self-contained HTML pages with Plotly embedded locally, all interactions continue to work without an active Python kernel, and the HTML files can also be opened directly in a browser without a server, internet connection, dataset, or caches. When viewing `analysis.ipynb` on GitHub, the seven static figures and saved outputs remain displayed inline.

To regenerate both visualizations from the existing Phase II caches:

```bash
.venv/bin/python -m phase2.ai_aided.build_interactive
```

## Directory Layout

| Path | Tracked in Git | Purpose |
|---|---:|---|
| `pilot_verify.py` | Yes | Step 0 data alignment, numerical CAM/CBAM checks, and elementwise determinism test |
| `extract_internals.py` | Yes | Full 13,754-clip *Anopheles* feature/CAM/gate extraction, SNR/frequency descriptors, and 1-to-1 cohort matching |
| `analyze_representations.py` | Yes | High-dimensional blockwise cosine k-NN across 9 stages (`P2-RQ1`), full-spectrogram sensitivity check, and PCA/UMAP |
| `analyze_cam_cbam.py` | Yes | Stage-4 contrastive CAM, signed Stage-3 Grad-CAM, CBAM spatial/channel analysis, and 7-condition CBAM ablation (`P2-RQ2`) |
| `analyze_snr_and_occlusion.py` | Yes | Phase I estimated-SNR internal analysis and equal-area normalized-log-Mel CAM occlusion check (`P2-RQ3`) |
| `build_interactive.py` | Yes | Builds the two interactive HTML explorers from existing Phase II caches |
| `interactive/representation_explorer.html` | Yes | Standalone representation explorer |
| `interactive/matched_recording_explorer.html` | Yes | Standalone matched recording, CAM and masking explorer |
| `analysis.ipynb` | Yes | Executed narrative notebook answering `P2-RQ1`–`P2-RQ3` with figures and limitations |
| `findings.md` | Yes | Concise verified summary of Phase II findings, caveats, and negative/unexpected results |
| [`../../ai-interactions/phase2/ai_interactions_phase2.md`](../../ai-interactions/phase2/ai_interactions_phase2.md) | Yes | Complete chronological record of Phase II AI interactions, decisions, bugs caught, and corrections |
| `requirements.txt` | Yes | Exact tested Python 3.11 package versions |
| `summaries/*.json` | Yes | Small tracked JSON verification and experiment summaries backing every reported number |
| `figures/*.png` | Yes | Saved presentation-ready figures generated from `analysis.ipynb` |
| `cache/` | **No** (`.gitignore`) | Local binary caches (`anopheles_internals.npz`, `anopheles_cohort.csv`, etc.) guarded by SHA-256 config hashes |
