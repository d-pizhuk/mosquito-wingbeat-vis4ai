# Mosquito Wingbeat Classification

This project classifies six mosquito species from their wingbeat recordings. It is part of the Vis4AI / AI4Vis course (Team **BTS — Behind The Scenes**). We use the trained model to study its predictions and errors in Phase I and its internal representations, activation maps and CBAM attention in Phase II.

## Presentation and results

- **Final presentation slides:** [presentation/presentation.pptx](presentation/presentation.pptx)
- **Final presentation video:** [presentation/video_link.md](presentation/video_link.md)
- **Midpoint presentation video:** [presentation/video_link_midpoint.md](presentation/video_link_midpoint.md)
- **Representation explorer (interactive HTML):** [phase2/ai_aided/interactive/representation_explorer.html](phase2/ai_aided/interactive/representation_explorer.html)
- **Matched recording explorer (interactive HTML):** [phase2/ai_aided/interactive/matched_recording_explorer.html](phase2/ai_aided/interactive/matched_recording_explorer.html)

Both interactive visualizations are self-contained HTML files. Download them from the repository (or clone the repository) and open them directly in a web browser — no Python installation, local server, or dataset download is required.

## Dataset

We use the [WINGBEATS dataset](https://www.kaggle.com/datasets/potamitis/wingbeats). After removing duplicate recordings, we have **279,566 recordings** from six mosquito species.

| Split | Recordings |
|---|---:|
| Training | 195,695 (70%) |
| Validation | 27,957 (10%) |
| Test | 55,914 (20%) |

The split is made by recording, so recordings from the same mosquito or recording session may appear in different splits. Because `waveforms.npy` is ~11.6 GB, the prepared dataset is stored in a private team Modal Volume rather than Git; see [data/README.md](data/README.md) for instructions on regenerating `data/manifest.csv` and `data/waveforms.npy` locally from Kaggle without retraining (committed notebooks, figures, findings and JSON summaries can be inspected directly without downloading the audio array).

## Model

We use **ResNet-50 with CBAM attention**:

- The audio is converted into log-Mel spectrograms.
- ResNet-50 starts with ImageNet-pretrained weights.
- CBAM attention is added after ResNet stages 2 and 3.
- The output is one of the six mosquito species.

The model is trained on an NVIDIA A100 GPU using [Modal](https://modal.com/). The goal is a working classifier for visualization, not the highest possible accuracy. This is a separate implementation from the original ResNet-9 and WbNet models.

## Training and evaluation

The full training run used **10 epochs** and a batch size of **128**. The best checkpoint was selected using validation macro-F1. It was evaluated on the test set after training.

Results for `r50-cbam-full-001`:

| Test metric | Result |
|---|---:|
| Accuracy | 93.14% |
| Macro-F1 | 90.71% |
| Balanced accuracy | 90.55% |

The selected checkpoint is from epoch 9.

The main outputs are:

- `results/runs/r50-cbam-full-001/best.pt` - trained model.
- `results/predictions.csv` - test predictions, confidence scores and class probabilities.
- `results/runs/r50-cbam-full-001/evaluation/test/metrics.json` - test metrics.
- `results/runs/r50-cbam-full-001/evaluation/test/confusion_counts.csv` - confusion matrix.
- `results/runs/r50-cbam-full-001/history.csv` - training history.

## How to run

### Inspecting existing results

All saved notebook outputs, figures, findings, JSON experiment summaries, and the two standalone interactive HTML visualizations can be inspected directly without retraining the model or downloading the dataset.

### Reproducing the analyses

To rerun any analysis locally, install the relevant Python dependencies and obtain the required local audio files (see [data/README.md](data/README.md) for the exact per-analysis data requirements and local directory layout). Start JupyterLab from the repository root (`jupyter lab`) and run notebooks that use relative paths with their own notebook directory as the kernel working directory.

- **Phase I — AI-aided (`phase1/ai_aided/`):** Run from the repository root:

  ```bash
  python -m pip install -r requirements.txt -r phase1/ai_aided/requirements.txt
  python -m phase1.ai_aided.extract_features --audio-root data/raw
  python -m phase1.ai_aided.run_probes
  ```

  These scripts generate the git-ignored caches (`phase1/ai_aided/cache/`) and the test waveform array (`data/prepared/phase1_test_waveforms.npy`) required by `phase1/ai_aided/analysis.ipynb`. For `phase1/ai_aided/analysis_paul.ipynb`, the audio and spectrogram cells expect the original archive at `data/downloads/wingbeats.zip`.

- **Phase I — Human-only (`phase1/human_only/`):** The waveform-level cells in `phase1/human_only/analysis.ipynb` require `data/manifest.csv` and `data/waveforms.npy`; see [data/README.md](data/README.md).

- **Phase II — AI-aided (`phase2/ai_aided/`):** See [phase2/ai_aided/README.md](phase2/ai_aided/README.md) for the full dependency, extraction, analysis, and interactive explorer build steps.

- **Phase II — Human-only (`phase2/human_only/`):** `phase2/human_only/analysis.ipynb` uses the trained checkpoint (`results/runs/r50-cbam-full-001/best.pt`), `results/predictions.csv`, `results/f0_band_peak.csv`, original WAV files under `data/raw/Wingbeats/`, and the existing shared model, audio decoding, and Phase I feature extraction utilities. Install its dependencies with the existing Phase I analysis requirements:

  ```bash
  python -m pip install -r requirements.txt -r phase1/ai_aided/requirements.txt
  ```

### Training the model (optional)

Training is **not** required for reviewing or reproducing the Phase I or Phase II analyses, which all use the saved checkpoint (`results/runs/r50-cbam-full-001/best.pt`). If you want to retrain on Modal, use Python 3.11 and a Modal account with GPU access:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m modal setup
jupyter lab notebooks/01_train_on_modal.ipynb
```

Follow the notebook cells to prepare the dataset, benchmark the GPU, train the model, evaluate it and download the results. Remote jobs can cost money, so check the Modal settings before starting them.

The settings are in `configs/data.json` and `configs/full.json`.

## Repository structure

| Folder | Contents |
|---|---|
| `common/` | Audio processing, model, data loading and inference |
| `training/` | Training, benchmarking, checkpoints and metrics |
| `modal_jobs/` | Modal functions for preparation, training and evaluation |
| `configs/` | Dataset and full-training settings |
| `notebooks/` | Notebook for running training on Modal |
| `results/` | Trained model, predictions and evaluation results |
| `phase1/ai_aided/` | Phase I black-box analysis with GenAI (Andrei Vasiliuk & Paul Poschenreither) |
| `phase1/human_only/` | Phase I black-box analysis — designated human-only pair (Davyd Pizhuk & Daria Kuklina) |
| `phase2/ai_aided/` | Phase II internal model analysis with GenAI (Davyd Pizhuk & Daria Kuklina) |
| `phase2/human_only/` | Phase II internal model analysis — designated human-only pair (Andrei Vasiliuk & Paul Poschenreither) |
| `ai-interactions/` | Documented GenAI interaction records for Phase I and Phase II |
| `reports/` | GenAI reflection reports for Phase I and the complete two-phase project |
| `presentation/` | Final presentation slides and video links for both phases |
| `team-info.json`, `workload.json` | Team information and workload distribution |

## Phase I - black-box analysis

In Phase I, both pairs treated the model as a **black box**, using recordings and predictions to understand its behavior beyond overall accuracy. Both pairs worked with the same six-class model and **55,914 test recordings**, investigating complementary questions.

### Human-only pair (Davyd Pizhuk & Daria Kuklina)

We organized the combined analysis around four research questions covering **species confusion (P1-RQ1)**, **prediction confidence (P1-RQ2)**, **recording characteristics (P1-RQ3)** and **recording sessions (P1-RQ4)**:

- **P1-RQ1 (Species confusion):** Mistakes occur mainly within the same genus or subfamily. The largest confusion is asymmetric: *An. arabiensis* predicted as *An. gambiae* (**16.7%** of *An. arabiensis* test recordings) versus **6.3%** in the reverse direction.
- **P1-RQ2 (Prediction confidence):** Wrong predictions generally have lower confidence, but **1,113** test mistakes still occur at **>= 80%** confidence and follow the same taxonomic pattern.
- **P1-RQ3 (Recording characteristics):** For *An. arabiensis* -> *An. gambiae*, lower **estimated session-based SNR** is associated with more mistakes (**about 18-20%** in lower-SNR groups versus **about 11%** in the highest group), without proving that background noise causes the errors. Signal strength (`raw_rms`) shows a weaker relationship, edge activity shows no clear effect, and `spectral_peak_hz` was concentrated near 0 Hz.
- **P1-RQ4 (Recording sessions):** Accuracy varies across recording sessions and dates, though uneven recording schedules and small session sizes limit strong conclusions.

Canonical combined notebook: [analysis.ipynb](phase1/human_only/analysis.ipynb) | [Detailed findings](phase1/human_only/findings.md)

### AI-aided pair (Andrei Vasiliuk & Paul Poschenreither)

We explored wingbeat-frequency patterns, confidence, recording sessions and how the model responds to modified audio inputs.

- Some species show different wingbeat-frequency groups with noticeably different classification performance. In particular, the frequencies of *An. gambiae* and *An. arabiensis* overlap strongly.
- Pitch-shifting and frequency-band removal experiments suggest that the model uses both wingbeat pitch and harmonic information, rather than a single frequency alone.
- Errors are concentrated in some recording sessions, and the model can produce confident but incorrect answers. The analyses also investigated how weak or noisy signals affect predictions.
- These experiments show possible reasons for errors, but they do not establish a definite causal explanation.

Canonical notebooks: [analysis.ipynb](phase1/ai_aided/analysis.ipynb) & [analysis_paul.ipynb](phase1/ai_aided/analysis_paul.ipynb) | [Findings](phase1/ai_aided/findings.md) | [Additional findings](phase1/ai_aided/findings_paul.md)

## Phase II - opening the black box (role switch)

In Phase II, the two pairs switched tracks while keeping the same frozen checkpoint (`r50-cbam-full-001`, epoch 9) without retraining:

| Pair | Phase I | Phase II |
|---|---|---|
| Davyd Pizhuk & Daria Kuklina | Designated human-only | **AI-aided** |
| Andrei Vasiliuk & Paul Poschenreither | AI-aided | **Designated human-only** |

### AI-aided pair (Davyd Pizhuk & Daria Kuklina)

Focusing on all **13,754** *Anopheles* test recordings (grouped by local `float32` predictions from the same forward pass, which agree with the saved GPU CSV on **98.60%** of clips; `713` local vs. `643` original `A -> G` errors), we investigated **learned representations across layers (P2-RQ1)**, **class-contrastive activation maps and CBAM attention (P2-RQ2)**, and **how Phase I estimated SNR and frequency relate to internal evidence and input masking (P2-RQ3)**:

- **P2-RQ1 (Representations):** Using class-balanced, session-excluded `15`-NN, separation decreases at frozen Stage 1 and then improves across fine-tuned Stages 2–4 (`6.6%` true-*gambiae* neighbors on correct *arabiensis* vs. `56.7%` on `A -> G` errors; confirmed on the prediction-consistent subset). Even across **507** same-session pairs matched within `<= 35 Hz`, `A -> G` recordings have a **45.3 percentage point** higher *gambiae* neighbor share at Stage 4.
- **P2-RQ2 (CAM, Grad-CAM and CBAM):** Exact `4×6` Stage-4 contrastive CAM places **~69–78%** of unsigned activity in the two feature-map rows nominally associated with higher frequencies (`1.2–3.9 kHz`, approximate regions with overlapping receptive fields), with matched `A -> G` errors showing **6.2 pp** less activity in the highest row; approximate `8×11` signed Stage-3 Grad-CAM did not yield a clearer explanation. In our trained model, CBAM spatial gate values are mostly close to `1` (`>= 0.999` on ~89–94% of cells), and temporary gate ablation on 2,000 clips shows disabling both spatial gates changes only **0.20%** of predictions whereas disabling both channel gates changes **82.60%** (accuracy **88.85% -> 16.35%**).
- **P2-RQ3 (Estimated SNR and CAM occlusion):** High-SNR *arabiensis* clips (`Q4`) have lower median fundamental frequency (`515 Hz`) than low-SNR clips (`Q1`, `735 Hz`); restricting `band_peak_hz` to `650–850 Hz` narrows the `A -> G` error-rate difference from `7.4 pp` to `1.7 pp`, suggesting frequency differences may account for part of the estimated-SNR relationship while smaller within-session (`+3.3 pp`) and `|CAM|` differences remain. As an input-sensitivity check, equal-area (`32×27`) spectrogram masking shifts the `z_G - z_A` margin in opposite directions on average when masking the maximum (`-0.45`) vs. minimum (`+0.44`) CAM cell on matched `A -> G` clips (vs. `+0.03` for random masks).

Canonical notebook: [analysis.ipynb](phase2/ai_aided/analysis.ipynb) | [Detailed findings](phase2/ai_aided/findings.md) | [Figures](phase2/ai_aided/figures/) | [Numerical summaries](phase2/ai_aided/summaries/) | [Reproduction guide](phase2/ai_aided/README.md)

### Human-only pair (Andrei Vasiliuk & Paul Poschenreither)

The independent Phase II human-only analysis examines CBAM spatial attention, wingbeat harmonics and frequency removal, and layerwise activation profiles across ResNet stages:

- **Spatial attention maps (Stages 2 and 3):** Compares mean Stage-2 and Stage-3 spatial attention maps using 200 recordings per group for correct *An. gambiae*, correct *An. arabiensis*, and *An. arabiensis* incorrectly classified as *An. gambiae*. The averaged attention maps show values close to 1 across most regions.
- **Fundamental frequencies, harmonics, and frequency removal:** Compares band-peak and comb-based fundamental frequency estimates across all six species, visualizes harmonic bands, and tests notch removal of the fundamental frequency, harmonics, and control bands.
- **Layer activations (`700–900 Hz`):** Compares stagewise activation maps and frequency activation profiles across Stages 1–4 using 200 recordings per group with estimated fundamental frequencies between 700 and 900 Hz. When comparing each clip's frequency activation profile against the average class profiles, the proportion of incorrectly classified *An. arabiensis* recordings closer to the *An. gambiae* average increases from **36%** at Stage 1 to **61%** at Stage 4 (compared with **33%** at Stage 4 for correctly classified *An. arabiensis* recordings).

These results complement the AI-aided pair's findings on spatial attention and learned representations.

Canonical notebook: [analysis.ipynb](phase2/human_only/analysis.ipynb)

## Submission and documentation files

- **Final presentation:** [Slides](presentation/presentation.pptx) | [Final video link](presentation/video_link.md)
- **Midpoint presentation:** [Progress video link](presentation/video_link_midpoint.md)
- **AI interaction records:** [Overview](ai-interactions/README.md) | [Phase I interactions](ai-interactions/phase1/ai_interactions_phase1.md) | [Phase II interactions](ai-interactions/phase2/ai_interactions_phase2.md)
- **GenAI reflection:** [Two-phase reflection (pending Pair A Phase II input)](reports/genai_reflection.md) | [Original Phase I reflection](reports/genai_reflection_phase1.md)
- **Team & workload metadata:** [team-info.json](team-info.json) | [workload.json](workload.json)

## References

- [WINGBEATS dataset](https://www.kaggle.com/datasets/potamitis/wingbeats)
- [TorchVision ResNet-50](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html)
- [CBAM paper](https://arxiv.org/abs/1807.06521)