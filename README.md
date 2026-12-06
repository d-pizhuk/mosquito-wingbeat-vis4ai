# Mosquito Wingbeat Classification

This project classifies six mosquito species from their wingbeat recordings. It is part of the Vis4AI / AI4Vis course (Team **BTS — Behind The Scenes**). We use the trained model to study its predictions and errors in Phase I and its internal representations, activation maps and CBAM attention in Phase II.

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

Use Python 3.11 and a Modal account with GPU access.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m modal setup
jupyter lab notebooks/01_train_on_modal.ipynb
```

Follow the notebook cells to prepare the dataset, benchmark the GPU, train the model, evaluate it and download the results. Remote jobs can cost money, so check the Modal settings before starting them.

The settings are in `configs/data.json` and `configs/full.json`. The complete training run is already saved, so you do **not** need to train again to start Phase I analysis.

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
| `phase2/human_only/` | Reserved for Phase II independent human-only analysis (Andrei Vasiliuk & Paul Poschenreither) |
| `ai-interactions/` | Documented GenAI interaction records for Phase I and Phase II |
| `reports/` | GenAI reflection reports (Phase I and combined two-phase draft) |
| `presentation/` | Midpoint progress video link |
| `team-info.json`, `workload.json` | Team metadata and provisional workload distribution |

## Phase I - black-box analysis

In Phase I, both pairs treated the model as a **black box**, using recordings and predictions to understand its behavior beyond overall accuracy. Both pairs worked with the same six-class model and **55,914 test recordings**, investigating complementary questions.

### Human-only pair (Davyd Pizhuk & Daria Kuklina)

We organized the combined analysis around four research questions covering **species confusion (P1-RQ1)**, **prediction confidence (P1-RQ2)**, **recording characteristics (P1-RQ3)** and **recording sessions (P1-RQ4)**:

- **P1-RQ1 (Species confusion):** Mistakes occur mainly within the same genus or subfamily. The largest confusion is asymmetric: *An. arabiensis* predicted as *An. gambiae* (**16.7%** of *An. arabiensis* test recordings) versus **6.3%** in the reverse direction.
- **P1-RQ2 (Prediction confidence):** Wrong predictions generally have lower confidence, but **1,113** test mistakes still occur at **>= 80%** confidence and follow the same taxonomic pattern.
- **P1-RQ3 (Recording characteristics):** For *An. arabiensis* -> *An. gambiae*, lower **estimated session-based SNR** is associated with more mistakes (**about 18-20%** in lower-SNR groups versus **about 11%** in the highest group), without proving that background noise causes the errors. Signal strength (`raw_rms`) shows a weaker relationship, edge activity shows no clear effect, and `spectral_peak_hz` was concentrated near 0 Hz.
- **P1-RQ4 (Recording sessions):** Accuracy varies across recording sessions and dates, though uneven recording schedules and small session sizes limit strong conclusions.

Canonical combined notebook: [analysis.ipynb](phase1/human_only/analysis.ipynb) | [Detailed findings](phase1/human_only/findings.md) *(Note: if `phase1/human_only/analysis_David.ipynb` is present locally, it is an earlier individual notebook whose contents were merged into the canonical `analysis.ipynb`.)*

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

*Pending independent completion in `phase2/human_only/`.*

## Submission and documentation files

- **AI interaction records:** [Overview](ai-interactions/README.md) | [Phase I interactions](ai-interactions/phase1/ai_interactions_phase1.md) | [Phase II interactions](ai-interactions/phase2/ai_interactions_phase2.md)
- **GenAI reflection:** [Two-phase reflection (draft)](reports/genai_reflection.md) | [Original Phase I reflection](reports/genai_reflection_phase1.md)
- **Team & workload metadata:** [team-info.json](team-info.json) | [workload.json](workload.json)
- **Midpoint presentation:** [Progress video link](presentation/video_link.md)

## References

- [WINGBEATS dataset](https://www.kaggle.com/datasets/potamitis/wingbeats)
- [TorchVision ResNet-50](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html)
- [CBAM paper](https://arxiv.org/abs/1807.06521)