# AI Interaction Records — Team BTS (Behind The Scenes)

This directory contains the documented Generative AI interactions across Phase I and Phase II of the project, organized to address the midpoint feedback requirement for a root-level `ai-interactions/` folder.

> **Note on Moodle specification:** If Moodle defines a different exact filename or JSON/Markdown schema for `ai-interactions/`, that official specification takes precedence and these records should be renamed or formatted accordingly before final upload.

## Pair Roles Across Phases

| Pair | Students | Phase I Role | Phase II Role |
|---|---|---|---|
| Pair A | Andrei Vasiliuk, Paul Poschenreither | **AI-aided** | **Designated human-only** |
| Pair B | Davyd Pizhuk, Daria Kuklina | **Designated human-only** | **AI-aided** |

## Directory Contents

| File | Scope & Authors | Description |
|---|---|---|
| [`phase1/ai_interactions_phase1.md`](phase1/ai_interactions_phase1.md) | **Phase I shared setup** + **Phase I AI-aided pair** (Andrei Vasiliuk & Paul Poschenreither) | Original Phase I interaction log preserved without content changes (moved from `reports/ai_interactions_phase1.md`). Covers shared model/Modal setup and Claude-assisted black-box analyses, parallel exploration, statistical tests, and audio perturbations. |
| [`phase2/ai_interactions_phase2.md`](phase2/ai_interactions_phase2.md) | **Phase II AI-aided pair** (Davyd Pizhuk & Daria Kuklina) + **final submission preparation** | Complete Phase II interaction record covering planning, repository/pilot verification, layerwise representations & k-NN (`P2-RQ1`), Stage-4 contrastive CAM, Stage-3 Grad-CAM & CBAM gate ablation (`P2-RQ2`), estimated-SNR checks & CAM input occlusion (`P2-RQ3`), ChatGPT simplification of notebook explanations, interactive HTML explorer development, final submission organization and presentation/repository review, and AI strengths vs. failures. |

## Project Stages and Transparent AI Disclosure

To keep the division of work clear across the whole project:

1. **Phase I shared model & dataset preparation (`common/`, `training/`, `modal_jobs/`, `notebooks/01_train_on_modal.ipynb`):** Shared baseline ResNet-50 + CBAM pipeline prepared with AI assistance, documented in the first section of [`phase1/ai_interactions_phase1.md`](phase1/ai_interactions_phase1.md).
2. **Phase I AI-aided black-box analysis (`phase1/ai_aided/`):** Conducted by Andrei Vasiliuk and Paul Poschenreither with Claude assistance, documented in [`phase1/ai_interactions_phase1.md`](phase1/ai_interactions_phase1.md).
3. **Phase I designated human-only analysis (`phase1/human_only/`):** Performed by Davyd Pizhuk and Daria Kuklina (`P1-RQ1`–`P1-RQ4`). For transparency:
   - In prior Phase I conversations, AI assistance occurred beyond light code completion/documentation (assisting with analysis code including session-based SNR estimation, result interpretation, combining the two individual notebooks, and drafting `findings.md`).
   - During final submission preparation and cleanup, AI was limited to editorial/reproducibility fixes on `phase1/human_only/analysis.ipynb` (moving `P1-RQ1`–`P1-RQ4` headings to the start, refining two overbroad Markdown descriptions on session-count normality and recording hours, and fixing one undefined variable `str(path)` -> `str(name)` in the spectrogram cell without changing any plots, saved outputs, or numerical results).
   - *Note:* Recording this disclosure provides an accurate factual record; disclosure alone does not establish compliance with the course human-only rules, and final approval of `phase1/human_only/` belongs to its original authors.
4. **Phase II AI-aided internal analysis (`phase2/ai_aided/`):** Conducted by Davyd Pizhuk and Daria Kuklina (`P2-RQ1`–`P2-RQ3`, including the two standalone interactive HTML explorers documented in Interaction 6) using ChatGPT and the Antigravity IDE agent, documented in [`phase2/ai_interactions_phase2.md`](phase2/ai_interactions_phase2.md).
5. **Phase II designated human-only analysis (`phase2/human_only/analysis.ipynb`):** Completed by Andrei Vasiliuk and Paul Poschenreither; no AI code, text, or direction was generated for their Phase II notebook during the AI-aided pair's sessions. For factual transparency, `phase2/human_only/analysis.ipynb` imports `measure()` from `phase1/ai_aided/extract_features.py`, a harmonic-comb fundamental frequency utility originally developed during Phase I AI-aided work. Noting this reuse does not by itself establish compliance or noncompliance with course rules; the original authors should confirm the circumstances if needed.
6. **Final submission preparation and presentation review:** Documented in Interactions 4, 5, and 7 of [`phase2/ai_interactions_phase2.md`](phase2/ai_interactions_phase2.md) (shared presentation structure/transcripts, repository documentation updates, and static checks, separate from the independent analysis).

## Clarification Note on `phase1/ai_interactions_phase1.md` (Preserved Unedited)

To avoid altering the other pair's historical record without their approval, [`phase1/ai_interactions_phase1.md`](phase1/ai_interactions_phase1.md) is preserved byte-for-byte as submitted at the midpoint. One closing sentence on line 142 deserves a small factual clarification:

> *"The AI did not access model weights, attention maps, or training logs — all analysis was black-box (predictions.csv only)."*

While the Phase I investigation remained **black-box** in methodology (internal hidden-layer activations, weight matrices, and CBAM attention maps were not inspected), the Phase I AI-aided code used several repository inputs in addition to `results/predictions.csv`:
- `phase1/ai_aided/analysis_paul.ipynb` also reads `results/f0_band_peak.csv`, `results/runs/r50-cbam-full-001/dataset_metadata.json`, and `results/runs/r50-cbam-full-001/history.csv`.
- `phase1/ai_aided/extract_features.py` and `phase1/ai_aided/run_probes.py` (used by `phase1/ai_aided/analysis.ipynb`) decode test waveforms (`data/prepared/phase1_test_waveforms.npy`) and run modified audio clips through the frozen checkpoint (`results/runs/r50-cbam-full-001/best.pt`) to measure black-box changes in output predictions and confidence.

Andrei Vasiliuk and Paul Poschenreither should confirm whether they want line 142 of [`phase1/ai_interactions_phase1.md`](phase1/ai_interactions_phase1.md) updated directly before final submission.
