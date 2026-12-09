# Phase II AI Interaction Documentation (AI-Aided Pair)

**Team:** BTS (Behind The Scenes)  
**Phase II AI-Aided Pair:** Davyd Pizhuk, Daria Kuklina *(former Phase I designated human-only pair after the role switch)*  
**Tools Used:** ChatGPT (initial context synthesis, research-question framing, methodological review, and simplifying the Phase II notebook Markdown explanations) and Antigravity IDE Agent (`Gemini 4 Carbon` / `Claude Sonnet`, repository audit, Python pipeline implementation, figure generation, and submission organization/cleanup).

> **Quoting Policy:** Exact user prompts preserved in the IDE session transcript are quoted directly. Multi-page specifications or external conversations where verbatim transcripts are outside this repository are explicitly labeled `[Prompt Summary]` or `[Historical Summary]` — never reconstructed as fake verbatim quotes.

---

## 1. Chronological Record of Important Interactions

### Interaction 0 — Initial Planning, Midpoint Feedback Review & Research Framing
- **Date:** 2026-12-05 (prior to IDE agent session)
- **AI Tool:** ChatGPT
- **Prompt Record (`[Historical Summary — planning conversation prior to IDE session]`):**
  We provided the current repository context, our Phase I results from both pairs, model/training configurations (`WingbeatResNet50` with CBAM after Stages 2 and 3, checkpoint `r50-cbam-full-001`), and the instructors' midpoint feedback to review assignment requirements, formulate clear Phase II research questions, and prepare a handoff specification (`BTS_final_submission_agent_prompt.md`).
- **What AI Proposed:**
  - Reviewed the midpoint feedback (formulate research questions before selecting charts, prioritize analytical depth over chart count, distinguish AI-aided vs. human-only contributions, and include `ai-interactions/`, `workload.json`, `team-info.json`, and the AI reflection).
  - Proposed focusing Phase II on the main Phase I failure mode (*An. arabiensis* vs. *An. gambiae*, 1,262 errors or 32.9% of all test mistakes) using three connected research questions (`P2-RQ1` learned representations across layers, `P2-RQ2` internal class evidence and CBAM attention, `P2-RQ3` connection to Phase I recording characteristics and input perturbations).
  - Suggested complementary techniques: layerwise pooled representations with UMAP and k-NN, exact Stage-4 linear contrastive CAM, Stage-3 Grad-CAM, CBAM spatial/channel gate inspection, and targeted spectrogram masking.
- **Human Decisions & Corrections:**
  - **Accepted:** Keeping the frozen `r50-cbam-full-001` checkpoint without retraining, focusing on *An. arabiensis* vs. *An. gambiae*, and combining representation, CAM, CBAM, and perturbation checks.
  - **Corrected / Restricted:** Enforced strict academic-integrity boundaries (no generation of the other pair's Phase II human-only analysis, no silent alteration of Phase I outputs, and transparent disclosure of prior Phase I AI assistance). Also required checking hypotheses empirically on a small pilot before running full extraction.

---

### Interaction 1 — Repository Audit, Implementation Plan & Pilot Verification
- **Timestamp:** 2026-12-05, 12:27–12:40 CET
- **AI Tool:** Antigravity IDE Agent (`Gemini 4 Carbon`)
- **Exact User Prompt:**
  > `@[/Users/dpizhuk/Downloads/BTS_final_submission_agent_prompt.md]`  
  > Read BTS_final_submission_agent_prompt.md completely and inspect the current repository thoroughly.  
  >  
  > First, verify the existing implementation, available data, checkpoint, dependencies, assignment requirements and missing submission files.  
  >  
  > Then propose a concrete implementation plan for our Phase II AI-aided analysis, based on the research questions and suggested techniques in the document.  
  >  
  > Prioritize depth of analysis over the number of visualizations. Reuse the existing trained model and implementation. Do not retrain the model or unnecessarily change the existing Phase I work.  
  >  
  > Start with a small experiment to verify that we can correctly extract internal representations, class activation maps and CBAM attention from our trained model.  
  >  
  > Keep all meaningful AI interactions and implementation decisions documented for the final submission. Distinguish existing findings, proposed hypotheses and newly verified experimental results.
- **What AI Proposed & Implemented:**
  1. Inspected the repository at commit `f54c1bf`, verified `best.pt` and `data/manifest.csv` SHA-256 hashes, checked `data/waveforms.npy` shape `(559132, 5200)` `float32`, confirmed `results/predictions.csv` matches `results/runs/r50-cbam-full-001/evaluation/test/predictions.csv`, and verified the 1-to-1 join with `results/f0_band_peak.csv`.
  2. Installed missing analysis packages (`torch 2.15.0`, `torchvision 0.29.2`, `librosa 0.11.0`, `scipy 1.17.1`, `soundfile 0.14.0`, `scikit-learn 1.9.1`, `umap-learn 0.6.0`) in `.venv` (requiring user approval to access PyPI outside the local sandbox).
  3. Implemented `phase2/ai_aided/pilot_verify.py` on 256 stratified test recordings and 128 *Anopheles* recordings to test forward hooks, exact Stage-4 CAM reconstruction, and CBAM gate extraction locally on the Mac CPU.
  4. Drafted a concrete Phase II plan covering cohort matching, layerwise representations, Stage-4 contrastive CAM + Stage-3 Grad-CAM, CBAM analysis, and SNR/occlusion checks.
- **Problems Discovered & How They Were Corrected:**
  1. **Invalid AI assumption on sigmoid gate bounds (`AssertionError`):** The AI initially wrote `assert 0.0 < gate < 1.0` for CBAM gates. This failed immediately because `stage2_spatial` reaches `1.0` in `float32`. Changing the check to `[0.0, 1.0]` and logging quantiles uncovered a key empirical finding: **CBAM spatial gates are nearly saturated (`94.1% >= 0.999` at Stage 2, `88.7% >= 0.999` at Stage 3 on the pilot)**, whereas **channel gates vary widely and suppress many channels (`<= 0.001`)**.
  2. **Original GPU (`bf16`) vs. local Mac CPU (`fp32`) near-tie differences:** Pilot inference showed ~99% top-1 agreement with `results/predictions.csv`, with small logit shifts flipping a few close *Anopheles* decisions.
  3. **Empty-slice numpy warning:** Fixed an unguarded group mean on a small 16-clip slice when an outcome subgroup had zero clips.
- **Effect on the Investigation:**
  Prevented us from building Phase II around informative CBAM spatial heatmaps (which would have failed or produced misleading rescaled noise) and shifted `P2-RQ2` toward comparing spatial vs. channel gating directly.

---

### Interaction 2 — Plan Review, Methodological Refinements & Full Pipeline Execution
- **Timestamp:** 2026-12-05, 12:49–14:10 CET
- **AI Tools:** ChatGPT (used by us to critique Interaction 1's plan and pilot) + Antigravity IDE Agent (`Gemini 4 Carbon` / `Claude Sonnet`, implementation and execution)
- **User Prompt (`[Prompt Summary — detailed 8-part specification preserved in IDE transcript]`):**
  Approved the overall Phase II direction and local CPU execution, with explicit methodological corrections:
  - **Step 0 verification:** Explicitly verify all 55,914 test rows after joins, sample-ID uniqueness, valid `row_idx`, class index agreement, session-ID extraction across all rows, frequency validity flags, and elementwise determinism across logits, pooled embeddings, CAMs, and gates.
  - **Prediction consistency:** Keep `results/predictions.csv` unchanged for Phase I, group Phase II internal representations by **local CPU `float32` 6-class predictions** (so activations, CAMs, and predicted labels come from the exact same forward pass), retain changed predictions in the main cohort, and repeat key checks on the `pred_agree == True` subset.
  - **Representations (`P2-RQ1`):** Do not rely only on 2D UMAP. Compute high-dimensional cosine `k`-NN (`k=15`, with `k=5, 30` checks) across layers, controlling for class imbalance (`50/50` balanced reference draws) and excluding same-session neighbors, plus deterministic 1-to-1 within-session frequency-matched pairs (`|Δband_peak_hz| <= 35 Hz`).
  - **CAM & Grad-CAM (`P2-RQ2`):** Separate raw signed CAMs from L1-normalized spatial shares, account for the Slaney Mel scale and overlapping receptive fields, and test signed `8×11` Stage-3 Grad-CAM.
  - **CBAM (`P2-RQ2`):** Reject multiplying Stage-2/3 channel weights directly with Stage-4 (`2048-D`) linear classifier weights (architecturally invalid across intermediate conv layers); instead compare pre-CBAM, channel-gated, and post-CBAM vectors and run a **7-condition temporary inference-time gate ablation** (setting spatial or channel gates to `1` and recomputing spatial attention when channel gates change).
  - **SNR & Occlusion (`P2-RQ3`):** Test Phase I `session_snr_db` against internal neighbors and CAM magnitude with within-session and narrow-frequency (`650–850 Hz`) controls, and run equal-area (`32×27`) normalized log-Mel occlusion (`-80 dB` floor + clip-median check) comparing maximum-CAM, minimum-CAM, lowest-`|CAM|`, and 5 random masks.
- **What Was Implemented & Verified (`phase2/ai_aided/`):**
  - **`pilot_verify.py` (improved):** Confirmed all 55,914 rows align cleanly. Caught a subtle cross-batch (`16` vs `32`) `float32` SIMD/BLAS summation difference (`2.10e-5`) in `torch.einsum` over 2,048 channels; separated verification into exact same-batch repeatability (`32 vs 32`, `max_abs_diff == 0.0` across all 14 tensors) and cross-batch invariance (`<= 2.10e-5`).
  - **`extract_internals.py` (all 13,754 *Anopheles* test clips, ~12 min on Mac CPU with batch progress reporting):**
    - Verified per-row `waveform_sha256` (`0` mismatches) and confirmed `waveforms.npy` preserves physical relative amplitude (`r = 0.999987` with `raw_rms`).
    - Confirmed original GPU vs. local CPU predictions agree on **13,562 / 13,754 clips (98.60%)**; the 192 changed clips were close decisions (median original top-1 minus top-2 probability gap `0.056` vs `0.902`).
    - Compared frequency descriptors (`raw_spectral_peak_hz` `< 50 Hz` on >95% of clips; `band_peak_hz` jumps to `~2× comb_f0_hz` on 14.0% of *arabiensis* and 12.1% of *gambiae*).
    - Built **507 within-session frequency-matched `A->G` / `A->A` pairs** (`<= 35 Hz`, median diff `7.7 Hz`, locked before inspecting CAMs) and **711 cross-session frequency + SNR matched pairs**.
    - Verified exact Stage-4 contrastive CAM reconstruction across all 13,754 clips (`max_abs_err = 5.96e-6`).
  - **`analyze_representations.py` (`P2-RQ1`):**
    - Showed separation dips slightly at frozen `stage1` (`40.8%` vs `57.3%` *gambiae* neighbors) before sharpening strongly across fine-tuned Stages 2–4 (`6.6%` on `A->A` vs `88.6%` on `G->G` at Stage 4).
    - Confirmed `A->G` errors reach **56.7%** true-*gambiae* neighbors at Stage 4 (`59.8%` on `pred_agree == True`), and diverge by **+45.3 percentage points** (`55.3%` vs `10.1%`) even against same-session, similar-frequency `A->A` twins.
    - Verified why both class balancing and session exclusion were needed (unbalanced k-NN inflated `A->G` *gambiae* share to `74.3%`).
  - **`analyze_cam_cbam.py` (`P2-RQ2`):**
    - Found upper-frequency CAM rows (`1.21–3.93 kHz` nominal, Rows 2–3) hold **~69–78%** of unsigned contrastive activity vs. **14–17%** in fundamental Row 1 (`0.60–1.18 kHz` nominal), and also computed Stage-4 CAM outcome-group summaries on the `pred_agree == True` subset. Matched `A->G` clips had **6.2 pp less** activity in highest-frequency Row 3 (`22.3%` vs `28.5%`).
    - Found signed Stage-3 Grad-CAM (`8×11`) had weak magnitudes (`±0.09`) and inconsistent signs (bottom row positive even on correct `A->A`), so it was kept as a negative/non-confirming comparison rather than forced into a positive claim.
    - Confirmed across all 13,754 clips that spatial gates are mostly `>= 0.999` (dipping mainly in Stage-2 column 0 near the padded start), whereas `125/512` Stage-2 and `58/1,024` Stage-3 channels are consistently suppressed (`<= 0.01`). In the 7-condition gate ablation (`n = 2,000`), disabling both spatial gates changed **0.20%** of predictions (`88.95%` accuracy), whereas disabling both channel gates changed **82.60%** of predictions and reduced accuracy from **88.85% to 16.35%**.
  - **`analyze_snr_and_occlusion.py` (`P2-RQ3`):**
    - Confirmed lower `session_snr_db` aligns with higher `A->G` error (`20.6%` in `Q1` vs `13.3%` in `Q4`), more *gambiae* neighbors (`19.5%` vs `12.6%`), and weaker `|CAM|` (`3.25` vs `4.03`), **but discovered a large pitch difference across SNR groups**: `Q4` clips have much lower median `comb_f0_hz` (`515.1 Hz`) than `Q1` (`735.4 Hz`). Inside `650–850 Hz` (`n = 1,781`), the error gap narrows to **1.74 pp** (overlapping CIs), while within-session comparisons (`+3.29 pp` error) and weaker `|CAM|` (`2.75` vs `3.23`) still remain.
    - Caught a mask-geometry bug before running occlusion: naive stride-32 slicing of 163 STFT frames would have truncated column 5 to 3 frames; fixed to six equal `32×27` (`864`-pixel, `4.14%` area) blocks. Masking the maximum-CAM cell on matched `A->G` shifted `z_G - z_A` toward *arabiensis* by **`-0.449` on average**, masking the minimum-CAM cell shifted it toward *gambiae* by **`+0.443` on average**, and 5 random equal-area masks averaged **`+0.026`**.

---

### Interaction 3 — Visual Inspection Corrections & ChatGPT Simplification of Notebook Prose
- **Timestamp:** 2026-12-05, 14:10–14:47 CET
- **AI Tools:** Antigravity IDE Agent (`Claude Sonnet`, visual PNG review & layout fixes) + ChatGPT (rewriting the Phase II notebook Markdown explanations in simpler student-like wording)
- **Prompts:**
  - Exact IDE prompts: `proceed`, followed by `good, but i want a simpler wording, still academic student like, but simpler, in analysis.ipynb`
  - External ChatGPT conversation (`[Historical Summary]`): We provided the seven rendered Phase II figures, findings, and `phase2/ai_aided/analysis.ipynb` to ChatGPT, discussed the methods and why Phase II requires another forward pass using local predictions, and asked ChatGPT to rewrite the notebook's Markdown cells using simpler, clearer student-level wording while keeping all code cells, figures, and outputs unchanged.
- **Problems Discovered & Corrections Made:**
  1. **AI Figure 1 overclaim caught after inspecting rendered PNGs:** The IDE agent initially drafted markdown from summary numbers before inspecting `01_representation_projections.png`, claiming Stage-4 `A->G` points "sit inside the *An. gambiae* region." Inspecting the actual plot showed `A->G` crosses sit in a mixed region shared with `G->A` triangles rather than deep inside `G->G`. Corrected the interpretation to match the visual plot and rely on 15-NN for exact neighborhood shares.
  2. **Overstrong causal/mechanistic wording softened:** Removed an unsupported "roughly two-thirds of the SNR effect is explained by pitch" claim (since `650–850 Hz` is a subset, not a formal variance decomposition) and relabeled untested explanations (frozen `layer1` causing the Stage-1 dip, gradient averaging causing flat Stage-3 Grad-CAM, pass timing lowering flattened-Mel k-NN) explicitly as hypotheses. Also fixed minor title/legend overlaps in Figures 3–6.
  3. **ChatGPT rewrite of `phase2/ai_aided/analysis.ipynb` Markdown cells:** ChatGPT reviewed the seven figures and findings, explained why Phase II runs another forward pass through the frozen checkpoint (since `results/predictions.csv` does not contain hidden-layer activations, CBAM gates, or gradients) and why local `float32` predictions are used to group local internals, and returned an updated `analysis.ipynb` with simpler Markdown explanations. The returned notebook preserved all 9 code cells, all 7 figures, saved outputs, and numerical results, and we incorporated that file into the repository.

---

### Interaction 4 — Addressing Midpoint Feedback & Final Submission Organization
- **Timestamp:** 2026-12-05, 17:28–17:45 CET
- **AI Tool:** Antigravity IDE Agent (`Gemini 4 Carbon`)
- **User Prompt (`[Prompt Summary — full prompt preserved in IDE transcript]`):**
  Requested final submission preparation without rerunning experiments or modifying `phase1/ai_aided/` or `phase2/ai_aided/` results:
  1. Improve `phase1/human_only/analysis.ipynb` minimally so clear research questions (`P1-RQ1`–`P1-RQ4`) covering both Daria's and Davyd's work appear at the beginning of the notebook, preserving code cells, visualizations, and saved outputs.
  2. Organize `ai-interactions/` (`README.md`, preserved `phase1/ai_interactions_phase1.md`, and complete `phase2/ai_interactions_phase2.md`).
  3. Prepare `team-info.json` and `workload.json` using the Moodle templates without inventing unconfirmed emails, GitHub usernames, or workload agreements.
  4. Prepare the two-phase GenAI reflection structure (preserving Phase I content, adding our completed Phase II AI-aided perspective, and marking Andrei & Paul's Phase II human-only reflection sections as pending).
  5. Update root `README.md` concisely and verify repository cleanliness.
- **Actions & Verification:**
  - Reorganized Markdown headings/transitions in `phase1/human_only/analysis.ipynb` (moving research questions to the top and removing the redundant midpoint bullet list) and aligned `phase1/human_only/findings.md` headings while keeping all 27 code cells and saved outputs identical.
  - Moved `reports/ai_interactions_phase1.md` -> `ai-interactions/phase1/ai_interactions_phase1.md` untouched, consolidated Phase II interaction records into this file, created provisional `team-info.json` and `workload.json` (subsequently updated by the user with verified GitHub usernames and Davyd's email), prepared `reports/genai_reflection.md`, and updated `README.md`.

---

### Interaction 5 — Final Technical and Documentation Corrections
- **Timestamp:** 2026-12-05, 21:31–21:58 CET
- **AI Tool:** Antigravity IDE Agent (`Gemini 4 Carbon`)
- **Prompt Record (`[Prompt Summary]`):**
  Following final repository reviews, we requested targeted technical and documentation corrections without rerunning experiments or modifying `phase1/ai_aided/`.
- **Changes Made:**
  - Fixed an undefined variable reference (`str(path)` -> `str(name)`) in the spectrogram cell of `phase1/human_only/analysis.ipynb` while preserving all saved outputs, and refined minor overbroad scientific wording in Phase I (session-size distribution and recording hours vs. mosquito activity) and Phase II (scoping CBAM conclusions to our trained model, specifying which analyses were repeated on the `pred_agree == True` subset, and keeping CAM/occlusion phrasing precise).
  - Improved dataset and checkpoint reproduction instructions in `data/README.md` and `phase2/ai_aided/README.md`, corrected the attribution of ChatGPT's Phase II notebook simplification, and removed redundant editorial commentary.

---

### Interaction 6 — Building Standalone Interactive Explorers (Figures 1+2 and 3+4+7)
- **Timestamp:** 2026-12-07, 08:33–09:53 CET
- **AI Tool:** Antigravity IDE Agent (`Gemini 4 Neon`)
- **Prompt Record (`[Prompt Summary — full prompt "# Phase II — Interactive Visualizations for Model Understanding" in IDE session]`):**
  Requested extending the completed Phase II AI-aided analysis with two standalone offline Plotly/JavaScript HTML explorers built by `phase2/ai_aided/build_interactive.py` — (1) a **Learned Representation Explorer** linking Figures 1 and 2 (`P2-RQ1`), and (2) a **Matched Recording and CAM Explorer** linking Figures 3, 4, and 7 (`P2-RQ2` & `P2-RQ3`) — strictly reusing existing caches and summaries without retraining, rerunning experiments, or modifying static figures or numerical results.
- **Why These Two Visualizations Were Selected:**
  - Static Figures 1 and 2 show aggregate separation across layers, but do not allow selecting one recording to see where it appears across all five UMAP stages while comparing its high-dimensional 15-NN trajectory against its full outcome-group average.
  - Static Figures 3, 4, and 7 show only four exemplars and cohort averages; linking all 507 same-session frequency-matched `A->A` / `A->G` pairs lets a viewer inspect individual spectrograms, native `4×6` contrastive CAMs, row activity shares, and measured equal-area masking effects side by side against the 507-pair averages.
- **Data Reuse & Key Implementation Decisions:**
  - Reused verified caches via `load_verified_cache()`, `projections_subset1000.csv`, `anopheles_knn_metrics.npz`, `cam_occlusion_results.csv`, `cam_gradcam_exemplars.npz`, and `summaries/*.json`, enforcing strict `sample_id` uniqueness and cross-source alignment before exporting.
  - Computed `128 × 163` log-Mel spectrograms for the 1,014 matched recordings using only the existing `LogMelFrontend` on `data/waveforms.npy` (no backbone or gradient execution) and encoded 8-bit quantized spectrograms with horizontal-delta + `zlib` compression so `matched_recording_explorer.html` stays self-contained at ~18.95 MB (with `plotly==7.2.0` JS embedded locally, zero CDN/server dependency).
  - Enforced methodological safeguards: independent per-stage UMAPs with fixed bounds (no cross-stage point animation or UMAP-distance k-NN), one fixed symmetric CAM scale (`±15.42`, 98th percentile of matched `|CAM|`) with unclipped hover values, exact `32×27` (`864`-pixel) mask geometry, no invented locations for the 5-mask random control, and no invented masked 6-class probabilities or confidence scores.
- **Problems Discovered, Corrected & Verified:**
  - Relaxed the batched vs. cached exemplar spectrogram cross-check tolerance from `1e-4` dB to `5e-4` dB after observing a `1.07e-4` dB float32 STFT rounding difference on `mel_typical_correct_AA` / `mel_high_conf_error_AG`; verified `max |CAM diff vs. occlusion CSV| = 1.24e-6` and `max |margin diff| = 0.0` across all 1,014 matched recordings.
  - Live browser testing (1440×900 viewport, 0 console errors, 0 external network requests) caught four visual layout issues — clipped CAM row labels, `#aggOccPlot` bar/error-bar text collision, 2-line pair dropdown wrapping, truncated 24-char sample ID input, and `"50% balanced mix"` curve overlap in `#knnPlot` — all of which were fixed and visually confirmed in reloaded screenshots.
  - Linked both standalone HTML explorers concisely from `phase2/ai_aided/analysis.ipynb` (two short Markdown cells, all 9 code cells and saved outputs unchanged) and `phase2/ai_aided/README.md`, and pinned `plotly==7.2.0` in `phase2/ai_aided/requirements.txt`. In a follow-up pass, we simplified both HTML templates to a plain white notebook-consistent style with native HTML controls and embedded both visualizations directly in `phase2/ai_aided/analysis.ipynb` via `IFrame` with `/view/` full-window links (verified live in JupyterLab without an active kernel, keeping all nine original analysis code cells and seven static figures unchanged).

---

### Interaction 7 — Final presentation and repository review
- **Date:** 9 December 2026
- **AI Tool:** ChatGPT and the Antigravity IDE Agent used for final repository preparation
- **Tasks (`[Prompt Summary]`):**
  - Prepared and refined the final presentation structure and slide content, and simplified the presentation transcripts with ChatGPT.
  - Discussed making the two interactive visualizations accessible through GitHub Pages.
  - Reviewed the final repository snapshot against the assignment requirements and updated outdated documentation and reproduction instructions (`README.md`, `reports/genai_reflection.md`, `ai-interactions/README.md`, `phase2/ai_aided/README.md`, `data/README.md`, and `.gitignore`), along with replacing two Windows-specific ZIP paths in `phase1/ai_aided/recompute_f0.py` and `phase1/ai_aided/analysis_paul.ipynb`.
  - Performed lightweight static checks: AST parsing of Python source files, validation of notebook JSON and code-cell Python syntax, JSON file validation, local relative Markdown link checks, verification that final and midpoint video URLs are distinct, inspection of hyperlink XML in `presentation/presentation.pptx`, and HTTP checks of the two planned GitHub Pages visualization URLs.
- **Verification & Scope Notes:**
  - All existing analysis results, figures, JSON summaries, checkpoints, interactive HTML visualizations, saved notebook outputs, presentation slides, video links, and human-only notebooks (`phase1/human_only/` and `phase2/human_only/`) were preserved unchanged. No retraining, notebook execution, or experiment reruns were performed.
  - Both planned GitHub Pages URLs returned HTTP `404` when checked, so repository HTML paths and local offline browser instructions were documented rather than claiming that GitHub Pages deployment works. Both video link files were checked to confirm they contain distinct URLs, without testing external video playback.
  - The shared presentation explanations and final repository documentation received AI assistance, which is separate from the independent Phase II human-only analysis (`phase2/human_only/analysis.ipynb`).

---

## 2. Strengths, Failures, and Lessons from AI Assistance

The assignment asks us to distinguish between **actual AI mistakes**, **unsuccessful scientific hypotheses**, and **technical constraints**:

### A. Concrete Strengths of AI Assistance
- **Methodological breadth & complementarity:** AI helped connect four complementary views of the frozen model — high-dimensional representations (`15`-NN), exact linear readout maps (Stage-4 contrastive CAM), architectural gating interventions (7-condition CBAM ablation), and input perturbations (equal-area log-Mel occlusion) — rather than relying on attention maps alone.
- **Implementation speed & reproducible engineering:** Writing vectorized blockwise cosine k-NN with session-cluster bootstraps, memory-mapped waveform verification across 13,754 recordings, and cached CLI scripts (`extract_internals.py` + analysis scripts) took hours instead of days, freeing human effort for checking assumptions and reviewing plots.
- **Catching subtle geometry & notebook bugs:** Checking STFT frame arithmetic caught that naive stride-32 slicing of 163 frames would shrink column 5 to 3 frames (`96` pixels instead of `864`) before running occlusion, and AST inspection confirmed and fixed the out-of-order `str(path)` -> `str(name)` bug in `phase1/human_only/analysis.ipynb`.
- **Improving readability when guided:** Providing the rendered figures and findings to ChatGPT and asking for simpler student-level explanations produced a much clearer `phase2/ai_aided/analysis.ipynb` narrative without altering any code cells or numerical outputs.

### B. Actual AI Mistakes and Invalid Assumptions (Caught & Corrected)
1. **Invalid open-interval sigmoid assumption (`0.0 < gate < 1.0`):** In `pilot_verify.py`, the AI assumed sigmoid outputs could never equal exact `1.0` in `float32`. Running the pilot immediately raised `AssertionError` on `stage2_spatial`, which led directly to discovering CBAM spatial gate saturation.
2. **Invalid cross-layer weight multiplication in initial brainstorming:** Early suggestions considered comparing Stage-2/3 CBAM channel weights directly against Stage-4 classifier weights. Human review rejected this before full implementation because intermediate convolutional blocks mix channels non-linearly between Stages 2/3 and Stage 4.
3. **Describing Figure 1 and Grad-CAM before inspecting rendered plots:** When generating the first notebook draft from JSON summaries, the IDE agent claimed Stage-4 `A->G` points sat inside the `G->G` UMAP cluster and overstated Stage-3 Grad-CAM alignment. Visual inspection of `01_representation_projections.png` and `03_cam_deterministic_exemplars.png` caught both mismatches.
4. **Overstating scope in summary documentation:** Initial summary drafts used overly broad phrases ("functionally inert / indispensable", "permanently near zero", and claiming "all primary findings" were repeated on `pred_agree == True` when only `15`-NN and Stage-4 CAM group summaries were repeated on that subset), and misattributed ChatGPT's notebook prose simplification to manual human editing. Final review caught and corrected each of these statements.

### C. Negative / Non-Confirming Scientific Hypotheses (Valid Findings, Not AI Bugs)
- **Stage-3 signed Grad-CAM (`8×11`):** Expected to sharpen frequency localization over `4×6` Stage-4 CAM, but produced small (`±0.09`), spatially inconsistent maps. Keeping this negative result showed that higher grid resolution does not guarantee a clearer explanation.
- **CBAM spatial attention in our trained model:** Initially expected to highlight wingbeat time-frequency regions, but gate values were mostly close to `1` (`>= 0.999` on ~89–94% of cells), and disabling both spatial gates changed only `0.20%` of predictions on the 2,000-clip ablation cohort (vs. `82.60%` when disabling both channel gates).
- **Phase I estimated-SNR hypothesis refinement:** Lower estimated SNR correlated with higher error and weaker CAM magnitude, but Phase II showed that high-SNR clips (`Q4`) also had lower median fundamental frequency (`515 Hz` vs. `735 Hz` in `Q1`), narrowing the error-rate difference inside `650–850 Hz` from `7.4 pp` to `1.7 pp`.

### D. Technical & Computational Issues Handled
- **GPU `bf16` vs. CPU `fp32` decision boundary flips (`192 / 13,754` clips):** Handled transparently by preserving original Phase I CSV predictions, grouping Phase II internals by the matching local `fp32` forward pass, and verifying `15`-NN representation shares and Stage-4 CAM group summaries on the `98.60%` agreement subset.
- **Cross-batch `float32` BLAS summation order (`2.10e-5`):** Separated exact same-batch determinism (`0.0` diff) from cross-batch SIMD tile order differences.
- **Local CPU runtime & caching:** Batched forward passes (`batch_size=64` / `128`) with progress logging and `.npz` caching avoided paid cloud GPU runs and kept notebook execution fast (~15 s from verified caches vs. ~12 min raw extraction).
