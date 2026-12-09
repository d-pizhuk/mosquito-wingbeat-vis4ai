# Generative AI Reflection — Phase I and Phase II

**Phase I — AI-aided pair**
- Andrei Vasiliuk — k12231339
- Paul Poschenreither — k12219428

**Phase II — AI-aided pair**
- Davyd Pizhuk — k12148477
- Daria Kuklina — k12226809

This report summarizes our experience with Generative AI during both phases of the project. It includes the original Phase I AI-aided reflection, the Phase II AI-aided reflection, and a comparison of the methods and findings of both pairs. Personal experiences are based on the documented AI-aided work of each pair.

---

## 1. Team Structure and Role Switch

| Pair | Students | Phase I Track | Phase II Track |
|---|---|---|---|
| **Pair A** | Andrei Vasiliuk, Paul Poschenreither | **AI-aided** (`phase1/ai_aided/`) | **Designated human-only** (`phase2/human_only/` — *completed*) |
| **Pair B** | Davyd Pizhuk, Daria Kuklina | **Designated human-only** (`phase1/human_only/`) | **AI-aided** (`phase2/ai_aided/` — *completed*) |

---

## 2. Phase I Reflection

### 2.1 Phase I AI-Aided Pair (Andrei Vasiliuk & Paul Poschenreither)

*(Preserved verbatim from `ai_reflection_midpoint.md` submitted at the midpoint.)*

#### What we used AI for

We used Claude (Anthropic) as an implementation tool throughout the Phase I black-box analysis. Our role was to design the investigation, define the hypotheses, interpret results, and decide what to report. The AI handled code generation and figure production so we could move faster and explore more directions in parallel.

Concretely, we used AI for:

- **Code generation:** We described analysis goals and the AI implemented them as notebook cells. This freed us from debugging boilerplate and let us focus on what the results meant.
- **Parallel analysis:** For the four deeper-analysis directions we ran multiple AI subagents simultaneously — something that would have taken days of sequential coding to do ourselves.
- **Statistical testing:** When we suspected a time-of-day effect but judged that visual inspection alone was not sufficient, we directed the AI to run formal statistical tests (Kruskal–Wallis, Mann–Whitney, Spearman). The tests came back non-significant, which we used to overrule the visual impression.
- **Presentation:** We directed the AI to assemble the figures into a structured slide deck, then reviewed and edited every slide for accuracy.

#### What worked well

**Speed.** A full analysis pass that would have taken days of solo coding was done in a few hours. The AI handled boilerplate (data loading, axis labelling, figure export) instantly, leaving us to focus on interpretation.

**Unexpected findings surface faster.** Because the AI runs every hypothesis without ego investment, it reported the reversed H2 lift for *An. arabiensis* (atypical frequency clips were *easier*, not harder) as clearly as a confirmed finding. A human analyst might have dismissed or delayed reporting a result that contradicted the hypothesis.

**Keeping us honest.** We pushed for statistical tests when visual inspection looked suspicious, and the tests correctly returned non-significant results. Having a tool that runs tests instantly made it easier to hold ourselves to a higher standard of evidence.

**Multiple angles in parallel.** Spawning separate agents for PCA, session clustering, probability scatter, and Lorenz curves simultaneously would be impossible with a human pair in real time.

#### What did not work well / limitations

**Hallucinated confidence.** The AI occasionally described a plot's visual appearance in a way that matched the expected finding rather than what the data actually showed. We caught this when the gambiae violin plot looked "not like a violin" — the AI initially described it as expected before we confirmed the skew was real.

**No ground truth for domain facts.** When we asked about the biological reason for the arabiensis vs gambiae frequency overlap, the AI gave a plausible explanation (sibling species share wing morphology) that we could not independently verify from the dataset alone. These causal claims should be treated as hypotheses, not findings.

**Statistical test selection is a black box.** The AI chose Kruskal–Wallis without explaining why it was preferred over ANOVA. We accepted it because the reasoning given (non-normal distributions) was plausible, but we did not independently verify the choice.

**Loss of intermediate reasoning.** When the AI runs a chain of analysis steps, it is not always clear which intermediate step drove the conclusion. For reproducibility and explanation, we had to ask for explicit reasoning rather than just accepting the final chart.

#### How it changed how we worked

Working with AI shifted our focus from implementation to analytical thinking. Instead of spending hours writing and debugging code, we spent that time deciding which questions to ask, what the results actually meant, and which findings were worth reporting. This is a different kind of work — and in some ways harder, because a vague question produces a generic answer. Getting useful output required us to be precise about what we wanted and critical about what we got back.

We also had to actively decide what not to include. The AI will produce a chart for every hypothesis regardless of whether the result matters. We kept three null results (H2 for arabiensis, the time-of-day tests, the no-bad-day calendar plot) and cut others — that curation was entirely our decision.

#### What we verified manually vs trusted the AI for

| Item | What we did |
|---|---|
| `f0_hz` recomputation | Spot-checked 20 clips manually; confirmed medians were anatomically plausible |
| Gini coefficients | Verified formula against a worked example from the literature |
| Statistical test results | Re-ran one test (Kruskal–Wallis) manually to confirm p-value |
| Spectrogram figure | Listened to 10 audio clips from each category to confirm visual claims |
| Session ID parsing | Checked 5 parsed timestamps against the raw folder names |
| Slide content | Reviewed every claim in the deck against the notebook output |

We did **not** independently re-derive: the PCA implementation (accepted numpy SVD as correct), the Lorenz curve algorithm, or the confidence CDF computation.

#### Overall assessment (Phase I AI-aided)

GenAI assistance made the Phase I analysis meaningfully richer than what a two-person team could have produced in the same time without it. The critical skill is not in using the AI but in questioning its outputs: our best findings came from moments where we disagreed with the AI's initial framing and pushed for a better test or a cleaner interpretation.

The AI is a fast, tireless analyst with no domain expertise and no sense of when a result matters. Those judgements still belong to the human pair.

---

### 2.2 Phase I Designated Human-Only Pair Context (Davyd Pizhuk & Daria Kuklina)

In Phase I, our pair worked on dataset exploration, taxonomic confusion patterns, high-confidence errors, session-level accuracy, and *An. arabiensis* -> *An. gambiae* signal properties (`raw_rms`, `spectral_peak_hz`, edge activity, and session-estimated SNR). Each student first explored different aspects independently before merging the two notebooks into `phase1/human_only/analysis.ipynb` (`P1-RQ1`–`P1-RQ4`).

Two workflow lessons stood out from Phase I:
1. **Bottom-up exploration vs. upfront research questions:** Because the two parts were developed separately and combined sequentially, several research questions originally appeared halfway through the notebook rather than framing the visualizations from the beginning (addressed editorially after the midpoint feedback).
2. **Transparent disclosure on AI boundaries:** In prior Phase I conversations, AI assistance was used beyond light code completion/documentation (assisting with analysis code including session-based SNR, interpretation, merging the two notebooks, and drafting `findings.md`). During final submission cleanup, AI was restricted to editorial organization (`P1-RQ1`–`P1-RQ4`), correcting two overbroad Markdown descriptions, and a 4-character undefined-variable fix (`str(path)` -> `str(name)`) without changing any plots or outputs. Recording this provides an accurate factual account, while recognizing that disclosure alone does not establish compliance with the course human-only rules.

---

## 3. Phase II Reflection (After the Role Switch)

### 3.1 Phase II AI-Aided Pair (Davyd Pizhuk & Daria Kuklina — Completed)

In Phase II, we worked on the AI-aided track (`phase2/ai_aided/`) using ChatGPT (for planning, methodological critique, and rewriting the notebook's Markdown explanations in simpler language) and the Antigravity IDE agent (for repository verification, Python script implementation, and figure generation) to inspect the frozen ResNet-50 + CBAM model across all 13,754 *Anopheles* test recordings.

#### Research question formulation and analytical depth vs. breadth
Taking the midpoint feedback into account changed how we used AI from the start. Instead of asking AI to generate many exploratory charts, we formulated three connected research questions (`P2-RQ1` learned representations across layers, `P2-RQ2` class-specific evidence and CBAM attention, `P2-RQ3` connection to Phase I estimated SNR/frequency and input masking) with explicit hypotheses *before* running full extraction.

We intentionally limited the notebook to **7 multi-panel figures**, focusing effort on methodological controls rather than chart count:
- Pairing 2D UMAP (`Figure 1`) with high-dimensional blockwise cosine `15`-NN across 9 representations (`Figure 2`), controlling for both the `9,894 vs 3,860` class imbalance and same-session neighbors.
- Locking **507 deterministic within-session, similar-frequency (`<= 35 Hz`) `A->G` / `A->A` pairs** *before* inspecting CAMs (`Figures 2, 4, 7`), so error comparisons were not driven simply by session differences or wingbeat pitch.
- Testing observational maps with two temporary inference-time interventions on the frozen model: a **7-condition CBAM gate ablation** (`Figure 5D`) and **equal-area (`32×27`) normalized log-Mel CAM occlusion** (`Figure 7`).

#### Implementation speed vs. verification effort
AI substantially reduced coding time for PyTorch forward hooks, memory-mapped waveform checks, session-cluster bootstrap confidence intervals, and batched CPU inference (~12 minutes for full extraction cached to `.npz`, ~15 seconds to run the notebook). At the same time, **verification became a major part of our work**:
- **Prediction consistency across hardware:** Local Mac CPU (`fp32`) predictions agreed with the saved A100 GPU (`bf16`) CSV on `98.60%` (`13,562 / 13,754`) of *Anopheles* recordings, changing 192 near-tie recordings (median original top-1 minus top-2 probability gap `0.056` vs `0.902`). We kept the original CSV unchanged for Phase I, used local `fp32` predictions consistently for Phase II internal grouping (so hidden features and CAMs matched the local logits), and verified that our `15`-NN representation shares and Stage-4 CAM group summaries also held on the `pred_agree == True` subset.
- **Exact numerical checks:** `pilot_verify.py` and `extract_internals.py` verified `waveform_sha256` on all 13,754 clips, exact linear Stage-4 CAM margin reconstruction (`max_abs_err = 5.96e-6`), same-batch determinism (`max_diff == 0.0`), and equal-area mask geometry (`32×27 = 864` pixels per cell, catching a column-5 STFT frame truncation issue before running occlusion).

#### Incorrect AI assumptions and how they were caught
Several important corrections came from testing or reviewing AI outputs rather than accepting them uncritically:
1. **Sigmoid gate bounds (`0.0 < gate < 1.0`):** In `pilot_verify.py`, the AI asserted that sigmoid outputs had to lie strictly inside `(0, 1)`. Running the script failed immediately because `stage2_spatial` rounded to `1.0` in `float32`. Investigating why led to a central Phase II result: in our trained model, **CBAM spatial gate values are mostly close to `1` (`>= 0.999` on 94.2% of Stage-2 and 89.0% of Stage-3 cells)**, and disabling both spatial gates changed only **0.20%** of predictions in the 2,000-recording ablation cohort, whereas disabling both channel gates changed **82.60%** of predictions and reduced accuracy from **88.85% to 16.35%**.
2. **Invalid cross-layer weight comparison:** Early AI brainstorming suggested comparing Stage-2/3 CBAM channel weights with Stage-4 (`2048-D`) linear classifier weights. We rejected this during plan review because intermediate convolutional blocks transform channels non-linearly before Stage 4, replacing it with cosine-similarity checks and the 7-condition gate ablation.
3. **Writing figure text before inspecting the rendered figure:** In the first draft of `phase2/ai_aided/analysis.ipynb`, the IDE agent wrote interpretation text from JSON summary tables before inspecting `01_representation_projections.png` and `03_cam_deterministic_exemplars.png`, claiming Stage-4 `A->G` points sat inside the `G->G` UMAP cluster (whereas the plot shows them in a mixed region shared with `G->A` errors) and overstating Stage-3 Grad-CAM alignment. Inspecting the rendered PNGs caught both issues.
4. **Overbroad claims and overly dense prose:** Early AI drafts stated some conclusions too broadly (e.g., calling spatial attention "inert" in general rather than scoping to our trained checkpoint, or claiming all Phase II analyses were repeated on `pred_agree == True` when only `15`-NN and Stage-4 CAM group summaries were repeated) and used dense technical wording. After reviewing the seven figures and findings with ChatGPT and discussing why Phase II requires another forward pass, we asked ChatGPT to rewrite the notebook's Markdown cells in simpler student-like wording (preserving all 9 code cells, 7 figures, and saved outputs), and then tightened the remaining scope claims across `findings.md` and the repository documentation.

#### Distinguishing negative scientific results from AI bugs
Not every unexpected outcome was an AI error:
- **Approximate Stage-3 signed Grad-CAM (`8×11`)** produced weak (`±0.09`), spatially inconsistent maps compared with exact `4×6` Stage-4 CAM. That was a genuine **negative methodological result** showing that higher spatial resolution does not automatically provide a clearer explanation.
- **Estimated-SNR and frequency relationship (`P2-RQ3`)** showed that high-SNR *arabiensis* clips (`Q4`) had much lower median fundamental frequency (`515.1 Hz`) than low-SNR clips (`Q1`, `735.4 Hz`). Restricting `band_peak_hz` to `650–850 Hz` narrowed the `A->G` error-rate difference to `1.74 pp`, suggesting that part of the Phase I estimated-SNR relationship may reflect frequency differences while smaller internal differences still remain.

#### Interactive visualizations
To move beyond static aggregate figures and four fixed exemplars, we built two standalone HTML explorers (`phase2/ai_aided/interactive/representation_explorer.html` and `matched_recording_explorer.html`) using `phase2/ai_aided/build_interactive.py` directly from our existing Phase II caches and summaries (documented in Interaction 6 of `ai-interactions/phase2/ai_interactions_phase2.md`). We chose the intended interactions — linking per-recording UMAP positions across all five stages with high-dimensional `15`-NN trajectories, and browsing all 507 same-session frequency-matched pairs alongside their spectrograms, exact Stage-4 contrastive CAMs, and measured occlusion shifts — and reviewed the visual layouts and behavior. AI helped implement the builder script, cache alignment checks, compressed spectrogram embedding, layout fixes caught during browser review, and simplified styling for notebook embedding, enabling inspection of individual recordings without rerunning model inference or experiments.

---

### 3.2 Phase II Designated Human-Only Pair (Andrei Vasiliuk & Paul Poschenreither)

The Phase II human-only notebook is completed at [`phase2/human_only/analysis.ipynb`](phase2/human_only/analysis.ipynb). Based strictly on its code and saved outputs, the analysis covered three parts:
- **Spatial attention maps:** Averaged Stage-2 and Stage-3 CBAM spatial attention maps and log-Mel spectrograms across 200 recordings per group (`An. gambiae` correct, `An. arabiensis` correct, and `An. arabiensis` predicted as `An. gambiae`), showing spatial attention values close to 1 across most regions.
- **Fundamental frequencies, harmonics, and notch removal:** Compared `results/f0_band_peak.csv` with comb-based `f0_hz` across all six species (20 clips per species; 32 of 120 disagreed by more than 20 Hz), visualized harmonic bands, and tested audio-domain notch removal (`original`, `no fundamental`, `no harmonics`, and half-harmonic `control` on 120 clips).
- **Layerwise activation profiles (`700–900 Hz`):** Hooked Stages 1–4 across 200 recordings per group (`A->A`, `A->G`, `G->G`) with comb `f0` in `700–900 Hz`, plotted stage-by-stage mean activation maps, `A->G - A->A` differences, and time-averaged frequency profiles, ran Bonferroni-adjusted Welch t-tests across the 60 stage-frequency points, and measured the share of clips whose frequency activation profile was closer to the *An. gambiae* average than to the *An. arabiensis* average (`A->G` increased from 36% at Stage 1 to 61% at Stage 4, versus 33% for `A->A` and 82% for `G->G` at Stage 4).

*Transparency note on utility reuse:* `phase2/human_only/analysis.ipynb` imports `measure()` from `phase1/ai_aided/extract_features.py` (a harmonic-comb fundamental frequency function originally created during Phase I AI-aided work) to estimate `comb f0` for its harmonic plots, frequency-removal tests, and `700–900 Hz` selection. Recording this reuse is factual only and does not automatically establish compliance or noncompliance with course rules; Andrei Vasiliuk and Paul Poschenreither should confirm the circumstances if needed.

The comparison of this pair's Phase II work is based on their completed notebook and results. Their experience with Generative AI is covered in the Phase I reflection, where they worked as the AI-aided pair. A separate firsthand account of their Phase II working process is not included.

---

## 4. Cross-Phase Comparison and Lessons from Switching Roles

### 4.1 Evidence-Based Comparison Across Dimensions

| Dimension | Phase I Observations | Phase II Observations |
|---|---|---|
| **Research question selection** | Pair A (AI-aided) tested structured hypotheses (`H1`–`H3`) plus four parallel deep dives; Pair B (designated human-only) explored bottom-up across two notebooks and later organized `P1-RQ1`–`P1-RQ4` after midpoint feedback. | Pair B (AI-aided) locked three connected questions (`P2-RQ1`–`P2-RQ3`) on *Anopheles* confusions upfront before full extraction. Pair A (human-only) examined CBAM spatial attention maps on *Anopheles*, compared fundamental-frequency estimators and harmonic notch removal across all six species, and analyzed layerwise frequency activation profiles on pitch-controlled *Anopheles* (`700–900 Hz`). |
| **Differences in visualization methods** | Phase I relied on distributions, confusion matrices, session timelines, spectrograms, and black-box audio perturbations across many static plots. | Pair B (AI-aided) combined 7 static multi-panel figures (UMAP, high-D `15`-NN trajectories, exact `4×6` Stage-4 contrastive CAM, `8×11` Stage-3 Grad-CAM, fixed-scale `[0, 1]` CBAM heatmaps and ablation bars, SNR controls, occlusion shifts) with two interactive HTML explorers (`representation_explorer.html`, `matched_recording_explorer.html`). Pair A (human-only) used averaged log-Mel and Stage-2/3 spatial attention heatmaps, FFT harmonic-band overlays, band-peak vs. comb-`f0` comparison plots, stage-by-stage activation and difference maps, frequency-profile line plots, and a layerwise average-profile proximity curve with 95% CIs. |
| **Breadth vs. depth of analysis** | Phase I AI-aided work achieved wide breadth across all 6 species via parallel agents; Phase I human-only narrowed from 6 species to *An. arabiensis* -> *An. gambiae* estimated SNR. | Pair B (AI-aided) focused deeply on all `13,754` *Anopheles* test clips, adding class-balanced session-excluded `15`-NN, 507 same-session frequency-matched pairs, 7-condition CBAM gate ablation (`n = 2,000`), SNR/frequency controls, and equal-area spectrogram masking. Pair A (human-only) combined six-species harmonic/notch checks (`n = 120`, 20 per species) with focused *Anopheles* samples (200 clips per group for attention maps and 200 per group in `700–900 Hz` for stagewise activation profiles and statistical tests). |
| **Verification effort and limitations** | AI accelerated boilerplate coding in Phase I, with verification focused on spot-checks, statistical re-runs, and correcting AI errors: the initial harmonic removal filter was too narrow and led to an incorrect interpretation (after correcting it, balanced accuracy without harmonics dropped to approximately 33%); the initial interpretation of confidence under noisy inputs was corrected after checking actual confidence values; formal statistical tests did not support the suspected time-of-day effect; and an inconclusive cue-conflict experiment was excluded from the main figures. | Pair B (AI-aided) wrote multi-stage extraction, k-NN, ablation, and interactive explorer code quickly with AI, while sustained human verification was needed (waveform hashes, `bf16` vs. `fp32` near-ties, CAM reconstruction `< 1e-5`, visual PNG/browser checks, and scoping claims accurately). Pair A's Phase II notebook works directly on smaller subsamples (20–200 clips per group) decoded from `data/raw/Wingbeats/` and reuses `measure()` from Phase I. |

#### Concise Factual Comparison of Phase II Findings

- **Findings shared by both pairs:**
  - **Spatial attention near 1:** Both pairs found that CBAM spatial attention maps in our trained model are mostly close to 1. Pair A observed this through averaged Stage-2 and Stage-3 spatial attention maps across 200 clips per group, while Pair B additionally verified it across all 13,754 *Anopheles* recordings and ran inference-time gate ablation, where disabling both spatial gates changed only `0.2%` (`4 / 2,000`) of predictions in its 2,000-recording cohort.
  - **Deeper-layer convergence of misclassified *An. arabiensis* toward *An. gambiae*:** Both pairs found that misclassified *An. arabiensis* recordings (`A->G`) increasingly resemble *An. gambiae* in deeper layers. Pair A measured this by comparing per-clip stage frequency activation profiles with average class profiles (on 200 clips per group in `700–900 Hz`, rising from 36% at Stage 1 to 61% at Stage 4 vs. 33% for `A->A`), whereas Pair B used high-dimensional balanced, session-excluded `15`-NN and UMAP (across all 13,754 *Anopheles* clips and 507 matched pairs). Because the two pairs used different cohorts and different similarity metrics (centroid proximity on frequency-averaged profiles vs. balanced session-excluded `15`-NN on channel vectors), their percentages should not be compared directly as identical quantities.
- **Findings specific to each pair:**
  - **Pair B (AI-aided):** Additionally investigated exact Stage-4 contrastive CAM (showing higher-frequency rows hold most unsigned activity and matched `A->G` clips have lower highest-row share), Stage-3 Grad-CAM (negative result), CBAM channel attention and 7-condition gate ablation, Phase I estimated-SNR vs. frequency controls, session-matched pairs, equal-area spectrogram masking, and interactive per-recording exploration.
  - **Pair A (designated human-only):** Additionally investigated harmonic structure across all six species, disagreements between `band-peak` and `comb-f0` estimators, audio-domain notch removal of fundamental vs. harmonic vs. half-harmonic control bands, and layerwise frequency activation profiles with stage-by-frequency effect sizes (largest `A->G` vs. `A->A` differences in upper frequencies such as Stage 4 around 2,964 Hz and Stage 3 around 1,890 Hz).

### 4.2 Lessons Learned from Switching Roles

- **From Pair B (Davyd & Daria — Phase I designated human-only -> Phase II AI-aided):**
  1. *AI is most useful when guided by clear upfront questions and strict verification checks.* Studying the dataset, sessions, and `session_snr_db` in Phase I gave us the context needed to spot both genuine discoveries (CBAM spatial saturation, estimated-SNR vs. pitch differences) and AI overstatements (`Figure 1` UMAP cluster wording, overbroad scope claims).
  2. *Human review is essential for visual accuracy, interactive design, and clear communication.* Even when numerical summaries are exact, AI drafts can misdescribe a scatter plot, introduce overlapping labels in interactive views, or use overly dense language; reviewing rendered figures and interactive views and checking all claims against the actual code made the final output clearer and more reliable.
  3. *Keeping negative results strengthens the investigation.* Reporting that `spectral_peak_hz` and edge activity were uninformative in Phase I, and that Stage-3 Grad-CAM and CBAM spatial gates did not provide useful spatial explanations in our trained Phase II model, avoided cherry-picking and clarified what the model actually relies on.

- **From Pair A (Andrei & Paul — lessons from Phase I AI-aided work):**
  1. AI made it possible to investigate several questions in parallel and reduced the time needed to implement analyses and visualizations.
  2. AI-generated results still required careful verification. For example, the harmonic removal experiment needed to be corrected, and some initial interpretations were not supported by the actual data.
  3. Clear instructions and human decisions were important when selecting hypotheses, interpreting results and deciding which findings to include. Unexpected and negative results were also useful for understanding the model.
  4. The Phase II notebook shows that a more focused investigation using different visualization techniques can also provide meaningful insights. Both approaches produced similar findings about spatial attention and deeper-layer activations.

### Overall reflection

Across both phases, AI helped us explore more ideas, implement more complex analyses and create interactive visualizations. However, the time saved during implementation was partly spent checking and correcting AI-generated code and interpretations.

The different approaches of the two pairs also showed that useful findings do not depend on AI alone. Clear research questions, suitable visualization techniques and careful interpretation remain important.

Overall, we found AI most useful as a tool for supporting the investigation, while the responsibility for analytical decisions and reliable conclusions remains with us.
