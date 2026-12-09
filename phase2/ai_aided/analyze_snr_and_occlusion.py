"""Phase II (AI-aided) Steps 6 & 7 — P2-RQ3 Connection to Phase I SNR & Input Occlusion.

Implements and verifies:
1. Connection of Phase I session-based estimated SNR (session_snr_db) to Phase II internals
   across all 3,860 An. arabiensis test recordings:
   - Error rates (A->G and overall), local margins (z_g - z_a), multi-stage balanced
     session-excluded 15-NN true-gambiae neighbor fractions, and absolute vs L1-normalized
     Stage-4 contrastive CAM patterns across SNR quartiles (Q1..Q4) and 8 Phase I bins.
   - Within-session SNR analysis (above vs below each session's own median session_snr_db
     in sessions with >= 6 test clips), eliminating between-session noise-floor confounding.
   - Frequency-controlled SNR analysis within the narrow 650-850 Hz wingbeat overlap band.
2. Controlled equal-area normalized-log-Mel CAM input occlusion corroboration:
   - Analysis-only backbone pass from exact normalized LogMelFrontend tensors, verified
     first to reproduce unmodified model(waveform) logits to 0.0 / <1e-6 error.
   - Uses exact ImageNet-normalized value corresponding to the -80 dB Mel floor (plus a
     secondary clip-median normalized Mel replacement sensitivity check).
   - Exact equal-area 32 x 27 (864 time-frequency pixel) rectangular masks for all 24
     coarse 4 x 6 cells, comparing paired delta(z_g - z_a) for:
       (a) strongest positive contrastive CAM cell,
       (b) strongest negative contrastive CAM cell,
       (c) lowest absolute contrastive CAM cell,
       (d) 5 deterministic random equal-area control cells per clip.

Saves per-clip occlusion results to phase2/ai_aided/cache/ and tracked JSON summaries to
phase2/ai_aided/summaries/snr_and_occlusion_summary.json.

Run from repository root:
    .venv/bin/python -m phase2.ai_aided.analyze_snr_and_occlusion
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import torch

from common.inference import load_model
from phase2.ai_aided.analyze_representations import session_cluster_bootstrap_ci
from phase2.ai_aided.extract_internals import (
    ARABIENSIS_ID,
    CACHE_DIR,
    GAMBIAE_ID,
    load_verified_cache,
)
from phase2.ai_aided.pilot_verify import CHECKPOINT_PATH, SUMMARIES_DIR, WAVEFORMS_PATH

# 6 equal-width 27-frame blocks across 163 STFT frames: [0:27], [27:54], [54:81], [82:109], [109:136], [136:163]
EQUAL_WIDTH_COL_STARTS = (0, 27, 54, 82, 109, 136)
CELL_MEL_HEIGHT = 32
CELL_TIME_WIDTH = 27


def analyze_snr_internal_relationships(
    df: pd.DataFrame,
    arrays: dict[str, np.ndarray],
    knn_npz: dict[str, np.ndarray],
) -> dict:
    """Connect Phase I session_snr_db to multi-stage KNN, margins, and raw/normalized CAMs."""
    arab_mask = (df["true_class"].to_numpy() == ARABIENSIS_ID)
    arab_df = df.loc[arab_mask].copy()
    arab_indices = arab_df.index.to_numpy(dtype=np.int64)

    contrast_arab = arrays["contrast_cam_s4"][arab_indices].astype(np.float64)  # [3860, 4, 6]
    abs_sum = np.maximum(np.abs(contrast_arab).sum(axis=(-2, -1), keepdims=True), 1e-12)
    unsigned_share = np.abs(contrast_arab) / abs_sum
    row_unsigned = unsigned_share.sum(axis=-1)                                  # [3860, 4]
    row_raw_signed = contrast_arab.mean(axis=-1)                                # [3860, 4]
    mean_abs_cam_strength = np.abs(contrast_arab).mean(axis=(-2, -1))           # [3860]
    top4_conc = np.sort(unsigned_share.reshape(len(arab_df), 24), axis=1)[:, -4:].sum(axis=1)

    arab_df["mean_abs_cam_strength"] = mean_abs_cam_strength
    arab_df["top4_cam_concentration"] = top4_conc
    for r in range(4):
        arab_df[f"cam_row{r}_unsigned_share"] = row_unsigned[:, r]
        arab_df[f"cam_row{r}_raw_signed"] = row_raw_signed[:, r]

    for st in ["input_mel", "stage1", "stage2_post_cbam", "stage3_post_cbam", "stage4"]:
        arab_df[f"knn_{st}"] = knn_npz[f"{st}_bal_sessex_k15"][arab_indices]

    # 1. 4 equal-count SNR quartiles (Q1 lowest .. Q4 highest)
    arab_df["snr_quartile"] = pd.qcut(
        arab_df["session_snr_db"], q=4, labels=["Q1_lowest", "Q2", "Q3", "Q4_highest"]
    )
    # Also compute Phase I 8 quantile bins for continuity
    arab_df["snr_octile"] = pd.qcut(arab_df["session_snr_db"], q=8, labels=False, duplicates="drop") + 1

    def _summarize_snr_group(sub: pd.DataFrame) -> dict:
        sess = sub["session_key"].to_numpy()
        aa_sub = sub.loc[sub["local_outcome"] == "A->A"]
        ag_sub = sub.loc[sub["local_outcome"] == "A->G"]
        return {
            "n": int(len(sub)),
            "n_sessions": int(sub["session_key"].nunique()),
            "session_snr_db_range": [
                round(float(sub["session_snr_db"].min()), 2),
                round(float(sub["session_snr_db"].max()), 2),
            ],
            "session_snr_db_median": round(float(sub["session_snr_db"].median()), 2),
            "band_peak_hz_median": round(float(sub["band_peak_hz"].median()), 2),
            "comb_f0_hz_median": round(float(sub["comb_f0_hz"].median()), 2),
            "local_A_to_G_rate": session_cluster_bootstrap_ci(
                (sub["local_outcome"] == "A->G").to_numpy(dtype=np.float64), sess
            ),
            "orig_phase1_A_to_G_rate": round(float((sub["orig_outcome"] == "A->G").mean()), 5),
            "local_margin_g_minus_a_all": session_cluster_bootstrap_ci(
                sub["local_margin_g_minus_a"].to_numpy(dtype=np.float64), sess
            ),
            "local_margin_g_minus_a_within_correct_AA": (
                round(float(aa_sub["local_margin_g_minus_a"].mean()), 4) if len(aa_sub) else None
            ),
            "local_margin_g_minus_a_within_error_AG": (
                round(float(ag_sub["local_margin_g_minus_a"].mean()), 4) if len(ag_sub) else None
            ),
            "knn_bal_sessex_k15_by_stage": {
                st: session_cluster_bootstrap_ci(sub[f"knn_{st}"].to_numpy(dtype=np.float64), sess)
                for st in ["input_mel", "stage1", "stage2_post_cbam", "stage3_post_cbam", "stage4"]
            },
            "knn_stage4_within_correct_AA": (
                round(float(aa_sub["knn_stage4"].mean()), 5) if len(aa_sub) else None
            ),
            "cam_evidence_strength_mean_abs": session_cluster_bootstrap_ci(
                sub["mean_abs_cam_strength"].to_numpy(dtype=np.float64), sess
            ),
            "cam_evidence_strength_within_correct_AA": (
                round(float(aa_sub["mean_abs_cam_strength"].mean()), 5) if len(aa_sub) else None
            ),
            "cam_top4_concentration": round(float(sub["top4_cam_concentration"].mean()), 5),
            "cam_row_unsigned_shares_0_to_3": [
                round(float(sub[f"cam_row{r}_unsigned_share"].mean()), 5) for r in range(4)
            ],
            "cam_row_raw_signed_0_to_3": [
                round(float(sub[f"cam_row{r}_raw_signed"].mean()), 5) for r in range(4)
            ],
        }

    quartile_summary = {
        q_name: _summarize_snr_group(arab_df.loc[arab_df["snr_quartile"] == q_name])
        for q_name in ["Q1_lowest", "Q2", "Q3", "Q4_highest"]
    }

    octile_rates = {}
    for b in sorted(arab_df["snr_octile"].unique()):
        sub_b = arab_df.loc[arab_df["snr_octile"] == b]
        octile_rates[f"bin_{int(b)}"] = {
            "n": int(len(sub_b)),
            "snr_median_db": round(float(sub_b["session_snr_db"].median()), 2),
            "orig_A_to_G_pct": round(float((sub_b["orig_outcome"] == "A->G").mean() * 100), 2),
            "local_A_to_G_pct": round(float((sub_b["local_outcome"] == "A->G").mean() * 100), 2),
            "stage4_knn_gambiae_share": round(float(sub_b["knn_stage4"].mean()), 4),
            "mean_margin_g_minus_a": round(float(sub_b["local_margin_g_minus_a"].mean()), 4),
        }

    # 2. Within-session SNR split (sessions with >= 6 An. arabiensis test clips)
    sess_sizes = arab_df.groupby("session_key").size()
    elig_sessions = set(sess_sizes[sess_sizes >= 6].index)
    ws_sub = arab_df.loc[arab_df["session_key"].isin(elig_sessions)].copy()
    ws_sub["sess_median_snr"] = ws_sub.groupby("session_key")["session_snr_db"].transform("median")
    low_ws = ws_sub.loc[ws_sub["session_snr_db"] < ws_sub["sess_median_snr"]]
    high_ws = ws_sub.loc[ws_sub["session_snr_db"] >= ws_sub["sess_median_snr"]]

    # Compute session-level paired differences (below-median minus above-median within each session)
    sess_diffs = []
    for s_key, grp in ws_sub.groupby("session_key"):
        lo_g = grp.loc[grp["session_snr_db"] < grp["sess_median_snr"]]
        hi_g = grp.loc[grp["session_snr_db"] >= grp["sess_median_snr"]]
        if len(lo_g) >= 2 and len(hi_g) >= 2:
            sess_diffs.append({
                "session_key": s_key,
                "d_ag_rate": float((lo_g["local_outcome"] == "A->G").mean() - (hi_g["local_outcome"] == "A->G").mean()),
                "d_margin": float(lo_g["local_margin_g_minus_a"].mean() - hi_g["local_margin_g_minus_a"].mean()),
                "d_knn_s4": float(lo_g["knn_stage4"].mean() - hi_g["knn_stage4"].mean()),
                "d_abs_cam": float(lo_g["mean_abs_cam_strength"].mean() - hi_g["mean_abs_cam_strength"].mean()),
                "d_freq": float(lo_g["band_peak_hz"].mean() - hi_g["band_peak_hz"].mean()),
            })
    sd_df = pd.DataFrame(sess_diffs)
    s_arr = sd_df["session_key"].to_numpy()

    within_session_summary = {
        "n_sessions_ge_6_clips": int(len(sd_df)),
        "n_clips_below_session_median": int(len(low_ws)),
        "n_clips_above_or_eq_session_median": int(len(high_ws)),
        "below_median_A_to_G_rate": round(float((low_ws["local_outcome"] == "A->G").mean()), 5),
        "above_median_A_to_G_rate": round(float((high_ws["local_outcome"] == "A->G").mean()), 5),
        "below_median_stage4_knn": round(float(low_ws["knn_stage4"].mean()), 5),
        "above_median_stage4_knn": round(float(high_ws["knn_stage4"].mean()), 5),
        "session_paired_diff_low_minus_high_A_to_G_rate": session_cluster_bootstrap_ci(
            sd_df["d_ag_rate"].to_numpy(), s_arr
        ),
        "session_paired_diff_low_minus_high_margin_g_minus_a": session_cluster_bootstrap_ci(
            sd_df["d_margin"].to_numpy(), s_arr
        ),
        "session_paired_diff_low_minus_high_stage4_knn": session_cluster_bootstrap_ci(
            sd_df["d_knn_s4"].to_numpy(), s_arr
        ),
        "session_paired_diff_low_minus_high_abs_cam_strength": session_cluster_bootstrap_ci(
            sd_df["d_abs_cam"].to_numpy(), s_arr
        ),
        "session_paired_diff_low_minus_high_band_peak_hz": session_cluster_bootstrap_ci(
            sd_df["d_freq"].to_numpy(), s_arr
        ),
    }

    # 3. Narrow frequency-controlled check (650-850 Hz band_peak_hz)
    narrow = arab_df.loc[(arab_df["band_peak_hz"] >= 650.0) & (arab_df["band_peak_hz"] <= 850.0)].copy()
    narrow["narrow_snr_q"] = pd.qcut(
        narrow["session_snr_db"], q=4, labels=["Q1_lowest", "Q2", "Q3", "Q4_highest"]
    )
    freq_controlled_summary = {
        "band_peak_window_hz": [650.0, 850.0],
        "n_arabiensis_in_window": int(len(narrow)),
        "Q1_lowest": _summarize_snr_group(narrow.loc[narrow["narrow_snr_q"] == "Q1_lowest"]),
        "Q4_highest": _summarize_snr_group(narrow.loc[narrow["narrow_snr_q"] == "Q4_highest"]),
    }

    return {
        "quartiles_all_arabiensis": quartile_summary,
        "octiles_phase1_continuity": octile_rates,
        "within_session_snr_control": within_session_summary,
        "frequency_controlled_650_850hz": freq_controlled_summary,
    }


def forward_backbone_from_normalized_image(
    model: torch.nn.Module,
    image: torch.Tensor,
) -> torch.Tensor:
    """Run frozen ResNet-50 + CBAM + GAP + classifier directly from normalized [B, 3, 128, 163] input."""
    x = image.contiguous(memory_format=torch.channels_last) if image.is_cuda else image
    x = model.backbone.maxpool(model.backbone.relu(model.backbone.bn1(model.backbone.conv1(x))))
    for stage in range(1, 5):
        x = getattr(model.backbone, f"layer{stage}")(x)
        if str(stage) in model.attention:
            x = model.attention[str(stage)](x)
    return model.classifier(torch.flatten(model.backbone.avgpool(x), 1))


def apply_equal_area_cell_mask(
    images: torch.Tensor,
    rows_r: np.ndarray,
    cols_c: np.ndarray,
    fill_mode: str,
    floor_norm_tensor: torch.Tensor,
) -> torch.Tensor:
    """Mask one 32 x 27 (864-pixel) time-frequency block per sample in normalized input space."""
    masked = images.clone()
    for i, (r, c) in enumerate(zip(rows_r, cols_c)):
        m_start = int(r) * CELL_MEL_HEIGHT
        m_end = m_start + CELL_MEL_HEIGHT
        t_start = EQUAL_WIDTH_COL_STARTS[int(c)]
        t_end = t_start + CELL_TIME_WIDTH
        if fill_mode == "db_floor_minus80":
            masked[i, :, m_start:m_end, t_start:t_end] = floor_norm_tensor[0]
        elif fill_mode == "clip_median":
            med = masked[i].flatten(1).median(dim=1).values.view(3, 1, 1)
            masked[i, :, m_start:m_end, t_start:t_end] = med
        else:
            raise ValueError(f"Unknown fill_mode: {fill_mode}")
    return masked


def run_cam_input_occlusion_experiment(
    model: torch.nn.Module,
    device: torch.device,
    df: pd.DataFrame,
    arrays: dict[str, np.ndarray],
    waveforms: np.ndarray,
    batch_size: int = 64,
    seed: int = 42,
) -> tuple[dict, pd.DataFrame]:
    """Run controlled equal-area normalized-log-Mel CAM occlusion experiment."""
    model.eval()
    rng = np.random.default_rng(seed)

    # Cohort: all primary within-session matched clips (A->A & A->G) + 150 G->G + 150 G->A
    ws_idx = df.index[df["within_session_pair_id"] >= 0].to_numpy(dtype=np.int64)
    gg_cand = df.index[df["local_outcome"] == "G->G"].to_numpy(dtype=np.int64)
    ga_cand = df.index[df["local_outcome"] == "G->A"].to_numpy(dtype=np.int64)
    gg_pick = rng.choice(gg_cand, size=min(150, len(gg_cand)), replace=False)
    ga_pick = rng.choice(ga_cand, size=min(150, len(ga_cand)), replace=False)
    target_idx = np.sort(np.unique(np.concatenate([ws_idx, gg_pick, ga_pick])))
    sub_df = df.loc[target_idx].copy().reset_index(drop=True)

    # Exact ImageNet-normalized value corresponding to -80 dB Mel floor (scaled value = 0.0)
    floor_norm = ((0.0 - model.frontend.image_mean) / model.frontend.image_std).float().to(device)
    floor_values_per_channel = [round(float(v), 6) for v in floor_norm[0, :, 0, 0].cpu().numpy()]

    # Verify unmodified frontend -> backbone path matches model(waveform) on first 128 clips
    with torch.inference_mode():
        check_rows = sub_df["row_idx"].iloc[:128].to_numpy(dtype=np.int64)
        xc = torch.from_numpy(np.array(waveforms[check_rows], dtype=np.float32, copy=True)).to(device)
        logits_direct = model(xc).float()
        img_c = model.frontend(xc, augment=False).float()
        logits_split = forward_backbone_from_normalized_image(model, img_c).float()
        unmodified_max_diff = float((logits_direct - logits_split).abs().max().item())
        torch.testing.assert_close(logits_direct, logits_split, rtol=1e-5, atol=1e-6)

    cams = arrays["contrast_cam_s4"][target_idx]  # [M, 4, 6]
    base_logits = arrays["local_logits"][target_idx]
    base_margins = (base_logits[:, GAMBIAE_ID] - base_logits[:, ARABIENSIS_ID]).astype(np.float64)

    flat_cams = cams.reshape(len(sub_df), 24)
    pos_flat_idx = np.argmax(flat_cams, axis=1)
    neg_flat_idx = np.argmin(flat_cams, axis=1)
    low_flat_idx = np.argmin(np.abs(flat_cams), axis=1)

    pos_r, pos_c = np.divmod(pos_flat_idx, 6)
    neg_r, neg_c = np.divmod(neg_flat_idx, 6)
    low_r, low_c = np.divmod(low_flat_idx, 6)

    # 5 deterministic random cells per clip without replacement
    n_rand = 5
    rand_flat = np.empty((len(sub_df), n_rand), dtype=np.int64)
    for i in range(len(sub_df)):
        rand_flat[i] = rng.choice(24, size=n_rand, replace=False)
    rand_r, rand_c = np.divmod(rand_flat, 6)

    delta_pos = np.empty(len(sub_df), dtype=np.float64)
    delta_neg = np.empty(len(sub_df), dtype=np.float64)
    delta_low = np.empty(len(sub_df), dtype=np.float64)
    delta_rand = np.empty((len(sub_df), n_rand), dtype=np.float64)

    # Also test clip-median replacement baseline on positive & negative cells as sensitivity check
    delta_pos_medfill = np.empty(len(sub_df), dtype=np.float64)
    delta_neg_medfill = np.empty(len(sub_df), dtype=np.float64)

    with torch.inference_mode():
        for start in range(0, len(sub_df), batch_size):
            end = min(start + batch_size, len(sub_df))
            rows = sub_df["row_idx"].iloc[start:end].to_numpy(dtype=np.int64)
            xb = torch.from_numpy(np.array(waveforms[rows], dtype=np.float32, copy=True)).to(device)
            img_b = model.frontend(xb, augment=False).float()
            bm = base_margins[start:end]

            def _eval_mask(r_arr, c_arr, fill="db_floor_minus80"):
                m_img = apply_equal_area_cell_mask(img_b, r_arr, c_arr, fill, floor_norm)
                lg = forward_backbone_from_normalized_image(model, m_img).float().cpu().numpy()
                return (lg[:, GAMBIAE_ID] - lg[:, ARABIENSIS_ID]).astype(np.float64) - bm

            delta_pos[start:end] = _eval_mask(pos_r[start:end], pos_c[start:end])
            delta_neg[start:end] = _eval_mask(neg_r[start:end], neg_c[start:end])
            delta_low[start:end] = _eval_mask(low_r[start:end], low_c[start:end])
            for k in range(n_rand):
                delta_rand[start:end, k] = _eval_mask(rand_r[start:end, k], rand_c[start:end, k])

            delta_pos_medfill[start:end] = _eval_mask(pos_r[start:end], pos_c[start:end], fill="clip_median")
            delta_neg_medfill[start:end] = _eval_mask(neg_r[start:end], neg_c[start:end], fill="clip_median")

    sub_df["max_pos_cam_val"] = flat_cams[np.arange(len(sub_df)), pos_flat_idx]
    sub_df["min_neg_cam_val"] = flat_cams[np.arange(len(sub_df)), neg_flat_idx]
    sub_df["min_abs_cam_val"] = flat_cams[np.arange(len(sub_df)), low_flat_idx]
    sub_df["delta_margin_mask_pos"] = delta_pos
    sub_df["delta_margin_mask_neg"] = delta_neg
    sub_df["delta_margin_mask_low_abs"] = delta_low
    sub_df["delta_margin_mask_rand_mean5"] = delta_rand.mean(axis=1)
    for k in range(n_rand):
        sub_df[f"delta_margin_mask_rand_{k}"] = delta_rand[:, k]
    sub_df["delta_margin_mask_pos_clipmedian"] = delta_pos_medfill
    sub_df["delta_margin_mask_neg_clipmedian"] = delta_neg_medfill

    def _summ_occ(sub: pd.DataFrame) -> dict:
        sess = sub["session_key"].to_numpy()
        has_pos = (sub["max_pos_cam_val"] > 0.0).to_numpy()
        has_neg = (sub["min_neg_cam_val"] < 0.0).to_numpy()
        return {
            "n": int(len(sub)),
            "frac_with_strictly_positive_cell": round(float(has_pos.mean()), 4),
            "frac_with_strictly_negative_cell": round(float(has_neg.mean()), 4),
            "mask_max_positive_cell_delta_margin": {
                **session_cluster_bootstrap_ci(sub["delta_margin_mask_pos"].to_numpy(), sess),
                "median": round(float(sub["delta_margin_mask_pos"].median()), 5),
                "frac_decreased_margin_as_hypothesized": round(
                    float((sub["delta_margin_mask_pos"] < 0.0).mean()), 4
                ),
                "when_cell_strictly_positive_mean": (
                    round(float(sub.loc[has_pos, "delta_margin_mask_pos"].mean()), 5) if has_pos.any() else None
                ),
            },
            "mask_min_negative_cell_delta_margin": {
                **session_cluster_bootstrap_ci(sub["delta_margin_mask_neg"].to_numpy(), sess),
                "median": round(float(sub["delta_margin_mask_neg"].median()), 5),
                "frac_increased_margin_as_hypothesized": round(
                    float((sub["delta_margin_mask_neg"] > 0.0).mean()), 4
                ),
                "when_cell_strictly_negative_mean": (
                    round(float(sub.loc[has_neg, "delta_margin_mask_neg"].mean()), 5) if has_neg.any() else None
                ),
            },
            "mask_lowest_abs_cell_delta_margin": {
                **session_cluster_bootstrap_ci(sub["delta_margin_mask_low_abs"].to_numpy(), sess),
                "median": round(float(sub["delta_margin_mask_low_abs"].median()), 5),
            },
            "mask_random_5controls_mean_delta_margin": {
                **session_cluster_bootstrap_ci(sub["delta_margin_mask_rand_mean5"].to_numpy(), sess),
                "median": round(float(sub["delta_margin_mask_rand_mean5"].median()), 5),
                "per_random_draw_means": [
                    round(float(sub[f"delta_margin_mask_rand_{k}"].mean()), 5) for k in range(n_rand)
                ],
            },
            "sensitivity_clip_median_fill": {
                "mask_max_positive_mean_delta": round(float(sub["delta_margin_mask_pos_clipmedian"].mean()), 5),
                "mask_min_negative_mean_delta": round(float(sub["delta_margin_mask_neg_clipmedian"].mean()), 5),
            },
        }

    by_outcome = {
        grp: _summ_occ(sub_df.loc[sub_df["local_outcome"] == grp])
        for grp in ["A->A", "A->G", "G->G", "G->A"]
    }

    return {
        "n_clips_evaluated": int(len(sub_df)),
        "unmodified_split_forward_max_abs_logit_diff": unmodified_max_diff,
        "mask_geometry": {
            "mel_bins_height": CELL_MEL_HEIGHT,
            "time_frames_width": CELL_TIME_WIDTH,
            "equal_area_pixels": CELL_MEL_HEIGHT * CELL_TIME_WIDTH,
            "spectrogram_area_fraction": round((CELL_MEL_HEIGHT * CELL_TIME_WIDTH) / (128 * 163), 5),
            "col_frame_starts": list(EQUAL_WIDTH_COL_STARTS),
            "db_floor_minus80_normalized_channel_values": floor_values_per_channel,
        },
        "caveat": (
            "Each 32x27 mask covers an identical rectangular area in normalized log-Mel space, "
            "approximating one 4x6 Stage-4 cell center. Because CNN receptive fields overlap "
            "widely and rectangular -80 dB patches create out-of-distribution spectral edges, "
            "results measure model logit-margin sensitivity under artificial perturbation rather "
            "than real-world acoustic causality."
        ),
        "all_evaluated_clips": _summ_occ(sub_df),
        "by_local_outcome_group": by_outcome,
    }, sub_df


def main() -> None:
    t0 = time.perf_counter()
    print("1. Loading verified Anopheles cache and high-D KNN metrics...")
    df, arrays, _ = load_verified_cache()
    knn_path = CACHE_DIR / "anopheles_knn_metrics.npz"
    if not knn_path.exists():
        raise FileNotFoundError("Run phase2.ai_aided.analyze_representations before analyze_snr_and_occlusion.")
    with np.load(knn_path, allow_pickle=False) as npz:
        knn_npz = {k: npz[k] for k in npz.files}
    assert (knn_npz["sample_ids"] == df["sample_id"].to_numpy(dtype="<U24")).all(), "KNN sample_id mismatch!"

    print("2. Analyzing Phase I session-based SNR relationships with Phase II internals...")
    snr_summary = analyze_snr_internal_relationships(df, arrays, knn_npz)

    print("3. Running equal-area normalized-log-Mel CAM occlusion corroboration...")
    model, _, device = load_model(CHECKPOINT_PATH, device="cpu")
    waveforms = np.load(WAVEFORMS_PATH, mmap_mode="r", allow_pickle=False)
    occ_summary, occ_df = run_cam_input_occlusion_experiment(
        model, device, df, arrays, waveforms, batch_size=64, seed=42
    )
    occ_df.to_csv(CACHE_DIR / "cam_occlusion_results.csv", index=False)

    report = {
        "snr_to_internals_investigation": snr_summary,
        "cam_normalized_logmel_occlusion": occ_summary,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    out_path = SUMMARIES_DIR / "snr_and_occlusion_summary.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"4. Saved tracked SNR & occlusion summary to {out_path}")


if __name__ == "__main__":
    main()
