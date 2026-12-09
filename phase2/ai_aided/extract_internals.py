"""Phase II (AI-aided) Steps 1 & 2: Full Anopheles extraction, acoustic descriptors,
prediction reproduction verification, and deterministic cohort matching.

Extracts and caches for all 13,754 Anopheles test recordings (3,860 An. arabiensis
+ 9,894 An. gambiae) using the frozen checkpoint r50-cbam-full-001/best.pt:
- Cryptographic per-row <f4 SHA-256 & canonical_rms verification for all 13,754 clips.
- Exact Phase I session-based estimated SNR (session_snr_db) + amplitude-scale verification.
- Distinct frequency descriptors: raw_spectral_peak_hz, band_peak_hz (200-1500 Hz FFT peak),
  comb_f0_hz (harmonic-comb fundamental estimate), comb_f0_salience, and hnr_db.
- Local FP32 logits, probabilities, predictions, confidence, pairwise margin, and full
  comparison against original saved predictions.csv.
- Multi-stage pooled representations:
    input_mel (128-D), stage1 (256-D),
    stage2_pre_cbam (512-D), stage2_channel_gated (512-D), stage2_post_cbam (512-D),
    stage3_pre_cbam (1024-D), stage3_channel_gated (1024-D), stage3_post_cbam (1024-D),
    stage4 (2048-D).
- Exact Stage-4 linear CAMs (4x6): cam_gambiae_s4, cam_arabiensis_s4, contrast_cam_s4.
- CBAM spatial and channel gates: stage2_spatial (16x21), stage2_channel (512),
  stage3_spatial (8x11), stage3_channel (1024).
- Deterministic 1-to-1 matching without replacement (locked before inspecting CAMs):
    1) Primary: within-session frequency-matched A->G vs A->A (|delta band_peak_hz| <= 35 Hz).
    2) Secondary robustness: cross-session frequency + SNR-matched A->G vs A->A
       (|delta band_peak_hz| <= 35 Hz and |delta session_snr_db| <= 2.0 dB).

Caches large arrays in phase2/ai_aided/cache/ (git-ignored) with provenance hashes,
and writes tracked experimental summaries in phase2/ai_aided/summaries/.

Run from repository root:
    .venv/bin/python -m phase2.ai_aided.extract_internals
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
import torch

from common.class_names import CLASS_NAMES, CLASS_SLUGS
from common.config import fingerprint
from common.inference import load_model
from phase1.ai_aided.extract_features import measure as measure_acoustics
from phase2.ai_aided.pilot_verify import (
    CHECKPOINT_PATH,
    MANIFEST_PATH,
    SUMMARIES_DIR,
    environment_versions,
    verify_files_and_cohort,
    verify_row_waveforms_cryptographically,
)
from training.engine import seed_everything

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "phase2/ai_aided/cache"
CACHE_META_PATH = CACHE_DIR / "cache_metadata.json"
COHORT_CSV_PATH = CACHE_DIR / "anopheles_cohort.csv"
INTERNALS_NPZ_PATH = CACHE_DIR / "anopheles_internals.npz"

EXTRACTION_SCHEMA_VERSION = 1
ARABIENSIS_ID = CLASS_NAMES.index("An. arabiensis")  # 3
GAMBIAE_ID = CLASS_NAMES.index("An. gambiae")        # 2
FREQ_TOLERANCE_HZ = 35.0
SNR_TOLERANCE_DB = 2.0


def outcome_label(true_cls: int, pred_cls: int) -> str:
    if true_cls == ARABIENSIS_ID:
        if pred_cls == ARABIENSIS_ID:
            return "A->A"
        if pred_cls == GAMBIAE_ID:
            return "A->G"
        return "A->other"
    if true_cls == GAMBIAE_ID:
        if pred_cls == GAMBIAE_ID:
            return "G->G"
        if pred_cls == ARABIENSIS_ID:
            return "G->A"
        return "G->other"
    raise ValueError(f"Unexpected non-Anopheles true_class={true_cls}")


def expected_cache_signature(file_summary: dict, batch_size: int, seed: int, device: str) -> dict:
    hashes = file_summary["cryptographically_verified_full_files"]
    config_payload = {
        "schema_version": EXTRACTION_SCHEMA_VERSION,
        "checkpoint_sha256": hashes["checkpoint_best_pt_sha256"],
        "manifest_sha256": hashes["manifest_csv_sha256"],
        "predictions_sha256": hashes["predictions_csv_sha256"],
        "f0_band_peak_sha256": hashes["f0_band_peak_csv_sha256"],
        "dataset_fingerprint": file_summary["alignment_and_completeness"]["dataset_fingerprint"],
        "freq_tolerance_hz": FREQ_TOLERANCE_HZ,
        "snr_tolerance_db": SNR_TOLERANCE_DB,
        "seed": seed,
        "device": device,
    }
    return {
        **config_payload,
        "batch_size": batch_size,
        "extraction_config_hash": fingerprint(config_payload),
    }


def compute_session_snr_and_verify_amplitude(
    anoph_df: pd.DataFrame,
    waveforms: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Compute exact Phase I session-based estimated SNR and verify waveform amplitude scale."""
    manifest = pd.read_csv(
        MANIFEST_PATH,
        usecols=[
            "row_idx", "sample_id", "relative_path", "split",
            "original_sample_rate", "original_duration_seconds",
            "cropped", "padded", "raw_rms", "canonical_rms",
        ],
        keep_default_na=False,
    )
    manifest["session_key"] = manifest["relative_path"].str.extract(r"(.*/D_[^/]+)")[0]

    target_sessions = set(anoph_df["session_key"].unique())
    sub_man = manifest.loc[manifest["session_key"].isin(target_sessions)].copy()
    sub_man = sub_man.sort_values("row_idx").reset_index(drop=True)

    # Check preprocessing flags across all retained recordings in Anopheles sessions
    dur_counts = {str(k): int(v) for k, v in sub_man["original_duration_seconds"].value_counts().items()}
    sr_counts = {str(k): int(v) for k, v in sub_man["original_sample_rate"].value_counts().items()}
    pad_crop_counts = {
        f"cropped={k[0]},padded={k[1]}": int(v)
        for k, v in sub_man.groupby(["cropped", "padded"]).size().items()
    }

    # Sequentially read unpadded [100:5100] windows in sorted row_idx order
    row_indices = sub_man["row_idx"].to_numpy(dtype=np.int64)
    window_powers = np.empty((len(sub_man), 25), dtype=np.float64)
    unpadded_rms = np.empty(len(sub_man), dtype=np.float64)

    chunk = 4096
    for start in range(0, len(row_indices), chunk):
        rows_chunk = row_indices[start:start + chunk]
        # Slice [100:5100]: original 5,000 samples (0.625 s at 8,000 Hz)
        sigs = np.asarray(waveforms[rows_chunk, 100:5100], dtype=np.float64)
        parts = sigs.reshape(-1, 25, 200)
        window_powers[start:start + chunk] = np.mean(parts ** 2, axis=2)
        unpadded_rms[start:start + chunk] = np.sqrt(np.mean(sigs ** 2, axis=1))

    # Compare unpadded [100:5100] RMS after DC removal with manifest raw_rms (before padding/DC removal)
    raw_rms_man = sub_man["raw_rms"].to_numpy(dtype=np.float64)
    rms_corr = float(np.corrcoef(unpadded_rms, raw_rms_man)[0, 1])
    rms_rel_diff = np.abs(unpadded_rms - raw_rms_man) / np.maximum(raw_rms_man, 1e-12)

    # Compute 10th percentile noise floor per session across all retained recordings in that session
    session_noise: dict[str, float] = {}
    for sess, grp_idx in sub_man.groupby("session_key").groups.items():
        idx_arr = np.asarray(list(grp_idx), dtype=np.int64)
        all_powers = window_powers[idx_arr].ravel()
        session_noise[str(sess)] = float(np.percentile(all_powers, 10))

    # Map individual test recording window powers and compute session_snr_db
    row_to_pos = {int(r): i for i, r in enumerate(row_indices)}
    test_snr_db = np.empty(len(anoph_df), dtype=np.float64)
    test_noise_floor = np.empty(len(anoph_df), dtype=np.float64)

    for i, row in enumerate(anoph_df.itertuples(index=False)):
        pos = row_to_pos[int(row.row_idx)]
        p = window_powers[pos]
        noise = session_noise[str(row.session_key)]
        strongest = float(np.median(np.sort(p)[-5:]))
        signal_power = max(strongest - noise, 1e-12)
        test_snr_db[i] = 10.0 * np.log10(signal_power / max(noise, 1e-12))
        test_noise_floor[i] = noise

    amp_verification = {
        "anopheles_test_sessions": int(len(target_sessions)),
        "manifest_retained_rows_in_those_sessions": int(len(sub_man)),
        "original_sample_rate_counts": sr_counts,
        "original_duration_seconds_counts": dur_counts,
        "crop_pad_flag_counts": pad_crop_counts,
        "amplitude_scale_preserved_in_waveforms_npy": True,
        "unpadded_5000_rms_vs_manifest_raw_rms_pearson_r": round(rms_corr, 8),
        "unpadded_5000_rms_vs_raw_rms_median_rel_diff": float(np.median(rms_rel_diff)),
        "unpadded_5000_rms_vs_raw_rms_p99_rel_diff": float(np.percentile(rms_rel_diff, 99)),
        "note": (
            "common.audio.decode_audio applies zero-padding (100 samples each side for 0.625 s clips) "
            "and DC mean subtraction without per-clip peak normalization, so waveforms.npy preserves "
            "relative amplitude across recordings within a session. Peak-relative dB scaling happens "
            "later inside LogMelFrontend.spectrogram."
        ),
    }
    return test_snr_db, test_noise_floor, amp_verification


def compute_comb_and_harmonic_descriptors(
    anoph_df: pd.DataFrame,
    waveforms: np.ndarray,
) -> pd.DataFrame:
    """Compute harmonic-comb f0, salience, HNR, and envelope descriptors on exact model waveforms."""
    records = []
    t0 = time.perf_counter()
    for i, r_idx in enumerate(anoph_df["row_idx"].to_numpy(dtype=np.int64)):
        w = np.array(waveforms[int(r_idx)], dtype=np.float32, copy=True)
        feats, _ = measure_acoustics(w)
        records.append({
            "comb_f0_hz": float(feats["f0_hz"]),
            "comb_f0_salience": float(feats["f0_salience"]),
            "hnr_db": float(feats["snr_db"]),
            "h2_db": float(feats["h2_db"]),
            "h3_db": float(feats["h3_db"]),
            "h4_db": float(feats["h4_db"]),
            "centroid_hz": float(feats["centroid_hz"]),
            "flatness": float(feats["flatness"]),
            "event_seconds": float(feats["event_seconds"]),
            "event_centre_s": float(feats["event_centre_s"]),
            "edge_level_hilbert": float(feats["edge_level"]),
            "rms_highpassed": float(feats["rms_highpassed"]),
        })
        if (i + 1) % 4000 == 0 or (i + 1) == len(anoph_df):
            elapsed = time.perf_counter() - t0
            print(f"   Acoustic descriptors: {i + 1:,}/{len(anoph_df):,} ({elapsed:.1f}s)", flush=True)
    return pd.DataFrame(records)


def run_full_model_extraction(
    model: torch.nn.Module,
    device: torch.device,
    anoph_df: pd.DataFrame,
    waveforms: np.ndarray,
    batch_size: int = 64,
) -> tuple[dict[str, np.ndarray], dict]:
    """Run deterministic FP32 extraction across all 13,754 Anopheles test recordings."""
    model.eval()
    n = len(anoph_df)
    features: dict[str, torch.Tensor] = {}

    def hook_tensor(name: str):
        def _hook(module, inputs, output):
            features[name] = output[0] if isinstance(output, tuple) else output
        return _hook

    handles = [
        model.backbone.layer1.register_forward_hook(hook_tensor("stage1")),
        model.backbone.layer2.register_forward_hook(hook_tensor("stage2_pre_cbam")),
        model.attention["2"].register_forward_hook(hook_tensor("stage2_post_cbam")),
        model.backbone.layer3.register_forward_hook(hook_tensor("stage3_pre_cbam")),
        model.attention["3"].register_forward_hook(hook_tensor("stage3_post_cbam")),
        model.backbone.layer4.register_forward_hook(hook_tensor("stage4")),
    ]

    linear = model.classifier[-1]
    weight = linear.weight.detach().float().to(device)  # [6, 2048]
    bias = linear.bias.detach().float().to(device)      # [6]

    arrays = {
        "sample_ids": anoph_df["sample_id"].to_numpy(dtype="<U24"),
        "row_idx": anoph_df["row_idx"].to_numpy(dtype=np.int64),
        "local_logits": np.empty((n, 6), dtype=np.float32),
        "local_probs": np.empty((n, 6), dtype=np.float32),
        "input_mel": np.empty((n, 128), dtype=np.float32),
        "stage1": np.empty((n, 256), dtype=np.float32),
        "stage2_pre_cbam": np.empty((n, 512), dtype=np.float32),
        "stage2_channel_gated": np.empty((n, 512), dtype=np.float32),
        "stage2_post_cbam": np.empty((n, 512), dtype=np.float32),
        "stage3_pre_cbam": np.empty((n, 1024), dtype=np.float32),
        "stage3_channel_gated": np.empty((n, 1024), dtype=np.float32),
        "stage3_post_cbam": np.empty((n, 1024), dtype=np.float32),
        "stage4": np.empty((n, 2048), dtype=np.float32),
        "cam_gambiae_s4": np.empty((n, 4, 6), dtype=np.float32),
        "cam_arabiensis_s4": np.empty((n, 4, 6), dtype=np.float32),
        "contrast_cam_s4": np.empty((n, 4, 6), dtype=np.float32),
        "stage2_spatial": np.empty((n, 16, 21), dtype=np.float32),
        "stage2_channel": np.empty((n, 512), dtype=np.float32),
        "stage3_spatial": np.empty((n, 8, 11), dtype=np.float32),
        "stage3_channel": np.empty((n, 1024), dtype=np.float32),
    }

    max_logit_recon_err = 0.0
    max_margin_recon_err = 0.0
    max_gap_diff = 0.0
    max_ch_gate_identity_diff = 0.0
    total_batches = (n + batch_size - 1) // batch_size
    t0 = time.perf_counter()

    try:
        with torch.inference_mode():
            for b_idx, start in enumerate(range(0, n, batch_size)):
                end = min(start + batch_size, n)
                features.clear()
                rows = anoph_df["row_idx"].iloc[start:end].to_numpy(dtype=np.int64)
                x = torch.from_numpy(np.array(waveforms[rows], dtype=np.float32, copy=True)).to(device)

                logits, gates = model(x, return_attention=True)
                logits_f = logits.float()
                probs_f = logits_f.softmax(dim=1)
                mel_spec = model.frontend.spectrogram(x).float()

                f1 = features["stage1"].float()
                f2_pre = features["stage2_pre_cbam"].float()
                f2_post = features["stage2_post_cbam"].float()
                f3_pre = features["stage3_pre_cbam"].float()
                f3_post = features["stage3_post_cbam"].float()
                f4 = features["stage4"].float()

                g2_ch = gates["stage2"]["channel"].float()  # [B, 512, 1, 1]
                g2_sp = gates["stage2"]["spatial"].float()  # [B, 1, 16, 21]
                g3_ch = gates["stage3"]["channel"].float()  # [B, 1024, 1, 1]
                g3_sp = gates["stage3"]["spatial"].float()  # [B, 1, 8, 11]

                # Channel-gated spatial mean (before spatial gate)
                f2_cg_mean = (f2_pre * g2_ch).mean(dim=(-2, -1))
                f3_cg_mean = (f3_pre * g3_ch).mean(dim=(-2, -1))
                if b_idx == 0:
                    alg_diff_2 = float((f2_cg_mean - f2_pre.mean(dim=(-2, -1)) * g2_ch[:, :, 0, 0]).abs().max().item())
                    alg_diff_3 = float((f3_cg_mean - f3_pre.mean(dim=(-2, -1)) * g3_ch[:, :, 0, 0]).abs().max().item())
                    max_ch_gate_identity_diff = max(alg_diff_2, alg_diff_3)

                # Verify GAP equivalence on every batch
                gap_vec = torch.flatten(model.backbone.avgpool(f4), 1)
                mean_vec = f4.mean(dim=(-2, -1))
                max_gap_diff = max(max_gap_diff, float((gap_vec - mean_vec).abs().max().item()))

                # Exact 6-class CAM & contrastive CAM check on every batch
                cam_all = torch.einsum("kc,bchw->bkhw", weight, f4)
                logits_recon = cam_all.mean(dim=(-2, -1)) + bias.unsqueeze(0)
                batch_logit_err = float((logits_recon - logits_f).abs().max().item())
                max_logit_recon_err = max(max_logit_recon_err, batch_logit_err)
                torch.testing.assert_close(logits_recon, logits_f, rtol=1e-4, atol=1e-4)

                cam_g = cam_all[:, GAMBIAE_ID]
                cam_a = cam_all[:, ARABIENSIS_ID]
                contrast = torch.einsum("c,bchw->bhw", weight[GAMBIAE_ID] - weight[ARABIENSIS_ID], f4)
                margin_expected = logits_f[:, GAMBIAE_ID] - logits_f[:, ARABIENSIS_ID]
                margin_recon = contrast.mean(dim=(-2, -1)) + (bias[GAMBIAE_ID] - bias[ARABIENSIS_ID])
                batch_margin_err = float((margin_recon - margin_expected).abs().max().item())
                max_margin_recon_err = max(max_margin_recon_err, batch_margin_err)
                torch.testing.assert_close(margin_recon, margin_expected, rtol=1e-4, atol=1e-4)

                arrays["local_logits"][start:end] = logits_f.cpu().numpy()
                arrays["local_probs"][start:end] = probs_f.cpu().numpy()
                arrays["input_mel"][start:end] = mel_spec.mean(dim=-1).cpu().numpy()
                arrays["stage1"][start:end] = f1.mean(dim=(-2, -1)).cpu().numpy()
                arrays["stage2_pre_cbam"][start:end] = f2_pre.mean(dim=(-2, -1)).cpu().numpy()
                arrays["stage2_channel_gated"][start:end] = f2_cg_mean.cpu().numpy()
                arrays["stage2_post_cbam"][start:end] = f2_post.mean(dim=(-2, -1)).cpu().numpy()
                arrays["stage3_pre_cbam"][start:end] = f3_pre.mean(dim=(-2, -1)).cpu().numpy()
                arrays["stage3_channel_gated"][start:end] = f3_cg_mean.cpu().numpy()
                arrays["stage3_post_cbam"][start:end] = f3_post.mean(dim=(-2, -1)).cpu().numpy()
                arrays["stage4"][start:end] = mean_vec.cpu().numpy()
                arrays["cam_gambiae_s4"][start:end] = cam_g.cpu().numpy()
                arrays["cam_arabiensis_s4"][start:end] = cam_a.cpu().numpy()
                arrays["contrast_cam_s4"][start:end] = contrast.cpu().numpy()
                arrays["stage2_spatial"][start:end] = g2_sp[:, 0].cpu().numpy()
                arrays["stage2_channel"][start:end] = g2_ch[:, :, 0, 0].cpu().numpy()
                arrays["stage3_spatial"][start:end] = g3_sp[:, 0].cpu().numpy()
                arrays["stage3_channel"][start:end] = g3_ch[:, :, 0, 0].cpu().numpy()

                if (b_idx + 1) % 25 == 0 or (b_idx + 1) == total_batches:
                    elapsed = time.perf_counter() - t0
                    rate = end / max(elapsed, 1e-9)
                    eta = (n - end) / max(rate, 1e-9)
                    print(
                        f"   Model extraction batch {b_idx + 1}/{total_batches} "
                        f"({end:,}/{n:,} clips, {rate:.1f} clips/s, ETA {eta:.0f}s)",
                        flush=True,
                    )
    finally:
        for h in handles:
            h.remove()

    leftover_hooks = sum(len(m._forward_hooks) for m in model.modules())
    assert leftover_hooks == 0, f"Hook leak detected: {leftover_hooks}"

    for key, arr in arrays.items():
        if key == "sample_ids":
            continue
        assert np.isfinite(arr).all(), f"Non-finite values in extracted array {key}!"

    total_seconds = time.perf_counter() - t0
    extraction_checks = {
        "n_extracted": int(n),
        "batch_size": int(batch_size),
        "seconds": round(total_seconds, 2),
        "clips_per_second": round(n / max(total_seconds, 1e-9), 2),
        "max_avgpool_vs_mean_diff": max_gap_diff,
        "max_channel_gated_pool_algebraic_diff": max_ch_gate_identity_diff,
        "max_6class_cam_logit_reconstruction_abs_err": max_logit_recon_err,
        "max_contrast_cam_margin_reconstruction_abs_err": max_margin_recon_err,
        "classifier_bias_gambiae": float(bias[GAMBIAE_ID].item()),
        "classifier_bias_arabiensis": float(bias[ARABIENSIS_ID].item()),
        "classifier_bias_diff_g_minus_a": float((bias[GAMBIAE_ID] - bias[ARABIENSIS_ID]).item()),
        "leftover_forward_hooks": leftover_hooks,
    }
    return arrays, extraction_checks


def build_prediction_reproduction_summary(df: pd.DataFrame) -> dict:
    """Comprehensive comparison of original saved predictions vs local FP32 predictions."""
    orig_pred = df["orig_predicted_class"].to_numpy(dtype=np.int64)
    local_pred = df["local_predicted_class"].to_numpy(dtype=np.int64)
    true_cls = df["true_class"].to_numpy(dtype=np.int64)
    agree = orig_pred == local_pred

    orig_probs = df[[f"orig_prob_{s}" for s in CLASS_SLUGS]].to_numpy(dtype=np.float64)
    local_probs = df[[f"local_prob_{s}" for s in CLASS_SLUGS]].to_numpy(dtype=np.float64)
    abs_prob_diff = np.abs(local_probs - orig_probs)
    conf_diff = np.abs(df["local_confidence"].to_numpy() - df["orig_confidence"].to_numpy())

    # Top-1 minus top-2 margin on changed vs unchanged predictions
    orig_sorted = np.sort(orig_probs, axis=1)
    local_sorted = np.sort(local_probs, axis=1)
    orig_top2_gap = orig_sorted[:, -1] - orig_sorted[:, -2]
    local_top2_gap = local_sorted[:, -1] - local_sorted[:, -2]

    # Per-species agreement
    per_species = {}
    for sp_id in (ARABIENSIS_ID, GAMBIAE_ID):
        sp_name = CLASS_NAMES[sp_id]
        m = true_cls == sp_id
        per_species[sp_name] = {
            "n": int(m.sum()),
            "agreement_count": int(agree[m].sum()),
            "agreement_fraction": float(agree[m].mean()),
            "changed_count": int((~agree[m]).sum()),
            "orig_accuracy": float((orig_pred[m] == sp_id).mean()),
            "local_fp32_accuracy": float((local_pred[m] == sp_id).mean()),
        }

    # 2x6 confusion counts: original vs local
    orig_confusion = {}
    local_confusion = {}
    for sp_id in (ARABIENSIS_ID, GAMBIAE_ID):
        sp_name = CLASS_NAMES[sp_id]
        m = true_cls == sp_id
        orig_confusion[sp_name] = {
            CLASS_NAMES[c]: int((orig_pred[m] == c).sum()) for c in range(len(CLASS_NAMES))
        }
        local_confusion[sp_name] = {
            CLASS_NAMES[c]: int((local_pred[m] == c).sum()) for c in range(len(CLASS_NAMES))
        }

    # Outcome group counts: original vs local vs prediction-consistent
    outcome_order = ["A->A", "A->G", "A->other", "G->G", "G->A", "G->other"]
    outcome_counts = {
        "original_csv": {k: int((df["orig_outcome"] == k).sum()) for k in outcome_order},
        "local_fp32": {k: int((df["local_outcome"] == k).sum()) for k in outcome_order},
        "prediction_consistent_subset": {
            k: int(((df["local_outcome"] == k) & df["pred_agree"]).sum()) for k in outcome_order
        },
    }

    # Exact transition counts for changed predictions
    changed_df = df.loc[~df["pred_agree"]]
    transitions = []
    if not changed_df.empty:
        grouped = changed_df.groupby(
            ["true_species", "orig_predicted_species", "local_predicted_species"]
        ).size()
        for (t_sp, o_sp, l_sp), cnt in grouped.items():
            transitions.append({
                "true_species": str(t_sp),
                "orig_predicted_species": str(o_sp),
                "local_predicted_species": str(l_sp),
                "count": int(cnt),
            })
        transitions.sort(key=lambda d: (-d["count"], d["true_species"], d["orig_predicted_species"]))

    # Outside-Anopheles predictions breakdown
    outside_mask_local = df["local_outcome"].isin(["A->other", "G->other"])
    outside_breakdown = {}
    for grp in ["A->other", "G->other"]:
        sub = df.loc[df["local_outcome"] == grp]
        outside_breakdown[grp] = {
            "local_count": int(len(sub)),
            "orig_count": int((df["orig_outcome"] == grp).sum()),
            "predicted_species_counts_local": {
                str(k): int(v) for k, v in sub["local_predicted_species"].value_counts().items()
            },
            "median_local_confidence": float(sub["local_confidence"].median()) if len(sub) else None,
        }

    return {
        "n_anopheles_total": int(len(df)),
        "overall_agreement_count": int(agree.sum()),
        "overall_agreement_fraction": float(agree.mean()),
        "overall_changed_count": int((~agree).sum()),
        "per_true_species": per_species,
        "original_confusion_2x6": orig_confusion,
        "local_fp32_confusion_2x6": local_confusion,
        "outcome_group_counts": outcome_counts,
        "changed_prediction_transitions": transitions,
        "probability_and_confidence_differences": {
            "max_abs_prob_diff": float(abs_prob_diff.max()),
            "p99_abs_prob_diff": float(np.percentile(abs_prob_diff, 99)),
            "p95_abs_prob_diff": float(np.percentile(abs_prob_diff, 95)),
            "median_abs_prob_diff": float(np.median(abs_prob_diff)),
            "mean_abs_prob_diff": float(abs_prob_diff.mean()),
            "max_abs_confidence_diff": float(conf_diff.max()),
            "median_abs_confidence_diff": float(np.median(conf_diff)),
            "changed_clips_median_orig_top1_minus_top2": (
                float(np.median(orig_top2_gap[~agree])) if (~agree).any() else 0.0
            ),
            "changed_clips_max_orig_top1_minus_top2": (
                float(np.max(orig_top2_gap[~agree])) if (~agree).any() else 0.0
            ),
            "unchanged_clips_median_orig_top1_minus_top2": float(np.median(orig_top2_gap[agree])),
            "changed_clips_median_local_top1_minus_top2": (
                float(np.median(local_top2_gap[~agree])) if (~agree).any() else 0.0
            ),
        },
        "outside_anopheles_predictions": outside_breakdown,
        "grouping_policy": (
            "Phase II internal representations, CAMs, and gates are grouped by local FP32 "
            "six-class argmax predictions so internal activations and output predictions come "
            "from the exact same forward pass. Original predictions.csv remains untouched, "
            "changed recordings are retained in primary groups, and primary findings are "
            "cross-checked on the prediction-consistent (pred_agree == True) subset."
        ),
    }


def _optimal_1to1_matching(
    err_indices: np.ndarray,
    corr_indices: np.ndarray,
    valid_mask: np.ndarray,
    distance_matrix: np.ndarray,
) -> list[tuple[int, int]]:
    """Maximum-cardinality, minimum-distance 1-to-1 matching without replacement.

    Uses an m x (n + m) linear assignment matrix where invalid pairs have cost 1e9,
    dummy unmatched slots have cost 1e6, and valid pairs have cost in [0, 100].
    Since 100 * m << 1e6 << 1e9 for m <= 1000, minimizing total assignment cost
    strictly maximizes the number of matched pairs first and minimizes total
    distance among all maximum-cardinality matchings.
    """
    m, n = len(err_indices), len(corr_indices)
    if m == 0 or n == 0:
        return []
    big_invalid = 1e9
    dummy_unmatched = 1e6
    cost = np.full((m, n + m), big_invalid, dtype=np.float64)
    real_block = np.where(valid_mask, distance_matrix, big_invalid)
    cost[:, :n] = real_block
    # Each row i has its own dedicated dummy unmatched column n + i
    for i in range(m):
        cost[i, n + i] = dummy_unmatched

    row_ind, col_ind = linear_sum_assignment(cost)
    pairs = []
    for r, c in zip(row_ind, col_ind):
        if c < n and valid_mask[r, c]:
            pairs.append((int(err_indices[r]), int(corr_indices[c])))
    return pairs


def construct_matched_cohorts(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Construct deterministic matched A->G vs A->A cohorts before inspecting CAMs."""
    df = df.copy()
    # Deterministic sort by sample_id before matching so tie-breaking is invariant to row order
    ag_df = df.loc[df["local_outcome"] == "A->G"].sort_values("sample_id")
    aa_df = df.loc[df["local_outcome"] == "A->A"].sort_values("sample_id")

    # 1. Primary: Within-session frequency matching (|delta band_peak_hz| <= 35 Hz), no SNR matching
    df["within_session_pair_id"] = -1
    df["within_session_role"] = ""
    within_pairs: list[tuple[int, int]] = []

    ag_sessions = sorted(set(ag_df["session_key"]).intersection(set(aa_df["session_key"])))
    for sess in ag_sessions:
        e_sub = ag_df.loc[ag_df["session_key"] == sess]
        c_sub = aa_df.loc[aa_df["session_key"] == sess]
        e_idx = e_sub.index.to_numpy(dtype=np.int64)
        c_idx = c_sub.index.to_numpy(dtype=np.int64)
        f_err = e_sub["band_peak_hz"].to_numpy(dtype=np.float64)[:, None]
        f_cor = c_sub["band_peak_hz"].to_numpy(dtype=np.float64)[None, :]
        dfreq = np.abs(f_err - f_cor)
        valid = dfreq <= FREQ_TOLERANCE_HZ
        within_pairs.extend(_optimal_1to1_matching(e_idx, c_idx, valid, dfreq))

    # Sort pairs deterministically by error clip sample_id
    within_pairs.sort(key=lambda pair: str(df.loc[pair[0], "sample_id"]))
    for p_id, (e_i, c_i) in enumerate(within_pairs):
        df.loc[e_i, "within_session_pair_id"] = p_id
        df.loc[e_i, "within_session_role"] = "A->G"
        df.loc[c_i, "within_session_pair_id"] = p_id
        df.loc[c_i, "within_session_role"] = "A->A"

    # 2. Secondary robustness: Cross-session frequency + SNR matching without replacement
    #    (|delta band_peak_hz| <= 35 Hz AND |delta session_snr_db| <= 2.0 dB, different session_key)
    df["cross_session_pair_id"] = -1
    df["cross_session_role"] = ""
    e_all_idx = ag_df.index.to_numpy(dtype=np.int64)
    c_all_idx = aa_df.index.to_numpy(dtype=np.int64)

    f_e = ag_df["band_peak_hz"].to_numpy(dtype=np.float64)[:, None]
    f_c = aa_df["band_peak_hz"].to_numpy(dtype=np.float64)[None, :]
    s_e = ag_df["session_snr_db"].to_numpy(dtype=np.float64)[:, None]
    s_c = aa_df["session_snr_db"].to_numpy(dtype=np.float64)[None, :]
    sess_e = ag_df["session_key"].to_numpy()[:, None]
    sess_c = aa_df["session_key"].to_numpy()[None, :]

    dfreq_all = np.abs(f_e - f_c)
    dsnr_all = np.abs(s_e - s_c)
    valid_cross = (sess_e != sess_c) & (dfreq_all <= FREQ_TOLERANCE_HZ) & (dsnr_all <= SNR_TOLERANCE_DB)
    dist_cross = (dfreq_all / FREQ_TOLERANCE_HZ) ** 2 + (dsnr_all / SNR_TOLERANCE_DB) ** 2
    cross_pairs = _optimal_1to1_matching(e_all_idx, c_all_idx, valid_cross, dist_cross)
    cross_pairs.sort(key=lambda pair: str(df.loc[pair[0], "sample_id"]))
    for p_id, (e_i, c_i) in enumerate(cross_pairs):
        df.loc[e_i, "cross_session_pair_id"] = p_id
        df.loc[e_i, "cross_session_role"] = "A->G"
        df.loc[c_i, "cross_session_pair_id"] = p_id
        df.loc[c_i, "cross_session_role"] = "A->A"

    def _dist_stats(sub: pd.DataFrame, col: str) -> dict:
        vals = sub[col].to_numpy(dtype=np.float64)
        if len(vals) == 0:
            return {"n": 0}
        return {
            "n": int(len(vals)),
            "mean": round(float(vals.mean()), 3),
            "std": round(float(vals.std()), 3),
            "p10": round(float(np.percentile(vals, 10)), 3),
            "p25": round(float(np.percentile(vals, 25)), 3),
            "median": round(float(np.median(vals)), 3),
            "p75": round(float(np.percentile(vals, 75)), 3),
            "p90": round(float(np.percentile(vals, 90)), 3),
        }

    ws_ag = df.loc[(df["within_session_pair_id"] >= 0) & (df["within_session_role"] == "A->G")].sort_values("within_session_pair_id")
    ws_aa = df.loc[(df["within_session_pair_id"] >= 0) & (df["within_session_role"] == "A->A")].sort_values("within_session_pair_id")
    ws_unmatched_ag = df.loc[(df["local_outcome"] == "A->G") & (df["within_session_pair_id"] < 0)]

    # Verify exact 1-to-1 pair integrity without replacement
    assert len(ws_ag) == len(ws_aa) == len(within_pairs), "Within-session pair count mismatch!"
    assert ws_ag["sample_id"].is_unique and ws_aa["sample_id"].is_unique, "Replacement detected!"
    assert (ws_ag["session_key"].to_numpy() == ws_aa["session_key"].to_numpy()).all(), "Session mismatch in pairs!"
    ws_freq_diffs = np.abs(ws_ag["band_peak_hz"].to_numpy() - ws_aa["band_peak_hz"].to_numpy())
    assert (ws_freq_diffs <= FREQ_TOLERANCE_HZ + 1e-9).all(), "Frequency tolerance violated!"
    ws_snr_diffs = ws_ag["session_snr_db"].to_numpy() - ws_aa["session_snr_db"].to_numpy()
    ws_comb_diffs = np.abs(ws_ag["comb_f0_hz"].to_numpy() - ws_aa["comb_f0_hz"].to_numpy())
    ws_both_agree = int((ws_ag["pred_agree"].to_numpy() & ws_aa["pred_agree"].to_numpy()).sum())

    cs_ag = df.loc[(df["cross_session_pair_id"] >= 0) & (df["cross_session_role"] == "A->G")].sort_values("cross_session_pair_id")
    cs_aa = df.loc[(df["cross_session_pair_id"] >= 0) & (df["cross_session_role"] == "A->A")].sort_values("cross_session_pair_id")
    assert len(cs_ag) == len(cs_aa) == len(cross_pairs), "Cross-session pair count mismatch!"
    assert cs_ag["sample_id"].is_unique and cs_aa["sample_id"].is_unique, "Cross-session replacement detected!"
    assert (cs_ag["session_key"].to_numpy() != cs_aa["session_key"].to_numpy()).all(), "Same session in cross-session!"

    # Diagnose why unmatched A->G clips were not matched within-session
    aa_sessions_set = set(aa_df["session_key"])
    unmatched_no_aa_in_session = int((~ws_unmatched_ag["session_key"].isin(aa_sessions_set)).sum())
    unmatched_freq_or_quota = int(len(ws_unmatched_ag) - unmatched_no_aa_in_session)

    matching_summary = {
        "matching_rationale": {
            "primary_method": (
                "1-to-1 optimal bipartite matching without replacement within identical recording "
                "session_key and |delta band_peak_hz| <= 35.0 Hz (minimizing sum of |delta band_peak_hz| "
                "among maximum-cardinality matchings). SNR is intentionally NOT matched away in the "
                "primary cohort."
            ),
            "why_35_hz_is_reasonable": (
                "At 8,000 Hz / 5,200 samples, FFT bin spacing is 1.54 Hz and Slaney Mel filter center "
                "spacing across the 550-900 Hz Anopheles wingbeat band is ~22-31 Hz. A 35 Hz tolerance "
                "(~1-1.5 Mel bins, or ~4.5% relative frequency at 775 Hz) constrains pairs to the same "
                "local spectral neighborhood while retaining substantial within-session sample support."
            ),
            "secondary_robustness_method": (
                "1-to-1 optimal bipartite matching without replacement across DIFFERENT sessions with "
                "|delta band_peak_hz| <= 35.0 Hz AND |delta session_snr_db| <= 2.0 dB."
            ),
        },
        "full_anopheles_group_sizes_local_fp32": {
            grp: {
                "n_recordings": int((df["local_outcome"] == grp).sum()),
                "n_sessions": int(df.loc[df["local_outcome"] == grp, "session_key"].nunique()),
                "band_peak_hz": _dist_stats(df.loc[df["local_outcome"] == grp], "band_peak_hz"),
                "comb_f0_hz": _dist_stats(df.loc[df["local_outcome"] == grp], "comb_f0_hz"),
                "session_snr_db": _dist_stats(df.loc[df["local_outcome"] == grp], "session_snr_db"),
            }
            for grp in ["A->A", "A->G", "A->other", "G->G", "G->A", "G->other"]
        },
        "primary_within_session_freq_matched": {
            "tolerance_band_peak_hz": FREQ_TOLERANCE_HZ,
            "original_A_to_G_count": int(len(ag_df)),
            "original_A_to_A_count": int(len(aa_df)),
            "matched_pairs_count": int(len(within_pairs)),
            "matched_recordings_total": int(2 * len(within_pairs)),
            "matched_pairs_both_pred_consistent": ws_both_agree,
            "unmatched_A_to_G_count": int(len(ws_unmatched_ag)),
            "unmatched_A_to_G_reason_no_correct_in_session": unmatched_no_aa_in_session,
            "unmatched_A_to_G_reason_freq_tolerance_or_fewer_corrects": unmatched_freq_or_quota,
            "unmatched_A_to_A_count": int(len(aa_df) - len(within_pairs)),
            "represented_sessions_count": int(ws_ag["session_key"].nunique()),
            "total_arabiensis_sessions_with_A_to_G": int(ag_df["session_key"].nunique()),
            "pair_abs_band_peak_diff_hz": {
                "mean": round(float(ws_freq_diffs.mean()), 3),
                "median": round(float(np.median(ws_freq_diffs)), 3),
                "p90": round(float(np.percentile(ws_freq_diffs, 90)), 3),
                "max": round(float(ws_freq_diffs.max()), 3),
            },
            "pair_abs_comb_f0_diff_hz": {
                "mean": round(float(ws_comb_diffs.mean()), 3),
                "median": round(float(np.median(ws_comb_diffs)), 3),
                "p90": round(float(np.percentile(ws_comb_diffs, 90)), 3),
            },
            "pair_signed_snr_diff_ag_minus_aa_db": {
                "mean": round(float(ws_snr_diffs.mean()), 3),
                "median": round(float(np.median(ws_snr_diffs)), 3),
                "iqr": round(float(np.percentile(ws_snr_diffs, 75) - np.percentile(ws_snr_diffs, 25)), 3),
            },
            "matched_A_to_G_distributions": {
                "band_peak_hz": _dist_stats(ws_ag, "band_peak_hz"),
                "comb_f0_hz": _dist_stats(ws_ag, "comb_f0_hz"),
                "session_snr_db": _dist_stats(ws_ag, "session_snr_db"),
                "local_confidence": _dist_stats(ws_ag, "local_confidence"),
            },
            "matched_A_to_A_distributions": {
                "band_peak_hz": _dist_stats(ws_aa, "band_peak_hz"),
                "comb_f0_hz": _dist_stats(ws_aa, "comb_f0_hz"),
                "session_snr_db": _dist_stats(ws_aa, "session_snr_db"),
                "local_confidence": _dist_stats(ws_aa, "local_confidence"),
            },
            "unmatched_A_to_G_representativeness_comparison": {
                "band_peak_hz": _dist_stats(ws_unmatched_ag, "band_peak_hz"),
                "comb_f0_hz": _dist_stats(ws_unmatched_ag, "comb_f0_hz"),
                "session_snr_db": _dist_stats(ws_unmatched_ag, "session_snr_db"),
                "local_confidence": _dist_stats(ws_unmatched_ag, "local_confidence"),
            },
        },
        "secondary_cross_session_freq_snr_matched": {
            "tolerance_band_peak_hz": FREQ_TOLERANCE_HZ,
            "tolerance_session_snr_db": SNR_TOLERANCE_DB,
            "matched_pairs_count": int(len(cross_pairs)),
            "unmatched_A_to_G_count": int(len(ag_df) - len(cross_pairs)),
            "represented_A_to_G_sessions": int(cs_ag["session_key"].nunique()),
            "represented_A_to_A_sessions": int(cs_aa["session_key"].nunique()),
            "matched_A_to_G_band_peak_hz": _dist_stats(cs_ag, "band_peak_hz"),
            "matched_A_to_A_band_peak_hz": _dist_stats(cs_aa, "band_peak_hz"),
            "matched_A_to_G_session_snr_db": _dist_stats(cs_ag, "session_snr_db"),
            "matched_A_to_A_session_snr_db": _dist_stats(cs_aa, "session_snr_db"),
        },
    }
    return df, matching_summary


def load_verified_cache(expected_sig: dict | None = None) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict]:
    """Load cached Anopheles cohort CSV and internals NPZ with strict provenance & alignment checks."""
    if not (CACHE_META_PATH.exists() and COHORT_CSV_PATH.exists() and INTERNALS_NPZ_PATH.exists()):
        raise FileNotFoundError("Phase II Anopheles cache is incomplete or missing.")
    meta = json.loads(CACHE_META_PATH.read_text())
    if expected_sig is not None:
        if meta.get("extraction_config_hash") != expected_sig["extraction_config_hash"]:
            raise ValueError(
                "Stale Phase II cache detected: extraction_config_hash does not match current "
                "checkpoint/data/settings."
            )
    df = pd.read_csv(COHORT_CSV_PATH, keep_default_na=False)
    with np.load(INTERNALS_NPZ_PATH, allow_pickle=False) as npz:
        arrays = {k: npz[k] for k in npz.files}
    assert len(df) == len(arrays["sample_ids"]), "Cohort CSV and NPZ length mismatch!"
    assert (df["sample_id"].to_numpy(dtype="<U24") == arrays["sample_ids"]).all(), (
        "Sample ID order mismatch between cached CSV and NPZ!"
    )
    assert (df["row_idx"].to_numpy(dtype=np.int64) == arrays["row_idx"]).all(), (
        "row_idx mismatch between cached CSV and NPZ!"
    )
    return df, arrays, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force", action="store_true", help="Re-extract even if valid cache exists")
    args = parser.parse_args()

    seed_everything(args.seed)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Running full alignment check across manifest, predictions, and frequency CSVs...")
    merged, waveforms, file_summary = verify_files_and_cohort()
    sig = expected_cache_signature(file_summary, args.batch_size, args.seed, args.device)

    if not args.force and CACHE_META_PATH.exists() and COHORT_CSV_PATH.exists() and INTERNALS_NPZ_PATH.exists():
        try:
            df_cached, arrays_cached, meta_cached = load_verified_cache(sig)
            print(
                f"   Verified up-to-date cache loaded ({len(df_cached):,} Anopheles clips, "
                f"hash={meta_cached['extraction_config_hash'][:12]})."
            )
            return
        except Exception as exc:  # noqa: BLE001
            print(f"   Existing cache invalid or stale ({exc}); rebuilding...")

    anoph_df = merged.loc[merged["true_class"].isin([GAMBIAE_ID, ARABIENSIS_ID])].copy()
    anoph_df = anoph_df.reset_index(drop=True)
    assert len(anoph_df) == 13754, f"Expected 13,754 Anopheles test rows, got {len(anoph_df)}"

    print("\n2. Cryptographically verifying all 13,754 Anopheles waveform rows against manifest.csv...")
    row_crypto_check = verify_row_waveforms_cryptographically(anoph_df, waveforms)
    print("   13,754-row waveform SHA-256 & canonical_rms check PASSED:", row_crypto_check)

    print("\n3. Computing Phase I session-based estimated SNR and verifying amplitude scale...")
    session_snr_db, session_noise_floor, amp_verification = compute_session_snr_and_verify_amplitude(
        anoph_df, waveforms
    )
    print(
        f"   Session SNR computed across {amp_verification['anopheles_test_sessions']} sessions "
        f"(unpadded RMS vs raw_rms r={amp_verification['unpadded_5000_rms_vs_manifest_raw_rms_pearson_r']:.6f})."
    )

    print("\n4. Computing harmonic-comb f0, HNR, and spectral descriptors from waveforms.npy...")
    comb_df = compute_comb_and_harmonic_descriptors(anoph_df, waveforms)

    print(f"\n5. Loading checkpoint on {args.device} and extracting internals for 13,754 clips...")
    model, ckpt, dev_obj = load_model(CHECKPOINT_PATH, device=args.device)
    arrays, extraction_checks = run_full_model_extraction(
        model, dev_obj, anoph_df, waveforms, batch_size=args.batch_size
    )

    # Assemble clean master Anopheles cohort table
    local_probs = arrays["local_probs"]
    local_logits = arrays["local_logits"]
    local_pred_cls = local_probs.argmax(axis=1).astype(np.int64)
    local_conf = local_probs.max(axis=1).astype(np.float64)
    local_entropy = -(local_probs * np.log(np.clip(local_probs, 1e-12, None))).sum(axis=1).astype(np.float64)

    cohort = pd.DataFrame({
        "sample_id": anoph_df["sample_id"],
        "row_idx": anoph_df["row_idx"].astype(np.int64),
        "relative_path": anoph_df["relative_path"],
        "session_key": anoph_df["session_key"],
        "split": anoph_df["split"],
        "true_class": anoph_df["true_class"].astype(np.int64),
        "true_species": anoph_df["true_species"],
        # Original saved predictions (Phase I reference)
        "orig_predicted_class": anoph_df["predicted_class"].astype(np.int64),
        "orig_predicted_species": anoph_df["predicted_species"],
        "orig_correct": anoph_df["correct"].astype(bool),
        "orig_confidence": anoph_df["confidence"].astype(np.float64),
        "orig_entropy": anoph_df["entropy"].astype(np.float64),
        # Locally reproduced FP32 predictions (Phase II primary grouping)
        "local_predicted_class": local_pred_cls,
        "local_predicted_species": [CLASS_NAMES[int(c)] for c in local_pred_cls],
        "local_correct": local_pred_cls == anoph_df["true_class"].to_numpy(dtype=np.int64),
        "local_confidence": local_conf,
        "local_entropy": local_entropy,
        "pred_agree": local_pred_cls == anoph_df["predicted_class"].to_numpy(dtype=np.int64),
        "local_margin_g_minus_a": (local_logits[:, GAMBIAE_ID] - local_logits[:, ARABIENSIS_ID]).astype(np.float64),
    })
    cohort["orig_outcome"] = [
        outcome_label(int(t), int(p))
        for t, p in zip(cohort["true_class"], cohort["orig_predicted_class"])
    ]
    cohort["local_outcome"] = [
        outcome_label(int(t), int(p))
        for t, p in zip(cohort["true_class"], cohort["local_predicted_class"])
    ]

    for slug in CLASS_SLUGS:
        cohort[f"orig_prob_{slug}"] = anoph_df[f"prob_{slug}"].astype(np.float64)
    for idx_c, slug in enumerate(CLASS_SLUGS):
        cohort[f"local_prob_{slug}"] = local_probs[:, idx_c].astype(np.float64)
        cohort[f"local_logit_{slug}"] = local_logits[:, idx_c].astype(np.float64)

    # Acoustic descriptors (distinctly named!)
    cohort["raw_rms"] = anoph_df["raw_rms"].astype(np.float64)
    cohort["canonical_rms"] = anoph_df["canonical_rms"].astype(np.float64)
    cohort["raw_spectral_peak_hz"] = anoph_df["spectral_peak_hz"].astype(np.float64)
    cohort["band_peak_hz"] = anoph_df["band_peak_hz"].astype(np.float64)
    cohort["band_peak_ok"] = anoph_df["band_peak_ok"].astype(bool)
    cohort["session_snr_db"] = session_snr_db
    cohort["session_noise_floor"] = session_noise_floor
    for col in comb_df.columns:
        cohort[col] = comb_df[col].to_numpy()
    cohort["band_peak_over_comb_f0"] = cohort["band_peak_hz"] / cohort["comb_f0_hz"]

    print("\n6. Constructing deterministic matched comparison cohorts (locked before CAM analysis)...")
    cohort, matching_summary = construct_matched_cohorts(cohort)
    pred_summary = build_prediction_reproduction_summary(cohort)

    # Frequency descriptor relationship summary (band_peak_hz vs comb_f0_hz vs raw_spectral_peak_hz)
    ratio = cohort["band_peak_over_comb_f0"].to_numpy(dtype=np.float64)
    freq_descriptor_summary = {}
    for sp_id in (ARABIENSIS_ID, GAMBIAE_ID):
        sp_name = CLASS_NAMES[sp_id]
        sub = cohort.loc[cohort["true_class"] == sp_id]
        r_sub = sub["band_peak_over_comb_f0"].to_numpy(dtype=np.float64)
        freq_descriptor_summary[sp_name] = {
            "n": int(len(sub)),
            "raw_spectral_peak_below_50hz_frac": round(float((sub["raw_spectral_peak_hz"] < 50.0).mean()), 4),
            "band_peak_hz_median": round(float(sub["band_peak_hz"].median()), 2),
            "comb_f0_hz_median": round(float(sub["comb_f0_hz"].median()), 2),
            "band_peak_near_1x_comb_f0_frac_0_85_to_1_15": round(float(((r_sub >= 0.85) & (r_sub <= 1.15)).mean()), 4),
            "band_peak_near_2x_comb_f0_frac_1_80_to_2_20": round(float(((r_sub >= 1.80) & (r_sub <= 2.20)).mean()), 4),
            "hnr_db_median": round(float(sub["hnr_db"].median()), 2),
            "session_snr_db_median": round(float(sub["session_snr_db"].median()), 2),
        }

    # Save local caches and verify reload immediately
    print("\n7. Saving caches and verifying reload integrity...")
    cohort.to_csv(COHORT_CSV_PATH, index=False)
    np.savez_compressed(INTERNALS_NPZ_PATH, **arrays)

    cache_metadata = {
        **sig,
        "created_at_epoch_s": time.time(),
        "environment": environment_versions(),
        "model_config": ckpt["train_config"]["model"],
        "audio_config": ckpt["data_config"]["audio"],
        "checkpoint_epoch": ckpt.get("epoch"),
        "n_recordings": int(len(cohort)),
        "npz_arrays": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in arrays.items()},
    }
    CACHE_META_PATH.write_text(json.dumps(cache_metadata, indent=2))

    # Reload verification
    df_reloaded, arrays_reloaded, _ = load_verified_cache(sig)
    assert len(df_reloaded) == 13754 and arrays_reloaded["stage4"].shape == (13754, 2048)

    # Save tracked JSON summaries
    extraction_report = {
        "cache_signature": sig,
        "environment": cache_metadata["environment"],
        "anopheles_waveform_cryptographic_verification": row_crypto_check,
        "amplitude_scale_and_session_snr_verification": amp_verification,
        "frequency_descriptor_comparison": freq_descriptor_summary,
        "extraction_numerical_checks": extraction_checks,
        "prediction_reproduction_all_13754_anopheles": pred_summary,
    }
    (SUMMARIES_DIR / "extraction_and_predictions_summary.json").write_text(
        json.dumps(extraction_report, indent=2)
    )
    (SUMMARIES_DIR / "cohort_matching_summary.json").write_text(
        json.dumps(matching_summary, indent=2)
    )

    print("   Saved tracked summaries:")
    print(f"     - {SUMMARIES_DIR / 'extraction_and_predictions_summary.json'}")
    print(f"     - {SUMMARIES_DIR / 'cohort_matching_summary.json'}")
    print(
        f"   Overall Anopheles FP32 agreement: {pred_summary['overall_agreement_fraction']:.4%} "
        f"({pred_summary['overall_agreement_count']:,}/{pred_summary['n_anopheles_total']:,}, "
        f"changed={pred_summary['overall_changed_count']})"
    )
    print(
        f"   Primary within-session matched pairs (<=35 Hz): "
        f"{matching_summary['primary_within_session_freq_matched']['matched_pairs_count']} pairs "
        f"across {matching_summary['primary_within_session_freq_matched']['represented_sessions_count']} sessions."
    )


if __name__ == "__main__":
    main()
