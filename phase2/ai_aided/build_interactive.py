"""Build two standalone offline interactive HTML explorers for Phase II (AI-aided).

Generates:
  1. phase2/ai_aided/interactive/representation_explorer.html  (P2-RQ1: Figures 1 + 2)
  2. phase2/ai_aided/interactive/matched_recording_explorer.html (P2-RQ2 & P2-RQ3: Figures 3 + 4 + 7)

Reuses all verified Phase II caches and summaries without retraining the model or
rerunning extraction, UMAP, k-NN, Grad-CAM, CBAM ablation, or input occlusion.
Only computes 128 x 163 log-Mel spectrograms for the 1,014 existing matched
recordings via the existing LogMelFrontend so they can be inspected interactively.

Run from repository root:
    .venv/bin/python -m phase2.ai_aided.build_interactive
"""
from __future__ import annotations

import base64
import json
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from plotly.offline import get_plotlyjs

from common.config import AudioConfig
from common.model import LogMelFrontend
from phase2.ai_aided.analyze_snr_and_occlusion import (
    CELL_MEL_HEIGHT,
    CELL_TIME_WIDTH,
    EQUAL_WIDTH_COL_STARTS,
)
from phase2.ai_aided.extract_internals import CACHE_DIR, ROOT, load_verified_cache
from phase2.ai_aided.pilot_verify import SUMMARIES_DIR, WAVEFORMS_PATH

INTERACTIVE_DIR = ROOT / "phase2/ai_aided/interactive"
DATASET_META_PATH = ROOT / "results/runs/r50-cbam-full-001/dataset_metadata.json"

PROJECTION_STAGES = [
    ("input_mel", "Input (128-D)", "Input"),
    ("stage1", "Stage 1 (256-D)", "Stage 1"),
    ("stage2_post_cbam", "Stage 2 (512-D)", "Stage 2"),
    ("stage3_post_cbam", "Stage 3 (1,024-D)", "Stage 3"),
    ("stage4", "Stage 4 (2,048-D)", "Stage 4"),
]

OUTCOME_ORDER = ["A->A", "A->G", "G->G", "G->A"]

MASK_COLUMNS = {
    "max_cam": "delta_margin_mask_pos",
    "min_cam": "delta_margin_mask_neg",
    "min_abs_cam": "delta_margin_mask_low_abs",
    "random_mean": "delta_margin_mask_rand_mean5",
}

SUMMARY_OCC_KEYS = {
    "max_cam": "mask_max_positive_cell_delta_margin",
    "min_cam": "mask_min_negative_cell_delta_margin",
    "min_abs_cam": "mask_lowest_abs_cell_delta_margin",
    "random_mean": "mask_random_5controls_mean_delta_margin",
}

# Project color palette (consistent with static Phase II figures)
C_ARAB = "#eda100"
C_GAMB = "#1baf7a"
C_ERR_AG = "#c0392b"
C_ERR_GA = "#2471a3"
CONTRAST_COLORS = ["#8c4700", "#eda100", "#f6f5f2", "#1baf7a", "#0a5c3e"]


def _check_required_files() -> None:
    required = [
        CACHE_DIR / "cache_metadata.json",
        CACHE_DIR / "anopheles_cohort.csv",
        CACHE_DIR / "anopheles_internals.npz",
        CACHE_DIR / "anopheles_knn_metrics.npz",
        CACHE_DIR / "projections_subset1000.csv",
        CACHE_DIR / "cam_gradcam_exemplars.npz",
        CACHE_DIR / "cam_occlusion_results.csv",
        SUMMARIES_DIR / "extraction_and_predictions_summary.json",
        SUMMARIES_DIR / "representations_knn_summary.json",
        SUMMARIES_DIR / "cohort_matching_summary.json",
        SUMMARIES_DIR / "cam_cbam_ablation_summary.json",
        SUMMARIES_DIR / "snr_and_occlusion_summary.json",
        DATASET_META_PATH,
        WAVEFORMS_PATH,
    ]
    missing = [str(p.relative_to(ROOT)) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Cannot build interactive visualizations because required local files are missing:\n  - "
            + "\n  - ".join(missing)
            + "\nRun the existing Phase II preparation/analysis scripts first rather than regenerating implicitly."
        )


def _encode_spectrogram_delta_zlib(mel_db: np.ndarray) -> str:
    """Losslessly compress an 8-bit quantized [-80, 0] dB (128, 163) spectrogram."""
    assert mel_db.shape == (128, 163), f"Unexpected spectrogram shape: {mel_db.shape}"
    u8 = np.rint((np.clip(mel_db, -80.0, 0.0) + 80.0) * 255.0 / 80.0).astype(np.uint8)
    delta = np.empty_like(u8)
    delta[:, 0] = u8[:, 0]
    delta[:, 1:] = (u8[:, 1:].astype(np.int16) - u8[:, :-1].astype(np.int16)) & 0xFF
    compressed = zlib.compress(delta.tobytes(), level=9)
    return base64.b64encode(compressed).decode("ascii")


def _verify_spectrogram_roundtrip(mel_db: np.ndarray, encoded: str) -> float:
    """Verify Python-side decoding recovers the exact quantized 8-bit spectrogram."""
    raw = np.frombuffer(zlib.decompress(base64.b64decode(encoded)), dtype=np.uint8).reshape(128, 163)
    rec_u8 = np.cumsum(raw.astype(np.uint16), axis=1, dtype=np.uint16) & 0xFF
    rec_db = rec_u8.astype(np.float32) * (80.0 / 255.0) - 80.0
    max_quant_err = float(np.max(np.abs(np.clip(mel_db, -80.0, 0.0) - rec_db)))
    assert max_quant_err <= (80.0 / 255.0) * 0.5 + 1e-4, f"Unexpected quantization err: {max_quant_err}"
    return max_quant_err


def _safe_json_for_script(obj: Any) -> str:
    """Serialize JSON safely for embedding inside an HTML <script> tag."""
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")


def load_and_verify_sources() -> dict[str, Any]:
    """Load all existing Phase II caches and summaries and verify provenance & alignment."""
    _check_required_files()

    cohort, arrays, cache_meta = load_verified_cache()
    dataset_meta = json.loads(DATASET_META_PATH.read_text(encoding="utf-8"))
    ext_summary = json.loads((SUMMARIES_DIR / "extraction_and_predictions_summary.json").read_text(encoding="utf-8"))
    knn_summary = json.loads((SUMMARIES_DIR / "representations_knn_summary.json").read_text(encoding="utf-8"))
    match_summary = json.loads((SUMMARIES_DIR / "cohort_matching_summary.json").read_text(encoding="utf-8"))
    cam_summary = json.loads((SUMMARIES_DIR / "cam_cbam_ablation_summary.json").read_text(encoding="utf-8"))
    snr_occ_summary = json.loads((SUMMARIES_DIR / "snr_and_occlusion_summary.json").read_text(encoding="utf-8"))

    # Verify caches belong to our trained checkpoint & dataset
    assert cache_meta["dataset_fingerprint"] == dataset_meta["dataset_fingerprint"], "Dataset fingerprint mismatch"
    assert cache_meta["manifest_sha256"] == dataset_meta["manifest_sha256"], "Manifest SHA-256 mismatch"
    assert cache_meta["extraction_config_hash"] == ext_summary["cache_signature"]["extraction_config_hash"], (
        "Cache extraction_config_hash does not match extraction_and_predictions_summary.json"
    )
    assert len(cohort) == 13754, f"Expected 13,754 Anopheles cohort rows, got {len(cohort)}"

    cohort_by_id = cohort.set_index("sample_id", verify_integrity=True)

    internal_sids = [str(s) for s in arrays["sample_ids"]]
    assert len(set(internal_sids)) == len(internal_sids) == 13754, "Non-unique sample_ids in anopheles_internals.npz"
    internal_index = {sid: i for i, sid in enumerate(internal_sids)}

    with np.load(CACHE_DIR / "anopheles_knn_metrics.npz", allow_pickle=False) as knn_npz:
        knn_sids = [str(s) for s in knn_npz["sample_ids"]]
        assert len(set(knn_sids)) == len(knn_sids) == 13754, "Non-unique sample_ids in anopheles_knn_metrics.npz"
        knn_index = {sid: i for i, sid in enumerate(knn_sids)}
        knn_stage_arrays = {
            st: knn_npz[f"{st}_bal_sessex_k15"].astype(np.float64).copy()
            for st, _, _ in PROJECTION_STAGES
        }

    proj_df = pd.read_csv(CACHE_DIR / "projections_subset1000.csv", keep_default_na=False)
    occ_df = pd.read_csv(CACHE_DIR / "cam_occlusion_results.csv", keep_default_na=False)
    occ_by_id = occ_df.set_index("sample_id", verify_integrity=True)

    with np.load(CACHE_DIR / "cam_gradcam_exemplars.npz", allow_pickle=False) as ex_npz:
        mel_centers_hz = ex_npz["mel_centers_hz"].astype(np.float64).copy()
        frame_times_s = ex_npz["frame_times_s"].astype(np.float64).copy()
        cached_exemplar_mels = {
            k: ex_npz[k].astype(np.float32).copy()
            for k in ex_npz.files
            if k.startswith("mel_") and k != "mel_centers_hz"
        }

    return {
        "cohort": cohort,
        "cohort_by_id": cohort_by_id,
        "arrays": arrays,
        "internal_index": internal_index,
        "cache_meta": cache_meta,
        "knn_index": knn_index,
        "knn_stage_arrays": knn_stage_arrays,
        "proj_df": proj_df,
        "occ_by_id": occ_by_id,
        "mel_centers_hz": mel_centers_hz,
        "frame_times_s": frame_times_s,
        "cached_exemplar_mels": cached_exemplar_mels,
        "knn_summary": knn_summary,
        "match_summary": match_summary,
        "cam_summary": cam_summary,
        "snr_occ_summary": snr_occ_summary,
    }


def prepare_representation_payload(src: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate and assemble the payload for the Learned Representation Explorer (Part A)."""
    proj_df: pd.DataFrame = src["proj_df"]
    cohort_by_id: pd.DataFrame = src["cohort_by_id"]
    internal_index: dict[str, int] = src["internal_index"]
    knn_index: dict[str, int] = src["knn_index"]
    knn_stage_arrays: dict[str, np.ndarray] = src["knn_stage_arrays"]
    knn_summary: dict[str, Any] = src["knn_summary"]
    cam_summary: dict[str, Any] = src["cam_summary"]

    assert len(proj_df) == 1000, f"Expected 1,000 projected rows, got {len(proj_df)}"
    assert proj_df["sample_id"].is_unique, "Duplicate sample_ids in projections_subset1000.csv"

    counts = proj_df["local_outcome"].value_counts().to_dict()
    for grp in OUTCOME_ORDER:
        assert counts.get(grp) == 250, f"Expected 250 rows for {grp}, got {counts.get(grp)}"

    stage_keys = [k for k, _, _ in PROJECTION_STAGES]
    for st in stage_keys:
        assert f"umap1_{st}" in proj_df.columns and f"umap2_{st}" in proj_df.columns, f"Missing UMAP cols for {st}"

    # Fixed coordinate bounds per stage (5% padding so filtering never causes points to jump)
    stage_bounds: dict[str, dict[str, list[float]]] = {}
    for st in stage_keys:
        xs = proj_df[f"umap1_{st}"].to_numpy(dtype=np.float64)
        ys = proj_df[f"umap2_{st}"].to_numpy(dtype=np.float64)
        assert np.isfinite(xs).all() and np.isfinite(ys).all(), f"Non-finite UMAP values at {st}"
        x_pad = max(float(xs.max() - xs.min()) * 0.06, 0.25)
        y_pad = max(float(ys.max() - ys.min()) * 0.06, 0.25)
        stage_bounds[st] = {
            "x": [round(float(xs.min() - x_pad), 4), round(float(xs.max() + x_pad), 4)],
            "y": [round(float(ys.min() - y_pad), 4), round(float(ys.max() + y_pad), 4)],
        }

    records: list[dict[str, Any]] = []
    max_margin_diff = 0.0
    for row in proj_df.itertuples(index=False):
        sid = str(row.sample_id)
        assert sid in cohort_by_id.index, f"Projected sample_id missing in full cohort: {sid}"
        assert sid in internal_index, f"Projected sample_id missing in internal cache: {sid}"
        assert sid in knn_index, f"Projected sample_id missing in k-NN cache: {sid}"

        crow = cohort_by_id.loc[sid]
        assert str(row.true_species) == str(crow["true_species"]), f"true_species mismatch for {sid}"
        assert str(row.local_predicted_species) == str(crow["local_predicted_species"]), f"local_pred mismatch for {sid}"
        assert str(row.local_outcome) == str(crow["local_outcome"]), f"local_outcome mismatch for {sid}"
        assert str(row.session_key) == str(crow["session_key"]), f"session_key mismatch for {sid}"
        assert bool(row.pred_agree) == bool(crow["pred_agree"]), f"pred_agree mismatch for {sid}"
        m_diff = abs(float(row.local_margin_g_minus_a) - float(crow["local_margin_g_minus_a"]))
        max_margin_diff = max(max_margin_diff, m_diff)
        assert m_diff < 1e-4, f"Margin mismatch for {sid}: {m_diff}"

        ki = knn_index[sid]
        knn_pcts = []
        for st in stage_keys:
            val = float(knn_stage_arrays[st][ki]) * 100.0
            assert 0.0 <= val <= 100.0, f"Out-of-bounds k-NN percentage at {st} for {sid}: {val}"
            knn_pcts.append(round(val, 2))

        coords = {
            st: [
                round(float(getattr(row, f"umap1_{st}")), 4),
                round(float(getattr(row, f"umap2_{st}")), 4),
            ]
            for st in stage_keys
        }

        records.append({
            "id": sid,
            "ts": str(crow["true_species"]),
            "ps": str(crow["local_predicted_species"]),
            "ops": str(crow["orig_predicted_species"]),
            "out": str(crow["local_outcome"]),
            "conf": round(float(crow["local_confidence"]), 4),
            "m": round(float(crow["local_margin_g_minus_a"]), 4),
            "bp": round(float(crow["band_peak_hz"]), 1),
            "f0": round(float(crow["comb_f0_hz"]), 1),
            "snr": round(float(crow["session_snr_db"]), 2),
            "sess": str(crow["session_key"]),
            "agree": bool(crow["pred_agree"]),
            "c": coords,
            "knn": knn_pcts,
        })

    # Full-cohort outcome-group averages from summaries/representations_knn_summary.json
    group_averages: dict[str, dict[str, Any]] = {}
    for grp in OUTCOME_ORDER:
        means, lo, hi = [], [], []
        n_group = int(knn_summary["stages"]["stage4"]["balanced_session_excluded_k15_main"][grp]["n"])
        for st in stage_keys:
            entry = knn_summary["stages"][st]["balanced_session_excluded_k15_main"][grp]
            m_pct = float(entry["mean"]) * 100.0
            l_pct = float(entry["ci95_low"]) * 100.0
            h_pct = float(entry["ci95_high"]) * 100.0
            assert 0.0 <= l_pct <= m_pct <= h_pct <= 100.0
            means.append(round(m_pct, 2))
            lo.append(round(l_pct, 2))
            hi.append(round(h_pct, 2))
        group_averages[grp] = {"n": n_group, "mean": means, "ci_lo": lo, "ci_hi": hi}

    # Deterministic default A->G recording:
    # Prefer Figure 3 matched_error_AG if present in subset; otherwise A->G closest to group median margin
    proj_ids = {r["id"] for r in records}
    fig3_matched_ag = next(
        e["sample_id"] for e in cam_summary["deterministic_exemplars"] if e["exemplar_key"] == "matched_error_AG"
    )
    if fig3_matched_ag in proj_ids:
        default_sid = fig3_matched_ag
        default_rule = "Figure 3 matched A->G exemplar"
    else:
        ag_recs = [r for r in records if r["out"] == "A->G"]
        med_margin = float(np.median([r["m"] for r in ag_recs]))
        best = min(ag_recs, key=lambda r: (abs(r["m"] - med_margin), r["id"]))
        default_sid = best["id"]
        default_rule = f"A->G recording closest to projected A->G median margin ({med_margin:+.3f})"

    payload = {
        "stages": [{"key": k, "label": lbl, "short": short} for k, lbl, short in PROJECTION_STAGES],
        "bounds": stage_bounds,
        "groupAverages": group_averages,
        "defaultSampleId": default_sid,
        "defaultRule": default_rule,
        "colors": {
            "A->A": C_ARAB,
            "A->G": C_ERR_AG,
            "G->G": C_GAMB,
            "G->A": C_ERR_GA,
            "arab": C_ARAB,
            "gamb": C_GAMB,
        },
        "recordings": records,
    }
    stats = {
        "n_recordings": len(records),
        "outcome_counts": counts,
        "n_stages": len(PROJECTION_STAGES),
        "max_margin_diff_vs_cohort": max_margin_diff,
        "default_sample_id": default_sid,
        "default_rule": default_rule,
    }
    return payload, stats


def prepare_matched_payload(src: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate and assemble the payload for the Matched Recording & CAM Explorer (Part B)."""
    cohort: pd.DataFrame = src["cohort"]
    cohort_by_id: pd.DataFrame = src["cohort_by_id"]
    arrays: dict[str, np.ndarray] = src["arrays"]
    internal_index: dict[str, int] = src["internal_index"]
    cache_meta: dict[str, Any] = src["cache_meta"]
    occ_by_id: pd.DataFrame = src["occ_by_id"]
    mel_centers_hz: np.ndarray = src["mel_centers_hz"]
    frame_times_s: np.ndarray = src["frame_times_s"]
    cached_exemplar_mels: dict[str, np.ndarray] = src["cached_exemplar_mels"]
    cam_summary: dict[str, Any] = src["cam_summary"]
    snr_occ_summary: dict[str, Any] = src["snr_occ_summary"]

    # Verify mask geometry from summary matches module constants
    geom_json = snr_occ_summary["cam_normalized_logmel_occlusion"]["mask_geometry"]
    assert int(geom_json["mel_bins_height"]) == CELL_MEL_HEIGHT == 32
    assert int(geom_json["time_frames_width"]) == CELL_TIME_WIDTH == 27
    assert int(geom_json["equal_area_pixels"]) == CELL_MEL_HEIGHT * CELL_TIME_WIDTH == 864
    assert tuple(geom_json["col_frame_starts"]) == EQUAL_WIDTH_COL_STARTS == (0, 27, 54, 82, 109, 136)

    matched = cohort.loc[cohort["within_session_pair_id"] >= 0].copy()
    assert len(matched) == 1014, f"Expected 1,014 matched recordings, got {len(matched)}"
    assert matched["sample_id"].is_unique, "Duplicate sample_id in matched cohort"

    # Collect and strictly verify all 507 within-session pairs
    pair_rows: list[tuple[int, pd.Series, pd.Series]] = []
    for pair_id, grp in matched.groupby("within_session_pair_id", sort=True):
        correct = grp.loc[grp["within_session_role"] == "A->A"]
        incorrect = grp.loc[grp["within_session_role"] == "A->G"]
        assert len(correct) == 1 and len(incorrect) == 1, f"Pair {pair_id} role count mismatch"
        aa = correct.iloc[0]
        ag = incorrect.iloc[0]
        assert aa["local_outcome"] == "A->A" and ag["local_outcome"] == "A->G"
        assert aa["true_species"] == "An. arabiensis" and ag["true_species"] == "An. arabiensis"
        assert aa["session_key"] == ag["session_key"], f"Pair {pair_id} session mismatch"
        assert abs(float(aa["band_peak_hz"]) - float(ag["band_peak_hz"])) <= 35.0 + 1e-6, (
            f"Pair {pair_id} freq diff > 35 Hz"
        )
        pair_rows.append((int(pair_id), aa, ag))

    assert len(pair_rows) == 507, f"Expected 507 matched pairs, got {len(pair_rows)}"

    # Resolve default pair from Figure 3 deterministic exemplars
    ex_map = {e["exemplar_key"]: e for e in cam_summary["deterministic_exemplars"]}
    fig3_aa_id = str(ex_map["typical_correct_AA"]["sample_id"])
    fig3_ag_id = str(ex_map["matched_error_AG"]["sample_id"])
    default_pair_id = int(cohort_by_id.loc[fig3_aa_id, "within_session_pair_id"])
    assert default_pair_id == int(cohort_by_id.loc[fig3_ag_id, "within_session_pair_id"]) >= 0, (
        "Figure 3 typical_correct_AA and matched_error_AG do not belong to the same within_session_pair_id!"
    )

    # Compute exact log-Mel spectrograms for all 1,014 matched recordings using existing LogMelFrontend
    ordered_sids: list[str] = []
    ordered_row_idx: list[int] = []
    for _, aa, ag in pair_rows:
        ordered_sids.append(str(aa["sample_id"]))
        ordered_row_idx.append(int(aa["row_idx"]))
        ordered_sids.append(str(ag["sample_id"]))
        ordered_row_idx.append(int(ag["row_idx"]))
    assert len(set(ordered_sids)) == 1014

    audio_cfg = AudioConfig(**cache_meta["audio_config"])
    frontend = LogMelFrontend(audio_cfg)
    frontend.eval()
    waveforms = np.load(WAVEFORMS_PATH, mmap_mode="r", allow_pickle=False)

    encoded_specs: dict[str, str] = {}
    exemplar_spec_max_diff: dict[str, float] = {}
    exemplar_id_to_cache_key = {
        str(ex_map[k]["sample_id"]): f"mel_{k}"
        for k in ("typical_correct_AA", "matched_error_AG", "high_conf_error_AG")
        if f"mel_{k}" in cached_exemplar_mels
    }

    batch_size = 64
    max_quant_err = 0.0
    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(ordered_sids), batch_size):
            end = min(start + batch_size, len(ordered_sids))
            rows_np = np.array(ordered_row_idx[start:end], dtype=np.int64)
            wf_batch = torch.from_numpy(np.array(waveforms[rows_np], dtype=np.float32, copy=True))
            mel_batch = frontend.spectrogram(wf_batch).cpu().numpy()  # [B, 128, 163]
            assert mel_batch.shape == (end - start, 128, 163)
            for j, sid in enumerate(ordered_sids[start:end]):
                mel_db = mel_batch[j]
                if sid in exemplar_id_to_cache_key:
                    ckey = exemplar_id_to_cache_key[sid]
                    diff = float(np.max(np.abs(mel_db - cached_exemplar_mels[ckey])))
                    exemplar_spec_max_diff[ckey] = diff
                    assert diff < 5e-4, f"Spectrogram mismatch vs cached {ckey}: {diff}"
                enc = _encode_spectrogram_delta_zlib(mel_db)
                if start == 0 and j < 4:
                    max_quant_err = max(max_quant_err, _verify_spectrogram_roundtrip(mel_db, enc))
                encoded_specs[sid] = enc
    spec_elapsed = time.perf_counter() - t0
    assert "mel_typical_correct_AA" in exemplar_spec_max_diff and "mel_matched_error_AG" in exemplar_spec_max_diff

    # Shared fixed symmetric CAM color scale across all 1,014 matched recordings (98th percentile)
    all_matched_cams = np.stack([arrays["contrast_cam_s4"][internal_index[sid]] for sid in ordered_sids], axis=0)
    assert all_matched_cams.shape == (1014, 4, 6)
    cam_vmax = round(float(np.percentile(np.abs(all_matched_cams), 98)), 2)
    cam_abs_max = round(float(np.abs(all_matched_cams).max()), 2)

    # Verify CAM cells and build per-pair compact JSON objects
    max_cam_val_diff = 0.0
    max_occ_margin_diff = 0.0
    pairs_payload: list[dict[str, Any]] = []

    def _build_clip_entry(crow: pd.Series) -> dict[str, Any]:
        nonlocal max_cam_val_diff, max_occ_margin_diff
        sid = str(crow["sample_id"])
        assert sid in internal_index, f"Matched clip missing in internals: {sid}"
        assert sid in occ_by_id.index, f"Matched clip missing in occlusion CSV: {sid}"

        orow = occ_by_id.loc[sid]
        assert str(orow["true_species"]) == str(crow["true_species"])
        assert str(orow["local_outcome"]) == str(crow["local_outcome"])
        m_orig = float(crow["local_margin_g_minus_a"])
        m_diff = abs(m_orig - float(orow["local_margin_g_minus_a"]))
        max_occ_margin_diff = max(max_occ_margin_diff, m_diff)
        assert m_diff < 1e-4, f"Occlusion margin mismatch for {sid}: {m_diff}"

        cam = arrays["contrast_cam_s4"][internal_index[sid]].astype(np.float64)
        assert cam.shape == (4, 6)
        flat = cam.reshape(24)
        max_r, max_c = divmod(int(np.argmax(flat)), 6)
        min_r, min_c = divmod(int(np.argmin(flat)), 6)
        low_r, low_c = divmod(int(np.argmin(np.abs(flat))), 6)

        # Verify selected cell values match cam_occlusion_results.csv exactly
        for computed_val, csv_col in [
            (float(cam[max_r, max_c]), "max_pos_cam_val"),
            (float(cam[min_r, min_c]), "min_neg_cam_val"),
            (float(cam[low_r, low_c]), "min_abs_cam_val"),
        ]:
            vdiff = abs(computed_val - float(orow[csv_col]))
            max_cam_val_diff = max(max_cam_val_diff, vdiff)
            assert vdiff < 1e-4, f"{csv_col} mismatch for {sid}: {computed_val} vs {orow[csv_col]}"

        # Unsigned row shares (same calculation as Figure 4)
        abs_cam = np.abs(cam)
        total_abs = float(abs_cam.sum())
        row_shares = [round(float(v / total_abs * 100.0), 2) for v in abs_cam.sum(axis=1)] if total_abs > 0 else [0.0] * 4

        deltas = {k: round(float(orow[col]), 4) for k, col in MASK_COLUMNS.items()}
        # Verify reconstructed masked margin = original + delta
        for k, dval in deltas.items():
            assert abs((m_orig + dval) - (m_orig + float(orow[MASK_COLUMNS[k]]))) < 1e-3

        return {
            "id": sid,
            "out": str(crow["local_outcome"]),
            "ps": str(crow["local_predicted_species"]),
            "ops": str(crow["orig_predicted_species"]),
            "agree": bool(crow["pred_agree"]),
            "conf": round(float(crow["local_confidence"]), 4),
            "m": round(m_orig, 4),
            "bp": round(float(crow["band_peak_hz"]), 1),
            "f0": round(float(crow["comb_f0_hz"]), 1),
            "snr": round(float(crow["session_snr_db"]), 2),
            "cam": [[round(float(x), 3) for x in r] for r in cam],
            "rowShare": row_shares,
            "cells": {
                "max_cam": [int(max_r), int(max_c)],
                "min_cam": [int(min_r), int(min_c)],
                "min_abs_cam": [int(low_r), int(low_c)],
            },
            "deltas": deltas,
            "spec": encoded_specs[sid],
        }

    for pair_id, aa, ag in pair_rows:
        aa_entry = _build_clip_entry(aa)
        ag_entry = _build_clip_entry(ag)
        pairs_payload.append({
            "pairId": pair_id,
            "isDefault": pair_id == default_pair_id,
            "sess": str(aa["session_key"]),
            "dfHz": round(abs(float(aa["band_peak_hz"]) - float(ag["band_peak_hz"])), 1),
            "dSnr": round(float(ag["session_snr_db"]) - float(aa["session_snr_db"]), 2),
            "aa": aa_entry,
            "ag": ag_entry,
        })

    # Nominal row frequency ranges from cam_cbam_ablation_summary.json
    rows_geom = cam_summary["mel_and_grid_geometry"]["stage4_4x6_rows_mel_geometry"]
    row_labels = []
    for rg in rows_geom:
        lo_hz, hi_hz = rg["nominal_mel_center_hz_range"]
        row_labels.append({
            "row": int(rg["row_index"]),
            "short": f"Row {int(rg['row_index'])}<br>{round(lo_hz):,}–{round(hi_hz):,} Hz",
            "range": f"{round(lo_hz):,}–{round(hi_hz):,} Hz",
        })

    # Aggregate Figure 4 unsigned row shares (507 matched pairs)
    ws_cam = cam_summary["stage4_exact_contrastive_cam"]["primary_within_session_freq_matched"]
    agg_row_share = {
        "A->A": [round(float(v) * 100.0, 2) for v in ws_cam["A_to_A"]["row_mean_unsigned_activity_share"]],
        "A->G": [round(float(v) * 100.0, 2) for v in ws_cam["A_to_G"]["row_mean_unsigned_activity_share"]],
    }

    # Aggregate Figure 7 occlusion results + 95% CIs (507 matched pairs)
    occ_groups = snr_occ_summary["cam_normalized_logmel_occlusion"]["by_local_outcome_group"]
    agg_occ: dict[str, dict[str, dict[str, float]]] = {"A->A": {}, "A->G": {}}
    for grp in ("A->A", "A->G"):
        assert int(occ_groups[grp]["n"]) == 507
        for cond_key, sum_key in SUMMARY_OCC_KEYS.items():
            entry = occ_groups[grp][sum_key]
            agg_occ[grp][cond_key] = {
                "mean": round(float(entry["mean"]), 4),
                "ci_lo": round(float(entry["ci95_low"]), 4),
                "ci_hi": round(float(entry["ci95_high"]), 4),
            }

    payload = {
        "defaultPairId": default_pair_id,
        "melCentersHz": [round(float(x), 1) for x in mel_centers_hz],
        "frameTimesS": [round(float(x), 4) for x in frame_times_s],
        "maskGeometry": {
            "melHeight": CELL_MEL_HEIGHT,
            "timeWidth": CELL_TIME_WIDTH,
            "colStarts": list(EQUAL_WIDTH_COL_STARTS),
            "areaPixels": CELL_MEL_HEIGHT * CELL_TIME_WIDTH,
            "areaPct": round(float(geom_json["spectrogram_area_fraction"]) * 100.0, 2),
        },
        "camScale": {"vmax": cam_vmax, "absMax": cam_abs_max},
        "contrastColors": CONTRAST_COLORS,
        "rowLabels": row_labels,
        "aggRowShare": agg_row_share,
        "aggOcclusion": agg_occ,
        "pairs": pairs_payload,
    }
    stats = {
        "n_pairs": len(pairs_payload),
        "n_unique_recordings": len(ordered_sids),
        "default_pair_id": default_pair_id,
        "default_aa_id": fig3_aa_id,
        "default_ag_id": fig3_ag_id,
        "cam_vmax_p98": cam_vmax,
        "cam_abs_max": cam_abs_max,
        "max_cam_val_diff_vs_occ_csv": max_cam_val_diff,
        "max_margin_diff_vs_occ_csv": max_occ_margin_diff,
        "exemplar_spec_max_diff": exemplar_spec_max_diff,
        "max_8bit_quant_err_db": round(max_quant_err, 4),
        "spectrogram_compute_seconds": round(spec_elapsed, 2),
    }
    return payload, stats


SHARED_CSS = """
* { box-sizing: border-box; }
body {
  margin: 0;
  padding: 12px 16px 20px;
  font-family: Arial, Helvetica, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  background: #ffffff;
  color: #1a1a1a;
  line-height: 1.45;
  font-size: 13.5px;
}
.container { max-width: 1360px; margin: 0 auto; }
header { margin-bottom: 10px; }
h1 {
  margin: 0 0 3px 0;
  font-size: 18px;
  font-weight: 600;
}
h2 {
  margin: 0 0 4px 0;
  font-size: 14px;
  font-weight: 600;
}
.subtitle { margin: 0; color: #444444; font-size: 13px; }
.controls-block {
  padding: 8px 0;
  border-top: 1px solid #e0e0e0;
  border-bottom: 1px solid #e0e0e0;
  margin-bottom: 12px;
}
.controls-row {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 16px;
  align-items: center;
  justify-content: space-between;
}
.controls-row + .controls-row {
  margin-top: 8px;
  padding-top: 8px;
  border-top: 1px solid #efefef;
}
.control-group {
  display: flex;
  flex-wrap: wrap;
  gap: 6px 12px;
  align-items: center;
}
label { font-size: 13px; color: #222222; }
select, input[type="text"], button {
  font: inherit;
  font-size: 13px;
  padding: 3px 7px;
}
button { cursor: pointer; }
.check-item {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 13px;
  cursor: pointer;
}
.check-item input { margin: 0; cursor: pointer; }
.swatch {
  display: inline-block;
  width: 9px;
  height: 9px;
  flex: none;
}
.swatch-circle { border-radius: 50%; }
.swatch-x {
  display: inline-block;
  width: 11px;
  color: #c0392b;
  font-weight: 700;
  line-height: 11px;
  text-align: center;
  font-size: 12px;
}
.swatch-tri {
  display: inline-block;
  width: 0;
  height: 0;
  border-left: 5px solid transparent;
  border-right: 5px solid transparent;
  border-bottom: 9px solid #1baf7a;
}
.grid-2 {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 18px;
}
.grid-pair {
  display: grid;
  grid-template-columns: calc(50% - 43px) calc(50% + 27px);
  gap: 16px;
}
.section {
  margin-top: 14px;
  padding-top: 12px;
  border-top: 1px solid #e4e4e4;
}
.plot-label {
  margin: 0 0 2px 0;
  font-size: 13.5px;
  font-weight: 600;
  color: #222222;
}
.note {
  margin: 6px 0 0 0;
  font-size: 12px;
  color: #555555;
}
.summary-title {
  margin: 0;
  font-size: 13.5px;
  font-weight: 600;
  color: #1a1a1a;
}
.summary-metrics {
  margin: 2px 0 0 0;
  font-size: 13px;
  color: #333333;
}
.warn-text {
  margin: 5px 0 0 0;
  font-size: 12.5px;
  color: #7a4b00;
}
details {
  margin-top: 7px;
}
summary {
  cursor: pointer;
  font-size: 13px;
  color: #333333;
  padding: 2px 0;
}
summary:hover { color: #000000; }
details[open] > summary {
  color: #1a1a1a;
  font-weight: 600;
  margin-bottom: 6px;
}
.details-body {
  padding: 2px 0 6px 16px;
}
.meta-table {
  width: 100%;
  max-width: 620px;
  border-collapse: collapse;
  font-size: 12.5px;
}
.meta-table td {
  padding: 4px 6px 4px 0;
  border-bottom: 1px solid #eeeeee;
  vertical-align: top;
}
.meta-table td:first-child { color: #555555; width: 46%; }
.meta-table td:last-child { text-align: right; color: #1a1a1a; }
.detail-table {
  width: 100%;
  max-width: 820px;
  border-collapse: collapse;
  font-size: 12.5px;
}
.detail-table th, .detail-table td {
  padding: 4px 10px 4px 0;
  border-bottom: 1px solid #eeeeee;
  text-align: left;
  vertical-align: top;
}
.detail-table th { font-weight: 600; color: #444444; }
.detail-table td:first-child { color: #555555; width: 32%; }
.mono {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 11.5px;
  color: #444444;
}
.clip-meta {
  font-size: 12.5px;
  color: #444444;
  margin: 0 0 6px 0;
}
.pair-info {
  font-size: 13px;
  color: #333333;
}
.margin-table {
  width: 100%;
  max-width: 660px;
  border-collapse: collapse;
  font-size: 13px;
  margin: 4px 0 4px 0;
}
.margin-table th, .margin-table td {
  padding: 5px 8px 5px 0;
  border-bottom: 1px solid #eeeeee;
  text-align: left;
}
.margin-table th { font-weight: 600; color: #444444; }
.margin-table td.num, .margin-table th.num {
  text-align: right;
  font-variant-numeric: tabular-nums;
}
.method-list {
  margin: 0;
  padding-left: 18px;
  font-size: 12.5px;
  color: #444444;
}
.method-list li + li { margin-top: 4px; }
@media (max-width: 960px) {
  .grid-2, .grid-pair { grid-template-columns: 1fr; }
}
"""


def build_representation_html(payload: dict[str, Any], plotly_js: str) -> str:
    data_json = _safe_json_for_script(payload)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Learned representations across layers</title>
<style>{SHARED_CSS}</style>
<script>{plotly_js}</script>
</head>
<body>
<div class="container">
  <header>
    <h1>Learned representations across layers</h1>
    <p class="subtitle">Click a recording to compare it across model layers.</p>
  </header>

  <div class="controls-block" aria-label="Controls">
    <div class="controls-row">
      <div class="control-group">
        <label for="leftStageSelect">Left stage:</label>
        <select id="leftStageSelect"></select>
        <label for="rightStageSelect" style="margin-left:6px;">Right stage:</label>
        <select id="rightStageSelect"></select>
        <button id="resetBtn" type="button" style="margin-left:6px;">Reset</button>
      </div>
      <span id="visibleCount" style="font-size:12.5px; color:#555555;"></span>
    </div>
    <div class="controls-row">
      <div class="control-group" role="group" aria-label="Outcome filters">
        <label class="check-item">
          <input type="checkbox" class="outcome-filter" value="A->A" checked>
          <span class="swatch swatch-circle" style="background:{C_ARAB};"></span>
          <span>A&rarr;A</span>
        </label>
        <label class="check-item">
          <input type="checkbox" class="outcome-filter" value="A->G" checked>
          <span class="swatch-x">✕</span>
          <span>A&rarr;G</span>
        </label>
        <label class="check-item">
          <input type="checkbox" class="outcome-filter" value="G->G" checked>
          <span class="swatch swatch-circle" style="background:{C_GAMB};"></span>
          <span>G&rarr;G</span>
        </label>
        <label class="check-item">
          <input type="checkbox" class="outcome-filter" value="G->A" checked>
          <span class="swatch-tri"></span>
          <span>G&rarr;A</span>
        </label>
      </div>
      <span style="font-size:12px; color:#555555;">
        A = <em>An. arabiensis</em>, G = <em>An. gambiae</em>. True species &rarr; predicted species.
      </span>
    </div>
  </div>

  <div class="grid-2">
    <div>
      <div id="leftTitle" class="plot-label"></div>
      <div id="leftPlot" style="width:100%; height:390px;"></div>
    </div>
    <div>
      <div id="rightTitle" class="plot-label"></div>
      <div id="rightPlot" style="width:100%; height:390px;"></div>
    </div>
  </div>
  <p class="note">
    Same 1,000 recordings at each stage (250 per outcome group). UMAP is fitted separately for each stage, so coordinates cannot be compared directly across stages. Stages 2 and 3 use post-CBAM representations.
  </p>

  <div class="section">
    <div id="selectedSummary"></div>
    <div id="filterNotice" class="warn-text" style="display:none;"></div>
    <div id="disagreeNote" class="warn-text" style="display:none;"></div>

    <details id="recDetails">
      <summary>Recording details</summary>
      <div class="details-body">
        <table class="meta-table" id="detailsTable"></table>
      </div>
    </details>

    <details id="findByIdDetails">
      <summary>Find recording by ID</summary>
      <div class="details-body">
        <div class="control-group">
          <label for="sampleSearch">Sample ID:</label>
          <input id="sampleSearch" type="text" list="sampleIdList" placeholder="Enter sample_id..." style="width:236px; font-family:ui-monospace,monospace; font-size:12px;">
          <datalist id="sampleIdList"></datalist>
          <button id="selectSampleBtn" type="button">Select</button>
          <span id="searchStatus" class="note" style="margin:0;"></span>
        </div>
      </div>
    </details>
  </div>

  <div class="section">
    <h2>Nearest neighbors across layers</h2>
    <div id="knnPlot" style="width:100%; height:270px;"></div>
    <p class="note">
      Share of <em>An. gambiae</em> among 15 nearest neighbors in the original high-dimensional features.
    </p>
    <details id="knnMethodDetails">
      <summary>Details of nearest-neighbor calculation</summary>
      <div class="details-body">
        <p class="note" style="margin:0;">
          Computed in the original high-dimensional feature space using cosine distance (<em>k</em> = 15) across balanced 50/50 reference pools (<em>An. arabiensis</em> vs. <em>An. gambiae</em>), excluding recordings from the same session and averaging across 10 random draws. 0% = all <em>An. arabiensis</em> neighbors, 100% = all <em>An. gambiae</em>, 50% = balanced mix. The shaded band shows the 95% session-cluster bootstrap CI for the full outcome-group average. Stages 2 and 3 use post-CBAM representations.
        </p>
      </div>
    </details>
  </div>
</div>

<script>
(function() {{
  const DATA = {data_json};
  const BY_ID = new Map(DATA.recordings.map(r => [r.id, r]));
  const STAGE_MAP = new Map(DATA.stages.map((s, idx) => [s.key, {{ ...s, idx }}]));

  const OUTCOME_META = {{
    "A->A": {{
      label: "An. arabiensis — correct (A→A)",
      short: "A → A",
      color: DATA.colors["A->A"],
      symbol: "circle",
      size: 6.5,
      opacity: 0.48,
      lineColor: "#b57900",
      lineWidth: 0.4,
    }},
    "G->G": {{
      label: "An. gambiae — correct (G→G)",
      short: "G → G",
      color: DATA.colors["G->G"],
      symbol: "circle",
      size: 6.5,
      opacity: 0.48,
      lineColor: "#0e7a53",
      lineWidth: 0.4,
    }},
    "A->G": {{
      label: "An. arabiensis — pred. gambiae (A→G)",
      short: "A → G",
      color: DATA.colors.arab,
      symbol: "x",
      size: 8.5,
      opacity: 0.85,
      lineColor: "#9e1c14",
      lineWidth: 1.2,
    }},
    "G->A": {{
      label: "An. gambiae — pred. arabiensis (G→A)",
      short: "G → A",
      color: DATA.colors.gamb,
      symbol: "triangle-up",
      size: 8.5,
      opacity: 0.85,
      lineColor: "#154360",
      lineWidth: 1.1,
    }},
  }};

  const PLOT_ORDER = ["A->A", "G->G", "A->G", "G->A"];
  const PLOT_CONFIG = {{
    responsive: true,
    displaylogo: false,
    modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d", "hoverClosestCartesian", "hoverCompareCartesian", "toggleSpikelines"],
  }};

  const state = {{
    leftStage: "input_mel",
    rightStage: "stage4",
    activeOutcomes: new Set(PLOT_ORDER),
    selectedId: DATA.defaultSampleId,
  }};

  const leftSelect = document.getElementById("leftStageSelect");
  const rightSelect = document.getElementById("rightStageSelect");
  const sampleSearch = document.getElementById("sampleSearch");
  const sampleList = document.getElementById("sampleIdList");
  const selectSampleBtn = document.getElementById("selectSampleBtn");
  const searchStatus = document.getElementById("searchStatus");
  const resetBtn = document.getElementById("resetBtn");
  const visibleCountEl = document.getElementById("visibleCount");
  const filterCheckboxes = Array.from(document.querySelectorAll(".outcome-filter"));
  const leftPlotEl = document.getElementById("leftPlot");
  const rightPlotEl = document.getElementById("rightPlot");
  const knnPlotEl = document.getElementById("knnPlot");

  function initControls() {{
    DATA.stages.forEach(s => {{
      leftSelect.add(new Option(s.label, s.key));
      rightSelect.add(new Option(s.label, s.key));
    }});
    leftSelect.value = state.leftStage;
    rightSelect.value = state.rightStage;

    const frag = document.createDocumentFragment();
    DATA.recordings.forEach(r => {{
      const opt = document.createElement("option");
      opt.value = r.id;
      opt.label = `${{r.out.replace("->", "→")}} | ${{r.bp}} Hz | margin ${{r.m >= 0 ? "+" : ""}}${{r.m.toFixed(2)}}`;
      frag.appendChild(opt);
    }});
    sampleList.appendChild(frag);
  }}

  function buildUmapTraces(stageKey) {{
    const traces = [];
    const selectedRec = state.selectedId ? BY_ID.get(state.selectedId) : null;
    const selectedVisible = selectedRec && state.activeOutcomes.has(selectedRec.out);

    PLOT_ORDER.forEach(grp => {{
      if (!state.activeOutcomes.has(grp)) return;
      const meta = OUTCOME_META[grp];
      const subset = DATA.recordings.filter(r => r.out === grp);
      traces.push({{
        type: "scatter",
        mode: "markers",
        name: meta.label,
        x: subset.map(r => r.c[stageKey][0]),
        y: subset.map(r => r.c[stageKey][1]),
        customdata: subset.map(r => r.id),
        text: subset.map(r =>
          `<b>${{meta.label}}</b><br>` +
          `Confidence: ${{(r.conf * 100).toFixed(1)}}% | Margin (G−A): ${{r.m >= 0 ? "+" : ""}}${{r.m.toFixed(2)}}<br>` +
          `Peak: ${{r.bp.toFixed(1)}} Hz | Est. f₀: ${{r.f0.toFixed(1)}} Hz | Est. SNR: ${{r.snr.toFixed(1)}} dB<br>` +
          `ID: ${{r.id}}`
        ),
        hovertemplate: "%{{text}}<extra></extra>",
        marker: {{
          size: meta.size,
          color: meta.color,
          symbol: meta.symbol,
          opacity: selectedVisible ? Math.max(0.32, meta.opacity * 0.8) : meta.opacity,
          line: {{ color: meta.lineColor, width: meta.lineWidth }},
        }},
      }});
    }});

    if (selectedVisible) {{
      const meta = OUTCOME_META[selectedRec.out];
      const pt = selectedRec.c[stageKey];
      traces.push({{
        type: "scatter",
        mode: "markers",
        name: "Selected recording",
        x: [pt[0]],
        y: [pt[1]],
        customdata: [selectedRec.id],
        hoverinfo: "skip",
        marker: {{
          size: 18,
          color: "rgba(255,255,255,0.92)",
          symbol: "circle",
          line: {{ color: "#111111", width: 2.8 }},
        }},
      }});
      traces.push({{
        type: "scatter",
        mode: "markers",
        name: "Selected marker",
        x: [pt[0]],
        y: [pt[1]],
        customdata: [selectedRec.id],
        text: [
          `<b>Selected: ${{meta.label}}</b><br>` +
          `Confidence: ${{(selectedRec.conf * 100).toFixed(1)}}% | Margin (G−A): ${{selectedRec.m >= 0 ? "+" : ""}}${{selectedRec.m.toFixed(2)}}<br>` +
          `ID: ${{selectedRec.id}}`
        ],
        hovertemplate: "%{{text}}<extra></extra>",
        marker: {{
          size: 10.5,
          color: meta.color,
          symbol: meta.symbol,
          line: {{ color: meta.lineColor, width: 1.5 }},
        }},
      }});
    }}

    return traces;
  }}

  function buildUmapLayout(stageKey) {{
    const b = DATA.bounds[stageKey];
    const hasAny = state.activeOutcomes.size > 0;
    return {{
      margin: {{ l: 44, r: 10, t: 6, b: 36 }},
      paper_bgcolor: "#ffffff",
      plot_bgcolor: "#ffffff",
      showlegend: false,
      hovermode: "closest",
      xaxis: {{
        title: {{ text: "UMAP 1", font: {{ size: 12, color: "#333333" }} }},
        range: b.x,
        fixedrange: false,
        zeroline: false,
        showline: true,
        linecolor: "#cccccc",
        gridcolor: "#eeeeee",
      }},
      yaxis: {{
        title: {{ text: "UMAP 2", font: {{ size: 12, color: "#333333" }} }},
        range: b.y,
        fixedrange: false,
        zeroline: false,
        showline: true,
        linecolor: "#cccccc",
        gridcolor: "#eeeeee",
      }},
      annotations: hasAny ? [] : [{{
        text: "No outcome groups selected. Enable at least one filter above.",
        xref: "paper", yref: "paper", x: 0.5, y: 0.5,
        showarrow: false, font: {{ size: 13, color: "#6e6d68" }},
      }}],
    }};
  }}

  function updateRepresentationPlots(initial) {{
    document.getElementById("leftTitle").textContent = STAGE_MAP.get(state.leftStage).short;
    document.getElementById("rightTitle").textContent = STAGE_MAP.get(state.rightStage).short;

    const visibleN = DATA.recordings.filter(r => state.activeOutcomes.has(r.out)).length;
    visibleCountEl.textContent = visibleN === DATA.recordings.length
      ? `${{visibleN.toLocaleString()}} recordings`
      : `${{visibleN.toLocaleString()}} of ${{DATA.recordings.length.toLocaleString()}} recordings`;

    const fn = initial ? Plotly.newPlot : Plotly.react;
    fn(leftPlotEl, buildUmapTraces(state.leftStage), buildUmapLayout(state.leftStage), PLOT_CONFIG);
    fn(rightPlotEl, buildUmapTraces(state.rightStage), buildUmapLayout(state.rightStage), PLOT_CONFIG);
  }}

  function updateRecordingDetails() {{
    const rec = state.selectedId ? BY_ID.get(state.selectedId) : null;
    const summaryEl = document.getElementById("selectedSummary");
    const table = document.getElementById("detailsTable");
    const filterNotice = document.getElementById("filterNotice");
    const disagreeNote = document.getElementById("disagreeNote");

    if (!rec) {{
      filterNotice.style.display = "none";
      disagreeNote.style.display = "none";
      summaryEl.innerHTML = '<p class="summary-metrics">Click any point in either UMAP plot to inspect a recording.</p>';
      table.innerHTML = "";
      return;
    }}

    const meta = OUTCOME_META[rec.out];
    summaryEl.innerHTML =
      `<p class="summary-title">Selected recording: ${{meta.short}}</p>` +
      `<p class="summary-metrics">` +
      `Confidence: ${{(rec.conf * 100).toFixed(1)}}% &middot; ` +
      `Frequency peak: ${{rec.bp.toFixed(1)}} Hz &middot; ` +
      `Estimated SNR: ${{rec.snr.toFixed(1)}} dB` +
      `</p>`;

    if (!state.activeOutcomes.has(rec.out)) {{
      filterNotice.style.display = "block";
      filterNotice.innerHTML = `This recording (${{meta.short}}) is hidden by the outcome filters above. <button type="button" id="showHiddenGroupBtn" style="margin-left:6px;">Show ${{rec.out.replace("->", "→")}}</button>`;
      document.getElementById("showHiddenGroupBtn").onclick = () => {{
        state.activeOutcomes.add(rec.out);
        filterCheckboxes.forEach(cb => {{ if (cb.value === rec.out) cb.checked = true; }});
        updateAll();
      }};
    }} else {{
      filterNotice.style.display = "none";
    }}

    if (!rec.agree) {{
      disagreeNote.style.display = "block";
      disagreeNote.innerHTML =
        `Note: Original GPU prediction (<em>${{rec.ops}}</em>) differs from the local CPU prediction (<em>${{rec.ps}}</em>) used with these internal features.`;
    }} else {{
      disagreeNote.style.display = "none";
    }}

    const signMargin = (rec.m >= 0 ? "+" : "") + rec.m.toFixed(3);
    const shortSession = rec.sess.split("/").slice(-1)[0];
    table.innerHTML = `
      <tr><td>Outcome group</td><td>${{meta.label}}</td></tr>
      <tr><td>True species</td><td><em>${{rec.ts}}</em></td></tr>
      <tr><td>Predicted species (local CPU)</td><td><em>${{rec.ps}}</em></td></tr>
      <tr><td>Original prediction (GPU CSV)</td><td><em>${{rec.ops}}</em> (${{rec.agree ? "agrees" : "differs"}})</td></tr>
      <tr><td>Prediction confidence</td><td>${{(rec.conf * 100).toFixed(1)}}%</td></tr>
      <tr><td>Pairwise logit margin (gambiae &minus; arabiensis)</td><td>${{signMargin}}</td></tr>
      <tr><td>Frequency peak (200&ndash;1,500 Hz)</td><td>${{rec.bp.toFixed(1)}} Hz</td></tr>
      <tr><td>Estimated fundamental f<sub>0</sub></td><td>${{rec.f0.toFixed(1)}} Hz</td></tr>
      <tr><td>Estimated SNR</td><td>${{rec.snr.toFixed(2)}} dB</td></tr>
      <tr><td>Recording session</td><td title="${{rec.sess}}">${{shortSession}}</td></tr>
      <tr><td>Sample ID</td><td class="mono">${{rec.id}}</td></tr>
    `;
  }}

  function updateNeighborChart(initial) {{
    const xLabels = DATA.stages.map(s => s.short);
    const rec = state.selectedId ? BY_ID.get(state.selectedId) : null;
    const traces = [];

    if (rec) {{
      const grp = DATA.groupAverages[rec.out];
      const meta = OUTCOME_META[rec.out];
      const grpColor = rec.out === "A->G" ? DATA.colors["A->G"] : (rec.out === "G->A" ? DATA.colors["G->A"] : meta.color);

      traces.push({{
        type: "scatter",
        mode: "lines",
        x: xLabels.concat([...xLabels].reverse()),
        y: grp.ci_hi.concat([...grp.ci_lo].reverse()),
        fill: "toself",
        fillcolor: "rgba(120,120,115,0.14)",
        line: {{ width: 0 }},
        hoverinfo: "skip",
        showlegend: false,
      }});

      traces.push({{
        type: "scatter",
        mode: "lines+markers",
        name: `Full ${{rec.out.replace("->", "→")}} group average (n=${{grp.n.toLocaleString()}})`,
        x: xLabels,
        y: grp.mean,
        line: {{ color: "#555450", width: 2.2, dash: "dash" }},
        marker: {{ size: 6, color: "#555450" }},
        customdata: grp.ci_lo.map((lo, i) => [lo, grp.ci_hi[i]]),
        hovertemplate: "<b>Group mean (%{{x}})</b><br>%{{y:.1f}}% gambiae neighbors<br>95% CI: [%{{customdata[0]:.1f}}%, %{{customdata[1]:.1f}}%]<extra></extra>",
      }});

      traces.push({{
        type: "scatter",
        mode: "lines+markers",
        name: "Selected recording",
        x: xLabels,
        y: rec.knn,
        line: {{ color: grpColor, width: 3.0 }},
        marker: {{
          size: xLabels.map((_, idx) =>
            (idx === STAGE_MAP.get(state.leftStage).idx || idx === STAGE_MAP.get(state.rightStage).idx) ? 11 : 7.5
          ),
          color: grpColor,
          line: {{ color: "#ffffff", width: 1.5 }},
        }},
        hovertemplate: "<b>Selected recording (%{{x}})</b><br>%{{y:.1f}}% gambiae neighbors<extra></extra>",
      }});

      traces.push({{
        type: "scatter",
        mode: "lines",
        name: "50% balanced mix",
        x: xLabels,
        y: [50, 50, 50, 50, 50],
        line: {{ color: "#8a8983", width: 1.4, dash: "dot" }},
        hoverinfo: "skip",
      }});
    }}

    const leftIdx = STAGE_MAP.get(state.leftStage).idx;
    const rightIdx = STAGE_MAP.get(state.rightStage).idx;
    const shapes = [];
    [leftIdx, rightIdx].forEach((idx, which) => {{
      shapes.push({{
        type: "line", xref: "x", x0: xLabels[idx], x1: xLabels[idx], yref: "y", y0: 0, y1: 100,
        line: {{ color: which === 0 ? "rgba(36,113,163,0.22)" : "rgba(192,57,43,0.22)", width: 1.5 }},
      }});
    }});

    const layout = {{
      margin: {{ l: 50, r: 14, t: 30, b: 34 }},
      paper_bgcolor: "#ffffff",
      plot_bgcolor: "#ffffff",
      yaxis: {{
        title: {{ text: "Gambiae neighbors (%)", font: {{ size: 12, color: "#333333" }} }},
        range: [0, 100],
        dtick: 25,
        showline: true,
        linecolor: "#cccccc",
        gridcolor: "#eeeeee",
      }},
      xaxis: {{
        showline: true,
        linecolor: "#cccccc",
        gridcolor: "#f3f3f3",
        tickfont: {{ size: 12 }},
      }},
      legend: {{ orientation: "h", y: 1.15, x: 0, font: {{ size: 11.5 }} }},
      shapes: shapes,
    }};

    const fn = initial ? Plotly.newPlot : Plotly.react;
    fn(knnPlotEl, traces, layout, PLOT_CONFIG);
  }}

  function selectRecording(sampleId) {{
    if (!BY_ID.has(sampleId)) return;
    state.selectedId = sampleId;
    sampleSearch.value = sampleId;
    searchStatus.textContent = "";
    updateAll();
  }}

  function updateAll(initial = false) {{
    updateRepresentationPlots(initial);
    updateRecordingDetails();
    updateNeighborChart(initial);
  }}

  initControls();
  sampleSearch.value = state.selectedId;
  updateAll(true);

  leftPlotEl.on("plotly_click", ev => {{
    if (ev && ev.points && ev.points.length && ev.points[0].customdata) {{
      selectRecording(ev.points[0].customdata);
    }}
  }});
  rightPlotEl.on("plotly_click", ev => {{
    if (ev && ev.points && ev.points.length && ev.points[0].customdata) {{
      selectRecording(ev.points[0].customdata);
    }}
  }});

  leftSelect.addEventListener("change", () => {{
    state.leftStage = leftSelect.value;
    updateRepresentationPlots(false);
    updateNeighborChart(false);
  }});
  rightSelect.addEventListener("change", () => {{
    state.rightStage = rightSelect.value;
    updateRepresentationPlots(false);
    updateNeighborChart(false);
  }});
  filterCheckboxes.forEach(cb => {{
    cb.addEventListener("change", () => {{
      if (cb.checked) state.activeOutcomes.add(cb.value);
      else state.activeOutcomes.delete(cb.value);
      updateRepresentationPlots(false);
      updateRecordingDetails();
    }});
  }});
  function handleSearch() {{
    const q = sampleSearch.value.trim();
    if (!q) {{
      searchStatus.textContent = "";
      return;
    }}
    if (BY_ID.has(q)) {{
      selectRecording(q);
    }} else {{
      const match = DATA.recordings.find(r => r.id.startsWith(q));
      if (match) {{
        selectRecording(match.id);
      }} else {{
        searchStatus.textContent = "No matching recording in the 1,000-recording subset.";
      }}
    }}
  }}
  selectSampleBtn.addEventListener("click", handleSearch);
  sampleSearch.addEventListener("keydown", e => {{ if (e.key === "Enter") handleSearch(); }});

  resetBtn.addEventListener("click", () => {{
    state.leftStage = "input_mel";
    state.rightStage = "stage4";
    state.activeOutcomes = new Set(PLOT_ORDER);
    state.selectedId = DATA.defaultSampleId;
    leftSelect.value = state.leftStage;
    rightSelect.value = state.rightStage;
    filterCheckboxes.forEach(cb => {{ cb.checked = true; }});
    sampleSearch.value = state.selectedId;
    searchStatus.textContent = "";
    updateAll(false);
  }});
}})();
</script>
</body>
</html>
"""


def build_matched_html(payload: dict[str, Any], plotly_js: str) -> str:
    data_json = _safe_json_for_script(payload)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Comparison of matched recordings</title>
<style>{SHARED_CSS}</style>
<script>{plotly_js}</script>
</head>
<body>
<div class="container">
  <header>
    <h1>Comparison of matched recordings</h1>
    <p class="subtitle">
      Select a matched pair and a masking condition to compare the recordings and their classification evidence.
    </p>
  </header>

  <div class="controls-block" aria-label="Pair and masking controls">
    <div class="controls-row">
      <div class="control-group">
        <button id="prevPairBtn" type="button">Previous</button>
        <label for="pairSelect">Pair:</label>
        <select id="pairSelect" style="max-width:340px;"></select>
        <button id="nextPairBtn" type="button">Next</button>
        <button id="defaultPairBtn" type="button">Figure 3 pair</button>
      </div>
      <div class="control-group">
        <label for="sortSelect">Sort by:</label>
        <select id="sortSelect">
          <option value="pairId">Pair ID (0–506)</option>
          <option value="dfHz">Smallest frequency diff</option>
          <option value="agConf">Highest A→G confidence</option>
          <option value="maxShift">Strongest max-CAM shift (A→G)</option>
          <option value="dSnr">Largest |SNR diff|</option>
        </select>
      </div>
    </div>

    <div class="controls-row">
      <div class="pair-info" id="pairSummary"></div>
    </div>

    <div class="controls-row">
      <div class="control-group" role="radiogroup" aria-label="Masking condition">
        <span>Mask:</span>
        <label class="check-item"><input type="radio" name="maskMode" value="none" checked> No mask</label>
        <label class="check-item"><input type="radio" name="maskMode" value="max_cam"> Maximum CAM</label>
        <label class="check-item"><input type="radio" name="maskMode" value="min_cam"> Minimum CAM</label>
        <label class="check-item"><input type="radio" name="maskMode" value="min_abs_cam"> Lowest |CAM|</label>
        <label class="check-item"><input type="radio" name="maskMode" value="random_mean"> Random (mean of 5)</label>
      </div>
      <span id="randomMaskNote" style="display:none; font-size:12px; color:#555555;">
        Average of 5 random masks (individual locations not saved).
      </span>
    </div>
  </div>

  <div class="grid-pair">
    <div>
      <h2>Correct: A &rarr; A</h2>
      <div class="clip-meta" id="aaStats"></div>
      <div class="warn-text" id="aaWarn" style="display:none; margin:0 0 4px 0;"></div>
      <div id="aaSpecPlot" style="width:100%; height:245px;"></div>
      <div id="aaCamPlot" style="width:100%; height:215px; margin-top:2px;"></div>
    </div>

    <div>
      <h2>Incorrect: A &rarr; G</h2>
      <div class="clip-meta" id="agStats"></div>
      <div class="warn-text" id="agWarn" style="display:none; margin:0 0 4px 0;"></div>
      <div id="agSpecPlot" style="width:100%; height:245px;"></div>
      <div id="agCamPlot" style="width:100%; height:215px; margin-top:2px;"></div>
    </div>
  </div>

  <p class="note">
    Both recordings use the same spectrogram (&minus;80 to 0 dB) and CAM (&plusmn;<span id="camVmaxLabel"></span>, clipped for display; hover shows exact values) color scales.
    Positive CAM values favor <em>An. gambiae</em>; negative values favor <em>An. arabiensis</em>, and the 4 &times; 6 grid provides approximate localization.
  </p>

  <div class="section">
    <h2>Masking results</h2>
    <div id="maskResultArea"></div>
    <p class="note">
      Margin = logit(<em>gambiae</em>) &minus; logit(<em>arabiensis</em>). Negative changes shift preference toward <em>An. arabiensis</em>; positive changes shift it toward <em>An. gambiae</em>. A change in pairwise margin does not necessarily change the final six-class prediction.
    </p>
  </div>

  <div class="section">
    <div class="grid-2">
      <div>
        <h2>Masking effects vs. group average</h2>
        <div id="aggOccPlot" style="width:100%; height:265px;"></div>
        <p class="note">
          Selected pair (bars) vs. 507-pair averages (diamonds, 95% CI).
        </p>
      </div>

      <div>
        <h2>CAM activity by frequency region</h2>
        <div id="rowSharePlot" style="width:100%; height:265px;"></div>
        <p class="note">
          Share of unsigned |CAM| per frequency region: selected pair (bars) vs. 507-pair averages (diamonds).
        </p>
      </div>
    </div>
  </div>

  <div class="section">
    <details id="pairDetails">
      <summary>Recording details</summary>
      <div class="details-body" id="pairDetailsBody"></div>
    </details>

    <details id="marginPlotDetails">
      <summary>Margin plot</summary>
      <div class="details-body">
        <div id="marginPlot" style="width:100%; height:180px;"></div>
        <p class="note">
          Original vs. masked pairwise margin (logit(<em>gambiae</em>) &minus; logit(<em>arabiensis</em>)) for both recordings.
        </p>
      </div>
    </details>

    <details id="methodDetails">
      <summary>Methodological details</summary>
      <div class="details-body">
        <ul class="method-list">
          <li><strong>Matched pairs:</strong> 507 within-session 1-to-1 frequency-matched <em>An. arabiensis</em> pairs (<code>A&rarr;A</code> vs. <code>A&rarr;G</code>, |&Delta;peak| &le; 35 Hz), grouped by local CPU <code>float32</code> predictions so activations, CAMs, and margins come from the same forward pass.</li>
          <li><strong>Spectrograms:</strong> 128 Slaney Mel bins &times; 163 time frames (0&ndash;0.65 s) on a shared &minus;80 to 0 dB Magma scale.</li>
          <li><strong>Contrastive CAM:</strong> Exact Stage-4 linear readout <code>CAM(gambiae) &minus; CAM(arabiensis)</code> on a 4 &times; 6 grid; convolutional receptive fields overlap, so each row corresponds only approximately to its nominal Mel frequency range. The displayed color scale is fixed at &plusmn;<span id="camVmaxMethodLabel"></span> (98th percentile of matched |CAM|; maximum |CAM| = <span id="camAbsMaxLabel"></span>); hover shows exact unclipped values.</li>
          <li><strong>Equal-area masking:</strong> Each mask sets one 32 &times; 27 (864-pixel, 4.14% area) block of the normalized log-Mel spectrogram to the &minus;80 dB floor before re-evaluating the frozen model. The random control averages five random equal-area masks per recording (individual random mask coordinates were not stored).</li>
        </ul>
      </div>
    </details>
  </div>
</div>

<script>
(function() {{
  const DATA = {data_json};
  const PAIRS_BY_ID = new Map(DATA.pairs.map(p => [p.pairId, p]));
  const SPEC_CACHE = new Map();

  const PLOT_CONFIG = {{
    responsive: true,
    displaylogo: false,
    modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d", "hoverClosestCartesian", "hoverCompareCartesian", "toggleSpikelines"],
  }};

  const CAM_COLORSCALE = [
    [0.0, DATA.contrastColors[0]],
    [0.25, DATA.contrastColors[1]],
    [0.5, DATA.contrastColors[2]],
    [0.75, DATA.contrastColors[3]],
    [1.0, DATA.contrastColors[4]],
  ];

  // Magma-compatible perceptually uniform stops (-80 to 0 dB)
  const MAGMA_SCALE = [
    [0.0, "#000004"], [0.125, "#180f3d"], [0.25, "#440f76"], [0.375, "#721f81"],
    [0.5, "#9f2f7f"], [0.625, "#cd4071"], [0.75, "#f1605d"], [0.875, "#fd9668"], [1.0, "#fcfdbf"]
  ];

  const MEL_TICKS = [0, 31, 63, 95, 127];
  const MEL_TICK_TEXT = MEL_TICKS.map(i => `${{Math.round(DATA.melCentersHz[i]).toLocaleString()}}`);
  const Y_BINS = Array.from({{ length: 128 }}, (_, i) => i);
  const ROW_RANGES = DATA.rowLabels.map(r => r.range);
  const COL_LABELS = ["c0", "c1", "c2", "c3", "c4", "c5"];

  document.getElementById("camVmaxLabel").textContent = DATA.camScale.vmax.toFixed(1);
  document.getElementById("camVmaxMethodLabel").textContent = DATA.camScale.vmax.toFixed(1);
  document.getElementById("camAbsMaxLabel").textContent = DATA.camScale.absMax.toFixed(1);

  const state = {{
    orderedPairIds: DATA.pairs.map(p => p.pairId),
    pairId: DATA.defaultPairId,
    maskMode: "none",
    sortMode: "pairId",
    renderSeq: 0,
    lastStacked: window.innerWidth <= 960,
  }};

  const pairSelect = document.getElementById("pairSelect");
  const sortSelect = document.getElementById("sortSelect");
  const prevBtn = document.getElementById("prevPairBtn");
  const nextBtn = document.getElementById("nextPairBtn");
  const defaultBtn = document.getElementById("defaultPairBtn");
  const maskRadios = Array.from(document.querySelectorAll('input[name="maskMode"]'));
  const marginPlotDetails = document.getElementById("marginPlotDetails");

  function fmtSigned(v, digits = 2) {{
    return (v >= 0 ? "+" : "") + v.toFixed(digits);
  }}

  async function decodeSpectrogram(sampleId, encoded) {{
    if (SPEC_CACHE.has(sampleId)) return SPEC_CACHE.get(sampleId);
    const binStr = atob(encoded);
    const bytes = new Uint8Array(binStr.length);
    for (let i = 0; i < binStr.length; i++) bytes[i] = binStr.charCodeAt(i);

    const ds = new DecompressionStream("deflate");
    const writer = ds.writable.getWriter();
    writer.write(bytes);
    writer.close();
    const rawBuf = await new Response(ds.readable).arrayBuffer();
    const raw = new Uint8Array(rawBuf);

    const matrix = new Array(128);
    const scale = 80.0 / 255.0;
    for (let r = 0; r < 128; r++) {{
      const row = new Array(163);
      let acc = 0;
      const base = r * 163;
      for (let c = 0; c < 163; c++) {{
        acc = (acc + raw[base + c]) & 255;
        row[c] = acc * scale - 80.0;
      }}
      matrix[r] = row;
    }}
    SPEC_CACHE.set(sampleId, matrix);
    return matrix;
  }}

  function makeMaskedSpectrogram(original, row, col) {{
    const g = DATA.maskGeometry;
    const melStart = row * g.melHeight;
    const melEnd = melStart + g.melHeight;
    const frameStart = g.colStarts[col];
    const frameEnd = frameStart + g.timeWidth;
    const copy = original.map(arr => arr.slice());
    for (let r = melStart; r < melEnd; r++) {{
      for (let c = frameStart; c < frameEnd; c++) {{
        copy[r][c] = -80.0;
      }}
    }}
    return copy;
  }}

  function formatPairOption(p) {{
    const figTag = p.isDefault ? " (Fig. 3)" : "";
    if (state.sortMode === "agConf") {{
      return `Pair #${{p.pairId}}${{figTag}} — A→G conf. ${{(p.ag.conf * 100).toFixed(1)}}%`;
    }}
    if (state.sortMode === "maxShift") {{
      return `Pair #${{p.pairId}}${{figTag}} — Max-CAM shift ${{fmtSigned(p.ag.deltas.max_cam)}}`;
    }}
    if (state.sortMode === "dSnr") {{
      return `Pair #${{p.pairId}}${{figTag}} — SNR diff ${{fmtSigned(p.dSnr, 1)}} dB`;
    }}
    return `Pair #${{p.pairId}}${{figTag}} — Δf ${{p.dfHz.toFixed(1)}} Hz`;
  }}

  function sortAndPopulateSelect() {{
    const sorted = [...DATA.pairs];
    if (state.sortMode === "pairId") {{
      sorted.sort((a, b) => a.pairId - b.pairId);
    }} else if (state.sortMode === "dfHz") {{
      sorted.sort((a, b) => a.dfHz - b.dfHz || a.pairId - b.pairId);
    }} else if (state.sortMode === "agConf") {{
      sorted.sort((a, b) => b.ag.conf - a.ag.conf || a.pairId - b.pairId);
    }} else if (state.sortMode === "maxShift") {{
      sorted.sort((a, b) => a.ag.deltas.max_cam - b.ag.deltas.max_cam || a.pairId - b.pairId);
    }} else if (state.sortMode === "dSnr") {{
      sorted.sort((a, b) => Math.abs(b.dSnr) - Math.abs(a.dSnr) || a.pairId - b.pairId);
    }}
    state.orderedPairIds = sorted.map(p => p.pairId);

    pairSelect.innerHTML = "";
    const frag = document.createDocumentFragment();
    sorted.forEach(p => {{
      frag.appendChild(new Option(formatPairOption(p), String(p.pairId)));
    }});
    pairSelect.appendChild(frag);
    pairSelect.value = String(state.pairId);
  }}

  function renderClipMeta(clip, statsEl, warnEl) {{
    statsEl.textContent =
      `Confidence: ${{(clip.conf * 100).toFixed(1)}}% · ` +
      `Peak: ${{clip.bp.toFixed(1)}} Hz · ` +
      `Est. SNR: ${{clip.snr.toFixed(1)}} dB`;
    if (!clip.agree) {{
      warnEl.style.display = "block";
      warnEl.innerHTML = `Note: Original GPU prediction (<em>${{clip.ops}}</em>) differs from the local CPU prediction shown here.`;
    }} else {{
      warnEl.style.display = "none";
      warnEl.textContent = "";
    }}
  }}

  function renderSpectrogram(el, zMatrix, clip, showColorbar) {{
    const isDetMask = state.maskMode === "max_cam" || state.maskMode === "min_cam" || state.maskMode === "min_abs_cam";
    const isStacked = window.innerWidth <= 960;
    let displayZ = zMatrix;
    const shapes = [];
    const annotations = [];

    if (isDetMask) {{
      const [r, c] = clip.cells[state.maskMode];
      displayZ = makeMaskedSpectrogram(zMatrix, r, c);
      const g = DATA.maskGeometry;
      const mel0 = r * g.melHeight - 0.5;
      const mel1 = (r + 1) * g.melHeight - 0.5;
      const fStart = g.colStarts[c];
      const fEnd = fStart + g.timeWidth - 1;
      const dt = (DATA.frameTimesS[1] - DATA.frameTimesS[0]) * 0.5;
      const t0 = DATA.frameTimesS[fStart] - dt;
      const t1 = DATA.frameTimesS[fEnd] + dt;
      shapes.push({{
        type: "rect", xref: "x", yref: "y",
        x0: t0, x1: t1, y0: mel0, y1: mel1,
        line: {{ color: "#ffffff", width: 2.5, dash: "dash" }},
        fillcolor: "rgba(0,0,0,0)",
      }});
      annotations.push({{
        xref: "x", yref: "y",
        x: (t0 + t1) / 2, y: (mel0 + mel1) / 2,
        text: `Masked<br>(r${{r}}, c${{c}})`,
        showarrow: false,
        font: {{ size: 11, color: "#ffffff" }},
        bgcolor: "rgba(0,0,0,0.55)",
        borderpad: 2,
      }});
    }}

    const melHzCol = DATA.melCentersHz.map(hz => new Array(163).fill(hz));
    const trace = {{
      type: "heatmap",
      x: DATA.frameTimesS,
      y: Y_BINS,
      z: displayZ,
      customdata: melHzCol,
      colorscale: MAGMA_SCALE,
      zmin: -80,
      zmax: 0,
      showscale: showColorbar,
      colorbar: showColorbar ? {{
        title: {{ text: "dB", font: {{ size: 11 }} }},
        x: 1.02,
        xpad: 4,
        thickness: 12,
        len: 0.9,
        tickvals: [-80, -60, -40, -20, 0],
      }} : undefined,
      hovertemplate: "Time: %{{x:.3f}} s<br>Mel center: %{{customdata:.0f}} Hz (bin %{{y}})<br>Level: %{{z:.1f}} dB<extra></extra>",
    }};

    const rightMargin = showColorbar ? 80 : (isStacked ? 80 : 10);
    const layout = {{
      margin: {{ l: 100, r: rightMargin, t: 22, b: 36, autoexpand: false }},
      paper_bgcolor: "#ffffff",
      plot_bgcolor: "#000004",
      title: {{ text: "Log-Mel spectrogram", font: {{ size: 12.5, color: "#333333" }}, x: 0.01, xanchor: "left" }},
      xaxis: {{ title: {{ text: "Time (s)", font: {{ size: 11.5 }}, standoff: 6 }}, range: [0, 0.65] }},
      yaxis: {{
        title: {{ text: "Mel freq (Hz)", font: {{ size: 11.5 }}, standoff: 8 }},
        tickmode: "array",
        tickvals: MEL_TICKS,
        ticktext: MEL_TICK_TEXT,
        range: [-0.5, 127.5],
      }},
      shapes: shapes,
      annotations: annotations,
    }};
    Plotly.react(el, [trace], layout, PLOT_CONFIG);
  }}

  function renderCam(el, clip, showColorbar) {{
    const vmax = DATA.camScale.vmax;
    const isDetMask = state.maskMode === "max_cam" || state.maskMode === "min_cam" || state.maskMode === "min_abs_cam";
    const isStacked = window.innerWidth <= 960;

    const hoverText = clip.cam.map((rowVals, r) =>
      rowVals.map((v, c) => {{
        const dir = v > 0.05 ? "Favors An. gambiae" : (v < -0.05 ? "Favors An. arabiensis" : "Near neutral");
        return `<b>Row ${{r}}, Col ${{c}}</b><br>` +
          `Approx. band: ${{DATA.rowLabels[r].range}}<br>` +
          `Exact CAM value: ${{fmtSigned(v, 3)}}<br>${{dir}}`;
      }})
    );

    const annotations = [];
    for (let r = 0; r < 4; r++) {{
      for (let c = 0; c < 6; c++) {{
        const v = clip.cam[r][c];
        const darkBg = Math.abs(v) > vmax * 0.52;
        annotations.push({{
          xref: "x", yref: "y", x: COL_LABELS[c], y: ROW_RANGES[r],
          text: (v >= 0 ? "+" : "") + v.toFixed(1),
          showarrow: false,
          font: {{ size: 11, color: darkBg ? "#ffffff" : "#171715", family: "ui-monospace, monospace" }},
        }});
      }}
    }}

    const shapes = [];
    if (isDetMask) {{
      const [mr, mc] = clip.cells[state.maskMode];
      shapes.push({{
        type: "rect", xref: "x", yref: "y",
        x0: mc - 0.48, x1: mc + 0.48, y0: mr - 0.48, y1: mr + 0.48,
        line: {{ color: "#111111", width: 3.2 }},
        fillcolor: "rgba(0,0,0,0)",
      }});
      shapes.push({{
        type: "rect", xref: "x", yref: "y",
        x0: mc - 0.44, x1: mc + 0.44, y0: mr - 0.44, y1: mr + 0.44,
        line: {{ color: "#ffffff", width: 1.4 }},
        fillcolor: "rgba(0,0,0,0)",
      }});
    }}

    const trace = {{
      type: "heatmap",
      x: COL_LABELS,
      y: ROW_RANGES,
      z: clip.cam,
      text: hoverText,
      hovertemplate: "%{{text}}<extra></extra>",
      colorscale: CAM_COLORSCALE,
      zmin: -vmax,
      zmax: vmax,
      zmid: 0,
      xgap: 2,
      ygap: 2,
      showscale: showColorbar,
      colorbar: showColorbar ? {{
        title: {{ text: "CAM", font: {{ size: 11 }} }},
        x: 1.02,
        xpad: 4,
        thickness: 12,
        len: 0.88,
      }} : undefined,
    }};

    const rightMargin = showColorbar ? 80 : (isStacked ? 80 : 10);
    const layout = {{
      margin: {{ l: 100, r: rightMargin, t: 22, b: 36, autoexpand: false }},
      paper_bgcolor: "#ffffff",
      plot_bgcolor: "#ffffff",
      title: {{ text: "Contrastive CAM (4 × 6)", font: {{ size: 12.5, color: "#333333" }}, x: 0.01, xanchor: "left" }},
      xaxis: {{ title: {{ text: "Stage-4 time column", font: {{ size: 11 }}, standoff: 6 }}, side: "bottom" }},
      yaxis: {{ automargin: false, tickfont: {{ size: 11 }} }},
      annotations: annotations,
      shapes: shapes,
    }};
    Plotly.react(el, [trace], layout, PLOT_CONFIG);
  }}

  function renderMaskResultsTable(pair) {{
    const areaEl = document.getElementById("maskResultArea");
    const isMask = state.maskMode !== "none";
    const isRand = state.maskMode === "random_mean";

    const items = [
      {{ label: "Correct A→A", clip: pair.aa }},
      {{ label: "Incorrect A→G", clip: pair.ag }},
    ];

    const rowsHtml = items.map(it => {{
      const orig = it.clip.m;
      if (!isMask) {{
        return `<tr><td>${{it.label}}</td><td class="num">${{fmtSigned(orig)}}</td><td class="num">&mdash;</td><td class="num">&mdash;</td></tr>`;
      }}
      const delta = it.clip.deltas[state.maskMode];
      const after = orig + delta;
      return `<tr><td>${{it.label}}</td><td class="num">${{fmtSigned(orig)}}</td><td class="num">${{fmtSigned(after)}}</td><td class="num"><strong>${{fmtSigned(delta)}}</strong></td></tr>`;
    }}).join("");

    let statusLine = "";
    if (!isMask) {{
      statusLine = "No masking intervention selected — showing original pairwise margins.";
    }} else if (isRand) {{
      statusLine = "Showing mean margin after five equal-area random masks.";
    }} else {{
      const [ar, ac] = pair.aa.cells[state.maskMode];
      const [gr, gc] = pair.ag.cells[state.maskMode];
      const flips = [];
      items.forEach(it => {{
        const o = it.clip.m;
        const a = o + it.clip.deltas[state.maskMode];
        if ((o > 0 && a < 0) || (o < 0 && a > 0)) flips.push(it.label);
      }});
      const flipNote = flips.length ? ` Pairwise margin changed sign for ${{flips.join(" and ")}}.` : "";
      statusLine = `Masked cells: Correct A→A (Row ${{ar}}, Col ${{ac}}; CAM ${{fmtSigned(pair.aa.cam[ar][ac], 1)}}), Incorrect A→G (Row ${{gr}}, Col ${{gc}}; CAM ${{fmtSigned(pair.ag.cam[gr][gc], 1)}}).${{flipNote}}`;
    }}

    areaEl.innerHTML = `
      <table class="margin-table">
        <thead>
          <tr>
            <th>Recording</th>
            <th class="num">Original margin</th>
            <th class="num">Masked margin</th>
            <th class="num">Change</th>
          </tr>
        </thead>
        <tbody>${{rowsHtml}}</tbody>
      </table>
      <p class="note" style="margin-top:4px; color:#333333;">${{statusLine}}</p>
    `;
  }}

  function renderMarginPlot(pair) {{
    const isMask = state.maskMode !== "none";
    const isRand = state.maskMode === "random_mean";
    const yCats = ["Incorrect A→G", "Correct A→A"];
    const origVals = [pair.ag.m, pair.aa.m];
    const traces = [{{
      type: "scatter",
      mode: "markers",
      name: "Original",
      x: origVals,
      y: yCats,
      marker: {{ size: 10, color: "#ffffff", line: {{ color: "#171715", width: 2.2 }} }},
      hovertemplate: "%{{y}} original margin: %{{x:+.3f}}<extra></extra>",
    }}];

    let maxAbs = Math.max(2.5, Math.abs(pair.aa.m), Math.abs(pair.ag.m));
    const shapes = [{{
      type: "line", xref: "x", x0: 0, x1: 0, yref: "paper", y0: 0, y1: 1,
      line: {{ color: "#666666", width: 1.3, dash: "dot" }},
    }}];

    if (isMask) {{
      const afterVals = [pair.ag.m + pair.ag.deltas[state.maskMode], pair.aa.m + pair.aa.deltas[state.maskMode]];
      maxAbs = Math.max(maxAbs, Math.abs(afterVals[0]), Math.abs(afterVals[1]));
      afterVals.forEach((av, idx) => {{
        shapes.push({{
          type: "line", xref: "x", yref: "y",
          x0: origVals[idx], x1: av, y0: yCats[idx], y1: yCats[idx],
          line: {{ color: idx === 0 ? "#c0392b" : "#d48c00", width: 3 }},
        }});
      }});
      traces.push({{
        type: "scatter",
        mode: "markers",
        name: isRand ? "Mean after 5 masks" : "After masking",
        x: afterVals,
        y: yCats,
        marker: {{ size: 11, color: ["#c0392b", "#d48c00"], symbol: "diamond" }},
        hovertemplate: "%{{y}} after masking: %{{x:+.3f}}<extra></extra>",
      }});
    }}

    const lim = Math.ceil((maxAbs + 0.6) * 2) / 2;
    const layout = {{
      margin: {{ l: 98, r: 14, t: 28, b: 38 }},
      paper_bgcolor: "#ffffff",
      plot_bgcolor: "#ffffff",
      xaxis: {{
        title: {{ text: "← Arabiensis | Margin (z_G − z_A) | Gambiae →", font: {{ size: 11.5 }}, standoff: 6 }},
        range: [-lim, lim],
        zeroline: false,
        showline: true,
        linecolor: "#cccccc",
        gridcolor: "#eeeeee",
      }},
      yaxis: {{ automargin: true }},
      legend: {{ orientation: "h", y: 1.24, x: 0, font: {{ size: 11 }} }},
      shapes: shapes,
    }};
    Plotly.react("marginPlot", traces, layout, PLOT_CONFIG);
  }}

  function renderAggregateOcclusion(pair) {{
    const conds = [
      ["max_cam", "Max CAM"],
      ["min_cam", "Min CAM"],
      ["min_abs_cam", "Low |CAM|"],
      ["random_mean", "Random (5)"],
    ];
    const xLabels = conds.map(c => c[1]);
    const selIdx = conds.findIndex(c => c[0] === state.maskMode);
    const hasHighlight = selIdx >= 0;

    const barOpacities = conds.map((_, i) => (!hasHighlight ? 0.9 : (i === selIdx ? 1.0 : 0.42)));
    const barLineWidths = conds.map((_, i) => (hasHighlight && i === selIdx ? 1.5 : 0));

    const traces = [
      {{
        type: "bar", name: "Selected A→A",
        x: xLabels, y: conds.map(c => pair.aa.deltas[c[0]]),
        marker: {{
          color: "#eda100",
          opacity: barOpacities,
          line: {{ color: "#7a4e00", width: barLineWidths }},
        }},
        hovertemplate: "Selected A→A (%{{x}}): %{{y:+.3f}}<extra></extra>",
      }},
      {{
        type: "bar", name: "Selected A→G",
        x: xLabels, y: conds.map(c => pair.ag.deltas[c[0]]),
        marker: {{
          color: "#c0392b",
          opacity: barOpacities,
          line: {{ color: "#6e1b14", width: barLineWidths }},
        }},
        hovertemplate: "Selected A→G (%{{x}}): %{{y:+.3f}}<extra></extra>",
      }},
      {{
        type: "scatter", mode: "markers", name: "507 A→A mean",
        x: xLabels, y: conds.map(c => DATA.aggOcclusion["A->A"][c[0]].mean),
        error_y: {{
          type: "data", symmetric: false,
          array: conds.map(c => DATA.aggOcclusion["A->A"][c[0]].ci_hi - DATA.aggOcclusion["A->A"][c[0]].mean),
          arrayminus: conds.map(c => DATA.aggOcclusion["A->A"][c[0]].mean - DATA.aggOcclusion["A->A"][c[0]].ci_lo),
          color: "#7a4e00", thickness: 1.5, width: 4,
        }},
        marker: {{ symbol: "diamond", size: 8, color: "#7a4e00", line: {{ color: "#ffffff", width: 1 }} }},
        hovertemplate: "507 A→A mean (%{{x}}): %{{y:+.3f}}<extra></extra>",
      }},
      {{
        type: "scatter", mode: "markers", name: "507 A→G mean",
        x: xLabels, y: conds.map(c => DATA.aggOcclusion["A->G"][c[0]].mean),
        error_y: {{
          type: "data", symmetric: false,
          array: conds.map(c => DATA.aggOcclusion["A->G"][c[0]].ci_hi - DATA.aggOcclusion["A->G"][c[0]].mean),
          arrayminus: conds.map(c => DATA.aggOcclusion["A->G"][c[0]].mean - DATA.aggOcclusion["A->G"][c[0]].ci_lo),
          color: "#6e1b14", thickness: 1.5, width: 4,
        }},
        marker: {{ symbol: "diamond", size: 8, color: "#6e1b14", line: {{ color: "#ffffff", width: 1 }} }},
        hovertemplate: "507 A→G mean (%{{x}}): %{{y:+.3f}}<extra></extra>",
      }},
    ];

    const shapes = hasHighlight ? [{{
      type: "rect",
      xref: "x",
      yref: "paper",
      x0: selIdx - 0.44,
      x1: selIdx + 0.44,
      y0: 0,
      y1: 1,
      fillcolor: "rgba(0,0,0,0.045)",
      line: {{ color: "#cccccc", width: 1 }},
      layer: "below",
    }}] : [];

    const layout = {{
      barmode: "group",
      margin: {{ l: 52, r: 10, t: 38, b: 32 }},
      paper_bgcolor: "#ffffff",
      plot_bgcolor: "#ffffff",
      yaxis: {{
        title: {{ text: "Δ margin (z_G − z_A)", font: {{ size: 11.5 }} }},
        zeroline: true,
        zerolinecolor: "#555555",
        showline: true,
        linecolor: "#cccccc",
        gridcolor: "#eeeeee",
      }},
      xaxis: {{ showline: true, linecolor: "#cccccc", tickfont: {{ size: 11.5 }} }},
      legend: {{ orientation: "h", y: 1.2, x: 0, font: {{ size: 11 }} }},
      shapes: shapes,
    }};
    Plotly.react("aggOccPlot", traces, layout, PLOT_CONFIG);
  }}

  function renderRowShares(pair) {{
    const yLabels = ROW_RANGES;
    const traces = [
      {{
        type: "bar", orientation: "h", name: "Selected A→A",
        y: yLabels, x: pair.aa.rowShare,
        marker: {{ color: "#eda100" }},
        hovertemplate: "Selected A→A (%{{y}}): %{{x:.1f}}%<extra></extra>",
      }},
      {{
        type: "bar", orientation: "h", name: "Selected A→G",
        y: yLabels, x: pair.ag.rowShare,
        marker: {{ color: "#c0392b" }},
        hovertemplate: "Selected A→G (%{{y}}): %{{x:.1f}}%<extra></extra>",
      }},
      {{
        type: "scatter", mode: "markers", name: "507 A→A mean",
        y: yLabels, x: DATA.aggRowShare["A->A"],
        marker: {{ symbol: "diamond", size: 8, color: "#7a4e00", line: {{ color: "#ffffff", width: 1 }} }},
        hovertemplate: "507 A→A mean (%{{y}}): %{{x:.1f}}%<extra></extra>",
      }},
      {{
        type: "scatter", mode: "markers", name: "507 A→G mean",
        y: yLabels, x: DATA.aggRowShare["A->G"],
        marker: {{ symbol: "diamond", size: 8, color: "#6e1b14", line: {{ color: "#ffffff", width: 1 }} }},
        hovertemplate: "507 A→G mean (%{{y}}): %{{x:.1f}}%<extra></extra>",
      }},
    ];
    const layout = {{
      barmode: "group",
      margin: {{ l: 96, r: 10, t: 38, b: 36 }},
      paper_bgcolor: "#ffffff",
      plot_bgcolor: "#ffffff",
      xaxis: {{ title: {{ text: "Share of unsigned |CAM| (%)", font: {{ size: 11.5 }} }}, range: [0, 85], showline: true, linecolor: "#cccccc", gridcolor: "#eeeeee" }},
      yaxis: {{ tickfont: {{ size: 11 }} }},
      legend: {{ orientation: "h", y: 1.2, x: 0, font: {{ size: 11 }} }},
    }};
    Plotly.react("rowSharePlot", traces, layout, PLOT_CONFIG);
  }}

  function renderPairDetails(pair, pos) {{
    const shortSess = pair.sess.split("/").slice(-1)[0];
    const figNote = pair.isDefault ? " (Figure 3 exemplar pair)" : "";
    document.getElementById("pairDetailsBody").innerHTML = `
      <p class="note" style="margin:0 0 8px 0; color:#333333;">
        Pair ID: <strong>#${{pair.pairId}}</strong>${{figNote}} &middot;
        Position in current sort: <strong>${{pos + 1}} of ${{DATA.pairs.length}}</strong> &middot;
        Session: <strong title="${{pair.sess}}">${{shortSess}}</strong> &middot;
        Frequency diff: <strong>${{pair.dfHz.toFixed(1)}} Hz</strong> &middot;
        Est. SNR diff (A→G &minus; A→A): <strong>${{fmtSigned(pair.dSnr, 2)}} dB</strong>
      </p>
      <table class="detail-table">
        <thead>
          <tr><th>Field</th><th>Correct: A &rarr; A</th><th>Incorrect: A &rarr; G</th></tr>
        </thead>
        <tbody>
          <tr><td>Sample ID</td><td class="mono">${{pair.aa.id}}</td><td class="mono">${{pair.ag.id}}</td></tr>
          <tr><td>Predicted species (local CPU)</td><td><em>${{pair.aa.ps}}</em> (${{(pair.aa.conf * 100).toFixed(1)}}%)</td><td><em>${{pair.ag.ps}}</em> (${{(pair.ag.conf * 100).toFixed(1)}}%)</td></tr>
          <tr><td>Original prediction (GPU CSV)</td><td><em>${{pair.aa.ops}}</em> (${{pair.aa.agree ? "agrees" : "differs"}})</td><td><em>${{pair.ag.ops}}</em> (${{pair.ag.agree ? "agrees" : "differs"}})</td></tr>
          <tr><td>Original pairwise margin</td><td>${{fmtSigned(pair.aa.m, 3)}}</td><td>${{fmtSigned(pair.ag.m, 3)}}</td></tr>
          <tr><td>Frequency peak (200&ndash;1,500 Hz)</td><td>${{pair.aa.bp.toFixed(1)}} Hz</td><td>${{pair.ag.bp.toFixed(1)}} Hz</td></tr>
          <tr><td>Estimated fundamental f<sub>0</sub></td><td>${{pair.aa.f0.toFixed(1)}} Hz</td><td>${{pair.ag.f0.toFixed(1)}} Hz</td></tr>
          <tr><td>Estimated SNR</td><td>${{pair.aa.snr.toFixed(2)}} dB</td><td>${{pair.ag.snr.toFixed(2)}} dB</td></tr>
        </tbody>
      </table>
    `;
  }}

  async function renderPair() {{
    const seq = ++state.renderSeq;
    const pair = PAIRS_BY_ID.get(state.pairId);
    const pos = state.orderedPairIds.indexOf(state.pairId);

    pairSelect.value = String(state.pairId);
    prevBtn.disabled = pos <= 0;
    nextBtn.disabled = pos >= state.orderedPairIds.length - 1;

    const figLabel = pair.isDefault ? ", Figure 3 pair" : "";
    document.getElementById("pairSummary").textContent =
      `Pair ${{pos + 1}} of ${{DATA.pairs.length}} (ID #${{pair.pairId}}${{figLabel}}) · Same session · Frequency difference: ${{pair.dfHz.toFixed(1)}} Hz`;

    document.getElementById("randomMaskNote").style.display =
      state.maskMode === "random_mean" ? "inline" : "none";
    maskRadios.forEach(r => {{ r.checked = (r.value === state.maskMode); }});

    renderClipMeta(pair.aa, document.getElementById("aaStats"), document.getElementById("aaWarn"));
    renderClipMeta(pair.ag, document.getElementById("agStats"), document.getElementById("agWarn"));
    renderCam("aaCamPlot", pair.aa, false);
    renderCam("agCamPlot", pair.ag, true);
    renderMaskResultsTable(pair);
    renderAggregateOcclusion(pair);
    renderRowShares(pair);
    renderPairDetails(pair, pos);
    if (marginPlotDetails.open) {{
      renderMarginPlot(pair);
    }}

    const [aaSpec, agSpec] = await Promise.all([
      decodeSpectrogram(pair.aa.id, pair.aa.spec),
      decodeSpectrogram(pair.ag.id, pair.ag.spec),
    ]);
    if (seq !== state.renderSeq) return;
    renderSpectrogram("aaSpecPlot", aaSpec, pair.aa, false);
    renderSpectrogram("agSpecPlot", agSpec, pair.ag, true);
  }}

  sortAndPopulateSelect();
  renderPair();

  pairSelect.addEventListener("change", () => {{
    state.pairId = Number(pairSelect.value);
    renderPair();
  }});
  sortSelect.addEventListener("change", () => {{
    state.sortMode = sortSelect.value;
    sortAndPopulateSelect();
    renderPair();
  }});
  prevBtn.addEventListener("click", () => {{
    const pos = state.orderedPairIds.indexOf(state.pairId);
    if (pos > 0) {{
      state.pairId = state.orderedPairIds[pos - 1];
      renderPair();
    }}
  }});
  nextBtn.addEventListener("click", () => {{
    const pos = state.orderedPairIds.indexOf(state.pairId);
    if (pos < state.orderedPairIds.length - 1) {{
      state.pairId = state.orderedPairIds[pos + 1];
      renderPair();
    }}
  }});
  defaultBtn.addEventListener("click", () => {{
    state.pairId = DATA.defaultPairId;
    renderPair();
  }});
  maskRadios.forEach(radio => {{
    radio.addEventListener("change", () => {{
      if (radio.checked) {{
        state.maskMode = radio.value;
        renderPair();
      }}
    }});
  }});
  marginPlotDetails.addEventListener("toggle", () => {{
    if (marginPlotDetails.open) {{
      const pair = PAIRS_BY_ID.get(state.pairId);
      renderMarginPlot(pair);
      requestAnimationFrame(() => Plotly.Plots.resize("marginPlot"));
    }}
  }});
  window.addEventListener("resize", () => {{
    const stacked = window.innerWidth <= 960;
    if (stacked !== state.lastStacked) {{
      state.lastStacked = stacked;
      renderPair();
    }} else if (marginPlotDetails.open) {{
      Plotly.Plots.resize("marginPlot");
    }}
  }});
}})();
</script>
</body>
</html>
"""


def main() -> None:
    t_start = time.perf_counter()
    print("1. Loading and verifying Phase II caches and summaries...")
    src = load_and_verify_sources()

    print("2. Preparing Learned Representation Explorer (P2-RQ1)...")
    rep_payload, rep_stats = prepare_representation_payload(src)
    print(f"   Verified {rep_stats['n_recordings']} projected recordings across {rep_stats['n_stages']} stages.")
    print(f"   Default recording: {rep_stats['default_sample_id']} ({rep_stats['default_rule']})")

    print("3. Preparing Matched Recording & CAM Explorer (P2-RQ2 & P2-RQ3)...")
    matched_payload, matched_stats = prepare_matched_payload(src)
    print(
        f"   Verified {matched_stats['n_pairs']} pairs ({matched_stats['n_unique_recordings']} unique clips), "
        f"spectrograms computed in {matched_stats['spectrogram_compute_seconds']:.2f}s."
    )
    print(
        f"   Default Figure 3 pair: #{matched_stats['default_pair_id']} "
        f"(A->A={matched_stats['default_aa_id']}, A->G={matched_stats['default_ag_id']})"
    )
    print(
        f"   Alignment checks: max |CAM diff vs occlusion CSV| = {matched_stats['max_cam_val_diff_vs_occ_csv']:.2e}, "
        f"max |margin diff| = {matched_stats['max_margin_diff_vs_occ_csv']:.2e}, "
        f"exemplar spectrogram max diffs = {matched_stats['exemplar_spec_max_diff']}"
    )

    print("4. Embedding local Plotly JS bundle and writing standalone HTML files...")
    plotly_js = get_plotlyjs()
    INTERACTIVE_DIR.mkdir(parents=True, exist_ok=True)

    rep_path = INTERACTIVE_DIR / "representation_explorer.html"
    matched_path = INTERACTIVE_DIR / "matched_recording_explorer.html"

    rep_html = build_representation_html(rep_payload, plotly_js)
    matched_html = build_matched_html(matched_payload, plotly_js)

    rep_path.write_text(rep_html, encoding="utf-8")
    matched_path.write_text(matched_html, encoding="utf-8")

    # Sanity check: ensure zero external <script src=...> or <link href="http..."> tags
    import re
    for p, html in [(rep_path, rep_html), (matched_path, matched_html)]:
        assert not re.search(r"<script[^>]+src=", html, re.IGNORECASE), f"External script tag in {p.name}"
        assert not re.search(r'<link[^>]+href=["\']https?://', html, re.IGNORECASE), f"External link tag in {p.name}"
        print(f"   Wrote {p.relative_to(ROOT)} ({p.stat().st_size / 1e6:.2f} MB)")

    print(f"Done in {time.perf_counter() - t_start:.2f}s.")


if __name__ == "__main__":
    main()
