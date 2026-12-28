"""End-to-end offline verification script for LEAF_IQ."""

import argparse
import os
from pathlib import Path
from PIL import Image

from backend.gradio_app import build_demo, on_crop_change, run_prediction
from ml.inference import LeafIQPredictor

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_splits_dir(data_root: str | None) -> Path:
    candidates = []
    if data_root:
        candidates.append(Path(data_root) / "splits")
    env_root = os.getenv("LEAF_IQ_DATA_ROOT")
    if env_root:
        candidates.append(Path(env_root) / "splits")
    candidates.append(PROJECT_ROOT / "data" / "splits")
    candidates.append(Path("D:/leaf_iq_data/splits"))
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end offline smoke tests for LEAF_IQ.")
    parser.add_argument("--data-root", default=None, help="Root data directory containing splits/")
    args = parser.parse_args()

    p = LeafIQPredictor()
    crops = p.available_crops()
    trained = [c for c in crops if c["status"] == "trained"]
    print("Available crops:", [(c["key"], c["status"]) for c in crops])
    assert trained, "Expected at least one trained crop model!"

    data_splits = _resolve_splits_dir(args.data_root)
    sample_for_checks = None
    first_crop_key = None

    for crop_info in trained:
        crop = crop_info["key"]
        test_dir = data_splits / crop / "test"
        if not test_dir.exists():
            print(f"[skip] {test_dir} missing")
            continue
        for cls_dir in sorted(d for d in test_dir.iterdir() if d.is_dir()):
            sample = next(cls_dir.glob("*.jpg"), None)
            if sample is None:
                continue
            if sample_for_checks is None:
                sample_for_checks = sample
                first_crop_key = crop
            res = p.predict(crop, Image.open(sample))
            assert res["backend"] == "onnx", f"Expected onnx backend for {crop}"
            assert res["latency_ms"] < 5000, f"Too slow: {res['latency_ms']}"
            assert len(res["prevention_steps"]) > 0
            assert len(res["sources"]) > 0
            print(
                f"[{crop:12s}] true={cls_dir.name:22s} "
                f"pred={res['predicted_label']:32s} "
                f"conf={res['confidence']*100:5.1f}% "
                f"lat={res['latency_ms']:5.1f}ms uncertain={res['is_uncertain']}"
            )

    assert sample_for_checks is not None and first_crop_key is not None, f"No test images found under {data_splits}"

    # Check uncertainty fallback
    unc = p.predict(first_crop_key, Image.open(sample_for_checks), threshold_override=0.9999)
    assert unc["is_uncertain"] and unc["predicted_label"] == "Not sure, consult an expert"
    print("[check] uncertainty fallback PASS ->", unc["predicted_label"])

    # Check unknown crop blocked
    try:
        p.predict("__nonexistent_crop__", Image.open(sample_for_checks))
        raise AssertionError("Should reject unregistered crop")
    except ValueError as e:
        print("[check] unregistered crop blocked PASS ->", e)

    # Check empty crop blocked
    try:
        p.predict("", Image.open(sample_for_checks))
        raise AssertionError("Should reject empty crop")
    except ValueError as e:
        print("[check] empty crop blocked PASS ->", e)

    # Check Gradio app builds & callbacks work cleanly for every trained crop
    demo = build_demo()
    assert demo is not None
    for crop_info in trained:
        topbar, scan_hdr, note_msg, upd_img, cam_init, upd_btn, diag_f, rail, prev = on_crop_change(crop_info["key"])
        assert upd_img.get("interactive") is True and upd_btn.get("interactive") is True, f"Crop {crop_info['key']} failed unlock"
        if crop_info.get("has_healthy") is False:
            assert "Dataset note" in note_msg, f"Expected dataset note for disease-only crop {crop_info['key']}"

    # Verify full scan prediction + real Grad-CAM attention overlay + history update
    sample_img = Image.open(sample_for_checks)
    hdr, cam_img, diag_html, rail_html, prev_html, hist_html, hist = run_prediction(first_crop_key, sample_img, [])
    assert cam_img is not None and cam_img.size == (384, 384), f"Unexpected Grad-CAM output: {cam_img}"
    assert "diag-headline" in diag_html and "LIQ-0001" in hist_html and len(hist) == 1
    assert "svg" in rail_html.lower() and "adv-sources" in prev_html
    print("[check] Gradio dark dashboard, Grad-CAM & scan log PASS!")


if __name__ == "__main__":
    main()
