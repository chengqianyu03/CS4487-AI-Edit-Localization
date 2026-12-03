import csv
import io
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from champion_v2 import PRESET_STAGE1, _load_torch_payload, build_stage2_features
from localization.data import decode_rle, read_records
from localization.forensics import (
    FORENSIC_CHANNELS,
    YCBCR_UNION_LUT,
    apply_smart_hole_closure,
    extract_calibrated_forensics,
    native_gamut_stats,
    simulate_training_regime,
)
from localization.models.champion import NATIVE_EXPERT_CHANNELS, RobustParentResidualExpert


class ChampionV2ForensicAndModelTests(unittest.TestCase):
    def test_jpeg_has_zero_false_gamut_under_union_lut(self) -> None:
        rng = np.random.default_rng(4487)
        # Create vivid saturated image with sharp edges that previously triggered float-LUT rounding
        rgb = np.zeros((128, 128, 3), dtype=np.uint8)
        rgb[:64, :64] = (250, 210, 10)
        rgb[:64, 64:] = (220, 15, 30)
        rgb[64:, :64] = (10, 180, 245)
        rgb[64:, 64:] = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)

        for quality in (75, 85, 90, 95):
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="JPEG", quality=quality, subsampling=2)
            buf.seek(0)
            jpeg_rgb = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)
            inv, _, clean_grid, has_gamut, _ = native_gamut_stats(jpeg_rgb)
            self.assertEqual(int(inv.sum()), 0)
            self.assertEqual(float(clean_grid.max()), 0.0)
            self.assertFalse(has_gamut)

            forensic = extract_calibrated_forensics(jpeg_rgb, (64, 64))
            self.assertEqual(tuple(forensic.shape), (FORENSIC_CHANNELS, 64, 64))
            # Channels 0..3 and 5 must be strictly 0 on JPEG so obs_box=1/inv=0 never suppresses masks
            self.assertEqual(float(forensic[[0, 1, 2, 3, 5]].abs().max()), 0.0)
            # Channel 4 (native high-frequency energy) remains active on JPEG
            self.assertGreater(float(forensic[4].max()), 0.0)

    def test_grok_resized_composite_preserves_boosted_gamut(self) -> None:
        rng = np.random.default_rng(99)
        bg = np.full((160, 160, 3), 128, dtype=np.uint8)
        # Valid JFIF gray (128, 128, 128) has 0 gamut invalidity
        fg_src = rng.integers(20, 235, size=(160, 160, 3), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(fg_src).resize((112, 112), Image.Resampling.BILINEAR).save(buf, format="JPEG", quality=88)
        buf.seek(0)
        fg_resized = np.asarray(
            Image.open(buf).convert("RGB").resize((160, 160), Image.Resampling.BILINEAR), dtype=np.uint8
        )
        mask = np.zeros((160, 160), dtype=bool)
        mask[32:128, 32:128] = True
        comp = np.where(mask[..., None], fg_resized, bg)

        _, _, _, has_gamut, _ = native_gamut_stats(comp)
        self.assertTrue(has_gamut)
        forensic = extract_calibrated_forensics(comp, (80, 80))
        self.assertEqual(float(forensic[5, 0, 0]), 1.0)
        self.assertGreater(float(forensic[3, 20:60, 20:60].mean()), 0.25)
        self.assertEqual(float(forensic[0, :10, :10].max()), 0.0)

    def test_simulate_training_regime_and_hole_closure(self) -> None:
        rng = np.random.default_rng(1234)
        rgb = rng.integers(10, 245, size=(96, 96, 3), dtype=np.uint8)
        mask = np.zeros((96, 96), dtype=bool)
        mask[24:72, 24:72] = True
        for _ in range(12):
            aug, drop = simulate_training_regime(rgb, mask, rng)
            self.assertEqual(aug.shape, rgb.shape)
            self.assertEqual(aug.dtype, np.uint8)
            self.assertIsInstance(drop, bool)

        prob = torch.zeros((96, 96), dtype=torch.float32)
        prob[20:76, 20:76] = 0.90
        prob[44:52, 44:52] = 0.10  # 64-px interior hole (<500 px)
        closed = apply_smart_hole_closure(prob, rgb, fg_threshold=0.42)
        self.assertGreaterEqual(float(closed[46, 46]), 0.90)

    def test_stage2_expert_zero_init_and_state_roundtrip(self) -> None:
        lut = torch.from_numpy(YCBCR_UNION_LUT.reshape(-1))
        rgb = torch.randint(0, 256, (2, 3, 64, 64), dtype=torch.uint8)
        parent = torch.randn(2, 64, 64)
        hg = torch.tensor([1.0, 0.0])
        bg = torch.tensor([0.0, 0.0])
        feats = build_stage2_features(rgb, parent, hg, bg, lut)
        self.assertEqual(tuple(feats.shape), (2, NATIVE_EXPERT_CHANNELS, 64, 64))

        expert = RobustParentResidualExpert().eval()
        with torch.no_grad():
            out = expert(feats)
        self.assertEqual(tuple(out.shape), (2, 2, 64, 64))
        # Zero-initialized final correction layer preserves parent logits at initialization
        self.assertEqual(float(out[:, 0].abs().max()), 0.0)

        state = expert.trainable_state()
        clone = RobustParentResidualExpert().eval()
        clone.load_trainable_state(state)
        for k, v in clone.trainable_state().items():
            self.assertTrue(torch.equal(v, state[k]))

    def test_sharded_checkpoint_loader_and_presets(self) -> None:
        import hashlib
        import json
        import tempfile

        self.assertEqual(set(PRESET_STAGE1.keys()), {"2nd-with-convnext", "3rd-no-convnext"})
        payload = {"epoch": 3, "config": {"arch": "convnext_b", "image_size": 896}, "ema": {"shadow": {"w": torch.arange(16)}}, "eval_ema": True}
        buf = io.BytesIO()
        torch.save(payload, buf)
        raw = buf.getvalue()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            (td_p / "best.pt.part00").write_bytes(raw[:20])
            (td_p / "best.pt.part01").write_bytes(raw[20:])
            (td_p / "best.pt.sha256.json").write_text(json.dumps({"sha256": hashlib.sha256(raw).hexdigest()}), encoding="utf-8")
            loaded = _load_torch_payload(td_p / "best.pt")
            self.assertEqual(loaded["config"], payload["config"])
            self.assertTrue(torch.equal(loaded["ema"]["shadow"]["w"], payload["ema"]["shadow"]["w"]))

    def test_exported_submissions_if_present(self) -> None:
        root = Path(__file__).resolve().parent.parent
        ds = root / "dataset"
        subs = [
            root / "submissions" / "champion_v2_5k_ensemble_web.csv",
            root / "submissions" / "champion_v2_dinoL_only_5k_web.csv",
        ]
        present = [s for s in subs if s.is_file()]
        if not (present and (ds / "test.csv").is_file()):
            self.skipTest("Submissions or dataset not present")
        csv.field_size_limit(2_147_483_647)
        test_records = read_records(ds, "test")
        for sub in present:
            with sub.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), len(test_records))
            for row, rec in zip(rows, test_records):
                self.assertEqual(row["ID"], rec.image_id)
                mask = decode_rle(row["Predicted"], rec.height, rec.width)
                self.assertEqual(mask.shape, (rec.height, rec.width))
                self.assertGreater(int(mask.sum()), 0)


if __name__ == "__main__":
    unittest.main()
