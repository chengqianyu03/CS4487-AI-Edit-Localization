import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from segment_anything.modeling import ImageEncoderViT, MaskDecoder, PromptEncoder, Sam, TwoWayTransformer

from localization.data import Record, SegmentationDataset, decode_rle, encode_rle, split_records
from localization.ema import ModelEMA
from localization.models import build_model
from localization.models.sam import PromptlessSAM
from localization.training import binary_metrics, original_probabilities, predict, segmentation_loss, train


def tiny_sam() -> Sam:
    return Sam(
        image_encoder=ImageEncoderViT(
            img_size=64, patch_size=16, embed_dim=32, depth=2, num_heads=4,
            mlp_ratio=2, out_chans=256, use_rel_pos=True, window_size=2,
            global_attn_indexes=(1,),
        ),
        prompt_encoder=PromptEncoder(
            embed_dim=256, image_embedding_size=(4, 4), input_image_size=(64, 64),
            mask_in_chans=16,
        ),
        mask_decoder=MaskDecoder(
            transformer_dim=256,
            transformer=TwoWayTransformer(depth=1, embedding_dim=256, num_heads=8, mlp_dim=256),
            num_multimask_outputs=3,
        ),
    )


class RLETests(unittest.TestCase):
    def test_column_major_known_example(self) -> None:
        expected = np.array([[0, 1, 0], [1, 0, 0]], dtype=np.uint8)
        np.testing.assert_array_equal(decode_rle("2 2", 2, 3), expected)
        self.assertEqual(encode_rle(expected, "column"), "2 2")
        self.assertEqual(encode_rle(expected, "row"), "2 1 4 1")

    def test_round_trip_and_empty_full(self) -> None:
        rng = np.random.default_rng(4487)
        for shape in ((1, 1), (3, 7), (8, 2)):
            for mask in (
                np.zeros(shape, dtype=np.uint8), np.ones(shape, dtype=np.uint8),
                rng.integers(0, 2, shape, dtype=np.uint8),
            ):
                np.testing.assert_array_equal(
                    decode_rle(encode_rle(mask, "column"), *shape), mask
                )

    def test_invalid_runs_fail(self) -> None:
        for rle in ("0 1", "1 0", "1", "6 2", "2 3 3 1", "x 2"):
            with self.subTest(rle=rle), self.assertRaises(ValueError):
                decode_rle(rle, 2, 3)


class DataAndMetricTests(unittest.TestCase):
    def test_padding_and_original_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "000001.webp"
            Image.new("RGB", (40, 20), "white").save(path, lossless=True)
            mask = np.zeros((20, 40), dtype=np.uint8)
            mask[:, :20] = 1
            record = Record("000001", encode_rle(mask, "column"), 20, 40, path, 0.5)
            sample = SegmentationDataset([record], 32, False, 1)[0]
            self.assertEqual(tuple(sample["image"].shape), (3, 32, 32))
            self.assertEqual(sample["resized_hw"].tolist(), [16, 32])
            self.assertEqual(int(sample["valid"].sum()), 512)
            self.assertEqual(int(sample["target"].sum()), 256)
            logits = torch.where(sample["target"] > 0, 20.0, -20.0).unsqueeze(0)
            prediction = original_probabilities(logits, sample["resized_hw"], record) >= 0.5
            np.testing.assert_array_equal(prediction.numpy(), mask.astype(bool))

    def test_padding_does_not_affect_loss(self) -> None:
        logits = torch.zeros(1, 1, 4, 4)
        target = torch.ones_like(logits)
        valid = torch.zeros_like(logits)
        valid[:, :, :2, :2] = 1
        initial = segmentation_loss(logits, target, valid)
        logits[:, :, 2:] = 100
        target[:, :, 2:] = 0
        self.assertAlmostEqual(float(initial), float(segmentation_loss(logits, target, valid)))

    def test_empty_metric_rules_and_per_image_values(self) -> None:
        self.assertEqual(binary_metrics(0, 0, 0), (1, 1))
        self.assertEqual(binary_metrics(0, 3, 0), (0, 0))
        self.assertEqual(binary_metrics(0, 0, 3), (0, 0))
        self.assertEqual(binary_metrics(2, 3, 4), (0.4, 0.5))

    def test_split_deterministic_disjoint_and_complete(self) -> None:
        records = [
            Record(str(i), "", 10, 10, Path(str(i)), i / 100) for i in range(100)
        ]
        train, val = split_records(records, 0.2, 4487)
        self.assertEqual((train, val), split_records(records, 0.2, 4487))
        self.assertFalse(set(train) & set(val))
        self.assertEqual(set(train) | set(val), set(records))


class ModelTests(unittest.TestCase):
    def test_dynamic_grid_batch_gradients_and_checkpoint(self) -> None:
        torch.manual_seed(4487)
        model = PromptlessSAM(tiny_sam(), image_size=32, rank=2, prompt_tokens=3)
        model.train()
        images = torch.rand(2, 3, 32, 32)
        logits = model(images)
        self.assertEqual(tuple(logits.shape), (2, 1, 32, 32))
        segmentation_loss(logits, torch.ones_like(logits), torch.ones_like(logits)).backward()
        self.assertIsNotNone(model.sparse_prompts.grad)
        self.assertGreater(float(model.sparse_prompts.grad.abs().sum()), 0)
        for block in model.sam.image_encoder.blocks:
            self.assertIsNone(block.attn.qkv.base.weight.grad)
            self.assertIsNotNone(block.attn.qkv.q_b.weight.grad)
            self.assertGreater(float(block.attn.qkv.q_b.weight.grad.abs().sum()), 0)
        parameters = [p for p in model.parameters() if p.requires_grad]
        torch.optim.AdamW(parameters, lr=1e-3).step()
        model.eval()
        with torch.no_grad():
            expected = model(images)
            separate = torch.cat([model(image.unsqueeze(0)) for image in images])
        torch.testing.assert_close(expected, separate, atol=1e-5, rtol=1e-4)
        state = model.trainable_state()
        with torch.no_grad():
            model.sparse_prompts.add_(1)
        model.load_trainable_state(state)
        with torch.no_grad():
            torch.testing.assert_close(expected, model(images))
        with self.assertRaises(ValueError):
            model.load_trainable_state({})

    def test_training_resume_and_both_submission_formats(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ("train", "test"):
                (root / split / "images").mkdir(parents=True)
            records = []
            mask = np.zeros((20, 40), dtype=np.uint8)
            mask[:, :20] = 1
            annotation = encode_rle(mask, "column")
            for i in range(5):
                image_id = f"{i:06d}"
                path = root / "train" / "images" / f"{image_id}.webp"
                Image.new("RGB", (40, 20), (100 + i, 80, 40)).save(path, lossless=True)
                records.append(Record(image_id, annotation, 20, 40, path, 0.5))
            args = SimpleNamespace(
                output=root / "run", resume=None, seed=4487, val_fraction=0.2,
                model="vit_h", image_size=32, rank=2, prompt_tokens=3,
                no_checkpointing=False, lr=1e-4, amp="off", device="cpu",
                batch_size=2, workers=0, recall_weight=None, epochs=1,
                checkpoint=root / "tiny_base.pt",
                augmentation="light", no_ema=False, ema_decay=0.999,
            )
            base = tiny_sam()
            torch.save(base.state_dict(), args.checkpoint)

            def build_tiny(checkpoint_path: Path, **config: object) -> PromptlessSAM:
                sam = tiny_sam()
                sam.load_state_dict(torch.load(checkpoint_path, weights_only=True))
                return PromptlessSAM(sam, 32, 2, 3)

            model = build_tiny(args.checkpoint)
            train_set = SegmentationDataset(records[:4], 32, True, args.seed)
            val_set = SegmentationDataset(records[4:], 32, False, args.seed)
            device = torch.device("cpu")
            train(model, train_set, val_set, args, device)
            first = torch.load(args.output / "last.pt", weights_only=True)
            self.assertEqual(first["epoch"], 1)
            self.assertTrue(first["optimizer"]["state"])
            args.resume = args.output / "last.pt"
            args.epochs = 2
            model = build_tiny(args.checkpoint)
            train(model, train_set, val_set, args, device)
            resumed = torch.load(args.output / "last.pt", weights_only=True)
            self.assertEqual(resumed["epoch"], 2)
            self.assertEqual(
                len((args.output / "metrics.jsonl").read_text().splitlines()), 2
            )
            split = json.loads((args.output / "split.json").read_text())
            self.assertEqual(len(split["train"]), 4)
            self.assertEqual(len(split["validation"]), 1)
            with (root / "test.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("ID", "annotation", "height", "width", "Usage"))
                for image_id in ("005001", "005002"):
                    Image.new("RGB", (40, 20), "white").save(
                        root / "test" / "images" / f"{image_id}.webp", lossless=True
                    )
                    writer.writerow((image_id, "", 20, 40, "Public"))
            args.data = root
            args.weights = args.output / "best.pt"
            args.rle_order = "column"
            args.threshold = None
            for format_name in ("web", "template"):
                args.submission_format = format_name
                args.output_csv = root / f"{format_name}.csv"
                with patch("localization.training.build_model", side_effect=build_tiny):
                    predict(args, device)
                with args.output_csv.open(newline="") as stream:
                    reader = csv.DictReader(stream)
                    rows = list(reader)
                    expected = ["ID", "Predicted"] if format_name == "web" else [
                        "ID", "annotation", "height", "width", "Usage",
                    ]
                    self.assertEqual(reader.fieldnames, expected)
                self.assertEqual([row["ID"] for row in rows], ["005001", "005002"])
                for row in rows:
                    encoded = row["Predicted" if format_name == "web" else "annotation"]
                    self.assertEqual(decode_rle(encoded, 20, 40).shape, (20, 40))

    def test_unet_ema_preserves_batchnorm_and_restores_raw_weights(self) -> None:
        torch.manual_seed(4487)
        model = build_model("unet", image_size=64, encoder="resnet18")
        ema = ModelEMA(model, 0.999)
        images = torch.rand(2, 3, 64, 64)
        model.train()
        logits = model(images)
        self.assertEqual(tuple(logits.shape), (2, 1, 64, 64))
        segmentation_loss(logits, torch.ones_like(logits), torch.ones_like(logits)).backward()
        torch.optim.AdamW(model.parameters(), lr=1e-3).step()
        ema.update(model)
        state = model.trainable_state()
        self.assertTrue(any("running_mean" in name for name in state))
        for name, buffer in model.named_buffers():
            torch.testing.assert_close(ema.shadow[name], buffer)
        with ema.apply(model):
            for name, tensor in model.training_tensors().items():
                torch.testing.assert_close(tensor, ema.shadow[name])
        for name, tensor in model.training_tensors().items():
            torch.testing.assert_close(tensor.cpu(), state[name])
        restored = ModelEMA(model, 0.999)
        restored.load_state_dict(ema.state_dict())
        self.assertEqual(restored.updates, 1)
        for name in ema.shadow:
            torch.testing.assert_close(restored.shadow[name], ema.shadow[name])
        model.eval()
        reconstructed = build_model("unet", image_size=64, encoder="resnet18").eval()
        reconstructed.load_trainable_state(state)
        with torch.no_grad():
            torch.testing.assert_close(model(images), reconstructed(images))

    def test_geometric_augmentation_keeps_masks_and_padding_aligned(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "000001.webp"
            pixels = np.zeros((20, 40, 3), dtype=np.uint8)
            pixels[:, :20] = 255
            Image.fromarray(pixels).save(path, lossless=True)
            mask = np.zeros((20, 40), dtype=np.uint8)
            mask[:, :20] = 1
            record = Record("000001", encode_rle(mask, "column"), 20, 40, path, 0.5)
            dataset = SegmentationDataset([record], 32, True, 4487, augmentation="geometry")
            for epoch in range(10):
                dataset.epoch = epoch
                sample = dataset[0]
                repeated = dataset[0]
                torch.testing.assert_close(sample["image"], repeated["image"])
                inferred = (sample["image"][0:1] > 0.5) & sample["valid"].bool()
                torch.testing.assert_close(inferred.float(), sample["target"])


if __name__ == "__main__":
    unittest.main()
