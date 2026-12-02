import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import lab


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.root / "experiments").mkdir()
        shutil.copy2(lab.ROOT / "experiments/real_only.json", self.root / "experiments")
        self.enterContext(patch.object(lab, "ROOT", self.root))
        for name in ("data/images/real_train/sample.jpg",
                     "datasets/real_train/images/sample.jpg",
                     "datasets/real_train/labels/sample.txt",
                     "results/real_only_batch.jpg", "results/real_only_misses.jpg"):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix == '.jpg':
                Image.new('RGB', (480, 300)).save(path)
            else:
                path.touch()
        self.manifest = self.root / "datasets/real_only/train.txt"
        self.manifest.parent.mkdir(parents=True)
        self.manifest.write_text("./../real_train/images/sample.jpg\n", encoding="utf-8")
        self.prediction = self.root / "results/real_only_pred.json"
        self.prediction.write_text('{"public": []}', encoding="utf-8")
        self.truth = {"public": [("car", (1, 1, 60, 60))]}
        synth_image = self.root / "data/images/test_synth/simulated.jpg"
        synth_image.parent.mkdir(parents=True)
        Image.new("RGB", lab.SIZE).save(synth_image)
        synth_label = self.root / "data/labels/test_synth/simulated.txt"
        synth_label.parent.mkdir(parents=True)
        synth_label.write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
        self.synth_prediction = self.root / "results/test_synth/real_only_pred.json"
        self.synth_prediction.parent.mkdir()
        synth_predictions = {"simulated": [[0.9, "person", [120, 75, 360, 225]]]}
        self.synth_prediction.write_text(json.dumps(synth_predictions), encoding="utf-8")
        self.synth_metrics = lab.score(synth_predictions, {"simulated": lab.truth("simulated")})
        self.config = lab.load_config("real_only")
        self.record = {"name": "real_only", "seed": 0, "config": self.config.copy(),
                       "train_images": {"real": 1, "synth": 0, "augmented": 0},
                       "metrics": {"test_real": lab.score({"public": []}, self.truth),
                                   "test_synth": self.synth_metrics}}

    def test_mixed_training_protocols_are_rejected(self):
        old = {"name": "real_only", "seed": 0}
        new = {"name": "synth_only", "protocol": lab.TRAIN_PROTOCOL, "seed": 0}
        errors = lab.check_protocols([old, new])
        self.assertEqual(len(errors), 1)
        self.assertIn("real_only", errors[0])
        self.assertIn("phiên bản 1", errors[0])
        self.assertEqual(lab.check_protocols([new, {**old, "protocol": lab.TRAIN_PROTOCOL}]), [])

    def test_compare_requires_current_training_protocol(self):
        results = self.root / "results"
        old = {**self.record, "labels": "a1b2c3"}
        current = {**old, "name": "synth_only", "protocol": lab.TRAIN_PROTOCOL}
        real_path = results / "real_only.json"
        real_path.write_text(json.dumps(old), encoding="utf-8")
        (results / "synth_only.json").write_text(json.dumps(current), encoding="utf-8")

        with patch("sys.stdout", new_callable=io.StringIO) as out, patch("sys.stderr", new_callable=io.StringIO) as err:
            status = lab.main(["compare"])
        self.assertEqual(status, 1)
        self.assertIn("real_only: train bằng quy trình phiên bản 1", err.getvalue())
        self.assertEqual(out.getvalue(), "")

        real_path.write_text(json.dumps({**old, "protocol": lab.TRAIN_PROTOCOL}), encoding="utf-8")
        with patch("sys.stdout", new_callable=io.StringIO) as out:
            status = lab.main(["compare"])
        self.assertEqual(status, 0)
        self.assertIn("| real_only |", out.getvalue())
        self.assertIn("| synth_only |", out.getvalue())

    def test_manifest_must_match_selected_images(self):
        lab.check_run(self.record, self.config, self.truth)
        self.manifest.write_text("./missing.jpg\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "train.txt"):
            lab.check_run(self.record, self.config, self.truth)

    def test_prediction_file_requires_public_frame_ids_and_valid_json(self):
        for invalid in ("{}", "not json"):
            with self.subTest(invalid=invalid):
                self.prediction.write_text(invalid, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "_pred.json"):
                    lab.check_run(self.record, self.config, self.truth)

    def test_synth_ap50_is_recomputed_from_submitted_predictions(self):
        lab.check_run(self.record, self.config, self.truth)
        for group in ("all", "person"):
            with self.subTest(group=group):
                metrics = self.synth_metrics[group]
                original = metrics["ap50"]
                self.assertGreater(original, 0)
                metrics["ap50"] = 0
                try:
                    with self.assertRaisesRegex(ValueError, "số đo ảnh synth"):
                        lab.check_run(self.record, self.config, self.truth)
                finally:
                    metrics["ap50"] = original

    def test_synth_predictions_require_the_synth_frame_ids(self):
        self.synth_prediction.write_text('{"public": []}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "test_synth"):
            lab.check_run(self.record, self.config, self.truth)
        self.synth_prediction.unlink()
        with self.assertRaisesRegex(ValueError, "test_synth"):
            lab.check_run(self.record, self.config, self.truth)

    def test_report_gap_requires_one_matching_value(self):
        field = "Domain gap (điểm AP50):"
        for value in ("-1.2", "-1,2"):
            with self.subTest(valid_value=value):
                lab.check_report_gap(f"{field} {value}", -1.2)
        for invalid in ("", f"{field} sai", f"{field} 1.2",
                        f"{field} -1.2\n{field} -1.2"):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "REPORT.md mục 2"):
                    lab.check_report_gap(invalid, -1.2)

    def test_changed_config_requires_rerun(self):
        edited = {**self.config, "freeze": 0}
        with self.assertRaisesRegex(ValueError, "cấu hình đã đổi"):
            lab.check_run(self.record, edited, self.truth)

    def test_malformed_result_has_a_file_specific_error(self):
        (self.root / "results/broken.json").write_text(json.dumps({}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "results/broken.json"):
            lab.records()

    def test_train_predictions_drop_boxes_that_cannot_be_drawn(self):
        image = self.root / "data/images/test_real/sample.jpg"
        image.parent.mkdir(parents=True)
        Image.new("RGB", lab.SIZE).save(image)
        boxes = SimpleNamespace(
            conf=np.array([0.8] * 6),
            cls=np.array([0] * 6),
            xyxy=np.array([[10, 20, 30, 40], [30, 20, 10, 40], [10, 40, 30, 20],
                           [10, 20, float("nan"), 40], [10, 20, 481, 40], [10.01, 20, 10.04, 40]]),
        )
        model = SimpleNamespace(names={0: "car"}, predict=lambda *args, **kwargs: [SimpleNamespace(boxes=boxes)])
        self.assertEqual(lab.predict(model, "test_real", "cpu", 480),
                         {"sample": [(0.8, "car", [10.0, 20.0, 30.0, 40.0])]})

    def test_empty_or_corrupt_evidence_jpeg_is_rejected(self):
        path = self.root / "results/real_only_batch.jpg"
        for data in (b"", b"not a JPEG"):
            with self.subTest(data=data):
                path.write_bytes(data)
                with self.assertRaisesRegex(ValueError, "_batch.jpg"):
                    lab.check_run(self.record, self.config, self.truth)

    def test_offline_labels_allow_background_and_reject_invalid_rows(self):
        config = {**self.config, "offline": {"copies": 1}}
        self.record["config"] = config
        self.record["train_images"]["augmented"] = 1
        directory = self.root / "datasets/real_only"
        for subdir in ("images", "labels"):
            (directory / subdir).mkdir()
        Image.new("RGB", lab.SIZE).save(directory / "images/sample_c1.jpg")
        Image.new("RGB", lab.SIZE).save(self.root / "results/real_only_augmented.jpg")
        self.manifest.write_text("./../real_train/images/sample.jpg\n./images/sample_c1.jpg\n",
                                 encoding="utf-8")
        label = directory / "labels/sample_c1.txt"
        for accepted in ("", "1 0.5 0.5 0.2 0.4\n"):
            label.write_text(accepted, encoding="utf-8")
            lab.check_run(self.record, config, self.truth)
        for invalid in ("invalid", "2 0.5 0.5 0.2 0.4", "0 0.5 0.5 0 0.4",
                        "0 0.5 nan 0.1 0.4", "0 0.01 0.5 0.2 0.4"):
            with self.subTest(invalid=invalid):
                label.write_text(invalid + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "sample_c1.txt"):
                    lab.check_run(self.record, config, self.truth)
