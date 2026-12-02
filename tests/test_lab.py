import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import augment
import lab


class LabTests(unittest.TestCase):
    def test_data_is_complete(self):
        for split, count in lab.SPLITS.items():
            self.assertEqual(len(lab.images(split)), count, split)
            for path in lab.images(split):
                self.assertEqual(augment.label_path(path).is_file(), split in lab.SIM_SPLITS, path)
        for split in lab.REAL:
            self.assertEqual(len(lab.read_xml(lab.ROOT / lab.REAL[split][1], split)), lab.SPLITS[split])

    def test_baselines(self):
        self.assertEqual(lab.load_config("real_only")["synth"]["count"], 0)
        self.assertEqual(lab.load_config("synth_only")["real"], 0)

    def test_synth_selection(self):
        first = lab.pick_synth({"count": 50, "night": 0, "min_car": 1}, 0)
        self.assertEqual(first, lab.pick_synth({"count": 50, "night": 0, "min_car": 1}, 0))
        self.assertEqual(len(set(first)), 50)
        with self.assertRaises(ValueError):
            lab.pick_synth({"count": 448, "night": 1}, 0)

    def test_scoring(self):
        truths = {"a": [("car", (0, 0, 50, 50)), ("person", (100, 100, 120, 160))]}
        perfect = {"a": [(0.9, "car", (0, 0, 50, 50)), (0.8, "person", (100, 100, 120, 160))]}
        self.assertEqual(lab.score(perfect, truths)["all"]["ap50"], 100)
        doubled = lab.score({"a": [(0.9, "car", (0, 0, 50, 50)), (0.8, "car", (1, 1, 50, 50))]}, truths)
        self.assertEqual((doubled["car"]["tp"], doubled["car"]["fp"], doubled["person"]["ap50"]), (1, 1, 0))

    def test_prelabel_has_no_edits(self):
        labels = lab.read_xml(lab.ROOT / lab.REAL["test_real"][1], "test_real")
        change = lab.edits("test_real", labels)
        self.assertEqual((change["chỉnh"], change["thêm"], change["xóa"]), (0, 0, 0))

    def test_offline_copies(self):
        files = lab.images("synth")[:3]
        with tempfile.TemporaryDirectory() as folder:
            made = augment.build_copies(files, lab.ROOT, Path(folder), {"copies": 2, "noise": 8, "blur": 1}, 0)
            self.assertEqual(len(made), 6)
            before = augment.read_boxes(augment.label_path(files[0]), lab.SIZE)
            self.assertEqual(len(augment.read_boxes(augment.label_path(made[0]), lab.SIZE)), len(before))
            pasted = augment.build_copies(files, lab.ROOT, Path(folder) / "p",
                                          {"copies": 1, "paste_car": 6, "paste_person": 2, "style": "fda"}, 0)
            more = sum(len(augment.read_boxes(augment.label_path(p), lab.SIZE)) for p in pasted)
            self.assertGreater(more, sum(len(augment.read_boxes(augment.label_path(p), lab.SIZE)) for p in files))

    def test_warmup_targets_three_percent_of_iterations(self):
        try:
            from ultralytics.engine.trainer import BaseTrainer
            warmup = BaseTrainer._get_warmup_iterations
        except (ImportError, AttributeError):
            self.skipTest("cần Ultralytics có BaseTrainer._get_warmup_iterations")

        def steps(iterations, images):
            epochs, warmup_epochs = lab.schedule(iterations, images)
            trainer = SimpleNamespace(args=SimpleNamespace(warmup_epochs=warmup_epochs), epochs=epochs)
            return epochs, warmup(trainer, math.ceil(images / lab.BATCH))

        self.assertEqual(steps(400, 30), (100, 12))
        self.assertEqual(steps(400, 448), (8, 12))
        # Một epoch: Ultralytics chừa epoch cuối không warmup, nên không còn bước warmup nào.
        self.assertEqual(steps(100, 1344), (1, 0))


if __name__ == "__main__":
    unittest.main()
