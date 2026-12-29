import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import yaml

from supplementary_analysis.registration_sensitivity import run


def actor(_, data):
    xyz = SimpleNamespace(as_array=data, landmark_names=NAMES)
    return SimpleNamespace(body=SimpleNamespace(xyz=xyz))


CONFIG = run.CONFIGS / "flexion/flexion_neutral.yaml"
DOC = yaml.safe_load(CONFIG.read_text())
NAMES = DOC["RMSEStep"]["markers_for_comparison"]


class TestSensitivity(unittest.TestCase):
    def test_paired_windows(self):
        cfg = run.SpatialAlignmentConfig(markers_for_alignment=["a"], frames_to_sample=2, neutral_frames=(1, 3))
        fits, neutral = run.split_frames(11, cfg)
        ref = np.zeros((11, 1, 3))
        full = ref.copy()
        full[:5] = 1
        full[5:] = 2
        full[neutral] = 999
        aligned = {"full": full, "first": full + 3, "second": full - 1}
        rows = run.paired_results(aligned, ref, ["a"], fits, neutral)
        pooled = rows[rows.coordinate == "XYZ"]
        self.assertEqual(pooled.n_evaluation.tolist(), [6, 3])
        self.assertEqual(pooled.full_fit_mm.tolist(), [2, 1])
        self.assertEqual(pooled.delta_mm.tolist(), [3, -1])

    def test_saved_baseline(self):
        xyz = np.zeros((8, 1, 3))
        frames = np.arange(8)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            dest = folder / "rmse/position"
            dest.mkdir(parents=True)
            values = run.metrics(xyz, xyz, ["a"], frames).rename("RMSE").reset_index()
            values[values.coordinate != "XYZ"].to_csv(dest / "position_rmse.csv", index=False)
            run.check_baseline(folder, None, xyz, xyz, ["a"], frames)
            with self.assertRaises(AssertionError):
                run.check_baseline(folder, None, xyz + 1, xyz, ["a"], frames)

    def test_shared_fit(self):
        raw = np.random.default_rng(23).normal(size=(451, len(NAMES), 3)) * 100
        hybrid = raw.copy()
        hybrid[:, NAMES.index("right_ankle"), 0] += 9
        doc = yaml.safe_load(CONFIG.read_text())
        doc["path_to_recording"] = "trial"
        doc["SpatialAlignmentStep"]["max_iterations"] = 2
        fake = SimpleNamespace(make_freemocap_actor_from_tracked_points=actor, make_qualisys_actor=actor)
        with tempfile.TemporaryDirectory() as tmp, patch.dict("sys.modules", {"validation.utils.actor_utils": fake}):
            root = Path(tmp)
            config = root / "example.yaml"
            config.write_text(yaml.safe_dump(doc))
            for name, data in [("rtmpose", raw), ("rtmpose_dlc", hybrid), ("qualisys", raw)]:
                folder = root / "trial" / ("validation" if name == "qualisys" else "output_data") / name
                folder.mkdir(parents=True)
                np.save(folder / f"{name}_body_3d_xyz.npy", data)
            with patch.object(run, "get_best_transformation_matrix_ransac",
                              wraps=run.get_best_transformation_matrix_ransac) as fit:
                rows, params = run.analyze(config, root)
                self.assertEqual([len(c.args[0]) for c in fit.call_args_list], [451, 225, 226])
            self.assertEqual(len(params), 3)
            ankle = rows[(rows.keypoint == "right_ankle") & (rows.coordinate == "x_error")]
            np.testing.assert_allclose(ankle.held_out_mm, [0, 0, 9, 9], atol=1e-8)
            np.testing.assert_allclose(rows.delta_mm, 0, atol=1e-8)
