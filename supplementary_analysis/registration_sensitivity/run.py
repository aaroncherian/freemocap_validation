"""Paired split-half spatial registration sensitivity for TF01."""
import argparse
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd
import yaml

from validation.pipeline.project_config import ProjectConfig
from validation.steps.rmse.core.error_metrics_builder import get_error_metrics
from validation.steps.spatial_alignment.config import SpatialAlignmentConfig
from validation.steps.spatial_alignment.core.alignment_utils import (
    apply_transformation, get_best_transformation_matrix_ransac,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "config_yamls/prosthetic_data"
KEY = ["keypoint", "dimension", "coordinate"]


def split_frames(n, cfg):
    frames = np.arange(n)
    neutral = np.array([], dtype=int)
    if cfg.neutral_frames is not None and cfg.vertical_offset_markers:
        start, stop = cfg.neutral_frames
        if not 0 <= start < stop <= n:
            raise ValueError("Invalid neutral interval")
        neutral = frames[start:stop]
    halves = {"first": frames[:n // 2], "second": frames[n // 2:]}
    for half in halves.values():
        if len(half) < cfg.frames_to_sample or not np.setdiff1d(half, neutral).size:
            raise ValueError("Insufficient registration or evaluation frames")
    return {"full": frames, **halves}, neutral


def select(actor, names):
    xyz = actor.body.xyz
    return xyz.as_array[:, [xyz.landmark_names.index(name) for name in names], :]


def estimate(fmc, qtm, frames, neutral, cfg):
    from validation.steps.spatial_alignment.core.ransac_spatial_alignment import compute_vertical_offset

    # Limit both the candidate draws and consensus scoring to the fit subset.
    transform = get_best_transformation_matrix_ransac(
        select(fmc, cfg.markers_for_alignment)[frames], select(qtm, cfg.markers_for_alignment)[frames],
        frames_to_sample=cfg.frames_to_sample, max_iterations=cfg.max_iterations,
        inlier_threshold=cfg.inlier_threshold, random_seed=cfg.random_seed,
    )
    if neutral.size:
        transform[2] += compute_vertical_offset(
            apply_transformation(transform, fmc.body.xyz.as_array), qtm.body.xyz.as_array,
            fmc, qtm, neutral, foot_markers=tuple(cfg.vertical_offset_markers),
        )
    if not np.isfinite(transform).all():
        raise ValueError("Nonfinite registration")
    return transform


def metrics(fmc, qtm, names, frames):
    tables = []
    for system, xyz in [("freemocap", fmc), ("qualisys", qtm)]:
        table = pd.DataFrame(xyz[frames].reshape(-1, 3), columns=list("xyz"))
        tables.append(table.assign(system=system, frame=np.repeat(frames, len(names)),
                                   keypoint=np.tile(names, len(frames))))
    errors = get_error_metrics(pd.concat(tables, ignore_index=True))
    base = errors["rmse_dataframe"].set_index(KEY)["RMSE"]
    squared = errors["squared_error_dataframe"]
    pooled = squared.groupby("keypoint")[["x_error", "y_error", "z_error"]].mean().mean(axis=1)
    pooled.index = pd.MultiIndex.from_product([pooled.index, ["Per Joint"], ["XYZ"]], names=KEY)
    return pd.concat([base, np.sqrt(pooled)])


def paired_results(aligned, reference, names, fits, neutral):
    rows = []
    for fit, test in [("first", "second"), ("second", "first")]:
        frames = np.setdiff1d(fits[test], neutral)
        baseline = metrics(aligned["full"], reference, names, frames)
        held = metrics(aligned[fit], reference, names, frames)
        delta = held - baseline
        pair = pd.DataFrame({"full_fit_mm": baseline, "held_out_mm": held,
                             "delta_mm": delta, "abs_delta_mm": delta.abs()})
        rows.append(pair.reset_index().assign(fit=fit, evaluation=test, n_evaluation=len(frames)))
    return pd.concat(rows, ignore_index=True)


def check_baseline(folder, transform, full, reference, names, frames):
    saved = folder / "transformation_3d.npy"
    rmse = folder / "rmse/position/position_rmse.csv"
    if saved.exists():
        np.testing.assert_allclose(transform, np.load(saved), atol=1e-5, rtol=1e-6)
    if rmse.exists():
        expected = pd.read_csv(rmse).set_index(KEY)["RMSE"].sort_index()
        actual = metrics(full, reference, names, frames)
        actual = actual[actual.index.get_level_values("coordinate") != "XYZ"].sort_index()
        pd.testing.assert_series_equal(actual, expected, check_names=False, check_dtype=False,
                                       check_exact=False, atol=1e-4, rtol=1e-6)
    return {"transform_checked": saved.exists(), "rmse_checked": rmse.exists()}


def analyze(path, root):
    from validation.utils.actor_utils import make_freemocap_actor_from_tracked_points, make_qualisys_actor

    doc = yaml.safe_load(path.read_text())
    recorded = doc["path_to_recording"]
    trial = root / PureWindowsPath(recorded).name if root else Path(recorded)
    project = ProjectConfig(**doc["ProjectConfig"])
    project.qualisys_model_info_path = ROOT / "qualisys_markerset" / PureWindowsPath(
        project.qualisys_model_info_path).name
    cfg = SpatialAlignmentConfig(**doc["SpatialAlignmentStep"])
    source = cfg.transform_source_tracker or project.freemocap_tracker
    names = doc["RMSEStep"]["markers_for_comparison"]
    validation = trial / "validation"
    qtm = make_qualisys_actor(project, np.load(validation / "qualisys/qualisys_body_3d_xyz.npy"))
    reference = select(qtm, names)
    fits, neutral = split_frames(len(reference), cfg)
    info = dict(trial=trial.name, manipulation=path.parent.name, condition=path.stem, source=source)
    actors = {}
    for method in dict.fromkeys([source, project.freemocap_tracker]):
        raw = np.load(trial / "output_data" / method / f"{method}_body_3d_xyz.npy")
        actors[method] = make_freemocap_actor_from_tracked_points(method, raw)
        if len(raw) != len(reference):
            raise ValueError(f"Frame count mismatch for {method}")
        if not np.isfinite(select(actors[method], names)).all():
            raise ValueError(f"Missing positions for {method}")
    if not np.isfinite(reference).all():
        raise ValueError("Missing reference positions")

    transforms = {key: estimate(actors[source], qtm, frames, neutral, cfg) for key, frames in fits.items()}
    params = pd.DataFrame.from_dict(transforms, orient="index", columns="tx ty tz rx ry rz scale".split())
    params = params.rename_axis("fit").reset_index().assign(**info, n_frames=len(reference),
                                                           neutral_frames=str(cfg.neutral_frames))
    rows = []
    for method, actor in actors.items():
        xyz = select(actor, names)
        aligned = {key: apply_transformation(t, xyz) for key, t in transforms.items()}
        saved_xyz = validation / method / f"{method}_body_3d_xyz.npy"
        if saved_xyz.exists():
            expected = np.load(saved_xyz)
            actual = apply_transformation(transforms["full"], actor.body.xyz.as_array)
            np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-6)
        checks = check_baseline(validation / method, transforms["full"], aligned["full"],
                                reference, names, fits["full"])
        checks["aligned_checked"] = saved_xyz.exists()
        result = paired_results(aligned, reference, names, fits, neutral)
        rows.append(result.assign(**info, **checks, method=method,
                                  registration_landmark=result.keypoint.isin(cfg.markers_for_alignment)))
    return pd.concat(rows, ignore_index=True), params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Parent of the sesh_* directories")
    parser.add_argument("--trial", help="Single YAML stem, e.g. flexion_neutral")
    parser.add_argument("--out", type=Path, default=Path("registration_sensitivity_results"))
    args = parser.parse_args()
    paths = [p for p in sorted(CONFIGS.glob("*/*.yaml")) if not p.stem.startswith("template")
             and (not args.trial or p.stem == args.trial)]
    if not paths:
        parser.error("No matching trial configurations")
    args.out.mkdir(parents=True, exist_ok=False)
    results, transforms, qc = [], [], []
    for path in paths:
        print(path.stem, flush=True)
        try:
            result, params = analyze(path, args.root)
            results.append(result)
            transforms.append(params)
            status = "ok" if result[["transform_checked", "rmse_checked", "aligned_checked"]].all().all() else "missing baseline files"
        except Exception as exc:
            status = f"failed: {type(exc).__name__}: {exc}"
        print(status)
        qc.append(dict(condition=path.stem, status=status))
        pd.DataFrame(qc).to_csv(args.out / "qc.csv", index=False)
    if results:
        data = pd.concat(results, ignore_index=True)
        data.to_csv(args.out / "paired.csv", index=False)
        pd.concat(transforms).to_csv(args.out / "transforms.csv", index=False)
        groups = ["method", *KEY]
        columns = ["full_fit_mm", "held_out_mm", "delta_mm", "abs_delta_mm"]
        trials = data.groupby(["trial", *groups])[columns].mean().reset_index()
        trials.to_csv(args.out / "trial_means.csv", index=False)
        summary = trials.groupby(groups)[columns].mean()
        summary["n_trials"] = trials.groupby(groups).size()
        summary["max_directional_abs_delta_mm"] = data.groupby(groups).abs_delta_mm.max()
        summary.to_csv(args.out / "summary.csv")
    if any(row["status"] != "ok" for row in qc):
        raise SystemExit("Incomplete or unverified analysis. Review qc.csv.")


if __name__ == "__main__":
    main()
