# TF01 registration sensitivity

Run from the repository root in the same Python environment used for the v3 analysis.
Start with one trial, inspect its QC, then use a new output directory for the batch.

```sh
python -m supplementary_analysis.registration_sensitivity.run --trial flexion_neutral --out pilot
python -m supplementary_analysis.registration_sensitivity.run --out registration_sensitivity_results
python -m unittest supplementary_analysis.registration_sensitivity.test_registration
```

The 15 individual YAMLs under `config_yamls/prosthetic_data` supply the recording paths,
methods and settings. Add `--root "D:\data\four_camera"` to override their common parent.
The directory should directly contain the sesh_* folders. The script only reads trial files.
It requires the original pre-registration `output_data/{tracker}/{tracker}_body_3d_xyz.npy`
for both RTMPose and RTMPose+DLC and synchronized, filtered
`validation/qualisys/qualisys_body_3d_xyz.npy`. Use the same Qualisys reference as the
primary analysis. No synchronization, pose inference or triangulation runs here.

## Design

Fit once on all frames, once before floor(N/2), and once from that index onward.
Both candidate fitting and consensus scoring use only the designated RANSAC subset.
Use the source tracker specified in each YAML for all three transforms, sharing
each with its hybrid method. Adjust each transform with the original left heel
neutral calibration [start, stop). Exclude that interval from **both** sides of
each paired RMSE comparison. Thus the reverse fit still uses shared calibration,
but no evaluation frame contributes to its transform. The comparison isolates
sensitivity to spatial registration given fixed preprocessing. Fewer fit frames
and motion differences can also affect the result.

## Outputs and quality control

- `qc.csv` records trial status. For each method, the full fit is checked against
  available validation/{tracker} files transformation_3d.npy, {tracker}_body_3d_xyz.npy
  and rmse/position/position_rmse.csv. This reproduction check includes neutral frames.
  A mismatch, missing input, nonfinite comparison position or invalid split excludes
  the entire trial. Missing baseline files allow exploratory rows with false check
  flags. Either situation gives a nonzero exit. Check QC before using summaries,
  which include all emitted trials, even unverified ones.
- `paired.csv` contains both directions. Positive delta_mm means held-out RMSE
  exceeded the full-fit RMSE on the same frames. The original axis, per-dimension
  and overall metrics are retained. Additional per-landmark XYZ is the square root
  of mean squared coordinate error across frames and axes, in mm.
- `trial_means.csv` averages the two directions equally. `summary.csv` averages
  those trial means equally and reports the largest absolute directional change.
- `transforms.csv` contains the final corrected translations, Euler angles in
  degrees and solver scale slot (effective scale fixed at one).
