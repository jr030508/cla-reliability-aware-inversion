# S3 revision data and replay

This directory covers the seven-member reliability analysis and the mask residual experiment. Each ensemble member predicts four log10 release rates, two coordinates in km and log10 height. The mask experiment uses its own three frozen TensorFlow base models. Repeated seed numbers across frameworks do not identify the same weights.

## Files

Download the [V1.1.0 assets](https://github.com/jr030508/cla-reliability-aware-inversion/releases/tag/V1.1.0) into this directory. Run the commands from this directory, inside a full checkout. SHA256SUMS lists archive digests. files.csv lists extracted files, exact sizes, SHA-256 digests and the containing archive.

| Archive | Extracted contents | Purpose |
|---|---|---|
| S3-replay.zip | runs/design.npz, seven joint predictions, seventeen perturbation records and two audit files | CPU statistics, no training |
| S3-seven-weights.zip | runs/joint42.pt through joint48.pt | PyTorch state dictionaries for the seven-member S3 experiment |
| S3-mask-adapters.zip | models/CLA_mask_residual_seed_42.keras through 44 | Each file includes the frozen backbone and the correction network |

The reference directory contains the immutable tables, training histories and risk parameters. Scripts write regenerated tables to results/. The S3 data file is ../data/simulated/data_s3.csv.gz. Its decompressed SHA-256 is 1d3aab2ddee90f62885797d52bf0b53cd456b89a7e79cc9397aeb7342f098e80.

## CPU statistical replay

Use Python 3.12 with NumPy 1.26.4, pandas 2.2.3 and SciPy 1.15.2. A single BLAS thread is recommended. Only S3-replay.zip is needed here.

    python -m zipfile -e S3-replay.zip .
    python verify.py
    python metrics.py
    python groups.py
    python gate.py
    python verify.py --compare

metrics.py evaluates all 127 nonempty subsets, including 70 pairs of disjoint triples. Different pairs reuse models. groups.py applies boundaries from training to predictions and reports coverage by true subgroup. The oracle rows are diagnostic only. For height 1–40 m, global and predicted-group calibration cover 926 and 1,197 of 1,370 cases respectively.

gate.py separates tolerance estimation, risk fitting, cutoff selection and risk-group calibration (400/600/400/600). The 17 conditions reuse the same 4,000 test IDs. Arrays place the 2,000 calibration rows before the 4,000 test rows. The gate reads the reference perturbation plan. Actions 0, 1 and 2 mean accept, review and reject. q01/q05/q10 identify the simulated positive-concentration percentiles P01/P05/P10. These are separate from absolute reporting thresholds.

## Checkpoints and mask inference

Extract both additional archives to verify the entire release. Mask inference requires the replay and mask archives only. Use Keras 3.15 with the TensorFlow backend and Matplotlib. The script reconstructs the residual branch and loads tensor values from the archived models. It does not require the early explicit-mask model or a separate HDF5 file.

    python -m zipfile -e S3-mask-adapters.zip .
    python -m zipfile -e S3-seven-weights.zip .
    python verify.py --all
    python mask.py
    python verify.py --mask
    python mask.py --plot-only

At each offline station all twelve observations are set to zero before the input transformation. The mask is zero for missing values and one for online values, including online zeros. The target is unchanged. The correction is multiplied by the missing fraction. The mask check compares 72 per-seed rows and 24 summary rows with absolute and relative tolerances of 1e-5. The statistical check uses 1e-8.

## Optional regeneration

Use a separate working copy to preserve the downloaded archives. For fresh seven-member predictions use PyTorch 2.6 with CUDA and h5py. Place design.npz, joint42–48.npz and joint42–48.pt in an otherwise empty runs/ directory, then run python predict.py repeat. Existing condition files are skipped. Use python gate.py for downstream statistics. For a fresh training run start with only runs/design.npz and execute python train.py before prediction. Training uses CUDA graphs and depends on GPU arithmetic. For the mask training procedure, python mask.py --train builds new corrections on the archived frozen networks. Use the supplied checkpoints for the reported numerical results.

## Grid provenance

The [meteorological input note](../docs/meteorology_inputs.md) describes preparation of the S2/S3 25 × 25 domain. CALMET_S23_template.INP is a reconstructed input template. The scope of V1.1.0 is the two revision experiments using archived simulations.
