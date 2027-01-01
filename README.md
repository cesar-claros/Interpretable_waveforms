# Interpretable Waveforms

Can the timing of a waveform across bipolar EEG channels help classify a whole recording beyond how often that waveform appears? This pilot compares interpretable bag-of-waves representations on identical signal blocks and held-out recordings. A label describes a recording. Individual matches are candidate motifs, with no event labels or event detection scores.

## Method

[Cano Achuri et al.](https://doi.org/10.1088/1741-2552/ae4d8c) learned class-specific shift-invariant waveform dictionaries from single-channel EEG. See the [authors' implementation](https://github.com/ajbrockmeier/bowaves-mice-genotyping). [Papastathopoulos-Katsaros et al.](https://arxiv.org/abs/2607.22508) extended the method to regional and spatial waveforms and explored transitions between tokens. This independent implementation adapts the approaches to short, bipolar recordings with three classes. It uses fewer atoms, a common linear classifier and unigram counts. Regional averaging, common average referencing, n-grams and the preprint's random forest are outside this pilot.

1. Start with 24 ordered bipolar channels at 200 Hz. Take only accepted five-second tiles. Form disjoint pairs of adjacent tiles within each continuous run. Choose one ten-second block from each of 60 strata of eligible blocks, fixed by recording key and seed. Use the same ten minutes for all methods and repeats. A gap never enters a match.
2. Use nonoverlapping two-second windows. For every channel, find the atom and shift maximizing **signed cosine similarity** over 201 valid offsets of a one-second waveform. For spatial models a single atom and shift cover all channels. Silent windows have no vote. Use 15 full assignment and update passes with a fixed seed. Each centroid is the normalized weighted mean of its aligned raw patches. Larger patches can contribute more to an update even with cosine matching.
3. Use five stratified outer folds repeated three times. Keep each verified group together at both split levels. Within each outer training fold, fit dictionaries on half A, then fit feature transforms and classifiers on half B. Swap A and B, refit everything, and average the two probability vectors for each held-out recording. This trades training size for separation between dictionary learning and classification. Each feature space has its own classifier.
4. The shared and spatial dictionaries use inverse class-frequency weights in initialization and updates, with the same number of windows per recording. This use of training labels is supervised sampling. Use `--uniform-dictionary` for a label-blind shared or spatial dictionary. The class-specific reference always uses its training labels. All classifiers are L2 multinomial logistic regression with `C=1` and balanced class weights learned on their own training half. Test prevalence is untouched.
5. Each count vector is a document. Fit smoothed TF-IDF on classifier training recordings only and L2-normalize. In two-block models normalize each block first, then normalize the concatenation. Standardize continuous baseline features using classifier training statistics. Model probabilities are scores under class weighting and should be validated before calibration-sensitive use.

### Comparisons

| Output | Features at default settings | Question |
|---|---|---|
| `class_banks` | 3 × 8 temporal atoms, pooled over channels. One vote per class dictionary per channel-window, concatenated | How well does the class-specific reference transfer? |
| `pooled` | 24 counts from one shared temporal dictionary | What does waveform frequency alone explain? |
| `coincidence` | 24 pooled counts and 24 coincidence counts | **Primary comparison against pooled**. Does cross-channel timing help? |
| `shifted` | Same features after a different circular time shift per channel | Does the gain survive destruction of alignment? |
| `localized` | 24 channels × 24 atoms from the same shared dictionary | Does location help despite the larger readout? |
| `spatial` | 24 full 24 × 200 templates, 24 counts | Is one common multichannel match useful? |
| `rank1` | 24 spatial vectors times temporal waveforms, 24 counts | Does constraining each aligned mean to its leading singular component help? |
| `spectrum` | Channel-wise log relative power in 1–4, 4–8, 8–13, 13–30 Hz bands | Are simple spectral features competitive? |
| `nuisance` | Optional predeclared numeric covariates alone | How much can acquisition and cohort differences explain? |

A coincidence is one unordered pair of derivations with **no common electrode** matching the same signed atom within ten samples (50 ms) in the same analysis window. The count is accumulated by atom. It tolerates small delays without learning a separate waveform for each channel. Reversed polarities and matches straddling window boundaries may be missed. A shared source, procedure or artifact may still drive several derivations. The shifted control preserves each channel's counts and moves its tokens and offsets together. Use it as a negative control. A permutation test would require repeated randomizations and refitting.

The primary endpoint is the difference in **balanced accuracy** between `coincidence` and `pooled`. Pool held-out predictions across folds once per repeat, then average repeat metrics. Also report macro F1, class recall and confusion matrices (true rows, predicted columns). Paired 95% percentile intervals resample whole split units with all their repeats together, conditional on fitted predictions. They omit retraining variability. Other contrasts are exploratory. Freeze settings before scoring. Additional tuning requires an inner selection loop with all learned steps refit, or fresh validation data.

## Private input

Keep source data, linkage, markers, labels, models, predictions and logs **outside this checkout**. The source tree contains synthetic tests only. Input consists of the following files in a private directory.

* `schema.json` has `rate_hz` equal to 200 and `channels` as a list of 24 ordered, consistently capitalized `A-B` names. Put the two additional midline derivations last for the 22-channel comparison.
* `manifest.csv` has one `id,label` row per recording. Use anonymous keys with letters, digits, dashes or underscores. Optional `cov_` columns contain finite numeric nuisance features for a separate baseline. Keep all outcomes, free text and identifiers out of those columns.
* `<id>.npz` contains `x` (float32, accepted tiles × 24 × 1000), `start_s` (integer original times on the five-second grid), and optional boolean `loud` and `procedure` arrays of equal length. No pickles.
* A separate verified `id,group` CSV links recordings to anonymous patient keys. Use `--groups "$GROUPS_CSV"`. If linkage is unavailable, replace this option with `--recording-only` for exploratory estimates that may share patients across folds.

The optional [export bridge](scripts/export_reviewed.py) runs in the existing private preprocessing environment with its `preprocess` module on `PYTHONPATH`. It needs the reviewed run JSON, recording CSV and windows Parquet. Use `--audit "$AUDIT" --raw "$RAW" --out "$DATA"` and optionally `--eda "$EDA"` for the nuisance baseline and procedure flags. `--preview` in place of `--raw` creates an index for `plan` only. No private modules are needed on the training cluster once exported. Other datasets can supply the input contract directly.

## Running on a GPU cluster

Start in the repository root with a PyTorch environment suitable for the compute node. Keep the cluster's compatible PyTorch build. Install the remaining dependencies from [pyproject.toml](pyproject.toml). The core can run directly from the checkout.

```bash
python -m pip install -e '.[test]'
python -m pytest -q
python -m iwaves plan --data "$DATA" --groups "$GROUPS_CSV"
```

The tests compare the batched matcher against explicit patches on CPU and on CUDA when available. Run them on a GPU allocation to exercise both. Run one outer fold before launching the rest. On Slurm, use private absolute paths visible on the compute nodes, set site options as needed, and optionally export `SIF` for a prepared Apptainer image. The example assumes an activated environment if `SIF` is unset.

```bash
umask 077
mkdir -p "$OUT/logs"
args=(--data "$DATA" --groups "$GROUPS_CSV" --out "$OUT")
sbatch --array=0 --output="$OUT/logs/%A_%a.log" scripts/slurm.sh "${args[@]}"
# Inspect job-000/complete.json for timings, peak CUDA allocation and versions.
# Submit after the first job has succeeded using the same configuration.
sbatch --array=1-14%3 --output="$OUT/logs/%A_%a.log" scripts/slurm.sh "${args[@]}"
# After all 15 jobs complete
python -m iwaves report --out "$OUT"
```

For another scheduler, run `python -m iwaves run --job "$TASK_ID" "${args[@]}"` once per zero-based job. The job number is repeat × folds + outer fold. Each job fits both directions and all model arms. `--device cpu` is available for small checks. Jobs refuse to overwrite an existing job directory. Move any incomplete directory aside before retrying. Keep versions, source, inputs and settings fixed across the array. The report checks configuration, sampled-signal fingerprints, probabilities and one prediction per recording per repeat.

## Finish a run and repeat job 0 for 50 passes

Use [finish_benchmark.sh](scripts/finish_benchmark.sh) once after job 0 has completed, as an alternative to submitting the remaining array. Start in the repository root. Set `DATA` to the private input directory and `OUT` to the original run directory containing `job-000/complete.json`. Use the same container and interpreter as the first job. For a grouped run append `--groups "$GROUPS_CSV"` to each invocation.

Inside an existing GPU session, inspect the plan and then run it.

```bash
bash scripts/finish_benchmark.sh "$DATA" "$OUT" --dry-run
bash scripts/finish_benchmark.sh "$DATA" "$OUT"
```

For batch execution instead, submit **one job** from the cluster shell with the path to the existing image. Make Singularity or Apptainer available on the compute node. The script requests one GPU, four CPUs, 12 GiB of RAM and an hour. Supply site options for your allocation. Keep any grouping file within a visible mount.

```bash
umask 077
sbatch --output="$OUT/finish-%j.log" scripts/finish_benchmark.sh --sif "$SIF" "$DATA" "$OUT"
```

The [driver](scripts/finish_benchmark.py) reads the saved configuration and checks the source and input manifest. A full launch also verifies library versions, GPU availability for CUDA runs, input signal and time fingerprints, and the split assignments. It reuses verified jobs. Each missing job runs in a private temporary directory and moves into place after validation. Retry the same command after interruption. Preserve and move aside any pre-existing incomplete job directory the driver reports.

1. The default schedule fills jobs 1–14 sequentially, leaving job 0 intact. The original repeated evaluation goes to `$OUT/summary.json`.
2. A separate run starts job 0 again with identical settings, changing only the pass count to 50. Its output is `${OUT}-50steps/job-000/` for an absolute `OUT` without a trailing slash. Each run has its own `logs/` directory.
3. In the second directory, `convergence.csv` compares each fit and bank with the original, including their final five-pass means and all 50 new updates. `prefix_matches` checks the common history with relative tolerance 1e-5 and absolute tolerance 1e-7. If it fails, inspect the discrepancy before attributing changes to the additional iterations. When Matplotlib is available, `convergence.png` shows both fits of the extended run. Small updates alone cannot certify convergence.

## Extend 50 passes to all folds

Use this mode once the original study and its separate 50-pass job 0 are complete. Keep `DATA` and `OUT` as before, with `OUT` pointing to the **original** study. In the same GPU container, run the following from the checkout. For grouped splits, include the original `--groups "$GROUPS_CSV"` on both lines.

```bash
bash scripts/finish_benchmark.sh "$DATA" "$OUT" --all-50 --dry-run
bash scripts/finish_benchmark.sh "$DATA" "$OUT" --all-50
```

For Slurm, submit this once from the host **instead of** running the second command above. Use the original image, a private output directory and any site-specific flags. The launcher requests one GPU for one hour. It runs the pending jobs sequentially.

```bash
umask 077
sbatch --output="${OUT}-50steps/finish-%j.log" scripts/finish_benchmark.sh \
  --sif "$SIF" "$DATA" "$OUT" --all-50
```

The default design has 14 pending jobs, numbered 1–14. The driver checks the original study and all saved extended jobs before training. It preserves the original files and the existing 50-pass job 0. Rerun the same command after interruption to resume. Incomplete job directories must be preserved elsewhere before retrying. Only the pass count changes. The original folds, swapped training roles, sampled windows, seeds, models and settings carry over.

The launcher writes the new study summary to `${OUT}-50steps/summary.json`. Open `${OUT}-50steps/comparison/summary.md` for the paired report and its tables. With Matplotlib installed the report also includes a figure. The job-0-only convergence files at the top level stay intact.

- `models.csv` includes balanced accuracy, macro F1, class recall, labels changed, gains and losses. Changes are longer minus original. The limits are conditional 95% intervals for the paired change in balanced accuracy, using 5,000 whole-unit bootstrap draws across all repeats and methods. `contrasts.csv` reports how each between-model difference changed. CSV metrics are fractions. The report expresses differences in percentage points.
- `folds.csv`, `repeats.csv`, `confusion.csv` and `timing.csv` give individual results. Aggregate scores pool test predictions within each repeat before averaging across repeats.
- `banks.csv` and `convergence.csv` compare final five-pass movement for every bank and both fits in every job. The launcher checks the common update history, then replays held-out full and rank-one assignments using the original PyTorch matcher. Shared tokens come from the saved files. Review warnings about early divergence, count discrepancies, changed controls or different hardware. Assignment comparisons exclude unverified fits.

To rebuild just the comparison from completed jobs, use the [comparison module](scripts/compare_steps.py) in the training container. It refreshes the generated comparison files without refitting.

```bash
python -m scripts.compare_steps --run "$OUT" --extended "${OUT}-50steps" --data "$DATA" --native
```

For CPU-only analysis with NumPy and SciPy, omit `--native` to use FFT matching. Omit both `--native` and `--data "$DATA"` to skip multichannel assignment replay. The saved model scores and update histories need no raw input.

## Inspect one completed job

Use [analyze_fold.py](scripts/analyze_fold.py) before the rest of the array finishes. The script and its two sibling modules run on CPU with NumPy, SciPy and Matplotlib. In a standalone analysis environment, install `numpy>=1.26`, `scipy>=1.10` and `matplotlib>=3.7`. In a training environment the optional `analysis` extra supplies the plotting packages. Run from this checkout and use a fresh private destination.

```bash
python scripts/analyze_fold.py --run "$OUT" --job 0 \
  --out "$OUT/analysis-000" --data "$DATA"
```

`OUT` is the run directory containing `job-000`. Omit `--data` for a report using only the saved job. Open `analysis-000/index.html` locally and keep the generated directory together. For a different fold, change both the job number and the destination. All fitted dictionaries and predictions remain unchanged.

- **Waveforms.** Browse paired channel traces with the sign and original time axes preserved. Dashed lines give the best rank-one approximation to each full atom. The separate rank-one bank was learned independently. One-to-one matching maximizes total signed correlation over all valid relative delays with zero padding and global norms. A weak match may be forced. Atom numbers are one-based within a fit and dictionary. Use `atoms.csv` for zero-based indices, energy fractions, counts and channel summaries. `pairs.csv` records match scores and delays.
- **Convergence.** `convergence.csv` has the recorded mean squared atom movement at each pass for every bank in both directions. This quantity measures update size and cannot certify a minimum. Supplying `--data` enables an independent estimate of the next full and rank-one update. It checks the sampled signal fingerprint, recomputes signed cosine assignments in float64 by FFT and accumulates updates on dictionary-training recordings only. An independent readout count check uses one file per fit. Near-ties can differ from the original float32 GPU assignments. The estimated step and per-atom contributions are diagnostics, separate from the training history.
- **Held-out predictions.** The script verifies disjoint roles, swapped training halves, test order, unit norms, the rank constraint and the saved probabilities reconstructed from both readouts. `metrics.csv` and `confusion.csv` describe this fold only. Use the full repeated evaluation for comparisons across methods.

## Analyze all folds and the longer rerun

Run [analyze_benchmark.py](scripts/analyze_benchmark.py) on CPU with the same analysis dependencies. Point `OUT` at the completed original study, `DATA` at the input export, and use a new private destination outside the checkout.

```bash
python scripts/analyze_benchmark.py --run "$OUT" --extended "${OUT}-50steps" \
  --out "${OUT}-analysis/all-folds" --data "$DATA"
```

The script checks the saved probabilities against both classifier fits, the roles and input fingerprints, one test prediction per recording per repeat, and agreement with the original summary when present. Only the original runs enter the repeated estimates. No model is refit.

- `scores.png` shows each repeat and mean balanced accuracy with class recall. `paired.png` shows the prespecified and exploratory differences. The CSVs give fractions, the figures give percentages or percentage points. `models.csv`, `contrasts.csv`, `repeats.csv`, `folds.csv`, `confusion.csv` and `consistency.csv` cover estimates, uncertainty, errors and how many repeats classified each recording correctly. Folds and repeats are one-based, jobs and fits are zero-based.
- `update_history.csv` and `spatial_atoms.csv` cover the original fits. The latter gives leading singular energy and readout and test counts for each atom, numbered from one within its bank. `convergence.png` overlays the middle half of the original update histories on both extended fits.
- `job0_convergence.csv` and `job0_predictions.csv` compare the two endpoints on job 0 alone. All settings except the pass count must agree and the shared part of the update history must match within numerical tolerance. Atom cosines use the same index and lag along that path. The assignment change rate compares winning indices, regardless of lag. Shared tokens count channel-windows, full and rank-one tokens count multichannel windows. The optional `--data` enables CPU replay for the latter two banks. If a near-tie changes the saved counts, inspect the discrepancy or omit `--data` to skip multichannel reassignment. Blank values mean the measurement was unavailable.

### What to inspect

* `summary.json` gives means, individual repeats, paired differences and conditional intervals. Each `job-*/predictions.npz` gives test indices and scores ordered by recording, model, class. The orders are in `complete.json`.
* `times.npz` gives sampled block starts in seconds. Within each `fit-*/`, `index.npz` gives the three roles, shared tokens and offsets for classifier training rows followed by held-out rows. Recover original time by adding block start, within-block window start and offset divided by 200.
* `atoms.npz` contains dictionaries and per-iteration squared changes. Class bank indices follow sorted training labels. Each model archive stores its features, transforms and linear coefficients. Review strong matches on held-out traces and compare their context to procedural and artifact markers. Atom numbers have no fixed correspondence across fits.
* Repeat selected analyses in separate output directories with `--channels 22`, `--mask procedure`, `--mask loud`, `--window-zscore`, `--uniform-dictionary`, `--minutes 5` or `--atom-ms 500`. Change one setting at a time. The mask options remove flagged tiles before sampling. They may change the sampled times. No additional rereferencing or resampling is done.

### GPU strategy

[PyTorch convolution](https://docs.pytorch.org/docs/main/generated/torch.nn.Conv1d.html) computes all dot products against unit atoms. Sliding energies provide the cosine denominator. Batching bounds the score tensor, and only the winning patches are gathered for centroid updates. Reduce `--batch` if necessary. FP32 is the reference. Check GPU agreement with the CPU oracle and record elapsed time before optimizing. [cuML KMeans](https://docs.nvidia.com/cuml/26.10/api/generated/cuml.cluster.KMeans/) would still need a joint search across shifts. [FAISS normalized inner product](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances) is a candidate for much larger dictionaries if profiling warrants patch indexing and a second reduction over lags. The small recording-level classifier stays on CPU.
