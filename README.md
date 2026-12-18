# WES2WGS_CNscaling

Scales whole-exome sequencing (WES) **off-target** read depth up to a WGS-comparable
scale, so copy-number signal outside the capture baits can be compared directly with
matched whole-genome sequencing (WGS). The pipeline:

1. tiles the genome into off-target windows,
2. builds a WGS panel of normals (PoN) over those windows,
3. LOESS-corrects each WES sample's off-target depth against the PoN (GC + distance to target),
4. pulls the matched WGS tumor depth over the same windows, and
5. searches for the WES (and WGS) amplification threshold that maximizes agreement
   between the two tracks (overlap coefficient and/or Jaccard).

All scripts live in `scripts/`. Reference files bundled in `data/`:
`GRCh38_chr_size.tsv` and `v5_offtargets_25kb.bed`.

---

## Requirements

- Python 3 with `pandas`, `numpy`, `scipy`, `statsmodels`, `scikit-learn`,
  `lightgbm`, `pybedtools`, `matplotlib`
  (`lightgbm` is imported by `scale_WES_tracks_withmatchedWGS.py` even though the LOESS path doesn't use it)
- `mosdepth` and `bedtools` on `PATH`
- GRCh38 reference FASTA with a `.fai` index (needed for GC, and for decoding CRAMs)
- Bait/target BED for your capture kit (original, unpadded)
- Accessible-regions BED (e.g. CNVkit `access-5kb`), centromere BED,
  mappability bedgraph (e.g. Umap k100)
- Two or more **normal** WGS BAMs/CRAMs for the PoN (e.g. 1000 Genomes high-coverage)
- Matched tumor WES + WGS BAMs/CRAMs for each sample

---

## Pipeline overview

| Step | Script | Runs | Main output |
|---|---|---|---|
| 1 | `define_genome_windows.py` | once | off-target windows BED |
| 2 | `compute_window_covariates.py` | once | per-window GC, mappability, distance-to-target |
| 3 | `count_matrix_WGS.py` | once (normal WGS) | GC-corrected normal depth matrix + `.scales` file |
| 4 | `WGS2PoN.py` | once | SVD-denoised WGS panel of normals |
| 5 | `scale_WES_tracks_withmatchedWGS.py` | per sample | `<sample>_off_target_copy_ratios.tsv` |
| 6 | `make_pooled_overlap_manifest.sh` → `compare_wes_wgs_overlap_grad_pooled.py` | once per cohort | optimized WES/WGS thresholds |

**Use the same windows BED in steps 2, 3 and 5.** The scaling step only checks that
window counts match, not coordinates.

---

## Step-by-step

Set up shared paths first:

```bash
S=/path/to/WES2WGS_CNscaling/scripts
REF=/path/to/GRCh38_no_alt_analysis_set.fa   # with .fai alongside
BAITS=/path/to/baits.bed                      # original, unpadded targets
```

### 1. Define off-target windows

Tiles accessible regions into 5 kb windows, removing baits (+ flank buffer) and
centromeres, and drops fragments shorter than 50% of the window size.

```bash
python3 $S/define_genome_windows.py \
  --targets $BAITS \
  --access access-5kb.GRCh38.bed \
  --centromeres centromeres.bed \
  --chr_sizes data/GRCh38_chr_size.tsv \
  --window_size 5000 --flank_buffer 200 \
  --output_bed offtargets.bed
```

### 2. Compute window covariates

```bash
python3 $S/compute_window_covariates.py \
  --windows_bed offtargets.bed \
  --reference $REF \
  --mappability_bedgraph k100.umap.bedgraph \
  --targets $BAITS \
  --output offtargets.covariates.tsv
```

Output columns: `window_id, chrom, start, end, gc_pct, mappability, dist_to_target,
gap_size, gap_fraction, log_gap_size`. Only `mappability` and `dist_to_target` are
carried into the PoN. (See *Known issues* — this script currently needs a one-line fix.)

### 3. Build the normal WGS depth matrix

Runs mosdepth (MAPQ ≥ 20, duplicates/secondary/supplementary/QC-fail excluded) on every
`*.bam` / `*.cram` in the folder, normalizes each sample to its autosomal median, and
LOESS-corrects for GC.

```bash
python3 $S/count_matrix_WGS.py \
  --windows_bed offtargets.bed \
  --reference $REF \
  --wgs_bams_dir /path/to/normal_wgs/ \
  --matrix normals_matrix.tsv \
  --temp_dir tmp/ -t 4
```

Also writes `normals_matrix.tsv.scales` (each sample's raw autosomal median).
Keep it next to the matrix — step 4 finds it automatically and uses it to put the PoN
back on an absolute depth scale (otherwise it falls back to 30×).

### 4. Build the panel of normals

Removes the top *k* SVD components (GATK-style) and reports per-window
`pon_median`, `pon_variance`, `is_high_variance` (top 1%), plus the covariates.

```bash
python3 $S/WGS2PoN.py \
  --wgs_matrix normals_matrix.tsv \
  --covariates offtargets.covariates.tsv \
  -k 5 \
  --output PoN.tsv
```

### 5. LOESS-correct WES and retrieve matched WGS depth (per sample)

For each WES BAM in `--wes_dir`:

1. mosdepth over the off-target windows → `raw_wes_depth`
2. ratio = raw WES depth / PoN median
3. LOESS fit of the ratio on GC (+ distance-to-target if available; 2D local-linear,
   `frac=0.25`), divide it out → `depth_scaled_ratio`
4. `predicted_loess_upscale_depth = pon_median × depth_scaled_ratio`
5. mosdepth over the same windows on the matched WGS → `wgs_tumor_depth`
6. QC flags

```bash
python3 $S/scale_WES_tracks_withmatchedWGS.py \
  --offtarget_windows offtargets.bed \
  --pon_tsv PoN.tsv \
  --wes_dir /path/to/WES/SAMPLE_X/ \
  --wgs_bam /path/to/WGS/SAMPLE_X.bam \
  --reference_fasta $REF \
  --min_mapq 20 \
  --output_dir results/SAMPLE_X \
  --temp_dir tmp/SAMPLE_X \
  -t 4
```

Notes:

- `--wes_dir` processes **every** `*.bam` in the folder, and names each output after
  the BAM's basename up to the first `.`. Put one sample per output folder, named after
  the sample — step 6 uses the folder name as the sample ID.
- `--reference_fasta` is needed when the WGS input is a CRAM.
- `--min_mapq 20` matches the MAPQ filter used for the PoN (the script's default is 15).

**Output: `results/SAMPLE_X/<name>_off_target_copy_ratios.tsv`**

| Column | Meaning |
|---|---|
| `chrom, start, end` | window coordinates (index column = `window_id`) |
| `gc_pct, dist_to_target` | covariates used in the LOESS |
| `raw_wes_depth` | raw WES off-target depth |
| `pon_median_wgs`, `pon_cv` | PoN median depth and coefficient of variation |
| `depth_scaled_ratio` | LOESS-corrected WES / PoN ratio |
| **`predicted_loess_upscale_depth`** | **LOESS-corrected WES depth on the WGS scale** |
| **`wgs_tumor_depth`** | **matched WGS tumor depth (NaN if no WGS given)** |
| `flag_high_cv` | PoN CV > 0.30 |
| `flag_zero_wes` | raw WES depth = 0 |
| `flag_extreme_scaling` | PoN median < 0.01 or scaled ratio > 1000 |
| `flag_pon_variance` | PoN variance in top 1% |
| `mask_rejected` | any of the flags above |
| `log2_ratio` | log2 of `depth_scaled_ratio` (NaN where `mask_rejected = 1`) |

To run a cohort on SLURM, loop over samples and submit
`scaling_WES_CCLE_slurm.sh <SAMPLE>` (edit its hardcoded paths first, and see
*Known issues*), or use `wrapper_scaling_WES_ccle.sh`.

### 6. Optimize the amplification threshold

**6a. Build the manifest** (`sample`, `wes_input`, `wgs_input`). Passing a WGS root that
doesn't exist makes it read the WGS column from the same file, which is the intended
mode since step 5 already puts both tracks in one table.

```bash
bash $S/make_pooled_overlap_manifest.sh results/ /nonexistent overlap_manifest.tsv
```

**6b. Pooled search (one threshold for the whole cohort)**

Each sample is rebinned to 25 kb, aligned, optionally masked, and converted to a
CN-like scale (value ÷ mean of that sample's positive bins). Bins are pooled across
samples, and the fraction of bins called amplified on each side is kept within
`[--min-frac, --max-frac]` while gradient descent maximizes the chosen metric.

```bash
python3 $S/compare_wes_wgs_overlap_grad_pooled.py \
  --manifest overlap_manifest.tsv \
  --wes-column predicted_loess_upscale_depth \
  --wgs-column wgs_tumor_depth \
  --metric both \
  --aggregate micro \
  --min-cn-like 4 --min-frac 0.0005 --max-frac 0.01 --min-bins 1000 \
  --n-jobs 8 \
  --outdir overlap_pooled/
# optional: --mask-regions recurrent_mask.csv   (chrom,start,end)
```

SLURM version: `compare_wes_wgs_overlap_grad_pooled_slurm.sh MANIFEST OUTDIR [MAX_FRAC] [MIN_CN_LIKE] [AGGREGATE] [MASK_REGIONS] [WES_COLUMN] [WGS_COLUMN]`.

Outputs (per metric):

- `pooled_grad_best_overlap.tsv` / `pooled_grad_best_jaccard.tsv` — best
  `wes_threshold` / `wgs_threshold` (CN-like units), with micro and macro scores
- `pooled_grad_per_sample_<metric>.tsv` — per-sample counts and scores at that threshold
- `pooled_grad_history_<metric>.tsv`, `pooled_grad_search_<metric>.png`
- `pooled_samples_used.tsv`, `pooled_skipped_samples.tsv`

**Converting to a depth threshold:** the threshold is on the CN-like scale. For a given
sample, depth threshold = `wes_threshold` × (mean of that sample's positive
`predicted_loess_upscale_depth` values after rebinning to 25 kb).

**6c. Per-sample search (alternative)**

```bash
python3 $S/compare_wes_wgs_overlap_grad.py \
  --wes-input results/SAMPLE_X/SAMPLE_X_off_target_copy_ratios.tsv \
  --wes-column predicted_loess_upscale_depth \
  --wgs-input results/SAMPLE_X/SAMPLE_X_off_target_copy_ratios.tsv \
  --wgs-column wgs_tumor_depth \
  --metric overlap \
  --outdir results/SAMPLE_X/overlap_grad
```

Writes `grad_best_raw.tsv` (thresholds in depth units) and `grad_best_cn_like.tsv`.
Cohort wrapper: `wrapper_compare_wes_wgs_overlap.sh` (submits
`compare_wes_wgs_overlap_grad_slurm.sh` per sample, `--metric jaccard` by default).

### Interpreting the overlap coefficient

Overlap = |WES ∩ WGS| / min(|WES|, |WGS|). It reaches 1.0 whenever one amplified set
is contained in the other, so it is easy to maximize by making one set small. Check
whether the best threshold sits exactly on `--min-cn-like` or on the
`--min-frac`/`--max-frac` bounds, and compare it with the Jaccard result
(`--metric both`).

---

## Optional: on-target depth

`define_ontarget_windows.py` tiles the baits into windows, and an on-target extractor
pulls raw WES and WGS depth over them (no LOESS). The pooled on/off-target searches
(`compare_wes_wgs_overlap_grad_pooled_on_off*.py`) take a manifest with
`sample, ontarget_input, offtarget_input [, offtarget_clusters]` and fit separate or
shared WES thresholds for on- and off-target bins. They drop `mask_rejected` rows by
default. See the script docstrings for details. The on-target extractor currently
needs restoring (see *Known issues*).

---

## Known issues

1. **`compute_window_covariates.py`** — `import numpy as np` was swallowed by a damaged
   docstring, so `compute_gap_covariates` fails with `NameError`. Add the import, or use
   `scripts/archive/compute_window_covariates.py` (GC, mappability, distance only — enough
   for the PoN).
2. **`compare_wes_wgs_overlap.py`** — crashes at line 190 (`.dropna()` on a numpy
   array). Wrap with `pd.Series(...)` to fix. Even when fixed, its grid search has no
   bounds on the fraction of bins called and can return near-trivial thresholds; prefer
   the `_grad` scripts.
3. **`extract_ontarget_depth.py`** — overwritten in commit `db83534` with a copy of the
   pooled on/off overlap search, so `wrapper_extract_ontarget_depth.sh` /
   `extract_ontarget_depth_slurm.sh` don't work. Restore with
   `git show f0bece1:scripts/extract_ontarget_depth.py`; that version has no
   `--reference` flag, so remove it from the SLURM script (or add CRAM reference support).
   (`extract_on_target_depth.py` is a separate CNVkit `.cnr` parser.)
4. **`scaling_WES_CCLE_slurm.sh`** calls `scale_WES_tracks_withmatchedWGS_080226.py`,
   which isn't in the repo — point it at `scale_WES_tracks_withmatchedWGS.py`.
5. **MAPQ mismatch** — the PoN uses MAPQ ≥ 20 (hardcoded in `count_matrix_WGS.py`) while
   the scaling script defaults to 15. Pass `--min_mapq 20`.
6. **QC flags in step 6** — `compare_wes_wgs_overlap_grad_pooled.py` and
   `compare_wes_wgs_overlap_grad.py` don't drop `mask_rejected` windows.
7. **Hardcoded paths** — SLURM scripts and wrappers contain cluster-specific paths
   (`/home/sspandau/...`, `/pedigree2/...`, `/nucleus/...`) and conda env names
   (`wes2wgs`, `wes_cnv`); edit before use.

---

## Other scripts

Not part of the core path above:

- Alternate threshold optimizers: `compare_wes_wgs_overlap_bayes*.py` (needs `scikit-optimize`),
  `compare_wes_wgs_overlap_grad_pooled_on_off_tuning.py`
- Recurrent-amplification masking: `optimize_recurrent_amplification_threshold*.py`,
  `find_recurrent_novel_amplifications_binlevel.py`
- Genomic clustering: `genomic_cluster_upscaleddepth.py`, `genomic_cluster_*_slurm.sh`,
  `analyze_cluster_tightness.py`, `compare_wes_wgs_clusters.py`, `filterSVs_bycluster.py`
- Plotting / diagnostics: `plot_*.py`, `pooled_grad_on_off_plots.py`,
  `replot_optimization_histograms.py`, `diagnose_missing_orange_bins.py`, `myc_amplicon_bins.py`
- Earlier scaling versions: `scale_WES.py`, `scale_WES_tracks.py`, `scripts/archive/`
- Manifest builders: `build_ccle_manifest.py`, `make_pooled_depmap_manifest.sh`,
  `build_pooled_manifest_depmap_tuning.sh`
- Tree-model experiments: `prepare_feats_wgs_treemodel.py`, `train_wgs_depth_treemodel.py`
