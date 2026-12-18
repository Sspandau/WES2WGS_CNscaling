# WES2WGS_CNscaling

Brings whole-exome sequencing (WES) depth onto a scale comparable with matched
whole-genome sequencing (WGS), then finds the WES amplification threshold that best
agrees with WGS.

- **Off-target bins:** raw WES off-target depth is LOESS-corrected (GC + distance to
  target) against a WGS panel of normals (PoN), giving `predicted_loess_upscale_depth`
  on the WGS depth scale. Matched WGS tumor depth is pulled over the same windows.
- **Recurrent-region mask:** bins that are elevated in many samples but aren't part of
  AmpliconClassifier ecDNA/BFB/complex amplicons are identified and masked.
- **On-target bins:** WES and matched WGS depths are taken from CNVkit `.cnr` files.
- **Threshold:** a cohort-wide search (`exp2_cnlike`) picks one CN-like WES threshold,
  shared by on- and off-target bins, plus one WGS threshold. The search runs on a
  training set, its settings are tuned on an eval set, and the result is scored once on
  a test set.

All scripts live in `scripts/`. Bundled reference files are in `data/`
(`GRCh38_chr_size.tsv`, `v5_offtargets_25kb.bed`).

---

## Requirements

- Python 3 with `pandas`, `numpy`, `scipy`, `statsmodels`, `scikit-learn`, `lightgbm`,
  `pybedtools`, `matplotlib`
  (`lightgbm` is imported by `scale_WES_tracks_withmatchedWGS.py` even though the LOESS path doesn't use it)
- `mosdepth` and `bedtools` on `PATH`
- GRCh38 reference FASTA with a `.fai` index
- Capture bait/target BED (original, unpadded), accessible-regions BED
  (e.g. CNVkit `access-5kb`), centromere BED, mappability bedgraph (e.g. Umap k100)
- Two or more **normal** WGS BAMs/CRAMs for the PoN (e.g. 1000 Genomes high-coverage)
- Matched tumor WES + WGS BAMs/CRAMs for each sample
- CNVkit `.cnr` files for each sample's WES **and** matched WGS, generated against the
  **same** CNVkit reference so the bins line up
- AmpliconArchitect (AA) results per sample (`<sample>_AA_CNV_SEEDS.bed`) and
  AmpliconClassifier (AC) results (`*_amplicon_classification_profiles.tsv` and its
  `*_classification_bed_files/` folder), for the recurrent-region mask

---

## Pipeline overview

| Step | Script | Runs | Main output |
|---|---|---|---|
| **Off-target reference** | | | |
| 1 | `define_genome_windows.py` | once | off-target windows BED |
| 2 | `compute_window_covariates.py` | once | GC, mappability, distance-to-target per window |
| 3 | `count_matrix_WGS.py` | once (normal WGS) | GC-corrected normal depth matrix + `.scales` |
| 4 | `WGS2PoN.py` | once | SVD-denoised WGS panel of normals |
| **Off-target depth** | | | |
| 5 | `scale_WES_tracks_withmatchedWGS.py` | per sample | `<S>_off_target_copy_ratios.tsv` (LOESS WES + matched WGS) |
| 6 | `optimize_recurrent_amplification_threshold_wgstreemodel.py` | once (cohort) | recurrent-region mask |
| 7 | `genomic_cluster_upscaleddepth.py` | per sample | `<S>_cluster_results/` (off-target clusters) |
| **On-target depth** | | | |
| 8 | CNVkit → `extract_on_target_depth.py` | per sample | `<S>_ontarget_cnvkit.tsv` (WES + matched WGS) |
| **Threshold** | | | |
| 9 | `build_pooled_manifest_depmap_tuning.sh` | once | train / eval / test manifests |
| 10 | `compare_wes_wgs_overlap_grad_pooled_on_off_tuning.py` | once | tuned `exp2_cnlike` thresholds |

**Use the same off-target windows BED in steps 2, 3 and 5.** Step 5 only checks that
window counts match, not coordinates. Step 6 needs step 5 to be finished for the whole
cohort. Steps 7 and 10 use step 6's mask.

```bash
S=/path/to/WES2WGS_CNscaling/scripts
REF=/path/to/GRCh38_no_alt_analysis_set.fa   # with .fai alongside
BAITS=/path/to/baits.bed                      # original, unpadded targets
```

---

## Off-target reference (run once)

### 1. Define off-target windows

Tiles accessible regions into 5 kb windows, subtracts baits (+ flank buffer) and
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

Writes `window_id, chrom, start, end, gc_pct, mappability, dist_to_target, gap_size,
gap_fraction, log_gap_size`. The PoN uses `mappability` and `dist_to_target`.
(Needs a one-line fix first. See *Known issues*.)

### 3. Build the normal WGS depth matrix

Runs mosdepth (MAPQ ≥ 20; duplicates, secondary, supplementary and QC-fail reads
excluded) on every `*.bam` / `*.cram` in the folder, normalizes each sample to its
autosomal median, and LOESS-corrects for GC.

```bash
python3 $S/count_matrix_WGS.py \
  --windows_bed offtargets.bed \
  --reference $REF \
  --wgs_bams_dir /path/to/normal_wgs/ \
  --matrix normals_matrix.tsv \
  --temp_dir tmp/ -t 4
```

Also writes `normals_matrix.tsv.scales` (each sample's raw autosomal median). Keep it next
to the matrix. Step 4 reads it to put the PoN back on an absolute depth scale
(otherwise it falls back to 30×).

### 4. Build the panel of normals

Removes the top *k* SVD components (GATK-style) and reports per-window `pon_median`,
`pon_variance` and `is_high_variance` (top 1%), plus the covariates.

```bash
python3 $S/WGS2PoN.py \
  --wgs_matrix normals_matrix.tsv \
  --covariates offtargets.covariates.tsv \
  -k 5 \
  --output PoN.tsv
```

---

## Off-target depth

### 5. LOESS-correct WES off-target depth and pull matched WGS depth (per sample)

For each WES BAM in `--wes_dir`:

1. mosdepth over the off-target windows → `raw_wes_depth`
2. ratio = raw WES depth / PoN median
3. LOESS fit of the ratio on GC (+ distance-to-target when available; 2D local-linear,
   `frac=0.25`), divided out → `depth_scaled_ratio`
4. `predicted_loess_upscale_depth = pon_median × depth_scaled_ratio`
5. mosdepth over the same windows on the matched WGS → `wgs_tumor_depth`
6. QC flags

```bash
python3 $S/scale_WES_tracks_withmatchedWGS.py \
  --offtarget_windows offtargets.bed \
  --pon_tsv PoN.tsv \
  --wes_dir /path/to/WES/SAMPLE/ \
  --wgs_bam /path/to/WGS/SAMPLE.cram \
  --reference_fasta $REF \
  --min_mapq 20 \
  --output_dir scaled_output/SAMPLE/offtarget_scaled_output \
  --temp_dir /scratch/tmp/SAMPLE \
  -t 4
```

- `--wes_dir` processes **every** `*.bam` in the folder and names each output after the
  BAM basename up to the first `.`. Use one sample per output folder, named after the sample.
- `--reference_fasta` is needed when the WGS input is a CRAM.
- `--min_mapq 20` matches the PoN (the script's default is 15).
- Keep `--temp_dir` outside the repo. mosdepth writes several files per sample there.

**Output: `<name>_off_target_copy_ratios.tsv`**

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
| `mask_rejected` | any of the flags above (dropped by steps 6 and 10) |
| `log2_ratio` | log2 of `depth_scaled_ratio` (NaN where `mask_rejected = 1`) |

SLURM: `scaling_WES_CCLE_slurm.sh <SAMPLE>` / `wrapper_scaling_WES_ccle.sh`
(edit hardcoded paths first, and see *Known issues*).

### 6. Find recurrent regions to mask (cohort)

Some bins look amplified in many samples for reasons other than a sample-specific
amplicon, such as shared technical artifacts or common gains. This step finds those
**recurrent** bins so they can be masked downstream.

**How a setting is scored.** For each pair of settings (`quantile`, `min_samples_ratio`):

1. Per sample, `mask_rejected` rows are dropped, depth is averaged into 25 kb bins, and
   bins above that sample's own `quantile` of `predicted_loess_upscale_depth` are called
   "high". Bins overlapping the sample's own AA seeds don't count.
2. A bin is **recurrent** if it is high in at least `min_samples_ratio` of the voting
   samples. By default, samples with an ecDNA, BFB or complex non-cyclic (CNC) amplicon
   don't vote.
3. Bins are then grouped:
   - **orange**: inside an AC-classified ecDNA / BFB / CNC / FAN amplicon (ground truth,
     fixed for every setting)
   - **blue**: everything that is neither orange nor recurrent
4. The score is how much the depth distributions of orange and blue overlap (a
   KDE-based overlap coefficient). Lower is better: a good mask pulls elevated
   non-amplicon bins out of blue, so blue separates cleanly from real amplicons.

The winner is the eligible setting with the lowest overlap (ties broken by highest AUC).
A setting is eligible only if orange and blue each have ≥
`--min-bin-instances-for-selection` bin-instances, and recurrent bins make up at most
`--max-recurrent-fraction` of recurrent + blue. Without that cap, sweeping more of the
genome into "recurrent" always lowers the overlap.

**Input manifest** (`sample`, `copy_ratio_tsv`, `seed_bed`):

```bash
AA=/path/to/AA_results      # <AA>/<S>/<S>_AA_CNV_SEEDS.bed
printf 'sample\tcopy_ratio_tsv\tseed_bed\n' > recurrent_manifest.tsv
for d in scaled_output/*/; do
  s=$(basename "$d")
  f=$(ls "$d"/offtarget_scaled_output/*_off_target_copy_ratios.tsv 2>/dev/null | head -1)
  [ -n "$f" ] && printf '%s\t%s\t%s\n' "$s" "$f" "$AA/$s/${s}_AA_CNV_SEEDS.bed" >> recurrent_manifest.tsv
done
```

(Alternatively, `--wes-root` / `--aa-root` work if each `<root>/<S>/` folder holds the
copy-ratio TSV and the seed BED directly.)

```bash
python3 $S/optimize_recurrent_amplification_threshold_wgstreemodel.py \
  --manifest recurrent_manifest.tsv \
  --classification-tsv /path/to/AC/<prefix>_amplicon_classification_profiles.tsv \
  --classification-bed-dir /path/to/AC/<prefix>_classification_bed_files \
  --base-script $S/find_recurrent_novel_amplifications_binlevel.py \
  --column predicted_loess_upscale_depth --mask-col mask_rejected \
  --rebin-to 25000 --smooth-window 1 \
  --quantiles 0.80:0.98:0.02 \
  --min-samples-ratios 0.05:0.50:0.05 \
  --min-bin-instances-for-selection 30 \
  --max-recurrent-fraction 0.5 \
  --wgs-depth-col wgs_tumor_depth \
  --outdir recurrent_bins_search/
# --sample-map map.tsv   if sample IDs differ from the AC sample_name column
#                        (columns: sample, classification_sample_name)
# --orange-categories    default ecDNA,BFB,CNC,FAN
```

Use the `_wgstreemodel` version even though you aren't using a tree model. Given
`--manifest` (or `--wes-root`/`--aa-root`) it runs on the copy-ratio TSVs, and it is the
version that writes the mask file. `optimize_recurrent_amplification_threshold.py` does not.

**Outputs (`--outdir`):**

| File | Contents |
|---|---|
| **`best_combo_recurrent_orange_overlap.csv`** | **the mask**: every recurrent bin for the winning setting (`chrom, start, end, n_samples_high, overlaps_orange`) |
| `best_combo_summary.txt` | winning setting and the ranked eligible table |
| `grid_results.csv` | every setting with its overlap, AUC and bin counts |
| `overlap_heatmap.png`, `auc_heatmap.png`, `n_bg_removed_heatmap.png` | the grid as heatmaps |
| `best_combo_histogram.png` | depth histograms of blue / orange / recurrent |
| `best_combo_wes_vs_wgs_scatter.png` | WES vs WGS depth, recurrent and ecDNA bins marked (needs `--wgs-depth-col`) |

The mask file is passed as `--mask-regions` in steps 7 and 10. It includes recurrent
bins that also overlap an AC amplicon in some sample (`overlaps_orange = True`). Masking
those would hide real amplicons, which is why step 10 uses
`--keep-masked-in-clusters both` (masked bins inside a sample's own clusters are kept).

SLURM: `run_recurrent_bin_opt_DepMap_CCLE_slurm.sh`. Before running the search it
matches WES sample names to AA samples across several AA folders and AC runs, links
everything into one shared naming scheme, and writes `sample_matching_report.tsv`.
Use it when your WES and AA/AC sample names don't line up. Bayesian-optimization
variant: `optimize_recurrent_amplification_threshold_bayes.py` /
`run_recurrent_bin_opt_bayes_DepMap_CCLE_slurm.sh`.

### 7. Find off-target clusters (per sample)

Finds spatial clusters of elevated `predicted_loess_upscale_depth` bins. Step 10 keeps
only off-target bins inside each sample's clusters.

```bash
python3 $S/genomic_cluster_upscaleddepth.py \
  --input scaled_output/SAMPLE/offtarget_scaled_output/SAMPLE_off_target_copy_ratios.tsv \
  --column predicted_loess_upscale_depth \
  --rebin-to 25000 --max-gap auto \
  --mask-regions recurrent_bins_search/best_combo_recurrent_orange_overlap.csv \
  --outdir scaled_output/SAMPLE/offtarget_scaled_output/SAMPLE_cluster_results
# optional: --compare-wgs-input <same file> --compare-wgs-column wgs_tumor_depth --compare-rebin-to 25000
```

SLURM: `genomic_cluster_CCLE_slurm.sh INPUT_TSV [MASK_REGIONS] [WGS_INPUT] [WGS_COLUMN]`
writes to `<prefix>_cluster_results/` next to the input.

---

## On-target depth

### 8. CNVkit on-target depth (per sample)

Run CNVkit on the WES and the matched WGS **with the same CNVkit reference**, for example
`cnvkit.py batch ... --reference wes_reference.cnn` for both. Then split each pair of
`.cnr` files into on-target and off-target (antitarget) tables, matched bin-for-bin:

```bash
python3 $S/extract_on_target_depth.py \
  --wes_cnr SAMPLE.wes.cnr \
  --wgs_cnr SAMPLE.wgs.cnr \
  --sample_name SAMPLE \
  --output_dir ontarget_output/SAMPLE
```

Outputs `SAMPLE_ontarget_cnvkit.tsv` and `SAMPLE_offtarget_cnvkit.tsv`, each with:

`chrom, start, end, gene, wes_depth, wes_log2, wes_cn, wgs_depth, wgs_log2, wgs_cn`

- Antitarget bins are identified by `gene == "Antitarget"` (`--antitarget-label` to change).
- `*_cn = ploidy × 2^log2` (`--ploidy`, default 2). This is a relative estimate, not purity-corrected.
- The script warns if fewer than half of WES bins find a matching WGS bin. That usually
  means the two `.cnr` files weren't made with the same reference.
- The pipeline uses only the **on-target** table. Off-target bins come from step 5.
- Column names can be overridden with `--chrom-col`, `--gene-col`, `--depth-col` and `--log2-col`.

---

## Threshold search

### 9. Build train / eval / test manifests

Checks every sample's files and splits complete samples into three sets
(60 / 20 / 20 by default, fixed by `--seed`). This file is a Python script despite the
`.sh` extension.

```bash
python3 $S/build_pooled_manifest_depmap_tuning.sh \
  --ontarget-root ontarget_output \
  --offtarget-root scaled_output \
  --ontarget-pattern '*_ontarget_cnvkit.tsv' \
  --ontarget-wes-column wes_depth --ontarget-wgs-column wgs_depth \
  --train-frac 0.6 --eval-frac 0.2 --seed 0 \
  --out-prefix manifests/pooled
# --allow-missing-clusters   keep samples without a step 7 cluster table
```

Writes `manifests/pooled.{train,eval,test,all,problems}.tsv` with columns
`sample, ontarget_input, offtarget_input, offtarget_clusters`. Check
`pooled.problems.tsv` for samples that were left out and why.

The default pattern and columns (`*_on_target_depth.tsv`, `raw_wes_depth`,
`wgs_tumor_depth`) are for legacy mosdepth on-target files. Always pass the CNVkit flags above.

### 10. Tune and fit the `exp2_cnlike` threshold

`exp2_cnlike` finds **two numbers**:

- **one shared WES threshold** on the CN-like scale, applied to on- and off-target bins
- **one WGS threshold** on the CN-like scale

```bash
python3 $S/compare_wes_wgs_overlap_grad_pooled_on_off_tuning.py \
  --manifest manifests/pooled.train.tsv \
  --eval-manifest manifests/pooled.eval.tsv \
  --test-manifest manifests/pooled.test.tsv \
  --experiments exp2_cnlike \
  --ontarget-wes-column wes_depth --ontarget-wgs-column wgs_depth \
  --offtarget-wes-column predicted_loess_upscale_depth --offtarget-wgs-column wgs_tumor_depth \
  --metrics overlap,jaccard --aggregate macro \
  --mask-regions recurrent_bins_search/best_combo_recurrent_orange_overlap.csv \
  --keep-masked-in-clusters both \
  --cluster-exclude-labels "-1,noise" --missing-clusters skip \
  --target-bin-size 25000 \
  --tune max_frac=0.01,0.05,0.10 min_bins=100,1000 min_samples=10,50 min_cn_like=3,4,5 \
  --lr 0.2 --temp 0.1 --n-steps 100 --n-starts 5 \
  --n-jobs 8 --cache-dir exp2_tuning/cache \
  --outdir exp2_tuning/
```

This tunes 36 combinations × 2 metrics = 72 searches. At roughly a minute per search on
a ~440k-bin training pool, that's about 1–2 hours.

#### Per-sample preparation

1. Off-target rows with `mask_rejected = 1` are dropped.
2. On- and off-target tracks are each averaged into 25 kb bins, and WES/WGS are aligned.
3. **CN-like** values are computed separately per region and per track:
   depth ÷ region mean. The on-target mean uses all bins, and the off-target mean uses
   bins with depth > 0. These means are taken before masking or cluster filtering.
4. Recurrent-mask bins are dropped, except those inside the sample's own clusters
   (`--keep-masked-in-clusters both`). Off-target bins outside the sample's clusters are dropped.

#### Inner loop: search on train

- The free parameters are the **fraction of bins called positive** on each side: one
  shared WES fraction over all bins, and one WGS fraction. Each stays inside
  `[min_frac, max_frac]`. The threshold is the quantile at `1 − fraction`, raised to
  `min_cn_like` if it falls below it.
- Adam (`--lr`, `--n-steps`, `--n-starts` starting points) optimizes a smoothed version
  of the score. Bins count as "partly positive" through a sigmoid in rank space, with
  width set by `--temp`. A penalty (`--count-penalty`) keeps total positives inside
  `[min_bins, max_frac × N]`.
- Every step is also scored with the true hard thresholds. The result is the
  **eligible** step with the best hard score. A step is eligible if both sides call
  between `max(min_bins, min_frac × N)` and `max_frac × N` pooled bins, and at least
  `min_samples` samples have positives on both sides.

#### Outer loop: `--tune`

- Every combination of the `--tune` values is searched on **train**, and its thresholds
  are scored on **eval**. The combination with the best eval score
  (`<aggregate>_<metric>`, e.g. `macro_overlap`) wins, with ties broken by train score.
- **Test** is scored once, at the winning combination, and never used for any choice.
  **Report the test score.**
- Tunable: `min_frac`, `max_frac`, `min_bins`, `min_samples`, `min_cn_like` (constraints)
  and `temp`, `lr`, `n_steps`, `n_starts` (optimizer settings). The command above fixes
  the optimizer settings and tunes only the constraints.

#### Outputs (`--outdir`)

| File | Contents |
|---|---|
| `summary.tsv` | one row per metric: `chosen_*` settings, `wes_threshold_shared`, `wgs_threshold`, train / eval / test scores and bin counts |
| `exp2_cnlike_<metric>_tuning.tsv` | every combination tried, with its thresholds, train score and eval score |
| `exp2_cnlike_<metric>_best.tsv` | full detail for the chosen combination |
| `exp2_cnlike_<metric>_search_history.tsv` | every Adam step of the chosen run (smoothed and hard scores) |
| `exp2_cnlike_<metric>_top_eligible.tsv` | top 50 distinct eligible steps |
| `exp2_cnlike_<metric>_per_sample_{train,eval,test}.tsv` | per-sample counts and scores, including `n_wes_pos_ontarget` / `n_wes_pos_offtarget` |
| `samples_used_{train,eval,test}.tsv` | bins used and per-sample region means (`on_wes_mean`, `off_wes_mean`, …) |
| `samples_skipped_{train,eval,test}.tsv` | skipped samples and the reason |

#### Converting the threshold to depth

The shared threshold is in units of "× region baseline", so for one sample it becomes
two depth cutoffs (region means are in `samples_used_*.tsv`):

- on-target WES depth cutoff = `wes_threshold_shared × on_wes_mean`
- off-target WES depth cutoff = `wes_threshold_shared × off_wes_mean`

#### Checking the result

- **Overlap vs Jaccard.** Overlap = |WES ∩ WGS| / min(|WES|, |WGS|). It reaches 1.0
  whenever one set sits inside the other, so typically one threshold rests on the
  `min_cn_like` floor while the other rises. Compare it with the Jaccard row in `summary.tsv`.
- **Tuned constraints define "amplified".** `min_cn_like` and `max_frac` decide which
  bins count. Eval picks whatever gives the best agreement, often the strictest setting.
  Check the `chosen_*` columns, and look across `*_tuning.tsv` to see how much the
  thresholds move between settings.
- **Eval and test aren't checked for eligibility.** They're scored at fixed thresholds,
  so check `eval_n_wes_pos` / `eval_n_wgs_pos` (in the tuning table) and the `test_n_*`
  columns to make sure enough bins are being called.
- **Shared threshold across regions.** CNVkit on-target depth and LOESS off-target depth
  have different noise. If almost all WES positives come from one region
  (`n_wes_pos_ontarget` vs `n_wes_pos_offtarget` in the per-sample tables), a single
  shared threshold isn't treating the two regions equally.

SLURM: `compare_wes_wgs_overlap_grad_pooled_on_off_tuning_slurm.sh` (and the
`filterall` variant) runs steps 9–10. As written it uses the legacy on-target columns,
all three experiments and a 288- or 432-combination grid. Edit the on-target
pattern/columns, `--experiments`, and `TUNE` to match the command above.

### Alternatives

- **Exact grid instead of gradient descent:** `compare_wes_wgs_overlap_grad_pooled_on_off.py`
  takes the same inputs and `--experiments exp2_cnlike`, scores every threshold pair on a
  grid exactly, and runs in seconds. It has no `--tune`, only `--holdout-manifest`.
- **Off-target bins only:** `make_pooled_overlap_manifest.sh` →
  `compare_wes_wgs_overlap_grad_pooled.py` (one WES + one WGS threshold, no CNVkit,
  no clusters, no holdout, and it doesn't drop `mask_rejected` windows).

---

## Known issues

1. **`compute_window_covariates.py`**: `import numpy as np` was swallowed by a damaged
   docstring, so `compute_gap_covariates` fails with `NameError`. Add the import, or use
   `scripts/archive/compute_window_covariates.py` (GC, mappability, distance only, which
   is enough for the PoN).
2. **`compare_wes_wgs_overlap.py`** crashes at line 190 (`.dropna()` on a numpy array;
   fix by wrapping in `pd.Series(...)`). Even when fixed, its grid has no bounds on the
   fraction of bins called and can return near-trivial thresholds. Its helper functions
   are still imported by the step 10 scripts, so keep the file.
3. **`scaling_WES_CCLE_slurm.sh`** calls `scale_WES_tracks_withmatchedWGS_080226.py`,
   which isn't in the repo. Point it at `scale_WES_tracks_withmatchedWGS.py`. It also
   sets `TEMP_DIR="./"`, which leaves mosdepth files in the working directory.
4. **MAPQ mismatch:** the PoN uses MAPQ ≥ 20 (hardcoded in `count_matrix_WGS.py`); the
   scaling script defaults to 15. Pass `--min_mapq 20`.
5. **On-target defaults:** the step 9 manifest builders and the step 10 SLURM scripts
   default to the legacy mosdepth on-target files and columns. Pass the CNVkit pattern
   and columns.
6. **Recurrent-mask script names:** only the `_wgstreemodel` and `_bayes` versions of
   `optimize_recurrent_amplification_threshold*.py` write
   `best_combo_recurrent_orange_overlap.csv`. The plain version does not. The default
   `--max-recurrent-fraction` is 0.15; the SLURM runner uses 0.5.
7. **CN-like scale:** the step 10 script's docstring says the CN-like scale factor is
   "normally 2". With this repo's `cn_like_from_track` it is 1 (depth ÷ mean). The value
   used is printed at start-up.
8. **Hardcoded paths:** SLURM scripts and wrappers contain cluster-specific paths
   (`/home/sspandau/...`, `/metropolis/...`, `/nucleus/...`, `/pedigree2/...`) and conda
   env names (`wes2wgs`, `wes_cnv`, `cfamp`). Edit them before use.

---

## Legacy (not used by the current pipeline)

On-target depth used to come from mosdepth over tiled target windows. That route is
retired in favor of CNVkit:

- `define_ontarget_windows.py`: by default drops any target fragment shorter than
  `min_frac × window_size` (2,500 bp), which removes most exons. Files made this way
  have only a few hundred windows per sample. Don't mix them with CNVkit on-target files.
- `extract_ontarget_depth.py`: **does not contain the extractor.** It was overwritten
  in commit `db83534` with a copy of `compare_wes_wgs_overlap_grad_pooled_on_off.py`.
  The last working extractor is in commit `f0bece1`.
- `wrapper_extract_ontarget_depth.sh`, `extract_ontarget_depth_slurm.sh`: call the
  extractor above and fail.

Other earlier versions: `scale_WES.py`, `scale_WES_tracks.py`, `scripts/archive/`.

---

## Other scripts

Not part of the core path above:

- Other threshold searches: `compare_wes_wgs_overlap_grad.py` (per sample),
  `compare_wes_wgs_overlap_bayes*.py` (needs `scikit-optimize`),
  `make_pooled_depmap_manifest.sh` (train / holdout manifests)
- Recurrent-region tools: `find_recurrent_novel_amplifications_binlevel.py` (the per-bin
  caller that step 6 imports; can also be run on its own for one setting)
- Clustering analysis: `analyze_cluster_tightness.py`, `compare_wes_wgs_clusters.py`,
  `filterSVs_bycluster.py`, `wrapper_*genomic_cluster*.sh`
- Plotting / diagnostics: `plot_*.py`, `pooled_grad_on_off_plots.py`,
  `replot_optimization_histograms.py`, `diagnose_missing_orange_bins.py`, `myc_amplicon_bins.py`
- Manifest builders: `build_ccle_manifest.py`, `make_pooled_overlap_manifest.sh`
- Tree-model experiments: `prepare_feats_wgs_treemodel.py`, `train_wgs_depth_treemodel.py`
