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

**Repository layout**

| Path | Contents |
|---|---|
| `scripts/` | the pipeline scripts (all commands below run these) |
| `slurm/` | SLURM job scripts and batch-submission wrappers for the lab cluster. They contain hardcoded cluster paths and conda env names; edit them before use. |
| `data/` | bundled reference files (`GRCh38_chr_size.tsv`, `v5_offtargets_25kb.bed`) |
| `environment.yml` | conda environment (`wes2wgs`) for the pipeline |

---

## Requirements

- The `wes2wgs` conda environment (Python, pybedtools, bedtools, mosdepth, samtools and
  the Python libraries):

  ```bash
  conda env create -f environment.yml     # or: mamba env create -f environment.yml
  conda activate wes2wgs
  ```

- CNVkit, in its own environment (step 8)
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
- `--min_mapq 20` (the default) matches the MAPQ filter used for the PoN.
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

SLURM: `slurm/scaling_WES_CCLE_slurm.sh <SAMPLE>` / `slurm/wrapper_scaling_WES_ccle.sh`
(edit hardcoded paths first).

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

Despite its name, this script doesn't need a tree model: given `--manifest` (or
`--wes-root`/`--aa-root`) it runs directly on the copy-ratio TSVs. The tree-model input
(`--cv-csv`) is an optional alternative mode.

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

SLURM: `slurm/run_recurrent_bin_opt_DepMap_CCLE_slurm.sh`. Before running the search it
matches WES sample names to AA samples across several AA folders and AC runs, links
everything into one shared naming scheme, and writes `sample_matching_report.tsv`.
Use it when your WES and AA/AC sample names don't line up.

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

SLURM: `slurm/genomic_cluster_CCLE_slurm.sh INPUT_TSV [MASK_REGIONS] [WGS_INPUT] [WGS_COLUMN]`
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

The CNVkit pattern and columns shown are the defaults; they're spelled out so the
command still works if the defaults change. To use the older mosdepth on-target files
instead, pass `--ontarget-pattern '*_on_target_depth.tsv' --ontarget-wes-column
raw_wes_depth --ontarget-wgs-column wgs_tumor_depth` here and the same two column flags
in step 10.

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

SLURM: `slurm/compare_wes_wgs_overlap_grad_pooled_on_off_tuning_slurm.sh` (and the
`filterall` variant) runs steps 9–10 with the CNVkit on-target columns. Before submitting, set
`ONTARGET_ROOT` to the folder holding your `<S>/<S>_ontarget_cnvkit.tsv` files, and edit
`--experiments` and `TUNE` to match the command above (as written it runs all three
experiments over a 288- or 432-combination grid).

### Alternative: exact grid instead of gradient descent

`compare_wes_wgs_overlap_grad_pooled_on_off.py` takes the same inputs and
`--experiments exp2_cnlike`, scores every threshold pair on a grid exactly, and runs in
seconds. It has no `--tune`, only a train / holdout split: build the manifests with
`make_pooled_depmap_manifest.sh` (same flags as step 9, without `--eval-frac`) and pass
`--holdout-manifest`. SLURM: `slurm/compare_wes_wgs_overlap_grad_pooled_on_off_slurm.sh`.

---

## Notes

- **`compare_wes_wgs_overlap.py`** is a helper library: steps 8 and 10 import its
  loading, rebinning, masking and CN-like functions. It can still be run on its own for
  one sample, but its grid search has no bounds on the fraction of bins called and can
  return near-trivial thresholds, so use the step 10 search instead.
- **Recurrent-mask defaults:** `--max-recurrent-fraction` defaults to 0.15 in the step 6
  script; the SLURM runner (and the step 6 command above) uses 0.5.
- **Hardcoded paths:** everything in `slurm/` contains cluster-specific paths
  (`/home/sspandau/...`, `/metropolis/...`, `/nucleus/...`, `/pedigree2/...`) and conda
  env names (`wes2wgs`, `cfamp`). Edit them before use. The step 9 manifest builders also
  default `--ontarget-root` / `--offtarget-root` to cluster paths, so always pass them.
- **CNVkit** (step 8) runs in its own environment and isn't part of `environment.yml`.

## Changes in this version

Fixes that can change results compared with earlier runs:

- **MAPQ:** `scale_WES_tracks_withmatchedWGS.py` now defaults to `--min_mapq 20`, the
  same filter the PoN uses (`count_matrix_WGS.py`). It was 15, so off-target depths from
  earlier runs counted some reads with MAPQ 15–19 that the PoN excluded.
- **Zero-depth normals:** `count_matrix_WGS.py` now drops a normal sample whose autosomal
  median depth is 0. Before, the sample stayed in the matrix unnormalized, and
  `WGS2PoN.py` then failed looking up its scale.
- **Tied targets:** `compute_window_covariates.py` now keeps one nearest target per window
  when two targets are equally close. Before, ties could duplicate windows in the
  covariate table. It also stops with an error if the row count doesn't match the windows.
- **On-target defaults:** the step 9 manifest builders and the step 10 search scripts
  (plus `myc_amplicon_bins.py` and `pooled_grad_on_off_plots.py`) now default to the
  CNVkit files and columns (`*_ontarget_cnvkit.tsv`, `wes_depth`, `wgs_depth`). The
  plotting and MYC SLURM jobs, which re-analyze runs made from the older mosdepth
  on-target files, pass the old column names explicitly.

Fixes that don't change results:

- `compute_window_covariates.py`: restored the `numpy` import that a damaged docstring had
  swallowed (the gap covariates failed with `NameError`).
- `compare_wes_wgs_overlap.py`: fixed the crash in its grid search (`.dropna()` on a numpy array).
- `scale_WES_tracks_withmatchedWGS.py`: scikit-learn and LightGBM are now imported only by
  the unused stacking-model function, so the LOESS path doesn't need them.
- `WGS2PoN.py`: clear error if the `.scales` file is missing a sample in the matrix.
- Step 10 scripts: the CN-like scale is documented as 1 (depth ÷ region mean), which is
  what `cn_like_from_track` gives; the fallback if probing fails is now 1, not 2.
- `slurm/scaling_WES_CCLE_slurm.sh`: calls `scale_WES_tracks_withmatchedWGS.py` (it named
  a file that doesn't exist), writes mosdepth files to `<output_dir>/tmp` instead of the
  current folder, and passes `--min_mapq 20`. `slurm/wrapper_scaling_WES_ccle.sh` now
  submits the job script next to it, wherever it's run from.

---

## Other scripts

Not part of the core path above:

- Recurrent-region tools: `find_recurrent_novel_amplifications_binlevel.py` (the per-bin
  caller that step 6 imports; can also be run on its own for one setting)
- Clustering analysis: `analyze_cluster_tightness.py`, `compare_wes_wgs_clusters.py`,
  `filterSVs_bycluster.py` (batch submission: `slurm/wrapper_*genomic_cluster*.sh`)
- Plotting / diagnostics: `plot_*.py`, `pooled_grad_on_off_plots.py`,
  `replot_optimization_histograms.py`, `diagnose_missing_orange_bins.py`, `myc_amplicon_bins.py`,
  `wes_wgs_signal_concordance.py`
- Manifest builders: `build_ccle_manifest.py` (sample / WES BAM / WGS BAM table),
  `make_pooled_depmap_manifest.sh` (train / holdout manifests for the exact-grid alternative)
- Tree-model experiments: `prepare_feats_wgs_treemodel.py`, `train_wgs_depth_treemodel.py`
- Example: `bash scripts/run_example.sh` (from the repo root) runs the clustering step on
  `scripts/example_data/`. `scripts/ncih889_own_ecdna_intervals.csv` holds NCI-H889 ecDNA
  intervals used for plotting.

Earlier versions and archived work are kept on the `genomequery_dev` branch and are
not part of `main`: the mosdepth on-target route, older scaling scripts,
`scripts/archive/`, the pooled GAM bias model in `models/`, the per-sample and Bayesian
overlap searches (`compare_wes_wgs_overlap_grad.py`, `_grad_pooled.py`, `_bayes*.py`),
and the plain and Bayesian recurrent-region optimizers.
