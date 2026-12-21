#!/bin/bash

# Base directory containing the WES samples
WES_BASE_DIR="/pedigree2/cui/CCLE_WXS"

# The job script writes its logs to /home/sspandau/logs; SLURM won't create it
mkdir -p /home/sspandau/logs

# Submit the job script that sits next to this wrapper, wherever it is run from
JOB_SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scaling_WES_CCLE_slurm.sh"

# Loop through all directories in the base folder
for dir in "$WES_BASE_DIR"/*/; do
    
    # Extract just the directory name (removes the path and trailing slash)
    SAMPLE=$(basename "$dir")

    # Exclude specific directories
    if [[ "$SAMPLE" == "1000genomes_highcov_WGS" || "$SAMPLE" == "GRCh37" || "$SAMPLE" == "logs" ]]; then
        echo "Skipping excluded directory: $SAMPLE"
        continue
    fi

    # Submit the Slurm job, passing the sample name as the first argument
    echo "Submitting job for sample: $SAMPLE"
    sbatch "$JOB_SCRIPT" "$SAMPLE"

done
