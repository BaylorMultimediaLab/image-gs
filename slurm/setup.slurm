#!/bin/bash
#SBATCH --job-name=igs_setup
#SBATCH --output=results/slurm-logs/%x.%j.out
#SBATCH --error=results/slurm-logs/%x.%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --gres=shard:20
#SBATCH --time=03:00:00

# Builds the Podman images of all jobs and checks them with short runs of each kind on Jockey. First image-gs (slurm/Containerfile) at 480p: hybrid
# encodes with x265 and NVENC (results/hybrid-test), all arms of the ablation and its NVENC anchor (results/ablation-test). Then, on top of it,
# comparisons (slurm/comparisons/Containerfile): MLVC at 480p (results/mlvc-test) and GSVC at 1080p (results/gsvc-test); if that fails, the jobs of
# image-gs can still run. From the repository root, with the inputs in media/uvg:
#   mkdir -p results/slurm-logs && sbatch slurm/setup.slurm
# Stay logged in until it ends: unlike the other jobs, the image builds use the login session's /run/user/<uid>, which disappears at logout.
set -eo pipefail

podman build --build-arg MAX_JOBS="${SLURM_CPUS_PER_TASK}" -t image-gs -f slurm/Containerfile .

rm -rf results/hybrid-test results/ablation-test
for encoder in x265 nvenc; do
    bash slurm/hybrid/encode.slurm --encoder "${encoder}" --configs live-2s --res 480p --sequences Jockey --qps 32 \
        --exp_name "hybrid-test/${encoder}"
    cat "results/hybrid-test/${encoder}/live-2s/480p/Jockey/qp32.json"
done
bash slurm/ablation/run.slurm --res 480p --sequences Jockey --budget 2 --exp_name ablation-test
if [ "$(cat results/ablation-test/*/completed.txt | wc -l)" != 37 ]; then  # 9 arms at 4 rate points and the NVENC anchor
    echo "Not all runs of the ablation completed (results/ablation-test/*.log)" >&2
    exit 1
fi
echo "image-gs is ready: the ablation and the hybrid can run"

podman build -t comparisons slurm/comparisons
rm -rf results/mlvc-test results/gsvc-test
bash slurm/comparisons/mlvc.slurm --res 480p --sequences Jockey --gops 60 --exp_name mlvc-test
bash slurm/comparisons/gsvc.slurm --sequence Jockey --frames 4 --iterations 1500 --exp_name gsvc-test
echo "Setup completed"
