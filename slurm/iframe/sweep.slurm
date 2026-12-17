#!/bin/bash
#SBATCH --job-name=igs
#SBATCH --dependency=singleton
#SBATCH --output=results/slurm-logs/sweep.%j.out
#SBATCH --error=results/slurm-logs/sweep.%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --time=01:00:00
#SBATCH --signal=B:TERM@60

# Runs main.py once per combination of the arguments, one after the other. Comma-separated values span a grid (here 3 x 4 x 4 = 48 runs):
#   sbatch slurm/iframe/sweep.slurm --exp_name=my-experiment --realtime --cuda_graph --max_time=2,4,10,20 --qp=22,27,32,37 \
#       --res=480p --sequences=Beauty,Bosphorus,Jockey
# --res and --sequences (defaults 480p,720p and all 7 UVG sequences) select the frames uvg/<res>/<sequence>_0001.png; --input_path
# replaces them. A run takes its budget plus about 10 s; for sweeps of more than an hour, pass sbatch a longer --time before the script. Jobs
# named igs wait for each other (singleton), so that they never take both GPUs of the node. Runs in the image of slurm/setup.slurm; results go to
# results/<exp_name>.
set -eo pipefail

res=480p,720p
sequences=Beauty,Bosphorus,HoneyBee,Jockey,ReadySetGo,ShakeNDry,YachtRide
args=()
while [ $# -gt 0 ]; do
    case "$1" in
        --res=*) res=${1#*=}; shift ;;
        --res) res=$2; shift 2 ;;
        --sequences=*) sequences=${1#*=}; shift ;;
        --sequences) sequences=$2; shift 2 ;;
        *) args+=("$1"); shift ;;
    esac
done
if [[ " ${args[*]} " != *" --input_path"* ]]; then
    inputs=()
    for r in ${res//,/ }; do
        for sequence in ${sequences//,/ }; do
            inputs+=("uvg/${r}/${sequence}_0001.png")
        done
    done
    args=(--input_path="$(IFS=,; echo "${inputs[*]}")" "${args[@]}")
fi
set -- "${args[@]}"
source slurm/container.sh

combinations=1
for arg in "$@"; do
    IFS=, read -ra values <<< "${arg}"
    combinations=$((combinations * ${#values[@]}))
done

for ((task = 0; task < combinations; task++)); do
    # The task index picks one value of each argument
    i=${task}
    args=()
    for arg in "$@"; do
        key=""
        if [[ ${arg} == --*=* ]]; then
            key=${arg%%=*}=
            arg=${arg#*=}
        fi
        IFS=, read -ra values <<< "${arg}"
        args+=("${key}${values[i % ${#values[@]}]}")
        i=$((i / ${#values[@]}))
    done
    in_container python main.py "${args[@]}" || echo "Combination ${task} failed: ${args[*]}" >&2
done
