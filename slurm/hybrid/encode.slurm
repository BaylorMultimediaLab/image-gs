#!/bin/bash
#SBATCH --job-name=igs
#SBATCH --dependency=singleton
#SBATCH --output=results/slurm-logs/hybrid.%j.out
#SBATCH --error=results/slurm-logs/hybrid.%j.err
#SBATCH --open-mode=append
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --time=24:00:00
#SBATCH --signal=B:TERM@60

# End-to-end encodes with the hybrid 2DGS + HEVC coder (hybrid/encode.py) on the DFL cluster: the UVG sequences at every 4th frame, played at
# 30 fps, low-delay, with real-time Image-GS I-frames, in the image of slurm/setup.slurm. One job per HEVC encoder, from the repository root:
#   sbatch slurm/hybrid/encode.slurm --encoder x265   # about 9-14 h
#   sbatch slurm/hybrid/encode.slurm --encoder nvenc  # about 6-9 h
# It takes a whole GPU, because Image-GS trains for a fixed time, and runs the encodes one after the other. Jobs named igs wait for each other
# (singleton), so that they never take both GPUs of the node. Configurations:
#   live-2s, live-4s  GoPs as long as the Image-GS budget (2 s = 60 frames, 4 s = 120 frames), so that one GPU trains each GoP's I-frame
#                     while the GoP before it plays
#   vod-20s           1 s GoPs (30 frames) with 20 s per I-frame
# A part of the grid: --configs live-2s,... --res 480p,... --sequences Beauty,... --qps 22,... --exp_name <name> (default hybrid-<encoder>).
# Inputs: media/uvg/gop/<res>/<sequence>_<N>f_step4.yuv (N = 150, ShakeNDry 75) as experiments/gop/gop.py writes them. Outputs per sequence and
# QP in results/<exp_name>/<configuration>/<res>/<sequence>/: qp<QP>.hevc (the hybrid stream), qp<QP>.<encoder>.hevc (the HEVC encoder's
# stream, with its own I-frames of the renders), qp<QP>.hevc-only.hevc (the HEVC encoder alone), qp<QP>.json (sizes, timings, machine),
# qp<QP>-runs/ (the Image-GS runs of the I-frames, without checkpoints). Encodes with a JSON are skipped, so that a resubmitted or requeued
# job continues.
set -eo pipefail

encoder=x265
configs=live-2s,live-4s,vod-20s
res=480p,720p,1080p,2160p
sequences=Beauty,Bosphorus,HoneyBee,Jockey,ReadySetGo,ShakeNDry,YachtRide
qps=22,27,32,37
exp_name=
while [ $# -gt 0 ]; do
    case "$1" in
        --encoder|--configs|--res|--sequences|--qps|--exp_name) declare "${1#--}=$2"; shift 2 ;;
        --encoder=*|--configs=*|--res=*|--sequences=*|--qps=*|--exp_name=*) arg=${1#--}; declare "${arg%%=*}=${arg#*=}"; shift ;;
        *) echo "Unknown argument $1" >&2; exit 1 ;;
    esac
done
exp_name=${exp_name:-hybrid-${encoder}}
declare -A gop=([live-2s]=60 [live-4s]=120 [vod-20s]=30)
declare -A budget=([live-2s]=2 [live-4s]=4 [vod-20s]=20)
declare -A interval=([480p]=100 [720p]=50 [1080p]=50 [2160p]=50)  # Pruning interval (README table)
declare -A sizes=([480p]=854x480 [720p]=1280x720 [1080p]=1920x1080 [2160p]=3840x2160)
declare -A clip_frames=([ShakeNDry]=75)  # 150 for the others
source slurm/container.sh

for config in ${configs//,/ }; do
    for r in ${res//,/ }; do
        flags=(--gop "${gop[${config}]}" --realtime --cuda_graph --max_time "${budget[${config}]}" --prune_max_interval "${interval[${r}]}")
        if [ "${r}" = 2160p ] && [ "${budget[${config}]}" = 2 ]; then
            flags+=(--prune_max_ratio 0.25 --prune_add_ratio 0.25)  # README table
        fi
        for sequence in ${sequences//,/ }; do
            input=media/uvg/gop/${r}/${sequence}_${clip_frames[${sequence}]:-150}f_step4.yuv
            if [ ! -f "${input}" ]; then
                echo "Missing input ${input}" >&2
                continue
            fi
            out=results/${exp_name}/${config}/${r}/${sequence}
            mkdir -p "${out}"
            for qp in ${qps//,/ }; do
                base=${out}/qp${qp}
                if [ -f "${base}.json" ]; then
                    continue
                fi
                rm -rf "${base}-runs"
                echo "$(date +%H:%M:%S) ${exp_name} ${config} ${r} ${sequence} QP ${qp}"
                in_container python hybrid/encode.py "${input}" "${base}.hevc" --size "${sizes[${r}]}" --encoder "${encoder}" --qp "${qp}" \
                    --runs "${base}-runs" --hevc_out "${base}.${encoder}.hevc" --hevc_only "${base}.hevc-only.hevc" --record "${base}.json" \
                    "${flags[@]}" || echo "Failed: ${exp_name} ${config} ${r} ${sequence} QP ${qp}" >&2
                rm -f "${base}-runs"/*/checkpoints/*.pt
            done
        done
    done
done
echo "Done: results in results/${exp_name}"
