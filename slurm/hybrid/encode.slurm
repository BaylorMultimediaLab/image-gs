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

# Configurations:
#   live-2s, live-4s, live-8s  GoPs of 2, 4 and 8 s (60, 120 and 240 frames); each I-frame is finished within its GoP's duration, everything
#                              included (--live). For live-8s, the sequences, which are shorter than the GoP, run back and forth for 16 s.
#   live-1s-2gpu, live-2s-2gpu, live-4s-2gpu
#                              GoPs of 1, 2 and 4 s whose I-frames two GPUs make in turn (--gpus 2): each is finished within two GoPs'
#                              durations, as long as those of live-2s, live-4s and live-8s. They need a job with two GPUs (sbatch --gpus=2).
#   vod-20s                    1 s GoPs (30 frames) with 20 s of training per I-frame
# --x265_threads N replaces the table of x265 thread counts below; the default exp_name then ends in -threads<N>.
# Inputs: media/uvg/gop/<res>/<sequence>_<N>f_step4.yuv (N = 150, ShakeNDry 75)
set -eo pipefail

encoder=x265
preset=
configs=live-2s,live-4s,live-8s,vod-20s
res=480p,720p,1080p,2160p
sequences=Beauty,Bosphorus,HoneyBee,Jockey,ReadySetGo,ShakeNDry,YachtRide
qps=22,27,32,37
x265_threads=
exp_name=
while [ $# -gt 0 ]; do
    case "$1" in
        --encoder|--preset|--configs|--res|--sequences|--qps|--x265_threads|--exp_name) declare "${1#--}=$2"; shift 2 ;;
        --encoder=*|--preset=*|--configs=*|--res=*|--sequences=*|--qps=*|--x265_threads=*|--exp_name=*)
            arg=${1#--}; declare "${arg%%=*}=${arg#*=}"; shift ;;
        *) echo "Unknown argument $1" >&2; exit 1 ;;
    esac
done
declare -A default_preset=([x265]=medium [nvenc]=p4)
preset=${preset:-${default_preset[${encoder}]}}
if [ "${preset}" = "${default_preset[${encoder}]}" ]; then
    exp_name=${exp_name:-hybrid-${encoder}${x265_threads:+-threads${x265_threads}}}
else
    exp_name=${exp_name:-hybrid-${encoder}-${preset}${x265_threads:+-threads${x265_threads}}}
fi
declare -A gop=([live-2s]=60 [live-4s]=120 [live-8s]=240 [live-1s-2gpu]=30 [live-2s-2gpu]=60 [live-4s-2gpu]=120 [vod-20s]=30)
declare -A timing=([live-2s]="--live" [live-4s]="--live" [live-8s]="--live --frames 480 --back_and_forth" [live-1s-2gpu]="--live --gpus 2"
    [live-2s-2gpu]="--live --gpus 2" [live-4s-2gpu]="--live --gpus 2" [vod-20s]="--max_time 20")
declare -A config_gpus=([live-1s-2gpu]=2 [live-2s-2gpu]=2 [live-4s-2gpu]=2)  # 1 for the others
declare -A interval=([480p]=100 [720p]=50 [1080p]=50 [2160p]=50)  # Pruning interval (README table)
# Tuned on the node, whose CPUs clock down with more threads
declare -A x265_threads_table=([medium-480p]=4 [medium-720p]=4 [medium-1080p]=8 [medium-2160p]=16
    [ultrafast-480p]=4 [ultrafast-720p]=16 [ultrafast-1080p]=16 [ultrafast-2160p]=16)
declare -A sizes=([480p]=854x480 [720p]=1280x720 [1080p]=1920x1080 [2160p]=3840x2160)
declare -A clip_frames=([ShakeNDry]=75)  # 150 for the others
job_gpus=$(tr ',' '\n' <<< "${CUDA_VISIBLE_DEVICES}" | grep -c . || true)
for config in ${configs//,/ }; do
    if [ "${config_gpus[${config}]:-1}" -gt "${job_gpus}" ]; then
        echo "${config} needs ${config_gpus[${config}]} GPUs (sbatch --gpus=${config_gpus[${config}]}), the job has ${job_gpus}" >&2
        exit 1
    fi
done
source slurm/container.sh

for config in ${configs//,/ }; do
    for r in ${res//,/ }; do
        flags=(--gop "${gop[${config}]}" ${timing[${config}]} --realtime --cuda_graph --prune_max_interval "${interval[${r}]}"
            "--${encoder}_preset" "${preset}")
        if [ "${encoder}" = x265 ]; then
            flags+=(--x265_threads "${x265_threads:-${x265_threads_table[${preset}-${r}]:?No thread count for x265 ${preset} at ${r}}}")
        fi
        if [ "${r}" = 2160p ] && [[ "${config}" =~ ^(live-2s|live-1s-2gpu)$ ]]; then
            flags+=(--prune_max_ratio 0.25 --prune_add_ratio 0.25)  # README table, for 2 s per I-frame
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
