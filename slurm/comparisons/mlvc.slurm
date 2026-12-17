#!/bin/bash
#SBATCH --job-name=igs
#SBATCH --dependency=singleton
#SBATCH --output=results/slurm-logs/mlvc.%j.out
#SBATCH --error=results/slurm-logs/mlvc.%j.err
#SBATCH --open-mode=append
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --time=08:00:00
#SBATCH --signal=B:TERM@60

# Encodes the UVG sequences of the hybrid coder's experiments with MLVC, in the image that slurm/setup.slurm builds from
# slurm/comparisons/Containerfile. Runs MLVC's own test program with its own test configuration, in which only the test set, the quality indices,
# and the intra period (the hybrid's GoP lengths: 30 frames for vod-20s, 60 for live-2s, 120 for live-4s) change. As in that configuration,
# the frames are the encoder's reconstructions, which its decoder reproduces exactly; the program's decoder option fails beyond 64 frames per GoP.
# One quality index at a time, because the times per frame are measured too; therefore a whole GPU. Jobs named igs wait for each other
# (singleton), so that they never take both GPUs of the node. From the repository root:
#   sbatch slurm/comparisons/mlvc.slurm [--res 480p,...] [--sequences Beauty,...] [--gops 30,60,120] [--q_indices 21,32,42,52,63] [--exp_name mlvc]
# Inputs: media/uvg/gop/<res>/<sequence>_<N>f_step4.yuv. Results in results/<exp_name>/gop<GoP>/<res>/<sequence>/: metrics_UVG.json (bits per
# frame from the bitstreams, times), q<q>.json (VMAF and PSNR per frame), mlvc.log. experiments/comparisons/collect.py compares them with the
# hybrid. A rerun skips the completed sequences.
set -eo pipefail

res=480p,720p,1080p,2160p
sequences=Beauty,Bosphorus,HoneyBee,Jockey,ReadySetGo,ShakeNDry,YachtRide
gops=30,60,120
q_indices=21,32,42,52,63
exp_name=mlvc
while [ $# -gt 0 ]; do
    case "$1" in
        --res|--sequences|--gops|--q_indices|--exp_name) declare "${1#--}=$2"; shift 2 ;;
        --res=*|--sequences=*|--gops=*|--q_indices=*|--exp_name=*) arg=${1#--}; declare "${arg%%=*}=${arg#*=}"; shift ;;
        *) echo "Unknown argument $1" >&2; exit 1 ;;
    esac
done
declare -A sizes=([480p]=854x480 [720p]=1280x720 [1080p]=1920x1080 [2160p]=3840x2160)
declare -A clip_frames=([ShakeNDry]=75)  # 150 for the others
image=comparisons
source slurm/container.sh
source slurm/comparisons/score.sh

failed=0
encode() {  # <GoP> <resolution> <sequence>
    local frames=${clip_frames[$3]:-150} out=${PWD}/results/${exp_name}/gop$1/$2/$3 q
    local clip=$3_${frames}f_step4
    rm -rf "${out}"
    mkdir -p "${out}"
    cat > "${out}/testset.json" <<EOF
{"root_path": "${PWD}/media/uvg/gop", "test_classes": {"$2": {"base_path": "$2", "src_type": "yuv420", "sequences":
    {"${clip}.yuv": {"width": ${sizes[$2]%x*}, "height": ${sizes[$2]#*x}, "frames": ${frames}, "frame_rate": 30}}}}}
EOF
    cat > "${out}/overrides.yaml" <<EOF
log_dir: /tmp
benchmark_test:
  UVG:
    config: ${out}/testset.json
    p_frame_q_index_list: [${q_indices}]
    intra_period: $1
    max_batch_size: 1
    encode_bit_stream: true
    decoder_folder: decoded
    decoder_format: yuv420
    verbose: 2
    # As in MLVC's configuration
    frame_type: all
    use_i_frame_model: false
    reset_period: 0
    ltr_period: 64
    ltr_start_idx: 8
    ltr_qp_shift: 8
    verbose_json: true
EOF
    in_container /opt/mlvc/.venv/bin/python /opt/mlvc/video/train_video.py --validate --config /opt/mlvc/video/configs/test_video-mlvc.yaml \
        --overrides_file "${out}/overrides.yaml" --data_mount "${PWD}" --checkpoints_mount /opt/mlvc-checkpoints --save_dir "${out}" \
        > "${out}/mlvc.log" 2>&1 || return 1
    for q in ${q_indices//,/ }; do
        score "${out}/decoded/$2/${clip}_qp${q}.yuv" "media/uvg/gop/$2/${clip}.yuv" "${sizes[$2]}" "${out}/q${q}.json" || return 1
    done
    rm -r "${out}/decoded"
    date > "${out}/completed.txt"
}

for r in ${res//,/ }; do
    for gop in ${gops//,/ }; do
        for sequence in ${sequences//,/ }; do
            name="GoP ${gop} ${r} ${sequence}"
            if [ -f "results/${exp_name}/gop${gop}/${r}/${sequence}/completed.txt" ]; then
                continue
            fi
            echo "$(date +%H:%M:%S) ${name}"
            encode "${gop}" "${r}" "${sequence}" || { echo "Failed: ${name}" >&2; failed=1; }
        done
    done
done
[ "${failed}" = 0 ] && echo "Done: results in results/${exp_name}"
exit "${failed}"
