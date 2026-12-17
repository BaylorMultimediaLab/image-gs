#!/bin/bash
#SBATCH --job-name=igs
#SBATCH --dependency=singleton
#SBATCH --output=results/slurm-logs/gsvc.%j.out
#SBATCH --error=results/slurm-logs/gsvc.%j.err
#SBATCH --open-mode=append
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --time=12:00:00
#SBATCH --signal=B:TERM@60

# Trial of GSVC on a UVG sequence of the hybrid coder's experiments, in the image that slurm/setup.slurm builds from
# slurm/comparisons/Containerfile: its three stages (overfitting, encoder, decoder) with the arguments of its README and its example job, for every
# number of Gaussians. The authors use 50 frames, 50000 iterations, 10000-50000 Gaussians, and an I-frame every 5 frames (Jockey and YachtRide 3).
# It takes a whole GPU, because the training times are measured. Jobs named igs wait for each other (singleton), so that they never take both
# GPUs of the node. From the repository root:
#   sbatch slurm/comparisons/gsvc.slurm [--res 1080p] [--sequence Beauty] [--num_points 10000,...] [--frames 50] [--iterations 50000] [--exp_name gsvc]
# Inputs: media/uvg/gop/<res>/<sequence>_<N>f_step4.yuv. Results in results/<exp_name>/<res>/<sequence>/n<Gaussians>/: overfitting.log, encoder.log,
# and decoder.log (per frame: PSNR, bits per pixel, training time), frames/ (the decoder's frames), scores.json (VMAF and PSNR per frame), GSVC's
# checkpoints. experiments/comparisons/collect.py prints them. A rerun skips the completed stages.
set -eo pipefail

res=1080p
sequence=Beauty
num_points=10000
frames=50
iterations=50000
exp_name=gsvc
while [ $# -gt 0 ]; do
    case "$1" in
        --res|--sequence|--num_points|--frames|--iterations|--exp_name) declare "${1#--}=$2"; shift 2 ;;
        --res=*|--sequence=*|--num_points=*|--frames=*|--iterations=*|--exp_name=*) arg=${1#--}; declare "${arg%%=*}=${arg#*=}"; shift ;;
        *) echo "Unknown argument $1" >&2; exit 1 ;;
    esac
done
declare -A sizes=([480p]=854x480 [720p]=1280x720 [1080p]=1920x1080 [2160p]=3840x2160)
declare -A clip_frames=([ShakeNDry]=75)  # 150 for the others
declare -A i_intervals=([Jockey]=3 [YachtRide]=3)  # 5 for the others
size=${sizes[${res}]}
clip=${PWD}/media/uvg/gop/${res}/${sequence}_${clip_frames[${sequence}]:-150}f_step4.yuv
image=comparisons
source slurm/container.sh
source slurm/comparisons/score.sh

stage() {  # <name> <its output> <script> <arguments>: runs a stage in the output folder unless its output exists
    if [ ! -e "${out}/$2" ]; then
        echo "$(date +%H:%M:%S) ${res} ${sequence} ${n} Gaussians: $1"
        in_container env --chdir="${out}" GSPLAT_ISECT_WARMUP=20 GSPLAT_ISECT_SAFETY=6 /opt/gsvc/.venv/bin/python "/opt/gsvc/$3" --dataset "${clip}" \
            --data_name "${sequence}" --width "${size%x*}" --height "${size#*x}" --image_length "${frames}" --fps 30 "${@:4}" > "${out}/$1.log" 2>&1 \
            || { echo "Failed: $1 (${out}/$1.log)" >&2; exit 1; }
    fi
}

for n in ${num_points//,/ }; do
    out=${PWD}/results/${exp_name}/${res}/${sequence}/n${n}
    mkdir -p "${out}"
    run=${sequence}/GaussianVideo_${iterations}_${n}
    overfitted=checkpoints/overfitting_m/${run}/gmodels_state_dict.pth
    encoded=checkpoints_quant/encoder_m/${run}/encoded_gmodels_state_dict.pth
    stage overfitting "${overfitted}" train_GSVC_overfitting.py --savdir overfitting --savdir_m overfitting_m --num_points "${n}" \
        --iterations "${iterations}" --seed 1 --loss_type L2 --look_ahead 1 --is_rm --is_ad
    stage encoder "${encoded}" train_GSVC_encoder.py --model_path "${overfitted}" --savdir encoder --savdir_m encoder_m --num_points "${n}" \
        --iterations "${iterations}" --seed 1 --I_interval "${i_intervals[${sequence}]:-5}" --is_rm
    stage decoder frames test_GSVC_decoder.py --model_path "${encoded}" --savdir decoder --save_imgs
    if [ ! -e "${out}/scores.json" ]; then
        # The decoder writes its frames to one folder per number of Gaussians
        mkdir -p "${out}/frames"
        for image_path in "${out}/checkpoints_quant/decoder/${sequence}"/*/img/*_fitting_quantized.png; do
            frame=${image_path##*/}
            mv "${image_path}" "${out}/frames/$(printf %04d "${frame%%_*}").png"
        done
        in_container ffmpeg -y -loglevel error -framerate 30 -i "${out}/frames/%04d.png" -sws_flags accurate_rnd+full_chroma_int -pix_fmt yuv420p \
            "${out}/decoded.yuv"
        score "${out}/decoded.yuv" "${clip}" "${size}" "${out}/scores.json"
        rm "${out}/decoded.yuv"
    fi
done
echo "Done: results in results/${exp_name}"
