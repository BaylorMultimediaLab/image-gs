#!/bin/bash
#SBATCH --job-name=igs
#SBATCH --dependency=singleton
#SBATCH --output=results/slurm-logs/ablation.%j.out
#SBATCH --error=results/slurm-logs/ablation.%j.err
#SBATCH --open-mode=append
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --time=36:00:00
#SBATCH --signal=B:TERM@60

# Ablation study from Image-GS to the default configuration, with its NVENC anchor, as one job: the first frames of the UVG sequences at 4
# resolutions and 4 rate points with a budget of 20 s, one encode at a time, so that the budgets and the timings measure the GPU alone. From the
# repository root:
#   sbatch slurm/ablation/run.slurm  # about 20 h
# Jobs named igs wait for each other (singleton), so that they never take both GPUs of the node. A part of the study: --arms i3-yuv,...
# --res 480p,... --sequences Beauty,... --budget 2 --exp_name <name>. Runs in the image of slurm/setup.slurm, which also holds the original Image-GS (commit 7f74702 with slurm/ablation/imagegs.patch: the input
# image in the log folder). Results go to results/<exp_name>/<arm>/uvg/<res>/<sequence>_0001/<run> (default exp_name ablation), the output of
# each arm's encodes to results/<exp_name>/<arm>.log; experiments/ablation/collect.py scores them. A rerun skips the encodes that completed
# (<arm>/completed.txt), so that a resubmitted or requeued job continues.
#
# Scoring a run (<run>/checkpoints/ckpt_step-*.pt is its final checkpoint):
#   rows 0-1  image: render_res-*.png (16-bit PNG of the quantized Gaussians, rounded to 8 bits); rate: the checkpoint's "bytes" (Image-GS's
#             16 bits per parameter times the number of Gaussians)
#   rows 2-3  image: the decoded bitstream.rans; rate: fixed-length codes of the quantization indices, not stored (the checkpoint's "bytes"
#             is 0 in real-time mode): the model's _get_fixed_length_bits() / 8 with the final checkpoint loaded
#   rows 4-6  image: the decoded bitstream.rans; rate: the checkpoint's "bitstream_bytes"
#
# Arms (the names of experiments/ablation/collect.py), in the order in which they run:
#   nvenc                 anchor: NVENC single I-frames at QPs 12-51, which cover the quality of all arms, in yuv420p with accurate rounding,
#                         without NVENC's picture timing SEI (NAL unit type 39), in nvenc/<res>/<sequence>_0001/qp<QP>.hevc;
#                         experiments/lowres/hevc.py --streams scores them
#   calib-imagegs         timing: the original Image-GS at a fixed number of steps
#   calib-graphs          timing: this repository's real-time encoder (our kernels, the real-time loop, and CUDA graphs) in the Image-GS
#                         configuration (the Image-GS settings of all rows below), without writing a bitstream
#   0-imagegs-16          row 0: the original Image-GS (16 bits) at the steps it makes in the budget (calib-imagegs)
#   1c-graphs-16          row 1 (I1 speed): the same at the steps that the real-time encoder makes in the budget (calib-graphs)
#   2c-qp-geometry-steps  rows 2-6: this repository, the default configuration with the Image-GS settings of all later rows (below): I2
#   i3-yuv                quantization, I3 YUV features, I4 entropy coding, I5 RD training, and I6 initialization (the default
#   i4-entropy-coding     configuration)
#   i5-rd-training
#   6c-chroma-steps
set -eo pipefail

res=480p,720p,1080p,2160p
sequences=Beauty,Bosphorus,HoneyBee,Jockey,ReadySetGo,ShakeNDry,YachtRide
arms=""
budget=20
exp_name=ablation
while [ $# -gt 0 ]; do
    case "$1" in
        --res|--sequences|--arms|--budget|--exp_name) declare "${1#--}=$2"; shift 2 ;;
        --res=*|--sequences=*|--arms=*|--budget=*|--exp_name=*) arg=${1#--}; declare "${arg%%=*}=${arg#*=}"; shift ;;
        *) echo "Unknown argument $1" >&2; exit 1 ;;
    esac
done
out=${PWD}/results/${exp_name}
source slurm/container.sh

qps=(22 27 32 37)
# Per resolution: the numbers of Gaussians that --qp starts from at these QPs (model.py, _init_qp), the rate points without rate control;
# the pruning interval at 20 s (README); Image-GS's position learning rate (5e-4 image widths per step, in pixels); the steps of the
# Image-GS timing runs
declare -A gaussians=([480p]="10199 5209 2660 1359" [720p]="16583 8469 4325 2209" [1080p]="26976 13777 7036 3594"
                      [2160p]="61974 31652 16165 8256")
declare -A interval=([480p]=100 [720p]=50 [1080p]=50 [2160p]=50)
declare -A imagegs_pos_lr=([480p]=0.427 [720p]=0.64 [1080p]=0.96 [2160p]=1.92)
declare -A calib_steps=([480p]=2000 [720p]=1500 [1080p]=800 [2160p]=300)

# Rows 2-6, each with the Image-GS settings that it replaces (POS_LR: imagegs_pos_lr at the resolution). A row runs the default
# configuration with the Image-GS settings of all rows after it, so that row 6 is the default configuration and the settings of all rows
# together are the Image-GS configuration (timing arm calib-graphs).
rows=(
    2c-qp-geometry-steps  "--qp=0 --qp_step_split=0"  # With --num_gaussians: a fixed number of Gaussians and fixed steps
    i3-yuv                "--color_space=rgb --uv_weight=1 --uv_step_ratio=1"
    i4-entropy-coding     "--feat_step_adapt=none --rot_step_adapt=none --pos_step_adapt=none --color_transform=none --no-feat_prediction \
                           --no-scale_prediction"
    i5-rd-training        "--qp_lambda_scale=0 --prune_add_ratio=0 --rate_weight=0 --decay_after_steps=0 --pos_lr_px=POS_LR"
    6c-chroma-steps       "--init_scale_knn=0 --init_scale=5 --init_aspect=1 --init_fine_ratio=0 --init_mode=gradient --init_random_ratio=0.3"
)
all_arms=(nvenc calib-imagegs calib-graphs 0-imagegs-16 1c-graphs-16 2c-qp-geometry-steps i3-yuv i4-entropy-coding i5-rd-training 6c-chroma-steps)

row_flags() {  # <row, or "" for all> <resolution>: sets flags to the Image-GS settings of the rows after it
    local found=0 i settings
    if [ -z "$1" ]; then
        found=1
    fi
    flags=()
    for ((i = 0; i < ${#rows[@]}; i += 2)); do
        if [ "${found}" = 1 ]; then
            read -ra settings <<< "${rows[i + 1]}"
            flags+=("${settings[@]//POS_LR/${imagegs_pos_lr[$2]}}")
        fi
        if [ "${rows[i]}" = "$1" ]; then
            found=1
        fi
    done
}

speed() {  # <timing arm> <input> <Gaussians>: the steps per second of optimization of its completed run of the input
    local log
    for log in "${out}/$1/$2/num-$3_"*/log_train.txt; do
        if grep -q "Optimization completed" "${log}" 2>/dev/null; then
            grep -hoE "Wall-clock time: [0-9.]+ s optimization \([0-9]+ steps\)|Step: [0-9]+ \| Total: [0-9.]+ s" "${log}" | tail -1 \
                | awk '{gsub(/\(/, ""); print ($1 == "Step:") ? $2 / $5 : $6 / $3}'
            return
        fi
    done
}

selected=()
for arm in "${all_arms[@]}"; do
    if [ -z "${arms}" ] || [[ ",${arms}," == *",${arm},"* ]]; then
        selected+=("${arm}")
    fi
done
read -ra resolutions <<< "${res//,/ }"
read -ra inputs <<< "${sequences//,/ }"
for r in "${resolutions[@]}"; do
    for sequence in "${inputs[@]}"; do
        if [ ! -f "media/uvg/${r}/${sequence}_0001.png" ]; then
            echo "Missing input media/uvg/${r}/${sequence}_0001.png" >&2
            exit 1
        fi
    done
done

nvenc_anchor() {
    local r sequence key streams
    for r in "${resolutions[@]}"; do
        for sequence in "${inputs[@]}"; do
            key=uvg/${r}/${sequence}_0001
            if grep -qxF "${key}" "${out}/nvenc/completed.txt" 2>/dev/null; then
                continue
            fi
            streams=${out}/nvenc/${r}/${sequence}_0001
            mkdir -p "${streams}"
            echo "$(date +%H:%M:%S) nvenc ${key}"
            # ffmpeg sets the I-frame QP to QP * i_qfactor + i_qoffset
            if in_container bash -c 'for ((qp = 12; qp <= 51; qp++)); do
                    ffmpeg -y -loglevel error -i "$1" -sws_flags accurate_rnd+full_chroma_int -pix_fmt yuv420p -c:v hevc_nvenc -preset p4 \
                        -tune hq -rc constqp -qp "${qp}" -i_qfactor 1 -i_qoffset 0 -bsf:v filter_units=remove_types=39 -f hevc \
                        "$2/qp${qp}.hevc" || exit
                done' nvenc "media/${key}.png" "${streams}" >> "${out}/nvenc.log" 2>&1; then
                echo "${key}" >> "${out}/nvenc/completed.txt"
            else
                echo "Failed: nvenc ${key} (${out}/nvenc.log)" | tee -a "${out}/nvenc.log" >&2
            fi
        done
    done
}

total=$((${#selected[@]} * ${#resolutions[@]} * ${#inputs[@]} * ${#qps[@]}))
count=0
mkdir -p "${out}"
for arm in "${selected[@]}"; do
    mkdir -p "${out}/${arm}"
    if [ "${arm}" = nvenc ]; then
        total=$((total - ${#resolutions[@]} * ${#inputs[@]} * ${#qps[@]}))
        nvenc_anchor
        continue
    fi
    for r in "${resolutions[@]}"; do
        read -ra starts <<< "${gaussians[${r}]}"
        for sequence in "${inputs[@]}"; do
            input=uvg/${r}/${sequence}_0001
            for i in "${!qps[@]}"; do
                count=$((count + 1))
                key="${input} QP ${qps[i]} N ${starts[i]}"
                if grep -qxF "${key}" "${out}/${arm}/completed.txt" 2>/dev/null; then
                    continue
                fi
                run=(--input_path="${input}.png" --log_root="${out}" --exp_name="${arm}" --num_gaussians="${starts[i]}")
                if [[ ${arm} == calib-imagegs || ${arm} == 0-imagegs-16 || ${arm} == 1c-graphs-16 ]]; then
                    case ${arm} in
                        calib-imagegs) steps=${calib_steps[${r}]} ;;
                        0-imagegs-16) steps=$(speed calib-imagegs "${input}" "${starts[i]}" || true) ;;
                        1c-graphs-16) steps=$(speed calib-graphs "${input}" "${starts[i]}" || true) ;;
                    esac
                    if [ -z "${steps}" ]; then
                        echo "Failed: no completed timing run for ${arm} ${key}" | tee -a "${out}/${arm}.log" >&2
                        continue
                    fi
                    if [ "${arm}" != calib-imagegs ]; then
                        steps=$(awk -v speed="${steps}" -v seconds="${budget}" 'BEGIN {print int(speed * seconds + 0.5)}')
                    fi
                    run+=(--quantize --post_min_steps=0 --save_image_format=png --pos_bits=16 --scale_bits=16 --rot_bits=16 --feat_bits=16
                          --max_steps="${steps}")
                    for schedule in add_steps=500 check_decay_steps=1000 eval_steps=100; do  # Image-GS's schedule of 10000 steps, scaled
                        scaled=$((${schedule#*=} * steps / 10000))
                        run+=(--"${schedule%=*}"=$((scaled > 0 ? scaled : 1)))
                    done
                    command=(in_container env -C /opt/imagegs/code /opt/imagegs/venv/bin/python main.py --data_root="${PWD}/media" "${run[@]}")
                else
                    if [ "${arm}" = calib-graphs ]; then
                        row_flags "" "${r}"
                        flags+=(--bitstream_codec=none)
                    else
                        row_flags "${arm}" "${r}"
                    fi
                    command=(in_container python main.py "${run[@]}" --realtime --cuda_graph --prune_max_interval="${interval[${r}]}" --qp="${qps[i]}"
                             "${flags[@]}" --max_time="${budget}")
                fi
                printf "%s [%d/%d] %-21s %s\n" "$(date +%H:%M:%S)" "${count}" "${total}" "${arm}" "${key}"
                echo "${command[*]}" >> "${out}/${arm}.log"
                if "${command[@]}" >> "${out}/${arm}.log" 2>&1; then
                    echo "${key}" >> "${out}/${arm}/completed.txt"
                else
                    echo "Failed: ${arm} ${key} (${out}/${arm}.log)" | tee -a "${out}/${arm}.log" >&2
                fi
                if [[ ${arm} == *imagegs* || ${arm} == 1c-graphs-16 ]]; then
                    # Only the final render, checkpoint, and logs are scored: the target, gradient map, and training renders (16-bit PNGs)
                    # would take 70% of the disk space
                    rm -f "${out:?}/${arm}/${input}"/*/{gt,gmap}_res-*.png "${out:?}/${arm}/${input}"/*/train/*.png
                fi
            done
        done
    done
done
echo "Done: results in ${out}"
