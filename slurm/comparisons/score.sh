# Sourced by the job scripts after slurm/container.sh: score writes the per-frame VMAF (vmaf_v0.6.1) and PSNR of a decoded yuv420p video against
# its source to a JSON file, as experiments/gop/gop.py scores the hybrid's streams. Stops at the end of the shorter one.
score() {  # <decoded.yuv> <source.yuv> <width>x<height> <output.json>
    local raw=(-f rawvideo -pix_fmt yuv420p -s "$3" -r 30)
    in_container ffmpeg-vmaf -y -loglevel error "${raw[@]}" -i "$1" "${raw[@]}" -i "$2" \
        -lavfi "[0:v][1:v]libvmaf=log_path=$4:log_fmt=json:n_threads=${SLURM_CPUS_PER_TASK}:feature=name=psnr:shortest=1" -f null -
}
