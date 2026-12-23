# Sourced by the job scripts from the repository root: in_container runs a command in an image of slurm/setup.slurm (image, by default image-gs) on
# the job's GPUs and CPUs, with the repository mounted at its own path. The container stays in the job's cgroup (without root, Podman's cgroupfs
# manager creates none; --cgroups=disabled does not work with runc) and is removed when the job ends.
# The jobs do not depend on a login session: Podman keeps its runtime files in a folder of the job instead of /run/user/<uid>, which disappears at
# logout, and finds no session bus, over which it would move the containers into the login session. --transient-store puts the container database in
# that folder too, because the one next to the images records /run/user/<uid>. The containers use the host's network, because AppArmor allows
# Podman's network helper (pasta) only /run/user/<uid>.
image=${image:-image-gs}
container=image-gs-${SLURM_JOB_ID}
# The CPUs that Slurm assigned to the job: it does not bind the job to them, and it numbers them by socket, core and thread, unlike Linux
cpu_ids=$(scontrol show job --details "${SLURM_JOB_ID}" | grep -oP ' CPU_IDs=\K\S+')
cpus=$(lscpu --parse=SOCKET,CORE,CPU | grep -v '^#' | sort -t, -n -k1,1 -k2,2 -k3,3 | awk -F, -v ids="${cpu_ids}" '
    {cpu[NR - 1] = $3}
    END {
        n = split(ids, ranges, ",")
        for (i = 1; i <= n; i++) {
            last = split(ranges[i], range, "-")
            for (id = range[1] + 0; id <= range[last] + 0; id++) list = list "," cpu[id]
        }
        print substr(list, 2)
    }')
XDG_RUNTIME_DIR=$(mktemp -d "/tmp/${container}.XXXXXX")
export XDG_RUNTIME_DIR DBUS_SESSION_BUS_ADDRESS=unix:path=${XDG_RUNTIME_DIR}/bus
trap 'podman rm --force --ignore "${container}" > /dev/null; rm -rf "${XDG_RUNTIME_DIR}"' EXIT
trap 'exit 143' TERM
gpus=()  # One --device per GPU of the job
for gpu in ${CUDA_VISIBLE_DEVICES//,/ }; do
    gpus+=(--device "nvidia.com/gpu=${gpu}")
done
echo "Job ${SLURM_JOB_ID}: GPU ${CUDA_VISIBLE_DEVICES}, CPUs ${cpus}"

podman() {
    command podman --cgroup-manager=cgroupfs --transient-store "$@"
}

in_container() {
    podman run --rm --replace --name "${container}" --network host "${gpus[@]}" \
        --volume "${PWD}:${PWD}" --workdir "${PWD}" "${image}" taskset --cpu-list "${cpus}" "$@" &
    wait $!
}
