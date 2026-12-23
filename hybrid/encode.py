"""
Hybrid 2DGS + HEVC encoder: codes a video into one HEVC stream whose I-frames are Image-GS bitstreams and whose other frames are those of an
HEVC encoder, x265 or NVENC (stream format and encoder settings: hybrid/codec.py). hybrid/decode.py turns the stream into one that any HEVC
decoder plays.
For each GoP, Image-GS trains on its first frame (converted to RGB as the study images are) with the Image-GS options given, and the render
of the bitstream replaces that frame in the HEVC encoder's input; the HEVC encoder codes all frames, and each GoP's IDR slices are replaced by
its bitstream. --qp is both the Image-GS QP and the HEVC encoder's.
Both run at the same time: while Image-GS trains on a GoP's first frame, the HEVC encoder codes the GoP before it, on all CPUs but one core per
training, which it leaves to the trainings. With --gpus N, N processes train in turn on N GPUs, GoP g on GPU g mod N; without it, the training
runs in this process. An encode thus keeps up with the video if the HEVC encoder takes at most a GoP's duration per GoP and each I-frame at most
N GoPs' durations (one without --gpus). With --live, the I-frames do by design: each gets N GoPs' durations (one without --gpus) from the
capture of its frame for everything, and the training ends when only the time for the rest (the bitstream, its render and its way to the HEVC
encoder, by the I-frames before it and the warm-up) is left. Live, the frames also reach the HEVC encoder as a camera gives them, from the begin
of the first GoP (after the warm-up) on, and the record has the latency of each frame: from its capture until its last byte leaves the HEVC
encoder. That of the HEVC-only encode (--hevc_only) comes from a second encode with the frames as the camera gives them.
Usage (repository root):
    .venv/bin/python hybrid/encode.py <input> <output.hevc> [--size WxH] [--fps 30] [--gop 30] [--frames N] [--encoder x265|nvenc]
        [--x265_threads N] [--x265_preset P] [--nvenc_preset P] [--back_and_forth] [--structure lowdelay|randomaccess] [--intra lossless|qp] [--live]
        [--gpus N] [--bitstreams a.rans,b.rans] [--runs DIR] [--hevc_out encoder.hevc] [--hevc_only hevc.hevc] [--record encode.json]
        [Image-GS options, e.g. --qp 32 --realtime --cuda_graph --max_time 4]
    .venv/bin/python hybrid/encode.py media/uvg/gop/480p/Beauty_60f_step4.yuv beauty.hevc --size 854x480 --qp 32 --max_time 2
The input is a raw yuv420p file (.yuv, with --size) or any video that ffmpeg reads. The studies take every 4th frame of the 120 fps UVG
footage at 30 fps, as the sources that experiments/gop/gop.py writes (media/uvg/gop/<res>/<seq>_<N>f_step4.yuv). Instead of training,
--bitstreams takes one existing bitstream per GoP (e.g., from main.py runs on the first frame of each GoP).
x265 needs the patched build of hybrid/build_x265.sh. NVENC needs a GPU that has it (not A100 or H100); before training, the encoder checks
that the decoder can rebuild its I-frames (check_nvenc).
"""
import argparse
import copy
import json
import multiprocessing
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from bisect import bisect_left
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from codec import (DEFAULT_CFG, ENCODERS, GS_NAL, IDR_SLICES, INTRA, NVENC_CTU, NVENC_PRESETS, PPS, REPO, SPS, STRUCTURES, X265_PRESETS,  # noqa: E402
                   Renderer, frame_bytes, gs_unit, lossless_iframe, nal_units, nvenc_command, rgb_to_yuv, sps_tools, starts_picture,
                   x265_command, x265_version, yuv_to_rgb)
from model import GaussianSplatting2D  # noqa: E402
from utils.misc_utils import load_cfg  # noqa: E402


def video_size(path, size):
    """
    (width, height) of the video: --size for a raw .yuv file, else from ffprobe.
    """
    if path.endswith(".yuv"):
        if not size:
            raise ValueError("A raw .yuv input requires --size WIDTHxHEIGHT")
        width, height = size.split("x")
        return int(width), int(height)
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", path],
                           check=True, capture_output=True, text=True).stdout
    width, height = probe.strip().split(",")
    return int(width), int(height)


def read_frames(path, width, height, max_frames, step=1, back_and_forth=False):
    """
    Every step-th yuv420p frame (bytes) of the video, from the first one, among its first max_frames frames (0: all). A raw .yuv video can run
    back and forth (without showing its first and last frames twice in a row) until it has max_frames frames.
    """
    size = frame_bytes(width, height)
    if path.endswith(".yuv"):
        count = os.path.getsize(path) // size
        with open(path, "rb") as file:
            for index in range(0, max_frames if back_and_forth else min(max_frames or count, count), step):
                position = index % max(1, 2 * (count - 1))
                file.seek(min(position, 2 * (count - 1) - position) * size if back_and_forth else index * size)
                yield file.read(size)
        return
    limit = ["-frames:v", str(max_frames)] if max_frames else []
    with subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", path, *limit, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                          stdout=subprocess.PIPE) as reader:
        try:
            for index, frame in enumerate(iter(lambda: reader.stdout.read(size), b"")):
                if index % step == 0 and len(frame) == size:
                    yield frame
        finally:
            reader.kill()


def train(args, image, name, run_dir, end=0.0):
    """
    Image-GS bitstream of the RGB image, trained with the given options into run_dir, the number of optimization steps, and the begin and the end
    (perf_counter) of the training budget: args.max_time, or the time left until end if that is given.
    """
    args = copy.copy(args)
    args.input_path, args.log_dir = name, run_dir
    model = GaussianSplatting2D(args, image)
    begin = perf_counter()
    if end:
        model.max_time = end - begin
        if model.max_time <= 0.0:
            raise RuntimeError("The GoP is too short for live encoding: the rest of the I-frame's work leaves no time for the training")
    model.optimize()
    steps, end = model.step, begin + model.max_time
    del model
    torch.cuda.empty_cache()
    with open(os.path.join(run_dir, f"bitstream.{args.bitstream_codec}"), "rb") as file:
        return file.read(), steps, begin, end


class Trainer:
    """
    Makes the I-frames in this process, each when its result is asked for: trains Image-GS with the encoder's options on the RGB image of a GoP's
    first frame (or reads the GoP's bitstream of --bitstreams) and renders the bitstream.
    """

    def __init__(self, options, width, height, workdir, runs, first):
        self.options, self.width, self.height, self.workdir, self.runs, self.first = options, width, height, workdir, runs, first
        self.bitstream_paths = options.bitstreams.split(",") if options.bitstreams else None
        self.renderer = Renderer(options.device)
        self.jobs = deque()

    def warm_up(self):
        """
        With --realtime and --warmup, a discarded training of --warmup seconds on the video's first frame and two renders, so that first-use costs
        (kernel loading, the first graph capture and rounds, the renderer's model) stay out of the I-frames' budgets. Returns the seconds that the
        work after the training took and the render (0 and None without a warm-up).
        """
        if not (self.options.realtime and self.options.warmup > 0.0) or self.bitstream_paths:
            return 0.0, None
        args = copy.copy(self.options)
        args.max_time, args.max_steps = self.options.warmup, 0
        bitstream, *_, train_end = train(args, yuv_to_rgb(self.first, self.width, self.height), "warm-up", os.path.join(self.workdir, "warm-up"))
        rest = perf_counter() - train_end
        self.renderer.render(bitstream)  # The first render sets up its model
        begin = perf_counter()
        render = self.renderer.render(bitstream)
        return rest + perf_counter() - begin, render

    def iframe(self, gop, frame, end):
        """
        The bitstream of the GoP whose first frame (yuv420p bytes) is given, trained until end (perf_counter; 0: for --max_time), its render (RGB
        uint8 [H, W, 3]), the number of optimization steps, and the begin and end of the training.
        """
        if self.bitstream_paths:
            if gop >= len(self.bitstream_paths):
                raise ValueError(f"--bitstreams gives {len(self.bitstream_paths)} bitstreams, fewer than the GoPs")
            with open(self.bitstream_paths[gop], "rb") as file:
                bitstream = file.read()
            steps, train_begin = 0, perf_counter()
            train_end = train_begin
        else:
            name = f"gop-{gop:04d}"
            bitstream, steps, train_begin, train_end = train(self.options, yuv_to_rgb(frame, self.width, self.height), name,
                                                             os.path.join(self.runs or self.workdir, name), end)
        render = self.renderer.render(bitstream)
        if render.shape[:2] != (self.height, self.width):
            raise ValueError(f"The bitstream of GoP {gop} is {render.shape[1]}x{render.shape[0]}, the video {self.width}x{self.height}")
        return bitstream, render, steps, train_begin, train_end

    def submit(self, gop, frame, end):
        self.jobs.append((gop, frame, end))

    def result(self):
        """
        Makes the I-frame of the oldest job submitted (iframe).
        """
        return self.iframe(*self.jobs.popleft())

    def close(self):
        pass


class TrainerProcess:
    """
    Makes the I-frames like a Trainer, in a process of its own (trainer_process) on one GPU (device, an entry of CUDA_VISIBLE_DEVICES), which
    warms up at once and makes each I-frame as soon as it is submitted. The times of both processes come from perf_counter, the system's
    monotonic clock.
    """

    def __init__(self, device, options, width, height, runs, first):
        context = multiprocessing.get_context("spawn")  # CUDA does not survive a fork
        self.device, self.jobs, self.results = device, context.Queue(), context.Queue()
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = device  # Inherited by the new process
        try:
            self.process = context.Process(target=trainer_process, args=(options, width, height, runs, first, self.jobs, self.results), daemon=True)
            self.process.start()
        finally:
            if visible is None:
                del os.environ["CUDA_VISIBLE_DEVICES"]
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = visible

    def receive(self):
        while True:
            try:
                message = self.results.get(timeout=1.0)
            except queue.Empty:
                if not self.process.is_alive():
                    raise RuntimeError(f"The training process on GPU {self.device} ended with code {self.process.exitcode}") from None
                continue
            if isinstance(message, Exception):
                raise message
            return message

    def warm_up(self):
        """
        Trainer.warm_up, with the time that the render took to arrive here added to the seconds of the work after the training.
        """
        rest = self.receive()
        begin = perf_counter()
        render = self.receive()  # Sent after rest, so its way starts about now
        return rest + perf_counter() - begin, render

    def submit(self, gop, frame, end):
        self.jobs.put((gop, frame, end))

    def result(self):
        """
        Trainer.iframe of the oldest job submitted.
        """
        return self.receive()

    def close(self):
        self.jobs.put(None)
        self.jobs.cancel_join_thread()  # This process does not wait at its exit for jobs that the other one will not read
        self.process.join(timeout=60.0)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()


def trainer_process(options, width, height, runs, first, jobs, results):
    """
    Body of a TrainerProcess, on the one GPU that CUDA_VISIBLE_DEVICES shows: sends the seconds of the work after the warm-up's training and then,
    apart, its render (Trainer.warm_up), and then the result (Trainer.iframe) of each job of the queue jobs until None. Sends an exception instead
    if one occurs.
    """
    torch.hub.set_dir(os.path.join(REPO, "models", "torch"))
    options.device = "cuda:0"
    try:
        with tempfile.TemporaryDirectory() as workdir:
            trainer = Trainer(options, width, height, workdir, runs, first)
            rest, render = trainer.warm_up()
            results.put(rest)
            results.put(render)
            for job in iter(jobs.get, None):
                results.put(trainer.iframe(*job))
    except Exception:  # Any failure ends the encode
        results.put(RuntimeError(f"The training on GPU {os.environ.get('CUDA_VISIBLE_DEVICES')} failed:\n{traceback.format_exc()}"))


def hevc_cpus(training_cores):
    """
    The CPUs of this process without those of training_cores cores, which the HEVC encoder leaves to the trainings (all if there are no more
    cores).
    """
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = f"/sys/devices/system/cpu/cpu{cpu}/topology"
        with open(f"{topology}/physical_package_id", encoding="utf-8") as package, open(f"{topology}/core_id", encoding="utf-8") as core:
            cores.setdefault((package.read(), core.read()), set()).add(cpu)
    return set().union(*(list(cores.values())[training_cores:] or cores.values()))


def read_stream(pipe, out, arrivals):
    """
    Writes what the pipe gives to the file out until the pipe ends, and appends to arrivals when (perf_counter) each part came and the size of the
    stream with it.
    """
    size = 0
    with open(out, "wb") as file:
        for part in iter(lambda: pipe.read1(1 << 20), b""):
            size += len(part)
            arrivals.append((perf_counter(), size))
            file.write(part)


def picture_ends(stream):
    """
    The offset in the Annex B stream after each picture's last slice, in coding order.
    """
    ends, offset = [], 0
    for kind, unit in nal_units(stream):
        offset += len(unit)
        if kind < 32:  # A slice
            if starts_picture(unit):
                ends.append(offset)
            else:
                ends[-1] = offset
    return ends


def hevc_encode(command, frames, out, cpus=None):
    """
    Runs the HEVC encoder's command, which writes its stream to stdout, on the yuv420p frames (an iterable of bytes), into the file out. Returns
    the number of frames and when (perf_counter) the last byte of each picture left the encoder, in coding order (stdbuf: x265 writes each
    picture right away). With cpus, the calling thread, the encoder, and the thread that reads the stream stay on these CPUs.
    """
    if cpus:
        os.sched_setaffinity(0, cpus)  # Of this thread, which the processes and threads that it starts inherit
    count, arrivals = 0, []
    with subprocess.Popen(["stdbuf", "-o0", *command], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        reader = threading.Thread(target=read_stream, args=(proc.stdout, out, arrivals))
        reader.start()
        try:
            for frame in frames:
                proc.stdin.write(frame)
                count += 1
        finally:
            with suppress(BrokenPipeError):
                proc.stdin.close()
            reader.join()
    if proc.returncode != 0:
        raise RuntimeError("HEVC encode failed")
    with open(out, "rb") as file:
        sizes = [size for _, size in arrivals]
        return count, [arrivals[bisect_left(sizes, end)][0] for end in picture_ends(file.read())]


def paced(frames, begin, fps, waits):
    """
    The frames as a camera gives them: frame i no earlier than begin() + i / fps (perf_counter). Appends the seconds that each waited to waits.
    """
    for index, frame in enumerate(frames):
        delay = begin() + index / fps - perf_counter()
        if delay > 0.0:
            time.sleep(delay)
            waits.append(delay)
        yield frame


def latencies(out_times, begin, fps, gop):
    """
    Seconds from the capture of each frame (frame i at begin + i / fps) until it left the encoder (out_times, in coding order, which is the
    display order of the low-delay structure), and their median and maximum after the first GoP (without the encoder's start-up).
    """
    seconds = [round(out - begin - index / fps, 4) for index, out in enumerate(out_times)]
    steady = sorted(seconds[gop:] or seconds)
    return seconds, steady[len(steady) // 2], steady[-1]


def replace_iframes(frames, gop, renders, converted, waits):
    """
    The yuv420p frames of the video with the first one of each GoP replaced by its render, the next RGB image of the queue renders (None if there is
    none because the training failed). Appends the converted renders to converted, and the seconds that each took to arrive to waits.
    """
    for index, frame in enumerate(frames):
        if index % gop == 0:
            begin = perf_counter()
            render = renders.get()
            waits.append(perf_counter() - begin)
            if render is None:
                raise RuntimeError("The HEVC encoder got no render")
            frame = rgb_to_yuv(render)
            converted.append(frame)
        yield frame


def check_nvenc(frame, width, height, preset):
    """
    Raises unless this machine has NVENC and the decoder can rebuild the I-frames of its streams: codes the yuv420p frame twice, as an I- and a
    P-frame, replaces the I-frame as the decoder does, and decodes the result, whose first frame must equal the input. NVENC must not pad the
    frames further than nvenc_command does, because the decoder would not know how.
    """
    encode = subprocess.run(nvenc_command(width, height, 30, 32, 2, "lossless", "-", preset), input=2 * frame, capture_output=True)
    if encode.returncode != 0:
        raise RuntimeError(f"NVENC does not work on this machine: {encode.stderr.decode(errors='replace').strip()}")
    units = nal_units(encode.stdout)
    last = dict(units)
    tools = sps_tools(last[SPS])
    if (tools["width"], tools["height"]) != (width + -width % NVENC_CTU, height + -height % NVENC_CTU):
        raise RuntimeError(f"This machine's NVENC pads the frames to {tools['width']}x{tools['height']}, not to CTUs of {NVENC_CTU} samples")
    iframe = lossless_iframe(frame, width, height, last[SPS], last[PPS])
    start = next(index for index, (kind, _) in enumerate(units) if kind in IDR_SLICES)
    stream = b"".join([unit for _, unit in units[:start]] + [iframe] + [unit for kind, unit in units[start:] if kind not in IDR_SLICES])
    decode = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "hevc", "-i", "-", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], input=stream,
                            capture_output=True)
    if decode.stderr or len(decode.stdout) != 2 * len(frame) or decode.stdout[:len(frame)] != frame:
        raise RuntimeError(f"The decoder cannot rebuild the I-frames of this machine's NVENC: {decode.stderr.decode(errors='replace').strip()}")


def machine(x265):
    """
    The GPU, its driver, the CPU model, the number of CPUs (hardware threads) this process may use, the ffmpeg version, and the given x265 version.
    """
    with open("/proc/cpuinfo", encoding="utf-8") as file:
        cpu = next((line.split(":", 1)[1].strip() for line in file if line.startswith("model name")), "unknown")
    driver = "unknown"
    if os.path.exists("/proc/driver/nvidia/version"):
        with open("/proc/driver/nvidia/version", encoding="utf-8") as file:
            driver = re.search(r"\d+\.[\d.]+", file.readline()).group()
    ffmpeg = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    return {"gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "none", "driver": driver, "cpu": cpu,
            "cpu_cores": len(os.sched_getaffinity(0)), "ffmpeg": ffmpeg, "libx265": x265}


def psnr_y(a, b, width, height):
    error = np.mean((np.frombuffer(a, np.uint8, width * height).astype(np.float64) - np.frombuffer(b, np.uint8, width * height)) ** 2)
    return 10.0 * np.log10(255.0**2 / max(error, 1e-10))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--size", help="WIDTHxHEIGHT of a raw yuv420p input")
    parser.add_argument("--fps", type=float, default=30.0, help="Frame rate written into the stream")
    parser.add_argument("--gop", type=int, default=30, help="Frames per GoP")
    parser.add_argument("--frames", type=int, default=0, help="Code only the first frames (0: all)")
    parser.add_argument("--back_and_forth", action="store_true", help="Run a raw .yuv input back and forth until it has --frames frames")
    parser.add_argument("--live", action="store_true", help="Finish each I-frame within a GoP's duration (N with --gpus N) from the capture of "
                        "its frame, everything included: the training gets the time that the rest leaves, instead of --max_time (requires "
                        "--realtime and --warmup)")
    parser.add_argument("--gpus", type=int, default=0, help="Make the I-frames on this many GPUs in turn, GoP g on GPU g mod N, each in a "
                        "process of its own; the GPUs of CUDA_VISIBLE_DEVICES, else all (0: in this process, on --device)")
    parser.add_argument("--encoder", choices=ENCODERS, default="x265", help="HEVC encoder of the frames between the I-frames")
    parser.add_argument("--x265_threads", type=int, default=0, help="Size of x265's thread pool (0: x265's default, all CPUs of the machine); "
                        "changes its speed, not its stream")
    parser.add_argument("--x265_preset", choices=X265_PRESETS, default="medium", help="x265's preset, also of --hevc_only (requires --intra "
                        "lossless unless medium, which the decoder of --intra qp assumes)")
    parser.add_argument("--nvenc_preset", choices=NVENC_PRESETS, default="p4", help="NVENC's preset (p1 fastest, p7 slowest), also of --hevc_only")
    parser.add_argument("--structure", choices=list(STRUCTURES), default="lowdelay", help="NVENC: lowdelay only")
    parser.add_argument("--intra", choices=list(INTRA), default="lossless",
                        help="HEVC coding of the render (hybrid/codec.py); NVENC: lossless only")
    parser.add_argument("--bitstreams", help="Comma-separated Image-GS bitstreams, one per GoP, instead of training")
    parser.add_argument("--runs", help="Directory for the Image-GS runs of the I-frames (default: a temporary one)")
    parser.add_argument("--hevc_out", help="Also write the HEVC encoder's stream, with its own I-frames of the renders")
    parser.add_argument("--hevc_only", help="Also encode the video with the HEVC encoder alone into this file (HEVC only: the same settings, "
                        "with its own I-frames at QP - 3), timed like the hybrid encode")
    parser.add_argument("--record", help="Write the sizes and timings of the encode to this JSON file")
    load_cfg(DEFAULT_CFG, parser)  # Image-GS options
    options = parser.parse_args()
    if not float(options.qp).is_integer() or not 1 <= options.qp <= 51:
        parser.error(f"--qp must be an integer from 1 to 51 (the HEVC QP) but got: {options.qp:g}")
    if options.gop < 1:
        parser.error(f"--gop must be positive but got: {options.gop}")
    if options.encoder == "nvenc" and (options.structure != "lowdelay" or options.intra != "lossless"):
        parser.error("--encoder nvenc requires --structure lowdelay and --intra lossless")
    if options.x265_preset != "medium" and (options.encoder != "x265" or options.intra != "lossless"):
        parser.error("--x265_preset requires --encoder x265 and --intra lossless")
    if options.nvenc_preset != "p4" and options.encoder != "nvenc":
        parser.error("--nvenc_preset requires --encoder nvenc")
    if options.back_and_forth and not (options.frames > 0 and options.input.endswith(".yuv")):
        parser.error("--back_and_forth requires --frames and a raw .yuv input")
    if options.live and (options.bitstreams or not options.realtime or options.warmup <= 0.0 or options.max_steps > 0):
        parser.error("--live requires --realtime and --warmup, and neither --bitstreams nor --max_steps")
    if options.gpus < 0 or (options.gpus and options.bitstreams):
        parser.error(f"--gpus must be at least 0 and needs training, not --bitstreams, but got: {options.gpus}")
    devices = []  # Of the training processes (--gpus)
    if options.gpus:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        devices = visible.split(",") if visible else [str(index) for index in range(torch.cuda.device_count())]
        if len(devices) < options.gpus:
            parser.error(f"--gpus {options.gpus} but this machine shows {len(devices)} GPUs")
    qp = int(options.qp)
    bitstream_paths = options.bitstreams.split(",") if options.bitstreams else None
    input_path, output_path = os.path.abspath(options.input), os.path.abspath(options.output)
    hevc_out, hevc_only, record_path, runs = [os.path.abspath(path) if path else None
                                              for path in (options.hevc_out, options.hevc_only, options.record, options.runs)]
    os.chdir(REPO)
    torch.hub.set_dir(os.path.join(REPO, "models", "torch"))
    width, height = video_size(input_path, options.size)

    def command(intra, out):
        if options.encoder == "nvenc":
            return nvenc_command(width, height, options.fps, qp, options.gop, intra, out, options.nvenc_preset)
        pools = ["--pools", str(options.x265_threads)] if options.x265_threads else []
        return [*x265_command(width, height, options.fps, qp, options.gop, options.structure, intra, out, options.x265_preset), *pools]

    def video(step=1):
        return read_frames(input_path, width, height, options.frames, step, options.back_and_forth)

    x265 = x265_version() if options.encoder == "x265" else "none"
    first = next(video())
    if options.encoder == "nvenc":
        check_nvenc(first, width, height, options.nvenc_preset)
    bitstreams, sources, gops = [], [], []  # Per GoP: its Image-GS bitstream, its first frame, and its record
    renders, converted, waits = queue.Queue(), [], []  # The renders on their way to the HEVC encoder (replace_iframes)
    capture = {}  # "begin": when (perf_counter) the camera gives the first frame, live
    duration = options.gop / options.fps
    with tempfile.TemporaryDirectory() as workdir, ThreadPoolExecutor(1) as executor:
        begin = perf_counter()
        iframes_end = begin
        hevc_stream = hevc_out or os.path.join(workdir, "encoder.hevc")
        frames = replace_iframes(video(), options.gop, renders, converted, waits)
        if options.live:
            frames = paced(frames, lambda: capture["begin"], options.fps, waits)  # Set before the first render arrives
        hevc = executor.submit(hevc_encode, command(options.intra, "-"), frames, hevc_stream, hevc_cpus(max(1, options.gpus)))
        trainers = []
        try:
            warm_begin = perf_counter()
            if options.gpus:
                trainers = [TrainerProcess(device, options, width, height, runs, first) for device in devices[:options.gpus]]
            else:
                trainers = [Trainer(options, width, height, workdir, runs, first)]
            rest = max(trainer.warm_up()[0] for trainer in trainers)  # Most seconds that the work after the training took for an I-frame so far
            warm_seconds = perf_counter() - warm_begin
            capture["begin"] = perf_counter()

            def finish(gop, frame, start):
                """
                Passes the GoP's I-frame on to the HEVC encoder once it is made, and records it.
                """
                nonlocal rest, iframes_end
                bitstream, render, steps, train_begin, train_end = trainers[gop % len(trainers)].result()
                renders.put(render)
                iframes_end = perf_counter()
                rest = max(rest, iframes_end - train_end)
                bitstreams.append(bitstream)
                sources.append(frame)
                gops.append({"gop": gop, "frame": gop * options.gop + 1, "gs_bytes": len(bitstream), "steps": steps,
                             "warmup_s": warm_seconds if gop == 0 else 0.0, "training_s": train_end - train_begin, "iframe_s": iframes_end - start})
                print(f"GoP {gop} (frame {gops[-1]['frame']}): Image-GS {len(bitstream)} B, {steps} steps in {gops[-1]['training_s']:.2f} s, "
                      f"{gops[-1]['iframe_s']:.2f} s in total", flush=True)

            pending = deque()  # The GoPs submitted and not finished: GoP, first frame, begin of its I-frame
            for gop, frame in enumerate(video(step=options.gop)):
                if hevc.done():  # It failed
                    break
                deadline = 0.0  # End of the training (perf_counter; 0: --max_time)
                if options.live:
                    # The GoP's first frame arrives at the begin of the GoP, and its I-frame is due as many GoPs later as there are trainers (at
                    # the end of the GoP with one), also if this one starts late
                    time.sleep(max(0.0, capture["begin"] + gop * duration - perf_counter()))
                    deadline = capture["begin"] + (gop + len(trainers)) * duration - rest
                pending.append((gop, frame, perf_counter()))
                trainers[gop % len(trainers)].submit(gop, frame, deadline)
                if len(pending) == len(trainers):  # All trainers are busy
                    finish(*pending.popleft())
            while pending:
                finish(*pending.popleft())
            if bitstream_paths and len(bitstream_paths) != len(bitstreams):
                raise ValueError(f"--bitstreams gives {len(bitstream_paths)} bitstreams for {len(bitstreams)} GoPs")
        finally:
            renders.put(None)  # Ends the HEVC encoder if the training failed
            for trainer in trainers:
                trainer.close()
        num_frames, out_times = hevc.result()
        # Each I-frame's IDR slices replaced by its bitstream
        mux_begin = perf_counter()
        with open(hevc_stream, "rb") as file:
            units = nal_units(file.read())
        if any(kind == GS_NAL for kind, _ in units):
            raise RuntimeError(f"{options.encoder} wrote a NAL unit of type {GS_NAL}")
        out, idr_bytes, gop = [], 0, 0
        for kind, unit in units:
            if kind not in IDR_SLICES:
                out.append(unit)
                continue
            idr_bytes += len(unit)
            if starts_picture(unit):
                if gop >= len(bitstreams):
                    raise RuntimeError(f"{options.encoder} wrote more I-frames than the {len(bitstreams)} GoPs")
                out.append(gs_unit(options.encoder, qp, options.intra, bitstreams[gop]))
                gop += 1
        if gop != len(bitstreams):
            raise RuntimeError(f"{options.encoder} wrote {gop} I-frames for {len(bitstreams)} GoPs")
        with open(output_path, "wb") as file:
            file.write(b"".join(out))
        end = perf_counter()
    for record, source, render in zip(gops, sources, converted):
        record["psnr_y"] = psnr_y(render, source, width, height)
    total = sum(len(unit) for unit in out)
    gs_bytes = sum(len(bitstream) for bitstream in bitstreams)
    kbps = 8.0 * total * options.fps / num_frames / 1000.0
    print(f"{output_path}: {num_frames} frames in {len(bitstreams)} GoPs, {total} B ({kbps:.1f} kbps at {options.fps:g} fps): Image-GS "
          f"I-frames {gs_bytes} B ({options.encoder}'s {idr_bytes} B), other frames and NAL headers {total - gs_bytes} B; {end - begin:.1f} s",
          flush=True)
    record = {"input": input_path, "output": output_path, "width": width, "height": height, "frames": num_frames,
              "back_and_forth": options.back_and_forth, "fps": options.fps, "gop": options.gop, "qp": qp, "encoder": options.encoder,
              "x265_threads": options.x265_threads, "x265_preset": options.x265_preset,
              "nvenc_preset": options.nvenc_preset,
              "structure": options.structure, "intra": options.intra, "max_time": options.max_time,
              "live": options.live, "gpus": options.gpus, "realtime": options.realtime, "cuda_graph": options.cuda_graph, "bytes": total,
              "gs_bytes": gs_bytes,
              f"{options.encoder}_idr_bytes": idr_bytes, "gops": gops, "iframes_s": iframes_end - begin,
              f"{options.encoder}_s": mux_begin - begin - sum(waits), "mux_s": end - mux_begin, "total_s": end - begin}
    live = options.live and options.structure == "lowdelay"  # Latencies need the display order
    if live:
        record["latency_s"], median, most = latencies(out_times, capture["begin"], options.fps, options.gop)
        record.update(latency_median_s=median, latency_max_s=most)
        print(f"Latency after the first GoP: {median:.2f} s median, {most:.2f} s at most", flush=True)
    if hevc_only:
        only_begin = perf_counter()
        hevc_encode(command("qp", "-"), video(), hevc_only)
        record.update(hevc_only=hevc_only, hevc_only_bytes=os.path.getsize(hevc_only), hevc_only_s=perf_counter() - only_begin)
        print(f"{hevc_only}: HEVC only, {record['hevc_only_bytes']} B; {record['hevc_only_s']:.1f} s", flush=True)
        if live:
            with tempfile.TemporaryDirectory() as workdir:
                capture_begin = perf_counter()
                frames = paced(video(), lambda: capture_begin, options.fps, [])
                _, out_times = hevc_encode(command("qp", "-"), frames, os.path.join(workdir, "paced.hevc"))
            record["hevc_only_latency_s"], median, most = latencies(out_times, capture_begin, options.fps, options.gop)
            record.update(hevc_only_latency_median_s=median, hevc_only_latency_max_s=most)
            print(f"HEVC only, latency after the first GoP: {median:.2f} s median, {most:.2f} s at most", flush=True)
    if record_path:
        record.update(machine(x265))
        with open(record_path, "w", encoding="utf-8") as file:
            json.dump(record, file, indent=1)

if __name__ == "__main__":
    main()
