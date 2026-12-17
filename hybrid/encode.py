"""
Hybrid 2DGS + HEVC encoder: codes a video into one HEVC stream whose I-frames are Image-GS bitstreams and whose other frames are those of an
HEVC encoder, x265 or NVENC (stream format and encoder settings: hybrid/codec.py). hybrid/decode.py turns the stream into one that any HEVC
decoder plays.
For each GoP, Image-GS trains on its first frame (converted to RGB as the study images are) with the Image-GS options given, and the render
of the bitstream replaces that frame in the HEVC encoder's input; the HEVC encoder then codes all frames, and each GoP's IDR slices are
replaced by its bitstream. --qp is both the Image-GS QP and the HEVC encoder's.
Usage (repository root):
    .venv/bin/python hybrid/encode.py <input> <output.hevc> [--size WxH] [--fps 30] [--gop 30] [--frames N] [--encoder x265|nvenc]
        [--structure lowdelay|randomaccess] [--intra lossless|qp] [--bitstreams a.rans,b.rans] [--runs DIR] [--hevc_out encoder.hevc]
        [--hevc_only hevc.hevc] [--record encode.json]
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
import os
import re
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from codec import (DEFAULT_CFG, ENCODERS, GS_NAL, IDR_SLICES, INTRA, PPS, REPO, SPS, STRUCTURES, Renderer, frame_bytes,  # noqa: E402
                   gs_unit, lossless_iframe, nal_units, nvenc_command, rgb_to_yuv, starts_picture, x265_command, x265_version, yuv_to_png)
from main import warm_up  # noqa: E402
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


def read_frames(path, width, height, max_frames):
    """
    The yuv420p frames (bytes) of the video, at most max_frames of them (0: all).
    """
    size = frame_bytes(width, height)
    if path.endswith(".yuv"):
        reader, stream = None, open(path, "rb")
    else:
        limit = ["-frames:v", str(max_frames)] if max_frames else []
        reader = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", path, *limit, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                                  stdout=subprocess.PIPE)
        stream = reader.stdout
    try:
        count = 0
        while max_frames == 0 or count < max_frames:
            frame = stream.read(size)
            if len(frame) < size:
                break
            count += 1
            yield frame
    finally:
        stream.close()
        if reader:
            reader.kill()
            reader.wait()


def train(args, png, run_dir, warm):
    """
    Image-GS bitstream of the image png, trained with the given options into run_dir; first a warm-up encode if warm (real-time mode).
    Also returns the seconds of the warm-up and the number of optimization steps.
    """
    args = copy.copy(args)
    args.data_root, args.input_path, args.log_dir = os.path.dirname(png), os.path.basename(png), run_dir
    begin = perf_counter()
    if warm:
        warm_up(args)
    warm_seconds = perf_counter() - begin
    model = GaussianSplatting2D(args)
    model.optimize()
    steps = model.step
    del model
    torch.cuda.empty_cache()
    with open(os.path.join(run_dir, f"bitstream.{args.bitstream_codec}"), "rb") as file:
        return file.read(), warm_seconds, steps


def hevc_encode(command, frames):
    """
    Runs the ffmpeg encode command on the yuv420p frames (an iterable of bytes); returns the number of frames.
    """
    proc = subprocess.Popen(command, stdin=subprocess.PIPE)
    count = 0
    for frame in frames:
        proc.stdin.write(frame)
        count += 1
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("HEVC encode failed")
    return count


def check_nvenc(frame, width, height):
    """
    Raises unless this machine has NVENC and the decoder can rebuild the I-frames of its streams: codes the yuv420p frame twice, as an I- and a
    P-frame, replaces the I-frame as the decoder does, and decodes the result, whose first frame must equal the input.
    """
    encode = subprocess.run(nvenc_command(width, height, 30, 32, 2, "lossless", "-"), input=2 * frame, capture_output=True)
    if encode.returncode != 0:
        raise RuntimeError(f"NVENC does not work on this machine: {encode.stderr.decode(errors='replace').strip()}")
    units = nal_units(encode.stdout)
    last = dict(units)
    iframe = lossless_iframe(frame, width, height, "nvenc", last[SPS], last[PPS])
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
    parser.add_argument("--encoder", choices=ENCODERS, default="x265", help="HEVC encoder of the frames between the I-frames")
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
            return nvenc_command(width, height, options.fps, qp, options.gop, intra, out)
        return x265_command(width, height, options.fps, qp, options.gop, options.structure, intra, out)

    x265 = x265_version() if options.encoder == "x265" else "none"
    if options.encoder == "nvenc":
        check_nvenc(next(read_frames(input_path, width, height, 1)), width, height)
    renderer = Renderer(options.device)
    gops = []  # Per GoP: its first frame, sizes, and seconds
    with tempfile.TemporaryDirectory() as workdir:
        # I-frames: Image-GS bitstreams and the yuv420p frames of their renders
        bitstreams, renders, begin = [], [], perf_counter()
        for index, frame in enumerate(read_frames(input_path, width, height, options.frames)):
            if index % options.gop > 0:
                continue
            gop = len(bitstreams)
            start = perf_counter()
            warm_seconds, steps = 0.0, 0
            if bitstream_paths:
                if gop >= len(bitstream_paths):
                    raise ValueError(f"--bitstreams gives {len(bitstream_paths)} bitstreams, fewer than the GoPs")
                with open(bitstream_paths[gop], "rb") as file:
                    bitstream = file.read()
            else:
                png = os.path.join(workdir, f"gop-{gop:04d}.png")
                yuv_to_png(frame, width, height, png)
                run_dir = os.path.join(runs or workdir, f"gop-{gop:04d}")
                bitstream, warm_seconds, steps = train(options, png, run_dir, warm=gop == 0 and options.realtime and options.warmup > 0.0)
            trained = perf_counter()
            render = renderer.render(bitstream)
            if render.shape[:2] != (height, width):
                raise ValueError(f"The bitstream of GoP {gop} is {render.shape[1]}x{render.shape[0]}, the video {width}x{height}")
            bitstreams.append(bitstream)
            renders.append(rgb_to_yuv(render))
            done = perf_counter()
            gops.append({"gop": gop, "frame": index + 1, "gs_bytes": len(bitstream), "psnr_y": psnr_y(renders[-1], frame, width, height),
                         "steps": steps, "warmup_s": warm_seconds, "train_s": trained - start - warm_seconds, "render_s": done - trained})
            print(f"GoP {gop} (frame {index + 1}): Image-GS {len(bitstream)} B, PSNR-Y {gops[-1]['psnr_y']:.2f} dB, {steps} steps, "
                  f"{done - start:.1f} s", flush=True)
        if bitstream_paths and len(bitstream_paths) != len(bitstreams):
            raise ValueError(f"--bitstreams gives {len(bitstream_paths)} bitstreams for {len(bitstreams)} GoPs")
        renderer.models.clear()
        torch.cuda.empty_cache()  # NVENC needs the memory on a small GPU
        # The HEVC encoder over all frames, with the renders as the I-frames
        hevc_begin = perf_counter()
        hevc_stream = hevc_out or os.path.join(workdir, "encoder.hevc")
        num_frames = hevc_encode(command(options.intra, hevc_stream),
                                 (renders[index // options.gop] if index % options.gop == 0 else frame
                                  for index, frame in enumerate(read_frames(input_path, width, height, options.frames))))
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
    total = sum(len(unit) for unit in out)
    gs_bytes = sum(len(bitstream) for bitstream in bitstreams)
    kbps = 8.0 * total * options.fps / num_frames / 1000.0
    print(f"{output_path}: {num_frames} frames in {len(bitstreams)} GoPs, {total} B ({kbps:.1f} kbps at {options.fps:g} fps): Image-GS "
          f"I-frames {gs_bytes} B ({options.encoder}'s {idr_bytes} B), other frames and NAL headers {total - gs_bytes} B; {end - begin:.1f} s",
          flush=True)
    record = {"input": input_path, "output": output_path, "width": width, "height": height, "frames": num_frames, "fps": options.fps,
              "gop": options.gop, "qp": qp, "encoder": options.encoder, "structure": options.structure, "intra": options.intra,
              "max_time": options.max_time, "realtime": options.realtime, "cuda_graph": options.cuda_graph, "bytes": total, "gs_bytes": gs_bytes,
              f"{options.encoder}_idr_bytes": idr_bytes, "gops": gops, "iframes_s": hevc_begin - begin,
              f"{options.encoder}_s": mux_begin - hevc_begin, "mux_s": end - mux_begin, "total_s": end - begin}
    if hevc_only:
        only_begin = perf_counter()
        hevc_encode(command("qp", hevc_only), read_frames(input_path, width, height, options.frames))
        record.update(hevc_only=hevc_only, hevc_only_bytes=os.path.getsize(hevc_only), hevc_only_s=perf_counter() - only_begin)
        print(f"{hevc_only}: HEVC only, {record['hevc_only_bytes']} B; {record['hevc_only_s']:.1f} s", flush=True)
    if record_path:
        record.update(machine(x265))
        with open(record_path, "w", encoding="utf-8") as file:
            json.dump(record, file, indent=1)

if __name__ == "__main__":
    main()
