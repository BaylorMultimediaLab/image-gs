"""
Shared parts of the hybrid 2DGS + HEVC coder (hybrid/encode.py, hybrid/decode.py): Image-GS codes the I-frame of each GoP, an HEVC encoder
(x265 or NVENC) the other frames, which predict from the I-frame, in one HEVC stream.

Stream: the HEVC encoder's stream of the video in which the first frame of each GoP is the render of that GoP's Image-GS bitstream, with the
IDR slices of each I-frame replaced by one NAL unit of type 48 (UNSPEC48, which HEVC leaves to applications and decoders skip). Its payload
is a byte with the QP (bits 0-5), the intra mode (bit 6), and the encoder (bit 7), then the Image-GS bitstream, with emulation prevention
and a stop bit. The decoder renders the bitstream, codes the render as an I-frame, and puts that in place of the NAL unit: the result is a
stream that any HEVC decoder plays.

Intra modes, i.e., how the HEVC encoder codes the render, from which the other frames of the GoP predict:
- "lossless": x265 codes it losslessly, with a patch (hybrid/build_x265.sh), since x265 itself codes either all frames losslessly or none.
  NVENC has the same limit and cannot be patched, so it codes the render at QP 0 instead, which nearly equals it (Jockey 1080p: 98.3% of the
  samples exact, the others within 2). The decoder codes the render losslessly with any libx265, under the block sizes and coding tools of
  the stream's SPS (lossless_iframe), and needs neither the patch nor NVENC. x265 streams then decode to the encoder's frames; in NVENC
  streams the P-frames drift slightly from them until the next I-frame, because NVENC's own I-frame is not exactly the render.
- "qp" (x265 only): at x265's usual I-frame QP (QP - 3). The decoder repeats the encode with the encoder's x265; the IDR slices depend only
  on the QP, not on the GoP length, the B-frames, or the frame rate, so a one-frame encode gives them.
Both require that the decoder renders the bitstream exactly as the encoder did (tested between an A100 and an RTX 2050).

x265 settings (those of the x265 anchors of the studies): preset medium, --tune psnr, constant QP, a key frame at the start of every GoP and
nowhere else, no informational SEI. NVENC settings (those of the NVENC anchors): preset p4, -tune hq, constant QP, no B-frames, the same key
frames, no SEI; the NVENC generation of the GPU sets the quality.
"""
import argparse
import logging
import math
import os
import re
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, REPO)
from compress import bitstream_steps  # noqa: E402
from compress.quantization import read_bitstream_meta  # noqa: E402
from model import GaussianSplatting2D  # noqa: E402
from utils.misc_utils import load_cfg  # noqa: E402

DEFAULT_CFG = os.path.join(REPO, "cfgs", "default.yaml")
GS_NAL = 48  # NAL unit type of the Image-GS bitstream
IDR_SLICES = (19, 20)  # NAL unit types IDR_W_RADL, IDR_N_LP
SPS, PPS = 33, 34  # NAL unit types of the parameter sets
ENCODERS = ("x265", "nvenc")
X265 = os.path.join(sys.prefix, "bin", "x265")  # The patched x265 (hybrid/build_x265.sh)
INTRA = {"lossless": ["--lossless-idr"], "qp": []}  # x265 options of the intra modes
# NVENC options of the intra modes (lossless: QP 0); ffmpeg sets the I-frame QP to QP * i_qfactor + i_qoffset and takes a factor of 0 as unset
NVENC_INTRA = {"lossless": ["-i_qfactor", "0.0001", "-i_qoffset", "0"], "qp": ["-i_qfactor", "1", "-i_qoffset", "-3"]}
STRUCTURES = {"lowdelay": ["--bframes", "0"], "randomaccess": []}  # Low-delay P, or x265's default B-frames
SWS = ["-sws_flags", "accurate_rnd+full_chroma_int"]  # No rounding bias in RGB -> yuv420p


def frame_bytes(width, height):
    return width * height * 3 // 2


def nal_units(data):
    """
    The NAL units of an Annex B stream, start codes included: [(type, bytes)].
    """
    starts = [match.start() for match in re.finditer(rb"\x00?\x00\x00\x01", data)]
    units = [data[begin:end] for begin, end in zip(starts, starts[1:] + [len(data)])]
    return [((unit[unit.index(1) + 1] >> 1) & 0x3F, unit) for unit in units]


def starts_picture(unit):
    """
    Whether a slice NAL unit is the first slice of its picture (first_slice_segment_in_pic_flag).
    """
    return bool(unit[unit.index(1) + 3] & 0x80)


def unescape(unit):
    """
    The payload of a NAL unit, without emulation prevention.
    """
    return re.sub(rb"\x00\x00\x03", b"\x00\x00", unit[unit.index(1) + 3:])


def gs_unit(encoder, qp, intra, bitstream):
    """
    The NAL unit that carries an Image-GS bitstream, with the encoder, the QP, and the intra mode that rebuild the I-frame.
    """
    payload = bytes([qp | (intra == "lossless") << 6 | (encoder == "nvenc") << 7]) + bitstream + b"\x80"  # Stop bit
    payload = re.sub(rb"\x00\x00(?=[\x00-\x03])", b"\x00\x00\x03", payload)  # Emulation prevention
    return b"\x00\x00\x01" + bytes([GS_NAL << 1, 1]) + payload


def read_gs_unit(unit):
    """
    The encoder, the QP, the intra mode, and the Image-GS bitstream of a NAL unit of gs_unit.
    """
    payload = unescape(unit)
    return "nvenc" if payload[0] & 0x80 else "x265", payload[0] & 0x3F, "lossless" if payload[0] & 0x40 else "qp", payload[1:-1]


def sps_tools(unit):
    """
    The syntax elements of a sequence parameter set (NAL unit) on which the slices of an I-frame depend: {name: value}.
    """
    bits, position = "".join(f"{byte:08b}" for byte in unescape(unit)), 0

    def u(count):
        nonlocal position
        position += count
        return int(bits[position - count:position] or "0", 2)

    def ue():  # Exp-Golomb code
        zeros = bits.index("1", position) - position
        u(zeros)
        return u(zeros + 1) - 1

    tools = {}
    u(4)
    sub_layers = u(3)  # Minus 1
    u(1 + 96)  # Temporal nesting; general profile, tier, and level
    if sub_layers:
        present = [(u(1), u(1)) for _ in range(8)]
        u(sum(88 * profile + 8 * level for profile, level in present[:sub_layers]))
    tools["sps_id"], tools["chroma_format_idc"] = ue(), ue()
    if tools["chroma_format_idc"] == 3:
        tools["separate_colour_plane"] = u(1)
    tools["width"], tools["height"] = ue(), ue()
    if u(1):  # Conformance window
        for _ in range(4):
            ue()
    tools["bit_depth_luma"], tools["bit_depth_chroma"], poc_bits = ue() + 8, ue() + 8, ue() + 4
    for _ in range(sub_layers + 1 if u(1) else 1):  # Picture buffering
        ue(), ue(), ue()
    tools["log2_min_cu"] = ue() + 3
    tools["log2_ctu"] = tools["log2_min_cu"] + ue()
    tools["log2_min_tu"] = ue() + 2
    tools["log2_max_tu"] = tools["log2_min_tu"] + ue()
    ue()  # Transform hierarchy depth of inter blocks
    tools["tu_intra_depth"] = ue()
    if u(1):
        raise ValueError("The stream uses scaling lists, which x265's I-frame cannot match")
    u(1)  # Asymmetric inter partitions
    tools["sao"], tools["pcm"] = u(1), u(1)
    if tools["pcm"]:
        u(8), ue(), ue(), u(1)
    reference_sets = []  # Short-term reference picture sets, as picture order count differences
    for index in range(ue()):
        pocs = []
        if index and u(1):  # Predicted from the set before
            delta = (-1) ** u(1) * (ue() + 1)
            for poc in reference_sets[-1] + [0]:
                if (u(1) or u(1)) and poc + delta != 0:
                    pocs.append(poc + delta)
            pocs = sorted([poc for poc in pocs if poc < 0], reverse=True) + sorted(poc for poc in pocs if poc > 0)
        else:
            for sign, count in [(-1, ue()), (1, ue())]:
                poc = 0
                for _ in range(count):
                    poc += sign * (ue() + 1)
                    u(1)
                    pocs.append(poc)
        reference_sets.append(pocs)
    if u(1):  # Long-term reference pictures
        u(ue() * (poc_bits + 1))
    u(1)  # Temporal motion vector prediction
    tools["strong_intra_smoothing"] = u(1)
    return tools


def raw_input(width, height, fps):
    """
    ffmpeg command up to its input, yuv420p frames from stdin.
    """
    return ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{width}x{height}", "-r", f"{fps:g}",
            "-i", "-"]


def x265_command(width, height, fps, qp, gop, structure, intra, out):
    """
    Command that encodes yuv420p frames from stdin with the patched x265 into the Annex B stream out ("-" for stdout).
    """
    return [X265, "--input", "-", "--input-res", f"{width}x{height}", "--fps", f"{fps:g}", "--preset", "medium", "--tune", "psnr", "--qp",
            str(qp), "--keyint", str(gop), "--min-keyint", str(gop), "--no-scenecut", "--no-open-gop", "--repeat-headers", "--no-info",
            "--no-progress", "--log-level", "error", *STRUCTURES[structure], *INTRA[intra], "--output", out]


def nvenc_command(width, height, fps, qp, gop, intra, out):
    """
    ffmpeg command that encodes yuv420p frames from stdin with NVENC into the Annex B stream out ("-" for stdout), without NVENC's picture
    timing SEI (NAL unit type 39).
    """
    return [*raw_input(width, height, fps), "-c:v", "hevc_nvenc", "-preset", "p4", "-tune", "hq", "-rc", "constqp", "-qp", str(qp),
            *NVENC_INTRA[intra], "-g", str(gop), "-bf", "0", "-no-scenecut", "1", "-strict_gop", "1", "-bsf:v",
            "filter_units=remove_types=39", "-f", "hevc", out]


def intra_slices(frame, width, height, qp):
    """
    The IDR slices (bytes) of x265's encode of one yuv420p frame as an I-frame at its usual I-frame QP.
    """
    stream = subprocess.run(x265_command(width, height, 24, qp, 1, "lowdelay", "qp", "-"), input=frame, capture_output=True, check=True).stdout
    return b"".join(unit for kind, unit in nal_units(stream) if kind in IDR_SLICES)


def pad_frame(frame, width, height, coded_width, coded_height):
    """
    The yuv420p frame with black (Y 0, U and V 128) added at the right and the bottom up to the coded size, as NVENC pads its input.
    """
    samples = np.frombuffer(frame, np.uint8)
    luma = np.zeros((coded_height, coded_width), np.uint8)
    luma[:height, :width] = samples[:width * height].reshape(height, width)
    chroma = np.full((2, coded_height // 2, coded_width // 2), 128, np.uint8)
    chroma[:, :height // 2, :width // 2] = samples[width * height:].reshape(2, height // 2, width // 2)
    return luma.tobytes() + chroma.tobytes()


def lossless_iframe(frame, width, height, encoder, sps, pps):
    """
    NAL units (bytes) that show one yuv420p frame exactly as an I-frame of a stream of the encoder with the given SPS and PPS: x265's PPS and
    the IDR slices of its lossless encode with the block sizes and coding tools of the SPS, then the stream's PPS again for the other frames.
    For NVENC, the frame is padded to the coded size of the SPS (whole CTUs, e.g., 736 lines for 720p), because the P-frames can predict from
    the padding; the SPS crops it from the output. x265 pads its input the same way in both encodes. Raises if x265 cannot match the SPS.
    """
    tools = sps_tools(sps)
    if encoder == "nvenc":
        frame = pad_frame(frame, width, height, tools["width"], tools["height"])
        width, height = tools["width"], tools["height"]
    params = (f"lossless=1:ctu={1 << tools['log2_ctu']}:min-cu-size={1 << tools['log2_min_cu']}:max-tu-size={1 << tools['log2_max_tu']}:"
              f"tu-intra-depth={tools['tu_intra_depth'] + 1}:strong-intra-smoothing={tools['strong_intra_smoothing']}:sao={tools['sao']}:"
              "keyint=1:bframes=0:info=0:log-level=error")
    stream = subprocess.run([*raw_input(width, height, 24), "-c:v", "libx265", "-preset", "medium", "-x265-params", params, "-f", "hevc", "-"],
                            input=frame, capture_output=True, check=True).stdout
    units = nal_units(stream)
    own = sps_tools(next(unit for kind, unit in units if kind == SPS))
    if own != tools:
        raise ValueError("x265 cannot match the stream's SPS: " + ", ".join(
            f"{name} {own.get(name)} instead of {tools.get(name)}" for name in {**tools, **own} if own.get(name) != tools.get(name)))
    return b"".join(unit for kind, unit in units if kind == PPS or kind in IDR_SLICES) + pps


def rebuild_iframe(frame, width, height, encoder, qp, intra, sps, pps):
    """
    NAL units (bytes) of the I-frame that the decoder puts in place of an Image-GS NAL unit (read_gs_unit), given the yuv420p frame of its
    render and the stream's SPS and PPS.
    """
    if intra == "lossless":
        return lossless_iframe(frame, width, height, encoder, sps, pps)
    return intra_slices(frame, width, height, qp)


def x265_version():
    """
    Version of the patched x265. Raises if it is missing.
    """
    if not os.path.exists(X265):
        raise RuntimeError(f"{X265} is missing: build it with hybrid/build_x265.sh")
    return re.search(r"HEVC encoder version (\S+)", subprocess.run([X265, "--version"], capture_output=True, text=True, check=True).stderr).group(1)


def rgb_to_yuv(rgb):
    """
    yuv420p bytes of an RGB uint8 image [H, W, 3], converted by ffmpeg with accurate rounding.
    """
    height, width = rgb.shape[:2]
    yuv = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-i", "-", *SWS,
                          "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"], input=np.ascontiguousarray(rgb).tobytes(), capture_output=True,
                         check=True).stdout
    if len(yuv) != frame_bytes(width, height):
        raise RuntimeError(f"ffmpeg returned {len(yuv)} bytes for a {width}x{height} frame")
    return yuv


def yuv_to_png(frame, width, height, path):
    """
    Writes a yuv420p frame as an RGB PNG with ffmpeg's default conversion (BT.601 limited range), the conversion of the study images.
    """
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{width}x{height}", "-i", "-",
                    "-frames:v", "1", "-pix_fmt", "rgb24", path], input=frame, check=True)


class Renderer:
    """
    Decodes and renders Image-GS bitstreams without their run: each with a model of the default settings (cfgs/default.yaml) and those that
    the bitstream stores (image size, color space, quantization, prediction, per-Gaussian steps, scale and rotation steps). Decoding needs
    neither the target image nor a checkpoint, so the model is built for a black image with a single Gaussian. Settings that the bitstream
    does not store keep their defaults: an RGB bitstream with feature prediction must use the default color_transform.
    """

    def __init__(self, device):
        self.device = device
        self.models = {}
        self.workdir = tempfile.TemporaryDirectory()

    def model(self, bitstream):
        meta, steps = bitstream_steps(bitstream)
        settings = read_bitstream_meta(meta)
        if settings["quant_mode"] == "step":
            settings["scale_step"] = float(steps[1][0])
            # The rotation step as the model derives it from degrees; its exact value matters only for per-Gaussian rotation and position
            # steps, which require a step that divides 90 degrees
            settings["rot_step"] = 90.0 / round(0.5 * math.pi / float(steps[2][0]))
        key = tuple(sorted(settings.items()))
        if key not in self.models:
            height, width = settings.pop("img_h"), settings.pop("img_w")
            name = f"black_{width}x{height}.png"
            cv2.imwrite(os.path.join(self.workdir.name, name), np.zeros((height, width, 3), dtype=np.uint8))
            args = load_cfg(DEFAULT_CFG, argparse.ArgumentParser()).parse_args([])
            vars(args).update(settings)
            vars(args).update(device=self.device, data_root=self.workdir.name, input_path=name, eval=False, realtime=True, cuda_graph=False,
                              qp=0.0, num_gaussians=1, init_mode="random", init_random_ratio=0.0, init_fine_ratio=0.0, init_scale_knn=0.0,
                              init_aspect=1.0, log_dir=os.path.join(self.workdir.name, f"model-{len(self.models)}"), log_level="WARNING")
            worklog = logging.getLogger("Image-GS Logger")  # The model's logger, shared with the encoder's training runs
            level = worklog.level
            worklog.setLevel(logging.WARNING)
            try:
                model = GaussianSplatting2D(args)
            finally:
                worklog.setLevel(level)
            # Per-Gaussian steps as in a saved model (GaussianSplatting2D._save_model)
            model.feat_step_adapt_active = model.feat_step_adapt != "none"
            model.geometry_step_adapt_active = model.geometry_step_adapt
            self.models[key] = model
        return self.models[key]

    def render(self, bitstream):
        """
        The decoded bitstream's render as a decoder shows it: RGB uint8 [H, W, 3].
        """
        model = self.model(bitstream)
        with torch.no_grad():
            model.feat_step_multiplier_cache = None
            xy, scale, rot, feat = model._dequantize_symbols(model._decode_bitstream(bitstream))
            image = model._to_rgb(model._rasterize(xy, scale, rot, feat, model.img_h, model.img_w, model.tile_bounds)).clamp(0.0, 1.0)
            return torch.round(255.0 * image).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
