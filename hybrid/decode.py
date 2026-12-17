"""
Hybrid 2DGS + HEVC decoder: turns a stream of hybrid/encode.py into an HEVC stream that any HEVC decoder plays. Each NAL unit with an Image-GS
bitstream is decoded and rendered, and an HEVC I-frame of the render replaces it (hybrid/codec.py): lossless, coded by ffmpeg's libx265, so
that the decoder needs neither the encoder's patched x265 nor NVENC. With --intra qp streams, it repeats the encoder's x265 encode instead.
Usage (repository root):
    .venv/bin/python hybrid/decode.py <input.hevc> <output.hevc> [--device cuda:0]
    ffmpeg -i <output.hevc> -f rawvideo -pix_fmt yuv420p <output.yuv>    # the decoded frames
"""
import argparse
import os
import sys
from time import perf_counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from codec import GS_NAL, PPS, SPS, Renderer, nal_units, read_gs_unit, rebuild_iframe, rgb_to_yuv  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--device", default="cuda:0", help="Device that renders the Image-GS bitstreams")
    options = parser.parse_args()
    with open(options.input, "rb") as file:
        units = nal_units(file.read())
    renderer = Renderer(options.device)
    out, gop, begin = [], 0, perf_counter()
    last = {}  # The last NAL unit of each type: the parameter sets in force
    for kind, unit in units:
        last[kind] = unit
        if kind != GS_NAL:
            out.append(unit)
            continue
        start = perf_counter()
        encoder, qp, intra, bitstream = read_gs_unit(unit)
        render = renderer.render(bitstream)
        height, width = render.shape[:2]
        frame = rgb_to_yuv(render)
        out.append(rebuild_iframe(frame, width, height, encoder, qp, intra, last[SPS], last[PPS]))
        print(f"GoP {gop}: Image-GS {len(bitstream)} B ({width}x{height}, {encoder}, QP {qp}, intra {intra}) -> I-frame {len(out[-1])} B, "
              f"{perf_counter() - start:.2f} s", flush=True)
        gop += 1
    if gop == 0:
        raise ValueError(f"{options.input} has no Image-GS NAL unit (type {GS_NAL})")
    with open(options.output, "wb") as file:
        file.write(b"".join(out))
    print(f"{options.output}: {gop} I-frames rebuilt, {perf_counter() - begin:.1f} s")


if __name__ == "__main__":
    main()
