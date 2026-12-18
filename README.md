# Image-GS

[Image-GS](https://github.com/NYU-ICL/image-gs) represents an image with 2D Gaussians that are optimized to reconstruct it. This version adds quantization of the Gaussian
parameters, entropy-coded bitstreams (rANS), pruning, and time-budgeted encoding.

## Setup

Requires Python 3.13 and the CUDA 12.8 toolkit (`nvcc`) to compile the CUDA extensions.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# CUDA extensions, compiled for the compute capability of your GPU (e.g., 8.0 for an A100, 8.6 for an RTX 30 series)
export TORCH_CUDA_ARCH_LIST="8.6"
pip install ./gsplat --no-build-isolation
pip install git+https://github.com/rahul-goel/fused-ssim/@77aba120314babc98140cd6c7e8c7119fa92cbee --no-build-isolation
# C++ modules: rANS coder, feature prediction, I-frames of the hybrid decoder
pip install ./compress/csrc --no-build-isolation
```

## Running with the default configuration

```bash
# real-time mode with a time budget and the pruning interval for it (see below)
python main.py --input_path uvg/<see-below>/Beauty_0001.png --realtime --cuda_graph --max_time <see-below> --prune_max_interval <see-below> --qp 32
```

By default, most compression-related options are guided by an HEVC-like QP, passed via the command line as `--qp <value>` (default: 32). Encoding stops after a time budget of `max_time` seconds (default: 4), or after a budget of `max_steps` steps when given, which then ignores `max_time`. For time-budgeted experiments, enable real-time mode and cuda graph capture (see [Speed Improvements](#speed-improvements)). The default config is the one that provides the highest BD-rate w.r.t. x265.

Pruning rounds are `prune_max_interval` steps apart (default: 50, see [Pruning and Densification](#pruning-and-densification)).
The best interval depends on the resolution and the budget. With the best VMAF BD-rate vs x265 on an A100, it is:

| Resolution | 2 s | 4 s | 10 s | 20 s |
|---|---|---|---|---|
| 480p | 100 | 100 | 100 | 100 |
| 720p | 50 | 50 | 50 | 50 |
| 1080p | 50 | 50 | 50 | 50 |
| 2160p | 50\* | 50 | 50 | 50 |

\* With `--prune_max_ratio 0.25 --prune_add_ratio 0.25`: the 4 rounds that fit are too few to prune to λ's number of Gaussians in rounds of 12.5%.

## Configurations

Every option has a default in `cfgs/default.yaml` and can be overridden on the command line as `--<key> <value>`. Boolean options are
flags: `--<key>` switches one on and `--no-<key>` off. Input images are read from `data_root` (default `media/`), and `input_path` is an
image file or a directory with a texture stack. Each run writes its log, config, checkpoints, renders, and bitstream to
`results/<exp_name>/<input_path without extension>/<folder named after the main settings>/`. To render a trained model, rerun with the
same options plus `--eval --render_height <height>`.

In the tables below, the column *Set by `--qp`* is *yes* for options that `--qp` derives (a given value is ignored), *qp only* for options
that only take effect with `--qp`, and *no* for options independent of it.

### Rate Control

`--qp` controls the rate like the quantization parameter of HEVC. The QP is first mapped to `qp_offset + qp_slope × QP`, so that the VMAF
roughly matches x265 all-intra at the same QP at 480p–1080p with 2–4 s encoding budgets. Four settings are derived at the mapped QP:

- **Number of Gaussians before pruning**: a content-agnostic density (3.9 per 1000 pixels at QP 32 and 854×480, doubling every 4.9 QPs down, with a
  number that grows as pixels^0.6) times `qp_overestimate`. [Pruning and densification](#pruning-and-densification) decide how many are kept, so this only needs to be in the
  right range. With `init_std_ref`, the number follows the content instead (see [Initialization](#initialization)).
- **Pruning λ**: `qp_lambda_scale` times HEVC's λ = 0.57 · 2^((QP − 12) / 3).
- **Feature step**: halves every 15 QPs (see [Quantization](#quantization)).
- **Position and scale steps**: below the mapped QP `qp_step_split`, positions take the finer step `qp_low_pos_step`; from it on, scales take
  the coarser step `qp_high_scale_step`. Precise positions pay off at high rates, cheap scales at low ones.

A rate term in the training loss (`rate_weight`, relative to λ) adds the estimated bits of the features and rotations, so that
optimization also trades distortion against rate. Distortion favors luma (see [Color Space](#color-space)). `--qp 0` turns QP rate control off: `num_gaussians` sets the number of Gaussians, and pruning and steps are set explicitly.

| Option | Values | Default | Set by `--qp` | Description |
|---|---|---|---|---|
| `qp` | ≥ 0 | `32` | – | HEVC-like quantization parameter; `0` disables QP rate control |
| `qp_offset` | float | `-2.0` | qp only | Offset of the QP mapping (`0` with `qp_slope 1` derives the settings at the QP itself) |
| `qp_slope` | > 0 | `0.95` | qp only | Slope of the QP mapping |
| `qp_step_split` | ≥ 0 | `26.5` | qp only | Mapped QP (QP 30 with the default mapping) below which positions take `qp_low_pos_step`, and from which scales take `qp_high_scale_step`; `0` keeps `pos_step` and `scale_step` at every QP |
| `qp_low_pos_step` | > 0 | `0.0625` | qp only | Position step in pixels below `qp_step_split` |
| `qp_high_scale_step` | > 0 | `0.0625` | qp only | Scale step in octaves from `qp_step_split` on |
| `qp_overestimate` | > 0 | `1.0` | qp only | Factor on the content-agnostic number of Gaussians before pruning |
| `qp_lambda_scale` | ≥ 0 | `4.0` | qp only | Factor on HEVC's λ for pruning and the rate term; `0` keeps every Gaussian (no pruning or densification) |
| `rate_weight` | ≥ 0 | `0.25` | qp only | Weight of the rate term in the loss, relative to λ; `0` disables it; requires `quant_mode step` |
| `num_gaussians` | int > 0 | `1000` | yes | Number of Gaussians without `--qp` |

### Color Space

By default, the Gaussian features are in YUV space. Metrics and saved images are converted back to RGB. The training
losses, the error of λ pruning, and the error map of densification compare the RGB images of Y, `uv_weight` × U, and `uv_weight` × V: a
luma error counts as in RGB, while a chroma error counts less. This favors luma, which VMAF measures; `uv_weight 1` is the RGB loss.

With `--qp`, the Y and U/V steps are those that give the per-channel error of RGB features at the QP's step, times `y_step_ratio` and
`uv_step_ratio`, so that chroma is quantized 2× coarser by default. The rate term weights the U and V bits by `rate_uv_weight`.

| Option | Values | Default | Set by `--qp` | Description |
|---|---|---|---|---|
| `color_space` | `yuv`, `rgb` | `yuv` | no | Color space of the Gaussian features and losses |
| `uv_weight` | > 0 | `0.25` | no | YUV: weight of chroma in the losses, the pruning error, and the error map of densification; `1` matches RGB |
| `y_step_ratio` | > 0 | `1.0` | qp only | YUV: factor on the Y step that gives the error of RGB features |
| `uv_step_ratio` | > 0 | `2.0` | qp only | YUV: factor on the U and V step that gives the error of RGB features |
| `uv_step_gamma` | float | `-1.0` | no | YUV: `feat_step_gamma` of U and V; negative uses `feat_step_gamma` |
| `rate_uv_weight` | float | `-1.0` | qp only | YUV: weight of the U and V bits in the rate term; negative uses `uv_weight` |

### Initialization

The initial number of gaussians is derived from `--qp` or given by `num_gaussians`. Half of them are placed on the strongest small bright or dark blobs of the target image, isotropic at the blob's size. The others are sampled with a density proportional to the local standard deviation. Each of these is
sized at `init_scale_knn` times the RMS distance to its 3 nearest neighbors, so that sparse Gaussians cover the image from the start, and
elongated along the edges of the target by the coherence of its structure tensor (up to `init_aspect`, at the same area). Features start
at the target color at each Gaussian's position. Gaussians added by [densification](#pruning-and-densification) are shaped the same way.

With `--qp` and `init_std_ref`, each pixel gets a Gaussian independently of the others, at the density of the QP times
(local standard deviation / `init_std_ref`)^`init_std_gamma`, so that images with more detail start with more Gaussians. Fine blobs then
replace a random `init_fine_ratio` of them.

| Option | Values | Default | Set by `--qp` | Description |
|---|---|---|---|---|
| `init_mode` | `local-std`, `gradient`, `random` | `local-std` | no | Position density of the Gaussians that are not on fine blobs: local luma standard deviation, squared image gradient, or uniform |
| `init_std_gamma` | float | `0.8` | no | `local-std`: exponent of the local standard deviation |
| `init_std_ref` | ≥ 0 | `0.0` | no | Local standard deviation at which a pixel gets the density of the QP; `0` uses the content-agnostic number of Gaussians; requires `--qp`, `init_mode local-std`, and `init_random_ratio 0` |
| `init_fine_ratio` | [0, 1) | `0.5` | no | Fraction of the Gaussians placed on fine blobs; `0` disables it |
| `init_random_ratio` | [0, 1] | `0.0` | no | Fraction of the other Gaussians placed uniformly at random instead of by `init_mode` |
| `init_scale_knn` | ≥ 0 | `0.4` | no | Initial size as a factor of the RMS distance to the 3 nearest Gaussians; `0` uses `init_scale` |
| `init_scale` | > 0 | `2.25` | no | Initial size in pixels (with `init_scale_knn 0`) |
| `init_aspect` | ≥ 1 | `4.0` | no | Maximum aspect ratio of initial and added Gaussians along edges; `1` keeps them isotropic |

### Pruning and Densification

Optimization alternates between fitting the Gaussians and changing how many there are. A round runs every `prune_max_interval` steps
over the first `prune_end_ratio` of the budget, so that longer budgets and faster steps get more rounds; if that is shorter than the
interval, a single round runs at its end. With `--qp` (or `prune_lambda` without it), each round:

1. **Prunes** by rate–distortion: every Gaussian is scored by how much the squared error increases without it (leave-one-out, 8-bit
   units, summed over pixels), and removed if that increase is below λ times the average bits per Gaussian. A round removes at most
   `prune_max_ratio` of the Gaussians, as leave-one-out scores ignore that neighbors compensate for each other.
2. **Densifies**, except after the last round: adds `prune_add_ratio` times the remaining number of Gaussians at pixels sampled by the
   error of the current rendering, shaped as at [initialization](#initialization). The next round keeps them only if they pay off.

The number of Gaussians thus shrinks or grows toward the number that λ pays for, from the start number that `--qp` derives. Pruning
ends after the last round, or, with `prune_add_ratio 0`, once a round removes none. Optimization then continues with the kept
Gaussians, and the learning rate decays once by `decay_ratio`: `decay_after_steps` steps after the last round, or at `decay_time_ratio` of
the budget if that comes first. `decay_after_steps 0` decays at `decay_time_ratio` only.

Without `--qp` and `prune_lambda`, the `num_gaussians` Gaussians are kept, without pruning or densification.

| Option | Values | Default | Set by `--qp` | Description |
|---|---|---|---|---|
| `prune_lambda` | ≥ 0 | `0.0` | yes | Squared-error increase per bit below which a Gaussian is removed; without `--qp`, `0` disables pruning |
| `prune_max_ratio` | (0, 1) | `0.125` | no | Maximum fraction of the Gaussians removed per round |
| `prune_add_ratio` | ≥ 0 | `0.125` | no | Gaussians added after each round but the last, as a fraction of the remaining ones; `0` disables densification |
| `prune_max_interval` | int ≥ 1 | `50` | no | Steps between rounds, over the first `prune_end_ratio` of the budget; best values per resolution and budget in [Running](#running-with-the-default-configuration) |
| `prune_end_ratio` | (0, 1] | `0.6667` | no | Fraction of the budget with rounds; one at its end if it is shorter than `prune_max_interval` |
| `add_color_init` | `target`, `residual` | `target` | no | Features of added Gaussians: the target, or the error of the rendered image at the pixel |

### Quantization

With `quant_mode step`, every parameter is rounded to a multiple of a fixed step: positions in pixels, scales in octaves, rotations in
degrees, and features per channel. Optimization renders the quantized parameters with straight-through gradients, so that the Gaussians
adapt to the grid. `--qp` sets the feature steps (in YUV mode, see [Color Space](#color-space)); the geometry steps are fixed.

Optimization uses uniform steps. The saved model and bitstream switch to per-Gaussian steps, which decoders derive from the geometry they
have already decoded, so they cost no side information:

- **Features**: coarser for Gaussians that contribute little to the image.
- **Rotation**: up to 4× coarser for rounder Gaussians, whose orientation matters less.
- **Position**: up to 8× coarser along the pixel axis nearer an elongated Gaussian's major axis. Positions are coded in two stages: coarse
  positions first, refinement bits after the scales and rotations.

`quant_mode minmax` instead spreads 2^bits levels over the range of each attribute, and `none` keeps float32 parameters (the steps then
only estimate the bits for λ pruning, and no bitstream is written).

| Option | Values | Default | Set by `--qp` | Description |
|---|---|---|---|---|
| `quant_mode` | `step`, `minmax`, `none` | `step` | no | Quantization mode; `--qp` requires `step` or `none` |
| `pos_step` | > 0 | `0.125` | no | Position step in pixels; with `--qp` and `qp_step_split`, from that mapped QP on |
| `scale_step` | > 0 | `0.03125` | no | Scale step in octaves; with `--qp` and `qp_step_split`, below that mapped QP |
| `rot_step` | > 0 | `0.703125` | no | Rotation step in degrees; per-Gaussian rotation steps require it to divide 22.5°, per-Gaussian position steps 90° |
| `feat_step` | > 0 | `0.015625` | yes | Feature step (RGB) |
| `y_step` | > 0 | `0.015625` | yes | Y step (YUV) |
| `uv_step` | > 0 | `0.015625` | yes | U and V step (YUV) |
| `feat_step_adapt` | `weight`, `none` | `weight` | no | Per-Gaussian feature steps by the sum of the squared blending weights, or uniform |
| `feat_step_gamma` | float | `0.25` | no | Strength: steps scale as (proxy / its geometric mean)^−γ, snapped to powers of 2^(1/4) in [1/4, 4] |
| `rot_step_adapt` | `aspect`, `none` | `aspect` | no | Per-Gaussian rotation steps by aspect ratio, or uniform |
| `rot_step_aspect` | float | `3.0` | no | Aspect ratio in octaves from which Gaussians keep `rot_step` |
| `rot_step_gamma` | float | `0.5` | no | Exponent on the rotation sensitivity ratio |
| `pos_step_adapt` | `major`, `none` | `major` | no | Per-Gaussian position steps along the major axis with two-stage positions, or uniform |
| `pos_step_gamma` | (0, 2] | `1.0` | no | Exponent on the position sensitivity ratio |
| `pos_bits`, `scale_bits`, `rot_bits`, `feat_bits`, `y_bits`, `uv_bits` | int | `16` | no | `minmax`: bit depth of each attribute (`feat_bits` for RGB, `y_bits` and `uv_bits` for YUV) |

### Entropy Coding

The bitstream stores the Gaussians in Morton (Z-order) order of their positions, so that positions are coded as small gaps between
consecutive Morton codes and Gaussians next to each other in the stream are also close in the image. The other attributes are coded as
residuals of predictions that the decoder repeats from what it has already decoded:

- **Features**: predicted from the nearest earlier Gaussians: Y (or G) from their mean, U from Y and V from U (or R−G and B−G from G) by a
  local linear fit, as in CCLM.
- **Scales**: the sum of the two log-scales predicted from the distances to the nearest Gaussians, as dense regions hold small Gaussians.
- **Rotations**: stored in [−45°, 45°], with the axes swapped where needed (the same ellipse).

rANS codes each stream with a static histogram of hybrid integer tokens (as in JPEG XL), stored in the header. Except in real-time mode,
the encoder decodes the bitstream and checks that it reproduces the quantized parameters.

| Option | Values | Default | Set by `--qp` | Description |
|---|---|---|---|---|
| `bitstream_codec` | `rans`, `none` | `rans` | no | Entropy coder (`none`: no bitstream); requires quantization |
| `feat_prediction` | bool | `true` | no | Code the features as residuals of their prediction |
| `scale_prediction` | bool | `true` | no | `step`: code the scales as residuals of their prediction |
| `color_transform` | `subtract-green`, `none` | `subtract-green` | no | RGB: code R−G, G, B−G; ignored in YUV |

### Speed Improvements

Encoding is bounded by a time budget (`max_time`) rather than a number of steps; pruning rounds and the learning-rate decay happen
at fractions of the budget. `max_steps` sets a budget in steps instead, for runs that do not depend on the speed of the GPU. `--realtime` (default off) skips what an encoder does not need (saved images, extra metrics, periodic evaluation, bitstream
verification), uses fused Adam, charges the budget by wall-clock time without synchronizing every step, and pauses Python's garbage
collection during optimization. At low resolutions on fast GPUs, a step is then limited by the CPU launching about 110 kernels;
`--cuda_graph` (default off) replays each step from a CUDA graph instead, captured again after every pruning or densification round.

| Option | Values | Default | Set by `--qp` | Description |
|---|---|---|---|---|
| `max_time` | > 0 | `4.0` | no | Optimization time budget in seconds; ignored with `max_steps` |
| `max_steps` | int ≥ 0 | `0` | no | Budget in steps instead of `max_time` (which is then ignored), with the same schedule at fractions of it; `0` uses `max_time` |
| `decay_time_ratio` | (0, 1] | `0.8333` | no | Fraction of the budget at which the learning rate decays by `decay_ratio`, unless `decay_after_steps` did so before |
| `decay_after_steps` | int ≥ 0 | `500` | no | Steps after the last pruning round at which the learning rate decays by `decay_ratio`, if that comes before `decay_time_ratio`; `0` leaves only `decay_time_ratio` |
| `pos_lr_px` | > 0 | `1.0` | no | Position learning rate in pixels per step along the longer image side, the same at every resolution |
| `realtime` | bool | `false` | no | Real-time encoding |
| `cuda_graph` | bool | `false` | no | Replay each step from a CUDA graph; requires `realtime`, `quant_mode step` or `none` |
| `warmup` | ≥ 0 | `2.0` | no | With `realtime`: discarded encode of this many seconds before the real one, so that first-use costs (kernel loading, the first graph capture and rounds) stay out of the budget; `0` disables it |
| `max_scale` | ≥ 0 | `0.0` | no | Upper bound of the Gaussian scales in pixels (`0` disables it); large Gaussians slow down rasterization |

## Hybrid 2DGS + HEVC Coder

`hybrid/` codes a video into one HEVC stream: Image-GS codes the I-frame of each GoP, and an HEVC encoder (x265 or NVENC) codes the other
frames, which predict from the render of that I-frame.

```bash
bash hybrid/build_x265.sh  # once: x265 with lossless I-frames, into the active venv
# encode: Image-GS trains on the first frame of each GoP; --qp is both the Image-GS and the HEVC QP; --encoder nvenc replaces x265
python hybrid/encode.py media/uvg/gop/480p/Beauty_60f_step4.yuv beauty.hevc --size 854x480 --gop 30 --qp 32 --realtime --cuda_graph --max_time 4
# decode: rebuilds the HEVC I-frames, after which any HEVC decoder plays the stream
python hybrid/decode.py beauty.hevc beauty.decoded.hevc
ffmpeg -i beauty.decoded.hevc -f rawvideo -pix_fmt yuv420p beauty.yuv
```

The example input holds every 4th frame of the 120 fps UVG footage, played at 30 fps (the frame rate convention of the studies), as
`experiments/gop/gop.py` writes it (`media/uvg/gop/<res>/<seq>_<N>f_step4.yuv`).

The encoder replaces the first frame of each GoP with the render of its Image-GS bitstream, encodes all frames with the HEVC encoder, and
replaces each I-frame's IDR slices with a NAL unit of type 48 (UNSPEC48, which HEVC leaves to applications). That unit holds a byte with
the encoder, the QP, and the intra mode, followed by the bitstream. The decoder renders each bitstream, codes the render losslessly as an
I-frame that fits the stream, and puts that in place of the unit. A stock HEVC decoder skips the unit, so it cannot play the hybrid stream
itself. The decoder needs no run files: the bitstream gives the image size and the coding options, and the other settings keep their defaults.

- **x265** codes the I-frames losslessly and the other frames at their QP, so these predict from the render itself and the stream decodes to
  exactly the encoder's frames. x265 has no option for this (`--lossless` applies to all frames), so `hybrid/build_x265.sh` builds x265 4.2
  with a patch (`hybrid/x265-lossless-idr.patch`) into the active venv; it needs CMake and nasm. The decoder doesn't need x265.
- **NVENC** can't code single frames losslessly either, and can't be patched. As a workaround, it codes the I-frames at QP 0, which differ
  slightly from the renders, so at the decoder the P-frames drift slightly from the encoder's reconstruction until the next I-frame. The
  encoder needs a GPU with NVENC (not A100 or H100), whose generation sets the quality. Before training, it checks on the first frame that
  the decoder can rebuild its I-frames. The decoder doesn't need NVENC.

Both require a render that matches the encoder's bit for bit (tested between an A100 and an RTX 2050).

x265 runs with preset medium and `-tune psnr`, NVENC with preset p4 and `-tune hq`, both with constant QP, a key frame at the start of every
GoP and nowhere else, and without SEI messages.

| Option | Default | Description |
|---|---|---|
| `--size` | | `WIDTHxHEIGHT` of a raw yuv420p input (`.yuv`); other inputs are read with ffmpeg |
| `--gop` | `30` | Frames per GoP |
| `--fps` | `30` | Frame rate written into the stream |
| `--frames` | `0` | Code only the first frames (`0`: all) |
| `--back_and_forth` | off | Run a raw `.yuv` input back and forth until it has `--frames` frames |
| `--live` | off | Finish each I-frame within a GoP's duration, everything included: the training gets the time that the rest leaves, instead of `--max_time`; requires `--realtime` and `--warmup`. The frames reach the HEVC encoder at the frame rate, as from a camera, and the record has each frame's latency (capture to its last byte out of the encoder), also of a second, paced HEVC-only encode |
| `--encoder` | `x265` | HEVC encoder of the frames between the I-frames: `x265` or `nvenc` |
| `--x265_threads` | `0` | Size of x265's thread pool (`0`: x265's default, all CPUs of the machine); changes its speed, not its stream |
| `--x265_preset` | `medium` | x265's preset, also of `--hevc_only`: `ultrafast` to `medium` (others than `medium` with `--intra lossless` only) |
| `--nvenc_preset` | `p4` | NVENC's preset, `p1` (fastest) to `p7` (slowest), also of `--hevc_only` |
| `--structure` | `lowdelay` | `lowdelay` (P-frames only) or `randomaccess` (x265's default B-frames; not with NVENC) |
| `--intra` | `lossless` | `lossless`: lossless I-frames (NVENC: QP 0), so that the other frames predict from (nearly) the render itself; `qp`: x265's usual I-frame QP (QP − 3; not with NVENC), which the decoder repeats with the patched x265 |
| `--bitstreams` | | Comma-separated existing Image-GS bitstreams, one per GoP, instead of training |
| `--runs` | | Directory for the Image-GS runs of the I-frames (default: temporary) |
| `--hevc_out` | | Also write the HEVC encoder's stream, with its own I-frames of the renders |
| `--hevc_only` | | Also encode the video with the HEVC encoder alone (same settings, its own I-frames at QP − 3) into this file, timed like the hybrid encode |
| `--record` | | Write the sizes, the timings (per GoP: warm-up, training, the whole I-frame; HEVC encoder without its waiting for I-frames; mux; with `--live`, the latency of each frame and its median and maximum after the first GoP), and the machine (GPU, driver, CPU, ffmpeg, x265) to this JSON file |

All Image-GS options of `main.py` apply to the I-frames (e.g., `--max_time`, `--realtime`, `--prune_max_interval`).
