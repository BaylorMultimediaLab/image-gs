/*
 * Lossless HEVC I-frame of a yuv420p frame, for the hybrid decoder (hybrid/codec.py): the picture from which the P-frames of a stream predict.
 * Its size does not matter, because it is never sent, so it does without an encoder's search: all coding units have the minimum size of the
 * stream's SPS (8x8 or 16x16) and 8x8 luma transform blocks, or 16x16 ones if the SPS does not let a 16x16 unit split its transform (x265's
 * preset ultrafast), each coding unit uses the best of three intra modes (DC, horizontal, vertical) by the sum of absolute differences, and
 * the prediction residuals are coded as they are (cu_transquant_bypass_flag). The decoded neighbors from which a
 * block predicts are the samples of the frame itself, since the coding is lossless. Independent slices of whole CTU rows are coded in parallel.
 * Section numbers refer to the HEVC specification (ITU-T H.265).
 * Build: pip install compress/csrc --no-build-isolation (from the repository root)
 */
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#ifndef SOURCE_HASH
#define SOURCE_HASH "unknown"
#endif

namespace py = pybind11;

namespace {

constexpr int MAX_SLICES = 8;  // Within the limit of every level
constexpr int INIT_QP = 26;    // Of the slices: sets only the initial state of the contexts
constexpr int LOG2_TU = 3;     // Luma transform blocks where the SPS allows them; their chroma blocks are 4x4
constexpr int NAL_IDR = 19, NAL_PPS = 34;
constexpr int DC = 1, HORIZONTAL = 10, VERTICAL = 26;  // Intra prediction modes
constexpr std::array<int, 3> MODES = {DC, HORIZONTAL, VERTICAL};
enum Scan { DIAGONAL, ROWS, COLUMNS };  // scanIdx (7.4.9.11)

using Bytes = std::vector<uint8_t>;

// The syntax elements of the stream's SPS on which the I-frame depends, and the frame, padded to the coded size
struct Frame {
    std::array<const uint8_t*, 3> planes;
    int width, height, log2_ctu, log2_min_cu, log2_min_tu, log2_max_tu, tu_intra_depth, sps_id;
    bool sao;
};

// ---- Bits and arithmetic coding ----

struct BitWriter {
    Bytes bytes;
    uint32_t current = 0;
    int num_bits = 0;

    void write(uint32_t value, int count) {
        for (int i = count - 1; i >= 0; --i) {
            current = (current << 1) | ((value >> i) & 1);
            if (++num_bits == 8) {
                bytes.push_back(static_cast<uint8_t>(current));
                current = 0;
                num_bits = 0;
            }
        }
    }

    // Exp-Golomb code
    void write_ue(uint32_t value) {
        const int length = 31 - __builtin_clz(value + 1);
        write(0, length);
        write(value + 1, length + 1);
    }

    // Stop bit and alignment
    void finish() {
        write(1, 1);
        while (num_bits > 0) {
            write(0, 1);
        }
    }
};

// Context variables: first index of each syntax element
constexpr int BYPASS_FLAG = 0, SPLIT_CU = 1, PART_MODE = 4, PREV_INTRA = 5, CHROMA_MODE = 6, SPLIT_TU = 7, CBF_LUMA = 10, CBF_CHROMA = 12,
              LAST_X = 16, LAST_Y = 34, CODED_SUB_BLOCK = 52, SIG_COEFF = 56, GREATER1 = 98, GREATER2 = 122, NUM_CONTEXTS = 128;

// Their initialization values for I slices (9.3.2.2)
constexpr uint8_t INIT_VALUES[NUM_CONTEXTS] = {
    154, 139, 141, 157, 184, 184, 63, 153, 138, 138, 111, 141, 94, 138, 182, 154,
    110, 110, 124, 125, 140, 153, 125, 127, 140, 109, 111, 143, 127, 111, 79, 108, 123, 63,
    110, 110, 124, 125, 140, 153, 125, 127, 140, 109, 111, 143, 127, 111, 79, 108, 123, 63,
    91, 171, 134, 141,
    111, 111, 125, 110, 110, 94, 124, 108, 124, 107, 125, 141, 179, 153, 125, 107, 125, 141, 179, 153, 125, 107, 125, 141, 179, 153, 125,
    140, 139, 182, 182, 152, 136, 152, 136, 153, 136, 139, 111, 136, 139, 111,
    140, 92, 137, 138, 140, 152, 138, 139, 153, 74, 149, 92, 139, 107, 122, 152, 140, 179, 166, 182, 140, 227, 122, 197,
    138, 153, 136, 167, 152, 152};

// Range of the less probable symbol per state and quantized range (rangeTabLps)
constexpr uint8_t LPS_RANGE[64][4] = {
    {128, 176, 208, 240}, {128, 167, 197, 227}, {128, 158, 187, 216}, {123, 150, 178, 205}, {116, 142, 169, 195}, {111, 135, 160, 185},
    {105, 128, 152, 175}, {100, 122, 144, 166}, {95, 116, 137, 158}, {90, 110, 130, 150}, {85, 104, 123, 142}, {81, 99, 117, 135},
    {77, 94, 111, 128}, {73, 89, 105, 122}, {69, 85, 100, 116}, {66, 80, 95, 110}, {62, 76, 90, 104}, {59, 72, 86, 99},
    {56, 69, 81, 94}, {53, 65, 77, 89}, {51, 62, 73, 85}, {48, 59, 69, 80}, {46, 56, 66, 76}, {43, 53, 63, 72},
    {41, 50, 59, 69}, {39, 48, 56, 65}, {37, 45, 54, 62}, {35, 43, 51, 59}, {33, 41, 48, 56}, {32, 39, 46, 53},
    {30, 37, 43, 50}, {29, 35, 41, 48}, {27, 33, 39, 45}, {26, 31, 37, 43}, {24, 30, 35, 41}, {23, 28, 33, 39},
    {22, 27, 32, 37}, {21, 26, 30, 35}, {20, 24, 29, 33}, {19, 23, 27, 31}, {18, 22, 26, 30}, {17, 21, 25, 28},
    {16, 20, 23, 27}, {15, 19, 22, 25}, {14, 18, 21, 24}, {14, 17, 20, 23}, {13, 16, 19, 22}, {12, 15, 18, 21},
    {12, 14, 17, 20}, {11, 14, 16, 19}, {11, 13, 15, 18}, {10, 12, 15, 17}, {10, 12, 14, 16}, {9, 11, 13, 15},
    {9, 11, 12, 14}, {8, 10, 12, 14}, {8, 9, 11, 13}, {7, 9, 11, 12}, {7, 9, 10, 12}, {7, 8, 10, 11},
    {6, 8, 9, 11}, {6, 7, 9, 10}, {6, 7, 8, 9}, {2, 2, 2, 2}};

// State after the less probable symbol (transIdxLps)
constexpr uint8_t LPS_STATE[64] = {0,  0,  1,  2,  2,  4,  4,  5,  6,  7,  8,  9,  9,  11, 11, 12, 13, 13, 15, 15, 16, 16,
                                   18, 18, 19, 19, 21, 21, 22, 22, 23, 24, 24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30,
                                   31, 32, 32, 33, 33, 33, 34, 34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63};

// CABAC encoder (9.3.4), which keeps the bytes that a carry can still change (a byte and the run of 0xff after it) out of the output
class ArithmeticCoder {
public:
    explicit ArithmeticCoder(Bytes& out) : out_(out) {
        for (int i = 0; i < NUM_CONTEXTS; ++i) {
            const int slope = (INIT_VALUES[i] >> 4) * 5 - 45, offset = ((INIT_VALUES[i] & 15) << 3) - 16;
            const int state = std::clamp(((slope * INIT_QP) >> 4) + offset, 1, 126);
            mps_[i] = state > 63;
            state_[i] = static_cast<uint8_t>(state > 63 ? state - 64 : 63 - state);
        }
    }

    void encode(int context, bool bin) {
        uint8_t& state = state_[context];
        const uint32_t lps_range = LPS_RANGE[state][(range_ >> 6) & 3];
        range_ -= lps_range;
        if (bin != mps_[context]) {
            const int shift = __builtin_clz(lps_range) - 23;
            low_ = (low_ + range_) << shift;
            range_ = lps_range << shift;
            bits_left_ -= shift;
            if (state == 0) {
                mps_[context] = !mps_[context];
            }
            state = LPS_STATE[state];
        } else {
            state += state < 62;
            if (range_ >= 256) {
                return;
            }
            low_ <<= 1;
            range_ <<= 1;
            --bits_left_;
        }
        write_out();
    }

    // Equiprobable bins: the count (below 32) lowest bits of value
    void encode_bypass(uint32_t value, int count) {
        while (count > 0) {
            const int chunk = std::min(count, 8);
            count -= chunk;
            low_ = (low_ << chunk) + range_ * ((value >> count) & ((1u << chunk) - 1));
            bits_left_ -= chunk;
            write_out();
        }
    }

    // end_of_slice_segment_flag
    void encode_end(bool end) {
        range_ -= 2;
        if (end) {
            low_ = (low_ + range_) << 7;
            range_ = 2 << 7;
            bits_left_ -= 7;
        } else if (range_ < 256) {
            low_ <<= 1;
            range_ <<= 1;
            --bits_left_;
        }
        write_out();
    }

    // Writes the rest after the last bin, with the stop bit and alignment of the slice
    void finish() {
        const bool carry = low_ >> (32 - bits_left_);
        if (num_pending_ > 0) {
            out_.push_back(static_cast<uint8_t>(pending_ + carry));
            out_.insert(out_.end(), num_pending_ - 1, carry ? 0x00 : 0xff);
        }
        low_ -= static_cast<uint32_t>(carry) << (32 - bits_left_);
        BitWriter rest;
        rest.write(low_ >> 8, 24 - bits_left_);
        rest.finish();
        out_.insert(out_.end(), rest.bytes.begin(), rest.bytes.end());
    }

private:
    void write_out() {
        if (bits_left_ >= 12) {
            return;
        }
        const uint32_t lead = low_ >> (24 - bits_left_);
        bits_left_ += 8;
        low_ &= 0xffffffffu >> bits_left_;
        if (lead == 0xff) {
            ++num_pending_;
            return;
        }
        if (num_pending_ > 0) {
            const uint32_t carry = lead >> 8;
            out_.push_back(static_cast<uint8_t>(pending_ + carry));
            out_.insert(out_.end(), num_pending_ - 1, static_cast<uint8_t>(0xff + carry));
        }
        num_pending_ = 1;
        pending_ = lead & 0xff;
    }

    Bytes& out_;
    uint32_t low_ = 0, range_ = 510, pending_ = 0xff;
    int bits_left_ = 23, num_pending_ = 0;  // num_pending_: the pending byte and the 0xff bytes after it
    std::array<uint8_t, NUM_CONTEXTS> state_;
    std::array<bool, NUM_CONTEXTS> mps_;
};

// ---- Residuals ----

struct Position {
    uint8_t x, y;
};

// Coefficient order of a 4x4 sub-block (and sub-block order of a 16x16 block), and sub-block order of an 8x8 block, per scan (6.5.3 to 6.5.5)
constexpr Position SCAN_4X4[3][16] = {
    {{0, 0}, {0, 1}, {1, 0}, {0, 2}, {1, 1}, {2, 0}, {0, 3}, {1, 2}, {2, 1}, {3, 0}, {1, 3}, {2, 2}, {3, 1}, {2, 3}, {3, 2}, {3, 3}},
    {{0, 0}, {1, 0}, {2, 0}, {3, 0}, {0, 1}, {1, 1}, {2, 1}, {3, 1}, {0, 2}, {1, 2}, {2, 2}, {3, 2}, {0, 3}, {1, 3}, {2, 3}, {3, 3}},
    {{0, 0}, {0, 1}, {0, 2}, {0, 3}, {1, 0}, {1, 1}, {1, 2}, {1, 3}, {2, 0}, {2, 1}, {2, 2}, {2, 3}, {3, 0}, {3, 1}, {3, 2}, {3, 3}}};
constexpr Position SCAN_2X2[3][4] = {{{0, 0}, {0, 1}, {1, 0}, {1, 1}}, {{0, 0}, {1, 0}, {0, 1}, {1, 1}}, {{0, 0}, {0, 1}, {1, 0}, {1, 1}}};

// Contexts of sig_coeff_flag (9.3.4.2.5), by row and column: in 4x4 blocks, and in the sub-blocks of larger blocks by which of the sub-blocks to
// the right (1) and below (2) are coded
constexpr uint8_t SIG_CONTEXT_4X4[16] = {0, 1, 4, 5, 2, 3, 4, 5, 6, 6, 8, 8, 7, 7, 8, 8};
constexpr uint8_t SIG_CONTEXT[4][16] = {{2, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0},
                                        {2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0},
                                        {2, 1, 0, 0, 2, 1, 0, 0, 2, 1, 0, 0, 2, 1, 0, 0},
                                        {2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2}};

// last_sig_coeff_x_prefix or last_sig_coeff_y_prefix of a position below 16; above 3, (prefix >> 1) - 1 suffix bits follow
int last_prefix(int position) {
    return position < 4 ? position : position < 8 ? 4 + (position - 4) / 2 : 6 + (position - 8) / 4;
}

void encode_last_prefix(ArithmeticCoder& coder, int first_context, int log2_size, bool chroma, int prefix) {
    const int offset = first_context + (chroma ? 15 : 3 * (log2_size - 2) + ((log2_size - 1) >> 2));
    const int shift = chroma ? log2_size - 2 : (log2_size + 1) >> 2;
    for (int i = 0; i < prefix; ++i) {
        coder.encode(offset + (i >> shift), true);
    }
    if (prefix < 2 * log2_size - 1) {
        coder.encode(offset + (prefix >> shift), false);
    }
}

// coeff_abs_level_remaining (9.3.3.11)
void encode_remaining(ArithmeticCoder& coder, uint32_t value, int rice) {
    if (value < (3u << rice)) {
        const int prefix = static_cast<int>(value >> rice);
        coder.encode_bypass((1u << (prefix + 1)) - 2, prefix + 1);
        coder.encode_bypass(value & ((1u << rice) - 1), rice);
        return;
    }
    value -= 3u << rice;
    int length = rice;
    while (value >= (1u << length)) {
        value -= 1u << length++;
    }
    coder.encode_bypass((1u << (4 + length - rice)) - 2, 4 + length - rice);
    coder.encode_bypass(value, length);
}

// residual_coding (7.3.8.11) of a block of 4x4 (log2_size 2) to 16x16 (4) residuals, at least one of them nonzero; 16x16 blocks have the
// diagonal scan
void encode_residual(ArithmeticCoder& coder, const int16_t* residual, int log2_size, Scan scan, bool chroma) {
    const int size = 1 << log2_size, side = size / 4, num_blocks = side * side;  // Sub-blocks of 4x4
    const Position* block_scan = log2_size == 4 ? SCAN_4X4[scan] : SCAN_2X2[scan];
    int16_t levels[16][16];
    uint32_t significant[16] = {};  // One bit per scan position
    bool coded[4][4] = {};          // By row and column
    int last_block = 0;
    for (int block = 0; block < num_blocks; ++block) {
        const auto [block_x, block_y] = block_scan[block];
        const int16_t* corner = residual + 4 * (block_y * size + block_x);
        for (int i = 0; i < 16; ++i) {
            levels[block][i] = corner[SCAN_4X4[scan][i].y * size + SCAN_4X4[scan][i].x];
            significant[block] |= static_cast<uint32_t>(levels[block][i] != 0) << i;
        }
        if (significant[block]) {
            coded[block_y][block_x] = true;
            last_block = block;
        }
    }
    const int last_index = 31 - __builtin_clz(significant[last_block]);

    int last_x = 4 * block_scan[last_block].x + SCAN_4X4[scan][last_index].x;
    int last_y = 4 * block_scan[last_block].y + SCAN_4X4[scan][last_index].y;
    if (scan == COLUMNS) {
        std::swap(last_x, last_y);
    }
    encode_last_prefix(coder, LAST_X, log2_size, chroma, last_prefix(last_x));
    encode_last_prefix(coder, LAST_Y, log2_size, chroma, last_prefix(last_y));
    for (const int position : {last_x, last_y}) {
        const int prefix = last_prefix(position), length = (prefix >> 1) - 1;
        if (prefix > 3) {
            coder.encode_bypass(position - ((2 + (prefix & 1)) << length), length);
        }
    }

    int greater1_context = 1;
    for (int block = last_block; block >= 0; --block) {
        const auto [block_x, block_y] = block_scan[block];
        const bool right = block_x + 1 < side && coded[block_y][block_x + 1], below = block_y + 1 < side && coded[block_y + 1][block_x];
        const int neighbors = right | below << 1;
        bool infer_first = false;  // The first coefficient is significant if no other one of the coded sub-block is
        if (block < last_block && block > 0) {
            coder.encode(CODED_SUB_BLOCK + (neighbors != 0) + (chroma ? 2 : 0), significant[block] != 0);
            if (!significant[block]) {
                continue;
            }
            infer_first = true;
        }
        for (int i = block == last_block ? last_index - 1 : 15; i >= 0; --i) {
            if (i == 0 && infer_first) {
                break;
            }
            const int at = 4 * SCAN_4X4[scan][i].y + SCAN_4X4[scan][i].x;
            int context = SIG_COEFF + (chroma ? 27 : 0);
            if (log2_size == 2) {
                context += SIG_CONTEXT_4X4[at];
            } else if (block > 0 || i > 0) {
                context += SIG_CONTEXT[neighbors][at] + (chroma ? (log2_size == 3 ? 9 : 12)
                                                                  : (block > 0 ? 3 : 0) + (log2_size == 3 ? (scan == DIAGONAL ? 9 : 15) : 21));
            }
            const bool is_significant = (significant[block] >> i) & 1;
            coder.encode(context, is_significant);
            infer_first = infer_first && !is_significant;
        }
        if (!significant[block]) {
            continue;
        }

        int magnitudes[16], count = 0;
        uint32_t signs = 0;
        for (int i = 15; i >= 0; --i) {
            if ((significant[block] >> i) & 1) {
                magnitudes[count++] = std::abs(levels[block][i]);
                signs = (signs << 1) | (levels[block][i] < 0);
            }
        }
        const int context_set = (block == 0 || chroma ? 0 : 2) + (greater1_context == 0);
        greater1_context = 1;
        int first_greater1 = -1;
        for (int i = 0; i < std::min(count, 8); ++i) {
            const bool greater1 = magnitudes[i] > 1;
            coder.encode(GREATER1 + 4 * context_set + greater1_context + (chroma ? 16 : 0), greater1);
            if (greater1) {
                greater1_context = 0;
                if (first_greater1 < 0) {
                    first_greater1 = i;
                }
            } else if (greater1_context > 0 && greater1_context < 3) {
                ++greater1_context;
            }
        }
        if (first_greater1 >= 0) {
            coder.encode(GREATER2 + context_set + (chroma ? 4 : 0), magnitudes[first_greater1] > 2);
        }
        coder.encode_bypass(signs, count);
        int rice = 0;
        for (int i = 0; i < count; ++i) {
            // The magnitudes from base on need a remainder: the flags above tell the smaller ones apart
            const int base = i >= 8 ? 1 : i > first_greater1 ? 2 : 3;
            if (magnitudes[i] >= base) {
                encode_remaining(coder, static_cast<uint32_t>(magnitudes[i] - base), rice);
                if (magnitudes[i] > (3 << rice)) {
                    rice = std::min(rice + 1, 4);
                }
            }
        }
    }
}

// ---- Prediction ----

// Residual of the N x N block at samples, predicted with the mode (8.4.4.2); returns the sum of its magnitudes. Unavailable neighbors (has_left,
// has_top) take the value of the nearest available one, or 128
template <int N>
int predict(const uint8_t* samples, int stride, bool has_left, bool has_top, int mode, bool luma, int16_t* residual) {
    uint8_t left[N], top[N], prediction[N * N];
    for (int i = 0; i < N; ++i) {
        left[i] = has_left ? samples[i * stride - 1] : has_top ? samples[-stride] : 128;
        top[i] = has_top ? samples[i - stride] : has_left ? samples[-1] : 128;
    }
    const uint8_t corner = has_left && has_top ? samples[-stride - 1] : has_top ? samples[-stride] : has_left ? samples[-1] : 128;
    if (mode == DC) {
        int sum = N;
        for (int i = 0; i < N; ++i) {
            sum += left[i] + top[i];
        }
        const int mean = sum / (2 * N);
        std::memset(prediction, mean, N * N);
        if (luma) {
            for (int i = 1; i < N; ++i) {
                prediction[i] = static_cast<uint8_t>((top[i] + 3 * mean + 2) >> 2);
                prediction[i * N] = static_cast<uint8_t>((left[i] + 3 * mean + 2) >> 2);
            }
            prediction[0] = static_cast<uint8_t>((left[0] + 2 * mean + top[0] + 2) >> 2);
        }
    } else if (mode == VERTICAL) {
        for (int y = 0; y < N; ++y) {
            std::memcpy(prediction + y * N, top, N);
            if (luma) {
                prediction[y * N] = static_cast<uint8_t>(std::clamp(top[0] + ((left[y] - corner) >> 1), 0, 255));
            }
        }
    } else {
        for (int y = 0; y < N; ++y) {
            std::memset(prediction + y * N, left[y], N);
        }
        for (int x = 0; luma && x < N; ++x) {
            prediction[x] = static_cast<uint8_t>(std::clamp(left[0] + ((top[x] - corner) >> 1), 0, 255));
        }
    }
    int sum = 0;
    for (int y = 0; y < N; ++y) {
        for (int x = 0; x < N; ++x) {
            const int difference = samples[y * stride + x] - prediction[y * N + x];
            residual[y * N + x] = static_cast<int16_t>(difference);
            sum += std::abs(difference);
        }
    }
    return sum;
}

// ---- Slices ----

// An independent slice of the CTU rows first_row to end_row - 1, as a NAL unit without start code and emulation prevention
class Slice {
public:
    Slice(const Frame& frame, int first_row, int end_row)
        : frame_(frame), first_row_(first_row), end_row_(end_row), top_(first_row << frame.log2_ctu), modes_stride_(frame.width >> frame.log2_min_cu),
          modes_(modes_stride_ * (frame.height >> frame.log2_min_cu), DC), coder_(bytes_) {}

    Bytes encode() {
        const int columns = (frame_.width + (1 << frame_.log2_ctu) - 1) >> frame_.log2_ctu;
        const int rows = (frame_.height + (1 << frame_.log2_ctu) - 1) >> frame_.log2_ctu;
        BitWriter header;
        header.write(NAL_IDR << 9 | 1, 16);
        header.write(first_row_ == 0, 1);  // first_slice_segment_in_pic_flag
        header.write(0, 1);                // no_output_of_prior_pics_flag
        header.write_ue(0);                // slice_pic_parameter_set_id
        if (first_row_ > 0) {
            header.write(first_row_ * columns, 32 - __builtin_clz(rows * columns - 1));  // slice_segment_address
        }
        header.write_ue(2);  // slice_type: I
        if (frame_.sao) {
            header.write(0, 2);  // slice_sao_luma_flag, slice_sao_chroma_flag
        }
        header.write_ue(0);  // slice_qp_delta
        header.finish();
        bytes_.reserve(frame_.width * ((end_row_ - first_row_) << frame_.log2_ctu) / 2);
        bytes_ = header.bytes;
        for (int row = first_row_; row < end_row_; ++row) {
            for (int column = 0; column < columns; ++column) {
                encode_tree(column << frame_.log2_ctu, row << frame_.log2_ctu, frame_.log2_ctu);
                coder_.encode_end(row == end_row_ - 1 && column == columns - 1);
            }
        }
        coder_.finish();
        return std::move(bytes_);
    }

private:
    // coding_quadtree, always split down to the minimum size
    void encode_tree(int x, int y, int log2_size) {
        if (x >= frame_.width || y >= frame_.height) {
            return;
        }
        if (log2_size == frame_.log2_min_cu) {
            encode_unit(x, y);
            return;
        }
        const int size = 1 << log2_size;
        if (x + size <= frame_.width && y + size <= frame_.height) {
            coder_.encode(SPLIT_CU + (x > 0) + (y > top_), true);  // The neighbors in the slice are split deeper
        }
        for (const auto& [right, down] : {Position{0, 0}, Position{1, 0}, Position{0, 1}, Position{1, 1}}) {
            encode_tree(x + right * size / 2, y + down * size / 2, log2_size - 1);
        }
    }

    // coding_unit: 2Nx2N, with one transform block of its size, or four of 8x8 if it is 16x16 and the SPS allows (or forces) the split
    void encode_unit(int x, int y) {
        const int log2_size = frame_.log2_min_cu;
        const bool split = log2_size > LOG2_TU && (log2_size > frame_.log2_max_tu || (frame_.tu_intra_depth > 0 && log2_size > frame_.log2_min_tu));
        const int log2_tu = split ? LOG2_TU : log2_size, tu = 1 << log2_tu, num_blocks = split ? 4 : 1;
        alignas(32) int16_t luma[MODES.size()][256], chroma[2][64];  // The transform blocks one after another
        int costs[MODES.size()] = {};
        for (int block = 0; block < num_blocks; ++block) {
            const int block_x = x + tu * (block & 1), block_y = y + tu * (block >> 1);
            const uint8_t* samples = frame_.planes[0] + block_y * frame_.width + block_x;
            for (size_t i = 0; i < MODES.size(); ++i) {
                int16_t* residual = luma[i] + block * tu * tu;
                costs[i] += log2_tu == LOG2_TU ? predict<8>(samples, frame_.width, block_x > 0, block_y > top_, MODES[i], true, residual)
                                               : predict<16>(samples, frame_.width, block_x > 0, block_y > top_, MODES[i], true, residual);
            }
        }
        const size_t best = std::min_element(costs, costs + MODES.size()) - costs;
        const int mode = MODES[best];
        // The scan of 8x8 luma and 4x4 chroma blocks depends on the mode, that of larger ones does not (7.4.9.11)
        const Scan scan = log2_tu > LOG2_TU ? DIAGONAL : mode == HORIZONTAL ? COLUMNS : mode == VERTICAL ? ROWS : DIAGONAL;

        coder_.encode(BYPASS_FLAG, true);
        coder_.encode(PART_MODE, true);
        encode_mode(x, y, mode);
        coder_.encode(CHROMA_MODE, false);  // The luma mode

        // transform_tree: the coded block flags of the chroma blocks, first for the unit, then for each of four transform blocks
        bool coded[2][4], any_coded[2] = {};
        const int stride = frame_.width / 2, chroma_tu = tu / 2;
        for (int plane = 0; plane < 2; ++plane) {
            for (int block = 0; block < num_blocks; ++block) {
                const int block_x = x / 2 + chroma_tu * (block & 1), block_y = y / 2 + chroma_tu * (block >> 1);
                const uint8_t* samples = frame_.planes[plane + 1] + block_y * stride + block_x;
                int16_t* residual = chroma[plane] + block * chroma_tu * chroma_tu;
                coded[plane][block] = (chroma_tu == 4 ? predict<4>(samples, stride, block_x > 0, block_y > top_ / 2, mode, false, residual)
                                                      : predict<8>(samples, stride, block_x > 0, block_y > top_ / 2, mode, false, residual)) > 0;
                any_coded[plane] |= coded[plane][block];
            }
        }
        encode_split(log2_size, 0, split);
        coder_.encode(CBF_CHROMA, any_coded[0]);
        coder_.encode(CBF_CHROMA, any_coded[1]);
        for (int block = 0; block < num_blocks; ++block) {
            if (split) {
                encode_split(LOG2_TU, 1, false);
                for (int plane = 0; plane < 2; ++plane) {
                    if (any_coded[plane]) {
                        coder_.encode(CBF_CHROMA + 1, coded[plane][block]);
                    }
                }
            }
            const int16_t* residual = luma[best] + block * tu * tu;
            const bool luma_coded = std::any_of(residual, residual + tu * tu, [](int16_t value) { return value != 0; });
            coder_.encode(CBF_LUMA + !split, luma_coded);
            if (luma_coded) {
                encode_residual(coder_, residual, log2_tu, scan, false);
            }
            for (int plane = 0; plane < 2; ++plane) {
                if (coded[plane][block]) {
                    encode_residual(coder_, chroma[plane] + block * chroma_tu * chroma_tu, log2_tu - 1, scan, true);
                }
            }
        }
    }

    // split_transform_flag, unless the SPS implies it
    void encode_split(int log2_size, int depth, bool split) {
        if (log2_size <= frame_.log2_max_tu && log2_size > frame_.log2_min_tu && depth < frame_.tu_intra_depth) {
            coder_.encode(SPLIT_TU + 5 - log2_size, split);
        }
    }

    // The luma mode of the unit, given the modes of the units to the left and above, the latter only in the same CTU (8.4.2)
    void encode_mode(int x, int y, int mode) {
        const int index = (y >> frame_.log2_min_cu) * modes_stride_ + (x >> frame_.log2_min_cu);
        const int left = x > 0 ? modes_[index - 1] : DC;
        const int above = y & ((1 << frame_.log2_ctu) - 1) ? modes_[index - modes_stride_] : DC;
        modes_[index] = static_cast<uint8_t>(mode);
        std::array<int, 3> candidates = {left, above, 0};  // 0: planar, which no unit uses
        if (left == above) {
            candidates = left == DC ? std::array<int, 3>{0, DC, VERTICAL} : std::array<int, 3>{left, 2 + (left + 29) % 32, 2 + (left - 1) % 32};
        }
        const auto candidate = std::find(candidates.begin(), candidates.end(), mode);
        coder_.encode(PREV_INTRA, candidate != candidates.end());
        if (candidate != candidates.end()) {
            const int position = static_cast<int>(candidate - candidates.begin());
            coder_.encode_bypass(position == 0 ? 0 : position + 1, position == 0 ? 1 : 2);
        } else {
            coder_.encode_bypass(mode - static_cast<int>(std::count_if(candidates.begin(), candidates.end(),
                                                                       [mode](int other) { return other < mode; })), 5);
        }
    }

    const Frame& frame_;
    const int first_row_, end_row_, top_, modes_stride_;
    std::vector<uint8_t> modes_;  // Luma mode of each coding unit
    Bytes bytes_;
    ArithmeticCoder coder_;
};

// PPS 0 of the I-frame: lossless coding units (transquant_bypass_enabled_flag) and no deblocking
Bytes parameter_set(int sps_id) {
    BitWriter writer;
    writer.write(NAL_PPS << 9 | 1, 16);
    writer.write_ue(0);  // pps_pic_parameter_set_id
    writer.write_ue(sps_id);
    writer.write(0, 7);  // dependent slices, output_flag_present, num_extra_slice_header_bits (3), sign data hiding, cabac_init_present
    writer.write_ue(0);  // num_ref_idx_l0_default_active_minus1
    writer.write_ue(0);  // num_ref_idx_l1_default_active_minus1
    writer.write_ue(0);  // init_qp_minus26
    writer.write(0, 3);  // constrained_intra_pred, transform_skip_enabled, cu_qp_delta_enabled
    writer.write_ue(0);  // pps_cb_qp_offset
    writer.write_ue(0);  // pps_cr_qp_offset
    writer.write(0, 3);  // slice_chroma_qp_offsets_present, weighted_pred, weighted_bipred
    writer.write(1, 1);  // transquant_bypass_enabled_flag
    writer.write(0, 3);  // tiles_enabled, entropy_coding_sync_enabled, pps_loop_filter_across_slices_enabled
    writer.write(1, 1);  // deblocking_filter_control_present_flag
    writer.write(0, 1);  // deblocking_filter_override_enabled_flag
    writer.write(1, 1);  // pps_deblocking_filter_disabled_flag
    writer.write(0, 2);  // pps_scaling_list_data_present, lists_modification_present
    writer.write_ue(0);  // log2_parallel_merge_level_minus2
    writer.write(0, 2);  // slice_segment_header_extension_present, pps_extension_present
    writer.finish();
    return writer.bytes;
}

// Appends a NAL unit with its start code and emulation prevention (7.3.1.1)
void append_unit(std::string& stream, const Bytes& unit) {
    stream.append("\0\0\0\1", 4);
    int zeros = 0;
    for (const uint8_t byte : unit) {
        if (zeros >= 2 && byte <= 3) {
            stream.push_back(3);
            zeros = 0;
        }
        stream.push_back(static_cast<char>(byte));
        zeros = byte == 0 ? zeros + 1 : 0;
    }
}

// PPS and IDR slices (Annex B) of the yuv420p frame of the coded size, for an SPS with the given syntax elements (8-bit 4:2:0, without PCM)
py::bytes encode_iframe(const py::bytes& samples, int width, int height, int log2_ctu, int log2_min_cu, int log2_min_tu, int log2_max_tu,
                        int tu_intra_depth, bool sao, int sps_id) {
    const std::string_view view = samples;
    const int unit = 1 << log2_min_cu;
    if (width <= 0 || height <= 0 || width % unit || height % unit || view.size() != static_cast<size_t>(width) * height * 3 / 2) {
        throw py::value_error("The frame must be yuv420p of the coded size, a multiple of the minimum coding unit");
    }
    if (log2_min_cu != LOG2_TU && log2_min_cu != LOG2_TU + 1) {
        throw py::value_error("The I-frame writer needs coding units of 8x8 or 16x16, but the SPS has a minimum of " + std::to_string(unit));
    }
    std::string stream;
    {
        py::gil_scoped_release release;
        const uint8_t* luma = reinterpret_cast<const uint8_t*>(view.data());
        const size_t luma_size = static_cast<size_t>(width) * height;
        const Frame frame{{luma, luma + luma_size, luma + luma_size + luma_size / 4}, width, height, log2_ctu, log2_min_cu, log2_min_tu,
                          log2_max_tu, tu_intra_depth, sps_id, sao};
        const int rows = (height + (1 << log2_ctu) - 1) >> log2_ctu, num_slices = std::min(rows, MAX_SLICES);
        std::vector<Bytes> slices(num_slices);
        std::vector<std::thread> threads;
        for (int i = 0; i < num_slices; ++i) {
            threads.emplace_back([&, i] { slices[i] = Slice(frame, rows * i / num_slices, rows * (i + 1) / num_slices).encode(); });
        }
        for (std::thread& thread : threads) {
            thread.join();
        }
        append_unit(stream, parameter_set(sps_id));
        for (const Bytes& slice : slices) {
            append_unit(stream, slice);
        }
    }
    return py::bytes(stream);
}

}  // namespace

PYBIND11_MODULE(igs_iframe, module) {
    module.doc() = "Lossless HEVC I-frames for the hybrid decoder (see hybrid/codec.py)";
    module.attr("SOURCE_HASH") = SOURCE_HASH;
    module.def("encode_iframe", &encode_iframe, py::arg("samples"), py::arg("width"), py::arg("height"), py::arg("log2_ctu"),
               py::arg("log2_min_cu"), py::arg("log2_min_tu"), py::arg("log2_max_tu"), py::arg("tu_intra_depth"), py::arg("sao"),
               py::arg("sps_id"));
}
