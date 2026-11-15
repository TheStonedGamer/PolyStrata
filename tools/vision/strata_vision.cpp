// tools/vision/strata_vision.cpp - the image half of Strata's multimodal path.
//
// Turns an image into the embeddings the text model reads in place of its <|image_pad|> tokens, with llama.cpp's
// mtmd library and the model's mmproj file (vision encoder + projector).  The engine does the rest: it places the
// rows at the image's pad tokens and gives them their 2-D M-RoPE positions (see --serve GENI in generate.cpp, and
// src/poly/main.cpp for the models strata-poly runs).
//
//   strata-vision --mmproj <mmproj.gguf> --model <text model .gguf, first split> [--gpu] [--threads N]
//                 [--max-tokens N] [--min-tokens N] [--flash-attn on|off|auto]
//                 [--max-frames N] [--video-fps F] [--ffmpeg-bin-dir DIR]
// Flash attention defaults to auto, and to off on the CPU when ggml is built with AVX-512 (see main).
// A video is read with mtmd's helper, which runs ffmpeg and ffprobe: they are looked for in PATH, or in
// --ffmpeg-bin-dir when it is given.  Frames are sampled at --video-fps (default 4, the file's own when <= 0), at
// most --max-frames of them.
//
// Resident: prints "READY <n_embd>", then per stdin line
//   ENC <image path> <output path>   ->  "OK <n_tokens> <nx> <ny> <ms>"  or  "ERR <message>"
//   VENC <video path> <output path>  ->  the same answer for the whole video group (n_tokens = its rows)
//   QUIT
// The output file is one or more records  int32 {0x31455653 'SVE1', n_tokens, nx, ny, n_embd}  then
// float32 [n_tokens][n_embd], row i at grid position (x = i % nx, y = i / nx), in prompt order: one record for a
// whole picture, or one per tile plus its text separators for a picture the encoder splits (MiniCPM-V 4.7).
// A record that has deepstack levels, or that is a video group, uses 'SVV1' with 2 more fields after n_embd: the
// frame blocks it has and the level count.  Its rows are the main path, then one block of n_tokens rows for each
// level.  A picture of a model with deepstack (Qwen3-VL) writes 'SVV1' with 1 frame; a video group is one record
// for the whole video, so the engine can give each row the frame it belongs to on its time axis.
// The text model is opened vocab-only (no weights).
#include "ggml-cpu.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <array>
#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

void quiet_log(ggml_log_level level, const char* text, void*) {
    if (level >= GGML_LOG_LEVEL_WARN) std::fputs(text, stderr);
}

// One record: the main path, then the encoder's deepstack levels when it has them.  A group with no levels keeps
// the 'SVE1' header every engine has always read, so an encoder built for another model writes byte for byte what
// it used to; a video group, or a picture of a model with deepstack (Qwen3-VL), writes 'SVV1' with the frame count
// and the level count after the width.  The row width the encoder gives is n_embd * (1 + levels), which the old
// writer read as plain n_embd - so a Qwen3-VL picture was misaligned past its first row.
bool write_record(std::FILE* f, const float* embd, int width, int n_embd, int rows, int nx, int ny, int frames,
                  int levels) {
    if (levels) {
        const int32_t hdr[7] = {0x31565653, rows, nx, ny, n_embd, frames, levels};
        if (std::fwrite(hdr, sizeof hdr, 1, f) != 1) return false;
    } else {
        const int32_t hdr[5] = {0x31455653, rows, nx, ny, n_embd};
        if (std::fwrite(hdr, sizeof hdr, 1, f) != 1) return false;
    }
    const size_t count = (size_t) rows * n_embd;
    if (std::fwrite(embd, sizeof(float), count, f) != count) return false;
    for (int l = 0; l < levels; ++l) {
        for (int t = 0; t < rows; ++t)
            if (std::fwrite(embd + (size_t) t * width + (size_t) (1 + l) * n_embd, sizeof(float), n_embd, f) != n_embd)
                return false;
    }
    return true;
}

#ifdef MTMD_VIDEO
// A video's frames, decoded with ffmpeg through mtmd's helper: each frame is a grid of patches, and a model that
// merges frames (Qwen3-VL, 2 at a time) makes one block of rows for each pair.  The whole group is one record, so
// the engine can give each row the frame it belongs to on its time axis (see src/poly/qwen3vlmoe.cpp).
// `buf` is the encoder's output for the group, in the layout write_record reads: rows of width floats.
bool encode_video(mtmd_context* ctx, const char* media, int max_frames, double fps, const std::string& bin_dir,
                  int n_embd, int levels, std::vector<float>& buf, int& rows, int& nx, int& ny, int& blocks,
                  std::string& err) {
    if (!mtmd_helper_support_video(ctx)) { err = "this build of strata-vision has no video support"; return false; }
    mtmd_helper_video_init_params vp = mtmd_helper_video_init_params_default();
    vp.fps_target = (float) fps;
    vp.timestamp_interval_ms = 0;   // no timestamp text between the frames: the record is the video's rows only
    vp.ffmpeg_bin_dir = bin_dir.empty() ? nullptr : bin_dir.c_str();
    mtmd_helper_video* v = mtmd_helper_video_init(ctx, media, vp);
    if (!v) { err = "cannot open the video with ffprobe (is ffmpeg on the path, or --ffmpeg-bin-dir?)"; return false; }
    std::vector<const mtmd_bitmap*> frames;
    std::vector<mtmd_bitmap*> owned;
    while ((int) frames.size() < max_frames) {
        mtmd_bitmap* bm = nullptr;
        char* text = nullptr;
        const int32_t got = mtmd_helper_video_read_next(v, &bm, &text);
        if (text) std::free(text);
        if (got == -1) break;
        if (got == -2) { if (bm) mtmd_bitmap_free(bm); err = "ffmpeg stopped reading the video"; break; }
        if (!bm) continue;
        owned.push_back(bm);
        frames.push_back(bm);
    }
    mtmd_helper_video_free(v);
    if (err.empty() && frames.empty()) err = "the video has no frames";
    bool ok = err.empty();
    if (ok) {
        std::string prompt;
        for (size_t i = 0; i < frames.size(); ++i) prompt += mtmd_default_marker();
        mtmd_input_text txt{prompt.c_str(), prompt.size(), false, true};
        mtmd_input_chunks* chunks = mtmd_input_chunks_init();
        if (mtmd_tokenize(ctx, chunks, &txt, frames.data(), frames.size()) != 0) err = "the video could not be preprocessed";
        for (size_t c = 0; ok && c < mtmd_input_chunks_size(chunks); ++c) {
            const mtmd_input_chunk* ch = mtmd_input_chunks_get(chunks, c);
            if (mtmd_input_chunk_get_type(ch) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
            if (mtmd_encode_chunk(ctx, ch) != 0) { err = "the vision encoder failed"; break; }
            const int n = (int) mtmd_input_chunk_get_n_tokens(ch);
            const mtmd_decoder_pos last = mtmd_image_tokens_get_decoder_pos(mtmd_input_chunk_get_tokens_image(ch), 0,
                                                                            (size_t) n - 1);
            const int gx = (int) last.x + 1, gy = (int) last.y + 1;
            if (blocks == 0) { nx = gx; ny = gy; }
            else if (gx != nx || gy != ny) { err = "the frames have different grids"; break; }
            const float* embd = mtmd_get_output_embd(ctx);
            buf.insert(buf.end(), embd, embd + (size_t) n * (size_t) n_embd * (1 + levels));
            ++blocks;
        }
        mtmd_input_chunks_free(chunks);
        rows = blocks ? (int) buf.size() / (n_embd * (1 + levels)) : 0;
    }
    for (mtmd_bitmap* bm : owned) mtmd_bitmap_free(bm);
    return err.empty();
}
#endif

// "ENC <image> <out>" and "VENC <video> <out>": paths may contain spaces, so the media path ends at the last " "
// before the output path; the server always writes paths without spaces, but a user calling the tool by hand might
// not.  `video` is set when the line asked for a video group.
bool parse_enc(const std::string& line, std::string& media, std::string& out, bool& video) {
    video = line.rfind("VENC ", 0) == 0;
    if (!video && line.rfind("ENC ", 0) != 0) return false;
    const std::string rest = line.substr(video ? 5 : 4);
    const size_t sp = rest.rfind(' ');
    if (sp == std::string::npos || sp == 0) return false;
    media = rest.substr(0, sp);
    out = rest.substr(sp + 1);
    return !media.empty() && !out.empty();
}

}  // namespace

int main(int argc, char** argv) {
    std::string mmproj, model;
    bool gpu = false;
    int threads = 0, max_tokens = 0, min_tokens = 0, max_frames = 64;
    double fps = 4.0;
    std::string ffmpeg_dir;
    llama_flash_attn_type fa = LLAMA_FLASH_ATTN_TYPE_AUTO;
    bool fa_given = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--mmproj") mmproj = next();
        else if (a == "--model") model = next();
        else if (a == "--gpu") gpu = true;
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--max-tokens") max_tokens = std::atoi(next().c_str());
        else if (a == "--min-tokens") min_tokens = std::atoi(next().c_str());   // mtmd image_min_tokens (#767)
        else if (a == "--max-frames") max_frames = std::atoi(next().c_str());   // a video group's frames, 0 for all
        else if (a == "--video-fps") fps = std::atof(next().c_str());            // mtmd's video helper, <= 0 = the file's own
        else if (a == "--ffmpeg-bin-dir") ffmpeg_dir = next();                   // where ffmpeg/ffprobe are, else PATH
        else if (a == "--flash-attn") {   // FA keeps K and V in FP16; off = the attention in FP32
            const std::string v = next();
            fa = v == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED : v == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                                                                        : LLAMA_FLASH_ATTN_TYPE_AUTO;
            fa_given = true;
        }
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (mmproj.empty() || model.empty()) {
        std::fprintf(stderr, "usage: strata-vision --mmproj <mmproj.gguf> --model <model.gguf> [--gpu] [--threads N] "
                             "[--max-tokens N] [--min-tokens N] [--flash-attn on|off|auto] "
                             "[--max-frames N] [--video-fps F] [--ffmpeg-bin-dir DIR]\n");
        return 2;
    }
    // On the CPU the GPU stays unseen: a CUDA build otherwise opens a context there (measured: 0.4-0.7 GB of VRAM,
    // 150-260 expert slots less for the engine beside it).  Before anything reaches the CUDA runtime.
    if (!gpu) {
#ifdef _WIN32
        _putenv_s("CUDA_VISIBLE_DEVICES", "-1");
#else
        setenv("CUDA_VISIBLE_DEVICES", "-1", 1);
#endif
    }
    llama_log_set(quiet_log, nullptr);
    mtmd_helper_log_set(quiet_log, nullptr);
    llama_backend_init();

    const auto load_t0 = std::chrono::steady_clock::now();
#if !defined(_WIN32) && !defined(__APPLE__)   // macOS has no posix_fadvise
    // ask the OS for the projector file up front (128 KiB steps) so the loader's sequential reads find it cached;
    // STRATA_READ_AHEAD=0 turns it off, as in the engine
    if (const char* ra = std::getenv("STRATA_READ_AHEAD"); ra == nullptr || std::atoi(ra) != 0) {
        const int fd = open(mmproj.c_str(), O_RDONLY);
        if (fd >= 0) {
            const off_t n = lseek(fd, 0, SEEK_END);
            for (off_t at = 0; at < n; at += (off_t) (128 << 10))
                (void) posix_fadvise(fd, at, std::min<off_t>((off_t) (128 << 10), n - at), POSIX_FADV_WILLNEED);
            close(fd);
        }
    }
#endif
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model* text = llama_model_load_from_file(model.c_str(), mp);
    if (!text) { std::printf("ERR cannot open the text model %s\n", model.c_str()); std::fflush(stdout); return 1; }

    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = gpu;
    cp.print_timings = false;
    cp.warmup = false;
    // On the CPU "auto" turns flash attention on.  ggml's fast (tiled) CPU kernel for it needs the head size, 72 in this
    // encoder, to be a multiple of the vector width: 8 floats with AVX2 (the release builds), 16 with AVX-512 (a build
    // from source on a CPU that has it), where ggml falls back to a kernel that is several times slower and accumulates
    // in FP16.  A 1024x1024 picture on a Ryzen 7 7700X, 8 threads: AVX2 8-10 s with it, 14-15 s without; AVX-512 44 s
    // with it (26% off the FP32 attention's output), 13 s without.
    if (!gpu && !fa_given && ggml_cpu_has_avx512()) fa = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.flash_attn_type = fa;
    // on the CPU without --threads: one per core (mtmd's own default is 4 threads)
    if (threads <= 0 && !gpu) threads = std::max(1u, std::thread::hardware_concurrency() / 2);
    if (threads > 0) cp.n_threads = threads;
    if (max_tokens > 0) cp.image_max_tokens = max_tokens;
    if (min_tokens > 0) cp.image_min_tokens = min_tokens;
    mtmd_context* ctx = mtmd_init_from_file(mmproj.c_str(), text, cp);
    if (!ctx || !mtmd_support_vision(ctx)) {
        std::printf("ERR cannot load the vision encoder %s\n", mmproj.c_str());
        std::fflush(stdout);
        return 1;
    }
    std::fprintf(stderr, "strata-vision: model files loaded in %.1f s\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count());
    // a vocab-only model reports no hparams, so the width comes from the projector: its output is the model's input
    int n_embd = 0, levels = 0;   // the encoder's row width, and the deepstack levels it has after the main path
    {
        gguf_init_params gp{true, nullptr};
        gguf_context* gg = gguf_init_from_file(mmproj.c_str(), gp);
        const int64_t k = gg ? gguf_find_key(gg, "clip.vision.projection_dim") : -1;
        if (k >= 0) n_embd = (int) gguf_get_val_u32(gg, k);
        const int64_t a = gg ? gguf_find_key(gg, "clip.vision.is_deepstack_layers") : -1;
        if (a >= 0) {
            const size_t n = gguf_get_arr_n(gg, a);
            const int8_t* v = (const int8_t*) gguf_get_arr_data(gg, a);
            for (size_t i = 0; i < n; ++i) if (v[i]) ++levels;
        }
        if (gg) gguf_free(gg);
    }
    if (n_embd <= 0) { std::printf("ERR the vision encoder has no projection_dim\n"); std::fflush(stdout); return 1; }
    // Warm up at the LARGEST picture before READY: the encoder's GPU work buffers are allocated now, not at the first
    // real picture.  The server starts this process before the engine, so the engine sizes its expert cache from
    // what is really left; allocating ~1 GB later, on a GPU the engine has filled, made Windows page GPU memory and
    // the engine crawl to a standstill.  (A square image well above any cap; mtmd scales it to the token limit.)
    // On the CPU there is no VRAM to reserve, and the warm-up would only delay the engine's start by one encode
    // (~6 s at 1,024 tokens).
    if (!gpu) std::fprintf(stderr, "strata-vision: on the CPU, %d threads, no warm-up\n", threads);
    else {
        const auto warm_t0 = std::chrono::steady_clock::now();
        const uint32_t side = 2048;
        std::vector<unsigned char> rgb((size_t) side * side * 3, 128);
        mtmd_bitmap* bm = mtmd_bitmap_init(side, side, rgb.data());
        mtmd_input_chunks* chunks = mtmd_input_chunks_init();
        const std::string marker = mtmd_default_marker();
        mtmd_input_text txt{marker.c_str(), marker.size(), false, true};
        const mtmd_bitmap* bms[1] = {bm};
        int warm_tokens = 0;
        if (bm && mtmd_tokenize(ctx, chunks, &txt, bms, 1) == 0) {
            for (size_t c = 0; c < mtmd_input_chunks_size(chunks); ++c) {
                const mtmd_input_chunk* ch = mtmd_input_chunks_get(chunks, c);
                if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE && mtmd_encode_chunk(ctx, ch) == 0)
                    warm_tokens = (int) mtmd_input_chunk_get_n_tokens(ch);
            }
        }
        std::fprintf(stderr, "strata-vision: warmed up at %d image tokens in %.1f s\n", warm_tokens,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - warm_t0).count());
        mtmd_input_chunks_free(chunks);
        if (bm) mtmd_bitmap_free(bm);
    }
    std::printf("READY %d\n", n_embd);
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        bool video = false;
        std::string media, out;
        if (!parse_enc(line, media, out, video)) {
            std::printf("ERR expected: ENC <image> <output> or VENC <video> <output>\n");
            std::fflush(stdout);
            continue;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const int width = n_embd * (1 + levels);
        std::string err;
        std::vector<float> buf;                       // the encoder's rows, in the layout write_record reads
        std::vector<std::array<int, 4>> recs;         // rows, grid width, grid lines, frame blocks
        mtmd_input_chunks* chunks = mtmd_input_chunks_init();
#ifdef MTMD_VIDEO
        if (video) {
            int rows = 0, nx = 0, ny = 0, blocks = 0;
            if (encode_video(ctx, media.c_str(), max_frames, fps, ffmpeg_dir, n_embd, levels, buf, rows, nx, ny,
                             blocks, err))
                recs.push_back({rows, nx, ny, blocks});
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (!err.empty()) std::printf("ERR %s\n", err.c_str());
            else {
                FILE* f = std::fopen(out.c_str(), "wb");
                if (!f) err = "cannot write " + out;
                if (f) {
                    if (!write_record(f, buf.data(), width, n_embd, rows, nx, ny, blocks, levels))
                        err = "short write to " + out;
                    std::fclose(f);
                }
                if (!err.empty()) std::printf("ERR %s\n", err.c_str());
                else std::printf("OK %d %d %d %.0f\n", rows, nx, ny, ms);
            }
            std::fflush(stdout);
            mtmd_input_chunks_free(chunks);
            continue;
        }
#endif
        mtmd_helper_bitmap_wrapper bw = mtmd_helper_bitmap_init_from_file(ctx, media.c_str(), false,
                                                                          mtmd_helper_init_opt_default());
        if (!bw.bitmap) { std::printf("ERR cannot read the image %s\n", media.c_str()); std::fflush(stdout); continue; }
        const std::string prompt = mtmd_default_marker();
        mtmd_input_text txt{prompt.c_str(), prompt.size(), false, true};
        const mtmd_bitmap* bm[1] = {bw.bitmap};
        const mtmd_input_chunk* ichunk = nullptr;
        if (mtmd_tokenize(ctx, chunks, &txt, bm, 1) != 0) err = "the image could not be preprocessed";
        for (size_t c = 0; err.empty() && c < mtmd_input_chunks_size(chunks); ++c) {
            const mtmd_input_chunk* ch = mtmd_input_chunks_get(chunks, c);
            if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE) ichunk = ch;
        }
        if (err.empty() && !ichunk) err = "no image chunk";
        if (err.empty() && mtmd_encode_chunk(ctx, ichunk) != 0) err = "the vision encoder failed";
        if (err.empty()) {
            const mtmd_image_tokens* it = mtmd_input_chunk_get_tokens_image(ichunk);
            const int n_all = (int) mtmd_input_chunk_get_n_tokens(ichunk);
            // the grid from the decoder positions (nx/ny getters are deprecated): x and y of the last token.  A
            // model whose image tokens count up like text (Gemma 4) has both at n - 1: its grid is one line.
            const mtmd_decoder_pos last = mtmd_image_tokens_get_decoder_pos(it, 0, (size_t) n_all - 1);
            int nx = (int) last.x + 1, ny = (int) last.y + 1;
            if (n_all > 1 && nx == n_all && ny == n_all) ny = 1;
            // the records to write: (rows, grid width, grid height).  One, unless the chunk is a canvas.
            recs.push_back({n_all, nx, ny, 1});
            std::vector<char> sep_rec{0};
            if (nx * ny != n_all) {
                // MiniCPM-V 4.7's canvas: one chunk holds the overview and every tile, and the encoder outputs a
                // text separator (</image>, <slice>, </slice>, \n) after each of them.  The picture rows sit at
                // the canvas origin (z = -1, held by the unsigned fields as 4294967295; t = the tile's place);
                // the separators count up in z.  One record per tile - its grid is the number of x values it
                // spans, the overview's x are stretched over the whole canvas - and one 1x1 per separator, so
                // the engine gives each its own place and positions.
                recs.clear();
                sep_rec.clear();
                int n_img = 0;
                for (int i = 0; i < n_all;) {
                    const mtmd_decoder_pos p = mtmd_image_tokens_get_decoder_pos(it, 0, (size_t) i);
                    if ((int32_t) p.z >= 0) {
                        recs.push_back({1, 1, 1, 1});
                        sep_rec.push_back(1);
                        ++i;
                        continue;
                    }
                    const int t = (int) p.t;
                    std::set<int> xs;
                    int j = i;
                    for (; j < n_all; ++j) {
                        const mtmd_decoder_pos q = mtmd_image_tokens_get_decoder_pos(it, 0, (size_t) j);
                        if ((int32_t) q.z >= 0 || (int) q.t != t) break;
                        xs.insert((int) q.x);
                    }
                    const int gw = (int) xs.size(), rows = j - i;
                    if (gw < 1 || rows % gw) {
                        err = "the image is split into tiles, which this encoder cannot read (" +
                              std::to_string(n_all) + " tokens)";
                        break;
                    }
                    recs.push_back({rows, gw, rows / gw, 1});
                    sep_rec.push_back(0);
                    n_img += rows;
                    i = j;
                }
                while (!sep_rec.empty() && sep_rec.back()) {   // the separator after the last tile, as for one tile
                    recs.pop_back();
                    sep_rec.pop_back();
                }
                if (err.empty() && n_img == 0)
                    err = "the image is split into tiles, which this encoder cannot read (" +
                          std::to_string(n_all) + " tokens)";
            }
            if (err.empty()) {
                const float* embd = mtmd_get_output_embd(ctx);
                buf.assign(embd, embd + (size_t) n_all * width);
            }
        }
        if (err.empty()) {
            int n = 0;
            for (size_t k = 0; k < recs.size(); ++k) n += recs[k][0];
            FILE* f = std::fopen(out.c_str(), "wb");
            if (!f) err = "cannot write " + out;
            if (f) {
                bool ok = true;
                size_t off = 0;
                for (const auto& r : recs) {
                    ok = write_record(f, buf.data() + off * width, width, n_embd, r[0], r[1], r[2], r[3], levels);
                    if (!ok) break;
                    off += (size_t) r[0];
                }
                std::fclose(f);
                if (!ok) err = "short write to " + out;
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (ok) std::printf("OK %d %d %d %.0f\n", n, recs[0][1], recs[0][2], ms);
            }
        }
        if (!err.empty()) std::printf("ERR %s\n", err.c_str());
        std::fflush(stdout);
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bw.bitmap);
        if (bw.video_ctx) mtmd_helper_video_free(bw.video_ctx);
    }
    mtmd_free(ctx);
    llama_model_free(text);
    llama_backend_free();
    return 0;
}
