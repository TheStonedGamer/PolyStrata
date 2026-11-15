// src/poly/qwen3vlmoe.cpp - the layers of Qwen3-VL with routed experts.  The reference for the math is
// llama.cpp's qwen3vlmoe graph (src/models/qwen3vlmoe.cpp), and the rotary positions as llama.cpp's mtmd counts
// them for the Qwen3 vision models.
#include "qwen3vlmoe.hpp"

#include "runtime.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::poly {
namespace {

constexpr float kMinWeightSum = 6.103515625e-5f;   // the floor ggml's MoE graph puts under the gate sum
constexpr size_t kScoreFloats = size_t(16) << 20;  // the attention's scores of the tokens it takes at a time
constexpr float kPi = 3.14159265358979323846f;

// ggml_rope_yarn_corr_dims(): the pair before which the rotation stays as it was trained, the one after which it
// goes back to the trained angle, and the window of pairs that blend between the two.
void yarn_corr_dims(int n_rot, int n_ctx_orig, float base, double beta_fast, double beta_slow, float* low,
                    float* high) {
    const auto corr = [&](double beta) {
        return (double) n_rot * std::log((double) n_ctx_orig / (beta * 2 * kPi)) / (2.0 * std::log((double) base));
    };
    *low = (float) std::max(0.0, std::floor(corr(beta_fast)));
    *high = (float) std::min((double) n_rot - 1.0, std::ceil(corr(beta_slow)));
}

// YaRN's ramp for a pair, as ggml's rope_yarn gives it from that window: the share of the trained angle it keeps.
float yarn_ramp(float low, float high, int pair, float ext) {
    const float y = ((float) pair - low) / std::max(0.001f, high - low);
    return (1.f - std::min(1.f, std::max(0.f, y))) * ext;
}

// The angle a pair turns by is position * theta_scale^pair, times the scaling mix.  The rotary kernel divides by
// freq[pair], so the divisor is one over that mix.
float yarn_divisor(float freq_scale, float ramp_mix) {
    const double mix = (1.0 - ramp_mix) * (double) freq_scale + (double) ramp_mix;
    return mix > 0.0 ? (float) (1.0 / mix) : 1.f;
}

}  // namespace

void Qwen3VLMoe::begin_pass() {
    blocks_.assign(layers_.size(), Block{});
    n_attn_ = 0;
}

void Qwen3VLMoe::load_geometry() {
    load_shape();
    auto find = [&](const char* key) { return meta_in(*gg_, key); };
    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported model: ") + what);
    };
    auto must = [&](const char* key) -> const MetaValue& {
        const MetaValue* v = find(key);
        need(v != nullptr, key);
        return *v;
    };
    n_head_ = shape_i("attention.head_count");
    n_kv_ = shape_i("attention.head_count_kv");
    head_dim_ = shape_i("attention.key_length");
    need(n_head_ > 0 && n_kv_ > 0 && n_head_ % n_kv_ == 0 && n_head_ <= 256, "bad attention.head_count(_kv)");
    need(shape_i("attention.value_length") == head_dim_, "the keys and values have different widths");
    need(head_dim_ % 32 == 0 && head_dim_ <= 256, "bad head size");
    const MetaValue* rot = find("rope.dimension_count");
    n_rot_ = rot ? (int) rot->u : head_dim_;
    need(n_rot_ > 0 && n_rot_ % 2 == 0 && n_rot_ <= head_dim_, "bad rope.dimension_count");

    // The rotary embedding has an axis for time, two for an image and a spare one, and its sections say which
    // pairs turn by which, in the interleaved order llama.cpp uses for Qwen3-VL.  A token of text has its position
    // on the first three, so every pair takes one of them: a pair the sections leave to the spare axis is the one
    // that would be wrong, and is refused here as qwen35.cpp refuses it.
    const MetaValue& sec = must("rope.dimension_sections");
    need(sec.type == MetaType::ARRAY && sec.items.size() >= 3, "no rope.dimension_sections");
    int sections[4] = {}, covered = 0;
    for (size_t i = 0; i < 4 && i < sec.items.size(); ++i) covered += sections[i] = (int) sec.items[i].u;
    need(covered > 0, "empty rope.dimension_sections");
    // The axis a pair falls on: accumulate sections until the pair's offset is within the range.
    // Axis 3 (index 3) is the spare one; if any pair lands there the model is not supported.
    for (int pair = 0; pair < n_rot_ / 2; ++pair) {
        const int s = pair % covered;
        int sum = 0, axis = 3;
        for (int k = 0; k < 4; ++k) {
            sum += sections[k];
            if (s < sum) { axis = k; break; }
        }
        need(axis < 3, "the rotary embedding leaves pairs to the spare axis text has no position on");
    }
    sections_ = covered;

    // The rotation, as the options ask for it or as the file's rope keys give it, and the pair divisors the rotary
    // kernel can hold: the angle scaling as one number a pair, and the magnitude correction as the attention's
    // scale, which is the same thing for the scores.
    const float base = shape_f("rope.freq_base");
    const MetaValue* kind = find("rope.scaling.type");
    const MetaValue* factor = find("rope.scaling.factor");
    const MetaValue* orig = find("rope.scaling.original_context_length");
    const MetaValue* fast = find("rope.scaling.yarn_beta_fast");
    const MetaValue* slow = find("rope.scaling.yarn_beta_slow");
    const std::string type = opt_.rope_scaling.empty() ? (kind ? kind->s : std::string("none")) : opt_.rope_scaling;
    need(type == "none" || type == "linear" || type == "yarn", "rope_scaling is not none, linear or yarn");
    const double f = opt_.rope_scale > 0 ? opt_.rope_scale : (factor && factor->is_num() ? factor->num() : 1.0);
    const long long n_ctx_orig = opt_.yarn_orig_ctx > 0 ? (long long) opt_.yarn_orig_ctx
                                 : orig && orig->is_num() ? (long long) orig->num()
                                                          : shape_i("context_length");
    const double ext = opt_.yarn_ext_factor >= 0 ? opt_.yarn_ext_factor : (type == "yarn" ? 1.0 : 0.0);
    const double attn = opt_.yarn_attn_factor;
    const double bfast = opt_.yarn_beta_fast > 0 ? opt_.yarn_beta_fast : (fast && fast->is_num() ? fast->num() : 32.0);
    const double bslow = opt_.yarn_beta_slow > 0 ? opt_.yarn_beta_slow : (slow && slow->is_num() ? slow->num() : 1.0);
    theta_scale_ = std::pow(base, -2.f / (float) n_rot_);

    if (type != "none" && f > 1.0) {
        freq_scale_ = (float) (1.0 / f);
        ext_factor_ = (float) ext;
        mscale_ = ext == 0.0 ? (float) attn : (float) attn * (1.f + 0.1f * std::log(1.f / freq_scale_));
        yarn_corr_dims(n_rot_, (int) n_ctx_orig, base, bfast, bslow, &corr_low_, &corr_high_);
        h_freq_.reserve((size_t) n_rot_ / 2);
        for (int pair = 0; pair < n_rot_ / 2; ++pair)
            h_freq_.push_back(yarn_divisor(freq_scale_, yarn_ramp(corr_low_, corr_high_, pair, ext_factor_)));
        std::fprintf(stderr, "strata-poly: %s rotary scaling: factor %g, trained context %lld, base %g, pairs %d, "
                             "correction [%g, %g], magnitude %g as the attention's scale\n",
                     type.c_str(), f, n_ctx_orig, base, n_rot_ / 2, corr_low_, corr_high_, mscale_);
    }

    // this architecture puts no limit on a SwiGLU's inputs
    clamp_exp_.assign((size_t) n_layer_ + 1, INFINITY);
    clamp_shexp_ = clamp_exp_;
}

void Qwen3VLMoe::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) { return upload(tensor(il, n), blk(il, n), a, b, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };

    L.attn_norm = f32("attn_norm.weight", n_embd_);
    L.ffn_norm = f32("ffn_norm.weight", n_embd_);
    L.fixed = true;   // the attention's launches read the position on the card when they are recorded
    B.wq = mat("attn_q.weight", n_embd_, (int64_t) n_head_ * head_dim_);
    B.wk = mat("attn_k.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
    B.wv = mat("attn_v.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
    B.q_norm = f32("attn_q_norm.weight", head_dim_);
    B.k_norm = f32("attn_k_norm.weight", head_dim_);
    B.wo = mat("attn_output.weight", (int64_t) n_head_ * head_dim_, n_embd_);
    ++n_attn_;
    load_moe(il, false);   // no shared expert, and no dense layer
}

size_t Qwen3VLMoe::recurrent_floats() const { return 0; }

int Qwen3VLMoe::widest() const { return n_head_ * head_dim_; }

// The attention caches, the call's rotary positions, and the pairs' scaling divisors.
void Qwen3VLMoe::alloc_caches() {
    const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!runs(il)) continue;
        B.keys = (uint16_t*) kv_alloc(row, 1);
        B.vals = (uint16_t*) kv_alloc(row, 1);
    }
    chunk_ = (int) std::clamp<size_t>(kScoreFloats / ((size_t) n_head_ * opt_.max_context), 1, (size_t) rows_);
    d_idx_ = (int32_t*) dmalloc((size_t) rows_ * sizeof(int32_t), "the call's picture rows");
    d_ds_ = (float*) dmalloc((size_t) std::max(rows_, read_rows_) * n_embd_ * 8 * sizeof(float),
                              "a picture's deepstack rows");
    if (axes_) return;   // bind(): a call's scratch is every sequence's
    axes_ = (int32_t*) dmalloc((size_t) rows_ * 3 * sizeof(int32_t), "a call's rotary positions");
    h_axes_.resize((size_t) rows_ * 3);
    if (!h_freq_.empty()) {
        freq_ = (float*) dmalloc(h_freq_.size() * sizeof(float), "the rotary pairs' scaling divisors");
        h2d(freq_, h_freq_.data(), h_freq_.size() * sizeof(float));
    }
}

// Per-token buffers hold rows_ tokens, row after row.
void Qwen3VLMoe::assign_scratch() {
    const size_t n = (size_t) rows_, heads = n * n_head_ * head_dim_, kv = n * n_kv_ * head_dim_;
    qraw_ = fbuf(heads);
    q_ = fbuf(heads);
    kraw_ = fbuf(kv);
    k_ = fbuf(kv);
    v_ = fbuf(kv);
    att_ = fbuf(heads);
    score_n_ = std::max((size_t) chunk_ * n_head_ * opt_.max_context,
                        attend_split_floats(chunk_, n_head_, opt_.max_context, head_dim_));
    score_ = fbuf(score_n_);
    if (rows_ >= kStageRows) awork_ = fbuf(heads + heads / 2 + 1 + 3 * n * n_head_);   // a prompt batch's attention
}

void Qwen3VLMoe::save_layer(int, int64_t, uint8_t*) {}   // nothing is recurrent

size_t Qwen3VLMoe::card_row_bytes() const {
    return (size_t) n_attn_ * 2 * n_kv_ * head_dim_ * sizeof(uint16_t);
}

void Qwen3VLMoe::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t), at = (size_t) first * row, bytes = (size_t) n * row;
    for (const Block& B : blocks_) {
        if (!B.keys || bytes == 0) continue;
        for (const uint16_t* cache : {B.keys, B.vals}) {
            ck(cudaMemcpy(dst, (const uint8_t*) cache + at, bytes, cudaMemcpyDeviceToHost), "save rows");
            dst += bytes;
        }
    }
}

void Qwen3VLMoe::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    cover(first + n);
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t), at = (size_t) first * row, bytes = (size_t) n * row;
    const size_t skip = (size_t) (first - from) * row, all = (size_t) count * row;
    for (const Block& B : blocks_) {
        if (!B.keys || bytes == 0) continue;
        for (uint16_t* cache : {B.keys, B.vals}) {
            ck(cudaMemcpy((uint8_t*) cache + at, src + skip, bytes, cudaMemcpyHostToDevice), "load rows");
            src += all;
        }
    }
}

// A row's position on the rotary embedding's three axes, as llama.cpp's mtmd counts them.  Text has the same on
// all three and counts up.  A picture's rows share the position the picture starts at on the first axis, and add
// their line to it on the second and their column on the third; the text after a picture goes on as many
// positions later as the picture has lines or columns, whichever is more.  A video group has its rows in blocks of
// nx * ny, one per frame (or per the pair of frames the encoder merges); HF gives each block its time position from
// the block's place in the video, which is what the group advances positions by when that is more than its lines or
// columns.  mtmd's own video positions keep the first axis for every row of a group, so this is where faithfulness
// to the model's training is added.
void Qwen3VLMoe::turn_of(int64_t row, int32_t* thw) const {
    int64_t skipped = 0;   // the rows before this one that took no position of their own
    for (const Image& im : images_) {
        if (row < im.at) break;
        const int64_t block = (int64_t) im.n / im.n_frames;   // the rows one frame (or a merged pair) takes
        const int64_t lines = block / im.nx;
        if (row < im.at + im.n) {
            const int64_t p = im.at - skipped, j = row - im.at, c = j % block;
            thw[0] = (int32_t) (p + j / block);
            thw[1] = (int32_t) (p + c / im.nx);
            thw[2] = (int32_t) (p + c % im.nx);
            return;
        }
        int take = std::max(im.nx, (int) lines);
        if (im.n_frames > take) take = im.n_frames;
        skipped += im.n - take;
    }
    thw[0] = thw[1] = thw[2] = (int32_t) (row - skipped);
}

// The rotary positions of n rows from row `pos`.  Rows of text alone count up from *first, and the result is
// null.  With a picture's rows among them the result is the positions of each row on the three axes, on the card.
const int32_t* Qwen3VLMoe::turns(int64_t pos, int n, int64_t* first) {
    int32_t thw[3];
    turn_of(pos, thw);
    *first = thw[0];
    const bool pictures = std::any_of(images_.begin(), images_.end(), [&](const Image& im) {
        return im.at < pos + n && im.at + im.n > pos;
    });
    if (!pictures) return nullptr;
    if (axes_pos_ != pos || axes_n_ != n || axes_set_ != images_set_) {
        for (int t = 0; t < n; ++t) turn_of(pos + t, h_axes_.data() + (size_t) t * 3);
        // the launches that read the positions of the call before this one have to be through
        ck(cudaStreamSynchronize(cs(st_)), "rotary positions");
        ck(cudaMemcpy(axes_, h_axes_.data(), (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice),
           "rotary positions");
        axes_pos_ = pos;
        axes_n_ = n;
        axes_set_ = images_set_;
    }
    return axes_;
}

int64_t Qwen3VLMoe::turn(int64_t row) const {
    int32_t thw[3];
    turn_of(row, thw);
    return thw[0];
}

// The attention: queries and keys normed a head and turned by the position on its axis, the keys and values into
// the caches.  YaRN's magnitude, when the scaling is on, rides on the scores' scale.
void Qwen3VLMoe::attn(Block& B, int64_t pos, int n) {
    if (rows_of_) return attn_rows(B, n);
    int64_t first;
    const int32_t* axes = turns(pos, n, &first);
    const long long* at = recording_ ? at_ : nullptr;   // a recorded launch: the tokens from what at_ holds
    lin(B.wq, xn_, qraw_, n, xq_);
    head_norm_rope(qraw_, head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, first, n, rms_eps_,
                   st_, freq_, axes, sections_, at ? at + 1 : nullptr);
    lin(B.wk, xn_, kraw_, n, xq_);
    head_norm_rope(kraw_, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, n_rot_, theta_scale_, first, n, rms_eps_,
                   st_, freq_, axes, sections_, at ? at + 1 : nullptr);
    lin(B.wv, xn_, v_, n, xq_);
    if (at) {
        store_f16_at(k_, B.keys, n_kv_ * head_dim_, at, n, 0, st_);
        store_f16_at(v_, B.vals, n_kv_ * head_dim_, at, n, 0, st_);
    } else {
        store_f16(k_, B.keys, n_kv_ * head_dim_, pos, n, st_);
        store_f16(v_, B.vals, n_kv_ * head_dim_, pos, n, st_);
    }
    const float scale = mscale_ * mscale_ / std::sqrt((float) head_dim_);
    // a prompt batch through cuBLAS; a few tokens with the kernels that give a token the same bits in any company
    if (n >= kStageRows)
        attend_batch(blas_, q_, B.keys, B.vals, pos, n, score_, (size_t) chunk_ * n_head_ * opt_.max_context, awork_,
                     att_, head_dim_, n_head_, n_kv_, scale, st_);
    else
        attend(q_, B.keys, B.vals, pos, n, score_, chunk_, att_, head_dim_, n_head_, n_kv_, scale, st_, 0, 0, false,
               at, at ? room(n) : 0, score_n_);
    lin(B.wo, att_, ao_, n);
}

// step()'s rows, each of its own sequence: the products for all of them at once, and a row at a time the turn (it
// takes one position and counts on from it), the stored keys and values and the attention, in the row's sequence.
void Qwen3VLMoe::attn_rows(Block& B, int n) {
    const long long* at = at_;
    lin(B.wq, xn_, qraw_, n, xq_);
    lin(B.wk, xn_, kraw_, n, xq_);
    lin(B.wv, xn_, v_, n, xq_);
    const float scale = mscale_ * mscale_ / std::sqrt((float) head_dim_);
    const size_t kv = (size_t) n_kv_ * head_dim_, hq = (size_t) n_head_ * head_dim_;
    for (int i = 0; i < n; ++i) {
        const Row& r = rows_of_[i];
        const long long* ai = at + 2 * i;
        head_norm_rope(qraw_ + i * hq, head_dim_, fp(B.q_norm), q_ + i * hq, head_dim_, n_head_, n_rot_, theta_scale_,
                       0, 1, rms_eps_, st_, freq_, nullptr, sections_, ai + 1);
        head_norm_rope(kraw_ + i * kv, head_dim_, fp(B.k_norm), k_ + i * kv, head_dim_, n_kv_, n_rot_, theta_scale_,
                       0, 1, rms_eps_, st_, freq_, nullptr, sections_, ai + 1);
        uint16_t* kc = (uint16_t*) seq_buf(r.seq, B.keys);
        uint16_t* vc = (uint16_t*) seq_buf(r.seq, B.vals);
        store_f16_at(k_ + i * kv, kc, (int) kv, ai, 1, 0, st_);
        store_f16_at(v_ + i * kv, vc, (int) kv, ai, 1, 0, st_);
        const int64_t keep = pos_;
        pos_ = r.pos;
        const int sized = room(1);
        pos_ = keep;
        attend(q_ + i * hq, kc, vc, r.pos, 1, score_, chunk_, att_ + i * hq, head_dim_, n_head_, n_kv_, scale, st_,
               0, 0, false, ai, sized, score_n_);
    }
    lin(B.wo, att_, ao_, n);
}

// The recordings of an attention layer's head are numbered by the rows they are sized for.
int Qwen3VLMoe::head_key(int, int n) const { return room_key(n); }

// A layer from its input to its router's copy.  A prompt batch's MoE (moe_rows) does its own routing.
void Qwen3VLMoe::layer_head(Layer& L, int il, int n) {
    const int threads = sum_threads(n_embd_);
    kernels::native_add_rms_norm_q8_1(r_, nullptr, fp(L.attn_norm), xn_, xq_, n_embd_, n, rms_eps_, threads, st_);
    dbg("attn_in", il, xn_, n_embd_);
    attn(blocks_[(size_t) il], pos_, n);
    dbg("attn", il, ao_, n_embd_);

    kernels::native_add_rms_norm_q8_1(r_, ao_, fp(L.ffn_norm), xn_, xq_, n_embd_, n, rms_eps_, threads, st_);
    dbg("ffn_in", il, xn_, n_embd_);
    if (!batched(L, n)) moe_router(L, n);
}

// The encoder's deepstack rows for the call's picture rows: llama.cpp adds them at the end of the layer, so the
// layer's output gets them after the experts' sum.  Text rows have none.  A picture is a whole call, so one level's
// block is the call's picture rows; it is put on the card as the layer reaches it, once a request for each level.
void Qwen3VLMoe::deepstack_rows(int il, int n) {
    for (const Image& im : images_) {
        if (!im.deepstack || il >= im.n_deepstack) continue;
        const int64_t last = std::min<int64_t>(im.at + im.n, pos_ + n), first = std::max<int64_t>(im.at, pos_);
        const int rows = (int) (last - first);
        if (rows < 1) continue;
        h_idx_.resize((size_t) rows);
        for (int j = 0; j < rows; ++j) h_idx_[j] = (int32_t) (first + j - pos_);
        h2d(d_idx_, h_idx_.data(), (size_t) rows * sizeof(int32_t));
        const size_t floats = (size_t) rows * n_embd_;
        h2d(d_ds_, im.deepstack + (size_t) il * (size_t) im.n * n_embd_, floats * sizeof(float));
        deepstack_add(d_ds_, r_, d_idx_, n_embd_, rows, st_);
    }
}

void Qwen3VLMoe::layer_tail(Layer&, int il, int n) {
    axpy(fo_, 1.f, r_, n * n_embd_, true, st_);
    deepstack_rows(il, n);
}

void Qwen3VLMoe::output_rows(int first, int rows, float* h) {
    rms_norm(r_ + (size_t) first * n_embd_, fp(out_norm_), h, n_embd_, rows, rms_eps_, st_);
}

// What ggml's MoE graph does for this model: a softmax over every expert's score, the n_used most likely, and
// their weights made to sum to one.  The same as qwen35moe's, and as llama.cpp's qwen3vlmoe graph does.
void Qwen3VLMoe::route(int, const float* logits, int32_t, int* ids, float* w, float* probs) const {
    float mx = logits[0];
    for (int e = 1; e < n_expert_; ++e) mx = std::max(mx, logits[e]);
    double all = 0.0;
    for (int e = 0; e < n_expert_; ++e) all += probs[e] = std::exp(logits[e] - mx);
    const float inv = (float) (1.0 / all);
    float sum = 0.f;
    for (int k = 0; k < n_used_; ++k) {
        int best = 0;
        for (int e = 1; e < n_expert_; ++e)
            if (probs[e] > probs[best]) best = e;
        ids[k] = best;
        w[k] = probs[best] * inv;
        sum += w[k];
        probs[best] = -1.f;
    }
    const float denom = std::max(sum, kMinWeightSum);
    for (int k = 0; k < n_used_; ++k) w[k] /= denom;
}

bool Qwen3VLMoe::route_card(int, int n, int32_t* ids, float* w) {
    route_rows(rl_, n_expert_, n_used_, n, 0, 1.f, nullptr, nullptr, true, 0.f, ids, w, st_);
    return true;
}

// No shared expert: the routed experts' sum starts from nothing.
void Qwen3VLMoe::moe_shared(const Layer&, int, int n) {
    ck(cudaMemsetAsync(fo_, 0, (size_t) n * n_embd_ * sizeof(float), cs(st_)), "experts");
}

}  // namespace strata::poly
