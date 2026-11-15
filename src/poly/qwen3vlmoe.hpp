// src/poly/qwen3vlmoe.hpp - Qwen3-VL with routed experts (llama.cpp architecture "qwen3vlmoe"): 30B-A3B.
//
// One residual stream, and attention in every layer: its queries and keys are normed a head and turned by the
// rotary embedding, which takes a pair's position from the axis its section is on, so a picture's rows get a line
// and a column. The attention has no gate. Every layer's FFN is routed experts, picked on a softmax of the
// router's scores and weighted by their sum: there is no shared expert and no dense layer. The output matrix is
// its own, or the token table when the file has none.
//
// The encoder's deepstack levels are read when strata-vision writes them: a record of this model's pictures has
// the main path and then one block of rows for each level, and the engine adds a level's rows to the residual at
// the end of the layers that have one (llama.cpp's qwen3vl graph does the same at layers 0, 1, 2).  A record
// without them - an encoder for another model, or one that wrote the plain 'SVE1' - is read as before.
//
// A video group is one record for the whole video, with the frame blocks it has; its rows get their time position
// from the block they are in, as the model was trained (see turn_of).
//
// The file has no rope.scaling keys, so the rotation is the trained one unless --rope-scaling asks for another.
// YaRN is then what the rotary kernel can hold: its per-pair angle scaling as a divisor table, and its magnitude
// correction folded into the attention's scale, which is the same thing for the scores (the kernel that norms and
// turns a head has no place for it on its own). Only this architecture reads the options; the others rotate by the
// file's own keys.
#pragma once

#include "engine.hpp"

namespace strata::poly {

class Qwen3VLMoe final : public Engine {
public:
    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;
    bool sees() const override { return true; }

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
    size_t recurrent_floats() const override;   // nothing is recurrent: 0
    int widest() const override;
    int streams() const override { return 1; }
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    bool route_card(int il, int n, int32_t* ids, float* w) override;
    void moe_shared(const Layer& L, int il, int n) override;
    int head_key(int il, int n) const override;
    bool batch_heads() const override { return true; }
    int64_t turn(int64_t row) const override;
    void alloc_caches() override;
    void assign_scratch() override;
    void save_layer(int il, int64_t pos, uint8_t* dst) override;   // nothing here is recurrent

private:
    /// A layer's weights beside the ones every architecture has (Layer), and its caches.
    struct Block {
        Dev wq, wk, wv, wo, q_norm, k_norm;
        uint16_t* keys = nullptr;   ///< max_context rows of n_kv * head_dim, fp16
        uint16_t* vals = nullptr;
    };

    void attn(Block& B, int64_t pos, int n);
    void attn_rows(Block& B, int n);
    /// A row's position on the rotary embedding's three axes, as llama.cpp's mtmd counts them.
    void turn_of(int64_t row, int32_t* thw) const;
    const int32_t* turns(int64_t pos, int n, int64_t* first);
    /// The encoder's deepstack rows for the call's picture rows, added to the residual at the end of layer il.
    void deepstack_rows(int il, int n);

    std::vector<Block> blocks_;   ///< one a layer of layers_
    int n_head_ = 0, n_kv_ = 0, head_dim_ = 0, n_rot_ = 0, n_attn_ = 0;
    float theta_scale_ = 0;   ///< a rotary pair turns by position * theta_scale^pair
    int sections_ = 1;        ///< the pairs the rotary embedding's three axes take in turn before they start over
    float w_scale_ = 0;       ///< the picked experts' weights, made to sum to one, are then scaled by this
    int chunk_ = 1;           ///< tokens the attention takes at a time

    // YaRN, as the rotary kernel takes it: the pairs' divisors on the card, and the magnitude correction on the
    // attention's scale. Both are the trained rotation when no scaling is asked for.
    float freq_scale_ = 1.f, ext_factor_ = 0.f, mscale_ = 1.f;
    float corr_low_ = 0.f, corr_high_ = 0.f;
    std::vector<float> h_freq_;   ///< the host copy of the divisors (n_rot / 2 of them)
    float* freq_ = nullptr;       ///< on the card; null: no scaling
    int32_t* axes_ = nullptr;       ///< a call's positions on the three axes, when it has a picture's rows
    std::vector<int32_t> h_axes_;
    int64_t axes_pos_ = -1;         ///< the call axes_ holds: its first row, its rows and the pictures it was
    int axes_n_ = 0;                ///< made for (images_set_)
    uint64_t axes_set_ = 0;
    int32_t* d_idx_ = nullptr;   ///< the call's picture rows, on the card, for the deepstack add
    float* d_ds_ = nullptr;      ///< one level's block on the card, rows_ * n_embd floats
    std::vector<int32_t> h_idx_;

    // device scratch
    float *qraw_ = nullptr, *q_ = nullptr, *kraw_ = nullptr, *k_ = nullptr, *v_ = nullptr, *att_ = nullptr,
          *score_ = nullptr;
    float* awork_ = nullptr;   ///< a prompt batch's attention (attend_batch)
    size_t score_n_ = 0;       ///< the floats of score_: room for attend()'s blocks of rows too
};

}  // namespace strata::poly
