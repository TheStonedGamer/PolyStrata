// include/strata/core/geometries/q4_lite.hpp - Qwen4-35B-A3B (qwen4exp): hidden 2048, 40 trunk layers, 16:2 heads,
// 32 GDN value heads, 256 experts top-8, ff 512, hyper-connection low rank 256, 1M context.
//
// The trunk, not the file: `qwen4exp.block_count` is 41, the 41st block being the in-file MTP layer
// (`nextn_predict_layers = 1`), which `n_mtp_layers` counts and the read paths subtract.  Values are the published
// Qwen4-35B-A3B config's text_config; the rest (head width 256, indexer 4 x 128, pooling block 4, rotary slice 64,
// full attention every 4th layer, vocabulary 248,320) are ModelGeometry's defaults, which this model shares with
// Flash-Next.
#pragma once

namespace strata::core {

inline constexpr const char* kGeometryName = "q4_lite";
inline constexpr ModelGeometry kCompiledGeometry = [] {
    ModelGeometry g;
    g.n_embd = 2048;
    g.n_layers = 40;
    g.n_head = 16;
    g.n_head_kv = 2;
    g.ssm_v_heads = 32;
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_state_size * g.ssm_v_heads;
    g.ssm_value_dim = g.ssm_state_size * g.ssm_v_heads;
    g.hc_lr = 256;
    g.n_expert = 256;
    g.n_expert_used = 8;
    g.n_ff = 512;
    g.n_ff_shexp = 512;
    // Qwen4-35B-A3B ships its single MTP layer inside the model file as blk.40.  The trunk is 40 layers; the MTP
    // block is loaded separately.
    g.n_mtp_layers = 1;
    // the per-layer embedding: 16 heads of 128 values (Qwen4's table rows), so the 16 rows gathered per token
    // flatten to n_embd = 2048.  Flash-Next's heads are 160 wide.
    g.ple_head_dim = 128;
    return g;
}();

}  // namespace strata::core
