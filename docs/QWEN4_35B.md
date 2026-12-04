# Qwen4-35B-A3B on one graphics card (q4_lite)

Qwen4-35B-A3B is the first published model on the `qwen4exp` architecture at the `q4_lite` shape (released
2026-12-03): hidden 2048, 40 trunk layers (a GDN block in three of every four, full attention in the fourth),
16 query heads over 2 KV heads, 256 experts top-8, ff 512, hyper-connections of low rank 256, and a per-layer
embedding (PLE) table read from the SSD.  The engine has that shape (`-DSTRATA_GEOMETRY=q4_lite`); the published
GGUF needs two conversions first.

**Status, 2026-12-04, one RTX 3060 12 GB:** the engine builds for the shape and runs the model end to end — prefill,
decode, the verify windows and the MTP drafter all complete, with the numbers in section 5.  The tokens it produces
are **not usable yet**: every position samples id 0 (`!`), because the window's head row comes back NaN.  Section 6
is what was measured about that and where the fault is not.  Do not read this page as "the model works here"; read
it as the recipe plus the measurements that exist.

## 1. Build

```sh
cmake -S . -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=ON \
      -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_GEOMETRY=q4_lite
cmake --build build-q4lite --target strata -j 10
```

`STRATA_GEOMETRY=q4_lite` picks `include/strata/core/geometries/q4_lite.hpp`; the compile-time checks in
`include/strata/core/geometry_checks.hpp` refuse a header the kernels were not written for, and
`compiled_geometry_mismatch` refuses a model file whose metadata disagrees with the build at startup.

## 2. The trunk view and the pack

The published file is `block_count` 41 (40 trunk layers plus the in-file MTP block `blk.40`) and uses llama.cpp's
merged tensors.  Write the 40-block trunk view, then pack it:

```sh
python tools/qwen4_split_gguf.py \
    --gguf Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
    --out  qwen4-35b-a3b-trunk40.gguf

python tools/iq_pack.py \
    --gguf qwen4-35b-a3b-trunk40.gguf --out pack-trunk40 --compat-bf16
```

`qwen4_split_gguf.py` cuts `block_count`, `nextn_predict_layers`, `compress_ratios` and `recurrent_layers` to the
trunk and splits `attn_qkv_gate` / `ssm_beta_alpha` / `hc_*_down_inject` along the output dimension in llama.cpp's
order.  A quantized row is self-contained, so the parts are byte-exact slices of the source — Q8_0/Q5_K/Q4_K/IQ4_XS
bytes are not re-quantized.  `iq_pack.py` refuses a file that still holds the merged tensors, so a pack built from
the published file by mistake is an error and not a pack with the wrong table.

The PLE/engram table (`per_layer_token_embd.weight`, 11.5 GB, IQ4_XS in the UD-IQ4_XS file) stays in the original
shard 2 and is read with `--ple-gguf`.

## 3. Run

`setup.py --family qwen4` installs the pack and the run config.  The arguments it ends up passing:

```JSON
{
 "exe": "build-q4lite/strata",
 "args": ["--pack", "pack-trunk40",
          "--native", "qwen4-35b-a3b-trunk40.gguf",
          "--native-dense-gguf", "qwen4-35b-a3b-trunk40.gguf",
          "--ple-gguf", "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
          "--expert-profile", "expert-profile.bin",
          "--expert-cache", "auto", "--prefill", "4096",
          "--max-context", "32768", "--kv", "fp16", "--spec", "2"]
}
```

`--native-dense-gguf` must name the trunk view: with only `--native` the engine adds the `--ple-gguf` file to the
dense list as well, and every tensor it holds twice is refused as a duplicate.  `--ple-gguf` is **shard 2** (the
file that holds `per_layer_token_embd.weight`), not shard 1.

The MTP drafter is the published sidecar, converted once with `tools/mtp_qwen4_rt.py --gguf
MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --out mtp/rt`, then `--mtp mtp/rt --spec 4`.

## 4. The engine has no tokenizer

`strata` compares against llama.cpp on the same ids, so `--tokens` takes ids.  To read the output as text, tokenize
with `tools/strata_tokenizer.py` (the GGUF carries the whole tokenizer in metadata):

```sh
python - <<'PY'
import sys; sys.path.insert(0, "tools")
from strata_tokenizer import Tokenizer
tk = Tokenizer.from_gguf("qwen4-35b-a3b-trunk40.gguf")
print(" ".join(map(str, tk.encode("The capital of France is"))))     # -> --tokens
print(tk.decode([...]))                                              # <- --tokens out
PY
```

## 5. Measured on one RTX 3060 12 GB

1x RTX 3060 (sm_86, 12 GB), 62 GB of RAM, Q4_K_M trunk + IQ4_XS PLE, `--expert-cache auto` (2,508 slots, 6.07 GiB
of VRAM), `--prefill auto`, engine 0.1.45, 2026-12-04.  64 new tokens after a 1,024-token prompt, 32 after a
4,096-token one (a run of ids, not text):

| Configuration | prefill | time to first token | decode |
| --- | ---: | ---: | ---: |
| 1,024-token prompt, `--spec 2` | 1,488.91 tok/s | 1,377 ms | 69.67 tok/s |
| 1,024-token prompt, `--mtp --spec 4` | 1,453.84 tok/s | 1,389 ms | 94.64 tok/s |
| 4,096-token prompt, `--mtp --spec 4` | 1,191.48 tok/s | 4,145 ms | 66.66 tok/s |

The MTP drafter accepted 48 of 48 drafts in 17 rounds on the 1K run (3.82 tokens a round) and 24 of 24 in 9 rounds
on the 4K run.  Every token these numbers count is id 0 — see section 6 for what that means and section 7 for the
same engine on hardware where the output was checked.

## 6. What does not work yet, and what was ruled out

`output : 0 0 0 ...` at every position, with `--spec 2` and with `--mtp`, at temperature 1.5 with `--top-k 10`, and
for two different prompts.  `--check-logits` finds every one of the 248,320 logits finite, and the first verify
window's row reads `min nan, max nan` — the row is NaN, and greedy answers a NaN row with id 0.

Ruled out by measurement tonight:

- **The file.** `output.weight` is Q8_0 `[2048, 248320]`, `token_embd.weight` Q5_K, every `blk.N.*` tensor in the
  engine's own layout (`attn_qkv` / `attn_gate` / `ssm_*` / `hc_*` / `attn_q|k|v|output` / `indexer.*`), the metadata
  16/2 heads, 256 experts top 8, ff 512, `ple.ngram_size` 3 with 8 heads a n-gram, `embedding_length_per_layer_input`
  128, and `output_hc_norm` reading 0.46 to 11.1 over its 8,192 values.
- **The expert path.** `--expert-cache 0` (CPU experts) and `--expert-cache auto` give the same NaN.
- **The hyper-connection Q8_0 read.** `STRATA_HC_Q8=0` and `1` give the same NaN.
- **The drafter.** The same run without `--mtp` gives the same NaN.

Three faults of the same kind were found and fixed on the way, and each was fatal before it was fixed: the MoE
combine, route and peer-scatter kernels had Flash-Next's 10 routed experts compiled in (Qwen4 has 8), so prefill
read past the routing buffers (`Invalid __global__ read of size 16 bytes`); the MTP drafter was handed a default
`ModelGeometry` (Flash-Next's 24 heads) instead of the build's compiled shape, so its `qsa_decode_attn_batch`
refused the window; and the route-override reader sized its records with 10.  With those in, prefill and decode
complete; the NaN is upstream of all of them.

`STRATA_DEBUG_GEOM=1` prints the geometry a verifier was given and, with `--check-logits`, the logits' range per
position — that is how the NaN above was found, and it is the first thing to run on this model again.

## 7. Measured elsewhere (not this machine)

The same engine on 3x Tesla V100-PCIE-16GB (layer split 12/14/14, `--kv fp16`, Q4_K_M, engine 0.1.73) answered
prompts correctly: chat decode 100.6-104.3 tok/s, a 4K prompt at 2,550-2,626 tok/s (first token 1.55-1.60 s), a 16K
prompt at 4,490-4,756 tok/s, and a 1,035,830-token prompt answered its needle after reading 560,694 new tokens at
2,883 tok/s.  On 2x and 1x V100: 101.7 and 77.8 tok/s chat decode; with MTP, 116.8 (+15%) and 82.7 (+6%) tok/s, with
40.3% of drafts accepted at `--spec 4`.  Those numbers are the 3x/2x/1x V100 runs of 2026-12-03 and are not
reproduced here.

## 8. Not tested here

- 1M context, `--kv int8`, more than one GPU and more than one slot: none of it was run on this machine.
- Anything about answer quality.  Section 6 is the reason: there is no correct output yet to judge.
- AMD/HIP and the SYCL path for this geometry: built nowhere in this session.
