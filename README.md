# DFlash2 drafter for Qwen4-35B-A3B in vLLM

A small recipe to run the DFlash2 block drafter
[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
(published for SGLang) against a Qwen4-35B-A3B target in vLLM, using the
`vllm/vllm-openai:qwen4` image.

The image already registers the DFlash2 draft model, but the Qwen4Exp target
does not hand out the hidden states the drafter needs. `patch_dflash2.py` adds
that. The important part is **which** hidden state is handed out: Qwen4Exp keeps
several hyper-connection (HC) streams per token, and the drafter wants one
vector per tapped layer. Tapping the HC-mixed block input instead of the stream
mean raises the acceptance length on code from ~2.9 to ~4.7 (see below).

Measured with an int4 AutoRound quant of the target,
[`MKRWW/Qwen4-35B-A3B-int4-AutoRound`](https://huggingface.co/MKRWW/Qwen4-35B-A3B-int4-AutoRound),
on RTX 3090 cards.

## Files

| File | What it does |
|---|---|
| `patch_dflash2.py` | Patches the Qwen4Exp target and the speculative-config check inside the image so the target returns aux hidden states to a DFlash/DFlash2 drafter. |
| `patch_lmhead.py` | Passes `quant_config` to the Qwen4 `lm_head`. Only needed for checkpoints with a quantized `lm_head`, such as the int4 quant above. |
| `run.sh` | Starts the image with both patches and DFlash2, MTP or no speculation. |
| `dfbench.py` | Decode bench that also reads the acceptance length per block from `/metrics`. |
| `tp2bench.py` | Decode, parallel and long-prefill bench (needs ~180K context). |
| `night.py` | Summarizes decode speed and acceptance from a running server's log. |

## What the patch does

`patch_dflash2.py` edits `vllm/models/qwen4_exp/nvidia/model.py` and
`vllm/model_executor/models/config.py` in place. It works on exact text anchors
and stops if one does not match exactly once, so it fails loudly on another
vLLM build instead of patching the wrong place. Running it twice is harmless.

- `Qwen4ExpModel` becomes an `EagleModelMixin`. `_set_aux_hidden_state_layers`
  marks the decoder layers to capture; it refuses pipeline parallel > 1 and HC
  sequence parallel.
- Aux layer `L` (the drafter's numbering: output of layer `L-1`) is captured in
  decoder layer `L`. Layer 0 is the token embedding, layer
  `num_hidden_layers` the final multi-stream state.
- With `DFLASH_TAP=blockin` (default) the capture is the `block_input` that
  `attn_hc.mix(...)` or `attn_hc.combine_and_mix(...)` return in layer `L`,
  i.e. the HC-mixed input of the block, not a reduction of the raw streams.
- The forward pass returns `(hidden_states, aux_hidden_states)` when taps are
  set, which is what vLLM's EAGLE/DFlash proposer expects.
- The Qwen4Exp check in `config.py` accepts the speculative method `dflash`.

Other taps for comparison: `mean`, `sum`, `first`, `last` (reductions over the
HC streams of the completed state). `DFLASH_SHIFT=<n>` moves all taps by `n`
layers.

## How to run

Put the target and the drafter checkpoints into one folder, then:

```bash
MODELS=/path/to/models ./run.sh dflash      # or: mtp, none
```

The defaults are TP2 on GPUs 0 and 1, 262144 context, bf16 KV cache, 16
sequences. See the header of `run.sh` for all settings. The essential parts are:

```bash
python3 patch_lmhead.py                 # only for a quantized lm_head
DFLASH_TAP=blockin python3 patch_dflash2.py
vllm serve <path>/Qwen4-35B-A3B-int4-AutoRound \
  --speculative-config '{"method":"dflash","model":"<path>/Qwen4-35B-A3B-Dflash2","num_speculative_tokens":7}' \
  --kv-cache-dtype auto ...
```

`num_speculative_tokens` is 7 because the drafter predicts blocks of 8
(anchor + 7).

Benchmarks and log summary:

```bash
python3 tp2bench.py http://localhost:8000/v1 mylabel
QUICK=1 python3 dfbench.py http://localhost:8000/v1 mylabel
docker logs dflash2-qwen4 2>&1 | python3 night.py --k 7
```

## The tap finding

Acceptance length (AL, tokens accepted per verification step including the
bonus token) on the code prompt, one RTX 3090, 3 runs of 700 tokens each,
temperature 0.7, mean of the three:

| Tap | Layer shift | AL code | AL prose |
|---|---|---|---|
| **blockin** (HC-mixed block input) | 0 | **4.7–4.9** | 1.7 |
| blockin | −1 | 3.0 | 1.3 |
| blockin | +1 | 2.6 | 1.4 |
| mean over HC streams | 0 | 2.9 | 1.5 |
| mean over HC streams | −1 | 2.9 | 1.4 |
| mean over HC streams | +1 | 3.6 | 1.5 |
| first HC stream | 0 | 2.3 | 1.3 |
| last HC stream | 0 | 1.5 | 1.2 |

The drafter's training target was evidently the mixed block input, not a plain
reduction of the streams.

## Numbers

All runs: int4 AutoRound target, bf16 KV cache, thinking off, `ignore_eos`,
700 tokens solo and 500 per request in parallel. DFlash2 with K=7 and the
`blockin` tap, MTP with 3 speculative tokens.

**One RTX 3090** (12K context, 4 sequences, `--language-model-only`), solo, t/s:

| | DFlash2 | MTP3 | no speculation |
|---|---|---|---|
| code | 347 | 245 | 137 |

**TP2 on 2× RTX 3090**, 262144 context, t/s:

| | DFlash2 | MTP3 | no speculation |
|---|---|---|---|
| code, solo | 402 | 255 | 143 |
| prose, solo | 146 | 170 | 143 |
| 4 parallel (total) | 378 | 450 | 410 |
| 8 parallel (total) | 524 | 633 | 660 |
| 16 parallel (total) | 719 | 884 | 1040 |
| 400 tokens after a 150K prefill | 3.1 s | 2.3 s | 3.2 s |

**Production** (TP2, long coding sessions at 100–200K context, one night, mostly one
request at a time): mean 207 t/s per 10-s decode window, median 174, peak 721;
overall AL 2.37.

## Limits

- **FP8 KV cache does not start**: the QSA ring capacity of 12 (compression 4 +
  7 drafts) does not divide the block size 2240. Use bf16 KV
  (`--kv-cache-dtype auto`).
- **Pipeline parallel size 1 only**, and **no HC sequence parallel**. The patch
  raises `NotImplementedError` otherwise. Tensor parallel works unchanged.
- **DFlash2 is weaker than MTP under parallel load and on prose.** It wins
  clearly on solo code. At long context its acceptance drops (AL ~2.4 in
  production against ~4.7 on short code prompts).
- The patch is tied to the source of the `vllm/vllm-openai:qwen4` image. On
  another build an anchor will not match and the script stops.

## Related

- vLLM PR [#66787](https://github.com/vllm-project/vllm/pull/66787) adds aux
  hidden states for Qwen4Exp (including pipeline parallel) and taps the mean
  over the HC streams.

## License

MIT, see [LICENSE](LICENSE).
