#!/usr/bin/env python3
"""Let the Qwen4Exp target in vLLM feed DFlash / DFlash2 drafters.

Tested against the vLLM build in the `vllm/vllm-openai:qwen4` image. It applies
the idea of vLLM PR #66787 to that build, for pipeline parallel size 1:

- Qwen4ExpModel becomes an EagleModelMixin and returns aux hidden states.
- Aux layer L is read at the input of decoder layer L. Layer 0 is the token
  embedding, layer num_hidden_layers is the final multi-stream state.
- The Qwen4Exp speculative-config check accepts method "dflash".

How the multi-stream (hyper-connection, HC) state is turned into one
hidden-size vector is chosen with DFLASH_TAP:

  blockin  (default) the HC-mixed block input of layer L, i.e. the
           `block_input` that `attn_hc.mix` / `attn_hc.combine_and_mix`
           return. This is what the drafter accepts best.
  mean     mean over the HC streams of the completed state (as in #66787)
  sum      sum over the HC streams
  first    first HC stream
  last     last HC stream

DFLASH_SHIFT=<n> moves every requested aux layer by n layers (for sweeps).
VLLM_ROOT overrides the location of the installed vllm package.

Every edit is anchored on exact source text. If an anchor does not occur
exactly once, the script stops without writing anything for that file.
Running it twice is harmless.
"""
import importlib.util
import os
import sys
from pathlib import Path


def vllm_root() -> Path:
    if os.environ.get("VLLM_ROOT"):
        return Path(os.environ["VLLM_ROOT"])
    spec = importlib.util.find_spec("vllm")  # locates the package without importing it
    if spec is None or not spec.submodule_search_locations:
        sys.exit("patch_dflash2: vllm not found, set VLLM_ROOT")
    return Path(list(spec.submodule_search_locations)[0])


V = vllm_root()
MODEL = V / "models/qwen4_exp/nvidia/model.py"
CONFIG = V / "model_executor/models/config.py"

TAP = os.environ.get("DFLASH_TAP", "blockin")
SHIFT = int(os.environ.get("DFLASH_SHIFT", "0"))

REDUCE = {
    "mean": "state.mean(dim=-2)",
    "sum": "state.sum(dim=-2)",
    "first": "state[..., 0, :]",
    "last": "state[..., -1, :]",
    # blockin has no block after the last layer; the final state uses the mean.
    "blockin": "state.mean(dim=-2)",
}
if TAP not in REDUCE:
    sys.exit(f"patch_dflash2: unknown DFLASH_TAP '{TAP}', use one of {', '.join(REDUCE)}")
REDUCE = REDUCE[TAP]


def sub(text, old, new, name):
    n = text.count(old)
    if n != 1:
        sys.exit(f"patch_dflash2: anchor '{name}' found {n} times, expected 1")
    return text.replace(old, new)


LAYER_CAPTURE = (
    "        if self.capture_aux_hidden_state:\n"
    "            aux_hidden_state = block_input.contiguous()\n\n"
    if TAP == "blockin" else
    "        if self.capture_aux_hidden_state and aux_hidden_state is None:\n"
    "            # combine_and_mix and mix both return the completed state.\n"
    "            aux_hidden_state = self._hc_stream_tap(hidden_states)\n\n"
)

m = MODEL.read_text()
if "capture_aux_hidden_state" in m:
    print("patch_dflash2: model already patched")
else:
    m = sub(m, "from vllm.model_executor.models.interfaces import (\n    HasInnerState,",
            "from vllm.model_executor.models.interfaces import (\n    EagleModelMixin,\n    HasInnerState,",
            "import")
    m = sub(m, "        self.ple: Qwen4ExpPLELayer | None = None\n        ple_layer_ids = config.ple_layer_ids",
            "        self.capture_aux_hidden_state = False\n"
            "        self.ple: Qwen4ExpPLELayer | None = None\n        ple_layer_ids = config.ple_layer_ids",
            "layer init")
    m = sub(m, "    def forward(\n        self,\n        hidden_states: torch.Tensor,\n        prev_block_output: BlockOutput | None,",
            "    def _hc_stream_tap(self, hidden_states: torch.Tensor) -> torch.Tensor:\n"
            "        \"\"\"Reduce the completed multi-stream state to one hidden-size tap.\"\"\"\n"
            "        attn_hc = self.attn_hyper_connection\n"
            "        state = hidden_states.unflatten(-1, (attn_hc.hc_count, attn_hc.hidden_size))\n"
            f"        return {REDUCE}.contiguous()\n\n"
            "    def forward(\n        self,\n        hidden_states: torch.Tensor,\n        prev_block_output: BlockOutput | None,",
            "layer tap method")
    m = sub(m, "        attn_hc = self.attn_hyper_connection\n        if self.ple is not None:\n",
            "        attn_hc = self.attn_hyper_connection\n        aux_hidden_state = None\n        if self.ple is not None:\n",
            "layer aux init")
    m = sub(m, "                prev_block_output = prev_injection = None\n\n            if input_ids is None or query_start_loc",
            "                prev_block_output = prev_injection = None\n"
            "            if self.capture_aux_hidden_state:\n"
            "                # The previous layer's output, before this layer's PLE.\n"
            "                aux_hidden_state = self._hc_stream_tap(hidden_states)\n\n"
            "            if input_ids is None or query_start_loc",
            "layer ple capture")
    m = sub(m, "            hidden_states, block_input, injection = attn_hc.mix(hidden_states)\n\n        if self.use_hc_sequence_parallel:",
            "            hidden_states, block_input, injection = attn_hc.mix(hidden_states)\n"
            + LAYER_CAPTURE +
            "        if self.use_hc_sequence_parallel:",
            "layer capture")
    m = sub(m, "        return hidden_states, mlp_out, injection\n",
            "        if aux_hidden_state is not None:\n"
            "            return hidden_states, mlp_out, injection, aux_hidden_state\n"
            "        return hidden_states, mlp_out, injection\n",
            "layer return")
    m = sub(m, "class Qwen4ExpModel(nn.Module):\n",
            "class Qwen4ExpModel(nn.Module, EagleModelMixin):\n", "model class")
    m = sub(m, "    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:\n        return self.embed_tokens(input_ids)\n",
            "    def _set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:\n"
            "        if get_pp_group().world_size > 1 or self.use_hc_sequence_parallel:\n"
            "            raise NotImplementedError(\"DFlash taps on Qwen4Exp: PP=1 and no HC SP only\")\n"
            "        if any(l < 0 or l > self.config.num_hidden_layers for l in layers):\n"
            "            raise ValueError(f\"Qwen4Exp aux layers out of range: {layers}\")\n"
            f"        layers = tuple(l + ({SHIFT}) for l in layers)\n"
            "        super()._set_aux_hidden_state_layers(layers)\n"
            "        for layer_idx in range(self.start_layer, self.end_layer):\n"
            "            self.layers[layer_idx].capture_aux_hidden_state = (\n"
            "                layer_idx > 0 and layer_idx in self.aux_hidden_state_layers\n"
            "            )\n\n"
            "    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:\n        return self.embed_tokens(input_ids)\n",
            "set aux layers")
    m = sub(m, "        deepstack_input_embeds: IntermediateTensors | None = None,\n    ) -> torch.Tensor | IntermediateTensors:\n        if get_pp_group().is_first_rank:\n",
            "        deepstack_input_embeds: IntermediateTensors | None = None,\n    ) -> torch.Tensor | IntermediateTensors:\n"
            "        aux_hidden_states: list[torch.Tensor] = []\n"
            "        if get_pp_group().is_first_rank:\n",
            "model aux list")
    m = sub(m, "                hidden_states = self.embed_input_ids(input_ids)\n            if self.use_hc_sequence_parallel:\n",
            "                hidden_states = self.embed_input_ids(input_ids)\n"
            "            if 0 in self.aux_hidden_state_layers:\n"
            "                aux_hidden_states.append(hidden_states)\n"
            "            if self.use_hc_sequence_parallel:\n",
            "embed capture")
    m = sub(m, "            hidden_states, block_output, injection = layer(\n                hidden_states=hidden_states,\n                prev_block_output=block_output,",
            "            layer_output = layer(\n                hidden_states=hidden_states,\n                prev_block_output=block_output,",
            "layer call")
    m = sub(m, "                ngram_context=ngram_context,\n            )\n            if deepstack_input_embeds is not None and layer_idx < len(",
            "                ngram_context=ngram_context,\n            )\n"
            "            if len(layer_output) == 4:\n"
            "                hidden_states, block_output, injection, aux_hidden_state = layer_output\n"
            "                aux_hidden_states.append(aux_hidden_state)\n"
            "            else:\n"
            "                hidden_states, block_output, injection = layer_output\n"
            "            if deepstack_input_embeds is not None and layer_idx < len(",
            "layer unpack")
    m = sub(m, "            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)\n        return sample_hidden_states\n",
            "            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)\n"
            "        if self.config.num_hidden_layers in self.aux_hidden_state_layers:\n"
            "            final_state = multi_hidden.unflatten(\n"
            "                -1, (self.config.hc_count, self.config.hidden_size)\n"
            "            )\n"
            f"            aux_hidden_states.append({REDUCE.replace('state', 'final_state', 1)}.contiguous())\n"
            "        if aux_hidden_states:\n"
            "            return sample_hidden_states, aux_hidden_states\n"
            "        return sample_hidden_states\n",
            "model return")
    MODEL.write_text(m)
    print(f"patch_dflash2: model patched (tap={TAP}, shift={SHIFT})")

c = CONFIG.read_text()
old = ("        if spec_config is not None and spec_config.method not in {\n"
       "            \"mtp\",\n            \"ngram\",\n            \"ngram_gpu\",\n        }:\n")
if "\"dflash\",\n            \"ngram\"" in c:
    print("patch_dflash2: config already patched")
else:
    c = sub(c, old, old.replace("\"mtp\",\n", "\"mtp\",\n            \"dflash\",\n"), "config methods")
    CONFIG.write_text(c)
    print("patch_dflash2: config patched")
