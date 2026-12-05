#!/usr/bin/env python3
"""Pass quant_config to the Qwen4 lm_head (main model and MTP head).

The vLLM build in `vllm/vllm-openai:qwen4` creates the Qwen4 lm_head without
quant_config, so a checkpoint with a quantized lm_head (such as the int4
AutoRound quant this recipe was measured with) fails to load. Not needed for a
checkpoint whose lm_head is unquantized. Running it twice is harmless.
VLLM_ROOT overrides the location of the installed vllm package.
"""
import importlib.util
import os
import sys
from pathlib import Path

if os.environ.get("VLLM_ROOT"):
    V = Path(os.environ["VLLM_ROOT"])
else:
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        sys.exit("patch_lmhead: vllm not found, set VLLM_ROOT")
    V = Path(list(spec.submodule_search_locations)[0])

D = V / "models/qwen4_exp/nvidia"
old = '                config.hidden_size,\n                prefix=maybe_prefix(prefix, "lm_head"),'
new = '                config.hidden_size,\n                quant_config=self.quant_config,\n                prefix=maybe_prefix(prefix, "lm_head"),'
for name in ("model.py", "mtp.py"):
    f = D / name
    s = f.read_text()
    n = s.count(old)
    if n:
        f.write_text(s.replace(old, new))
        print(f"patch_lmhead: {name} patched ({n} place(s))")
    else:
        print(f"patch_lmhead: {name} unchanged")
