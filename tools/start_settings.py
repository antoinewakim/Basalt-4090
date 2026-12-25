#!/usr/bin/env python3
"""The `basalt serve` flags start-basalt.bat starts a model with, on one line: a context for long chats, the 8-bit KV cache where the
model has one, and pictures when the file holds an image encoder. Flags given to start-basalt.bat come after these and win.

    python tools/start_settings.py MODEL.basalt
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.models import dialect_for  # noqa: E402
from tools.model_file import ModelFile  # noqa: E402

INT8_KV = {"qwen4exp", "qwen35", "qwen35moe", "museglimmer", "inkling2"}
CONTEXT = {"qwen4exp": 262144}   # its cells beyond the first 32,768 come from the expert cache as a chat needs them
DEFAULT_CONTEXT = 131072


def settings(path: str) -> list[str]:
    mf = ModelFile(path)
    kv = json.loads(mf.read("meta")).get("gguf_kv") or {}
    arch = kv.get("general.architecture", "")
    context = min(CONTEXT.get(arch, DEFAULT_CONTEXT), int(kv.get(f"{arch}.context_length") or DEFAULT_CONTEXT))
    words = ["--max-context", str(context)]
    if arch in INT8_KV:
        words += ["--kv", "int8"]
    key = dialect_for(arch).vision_layers_key
    if kv.get(key) if key else "vision/mmproj" in mf.sections:
        words += ["--vision", "dynamic"]
    return words


if __name__ == "__main__":
    print(" ".join(settings(sys.argv[1])))
