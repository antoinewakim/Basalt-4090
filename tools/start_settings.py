#!/usr/bin/env python3
"""What start-basalt.bat starts a model with: a settings file of its own, settings/<model>.json, made at its first start with a context for
long chats, the 8-bit KV cache where the model has one, and pictures when the file holds an image encoder. The console's cogwheel edits
that file. Flags given to start-basalt.bat come after it and win.

    python tools/start_settings.py MODEL.basalt [the flags given to start-basalt.bat]
    python tools/start_settings.py --list FOLDER      the models in it, a line each: file|name|, and below a Flash-Next that has a
                                                      control vector beside it a second line that ends with the vector's file

Prints the words for `basalt serve`: --config and the file, or the settings as flags where there can be no file (--alias names the model
of a command line only; a folder that takes no files).
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve.config import config_dir, read_config  # noqa: E402
from serve.config_edit import edit_text  # noqa: E402
from serve.models import dialect_for  # noqa: E402
from tools.model_file import ModelFile  # noqa: E402

FOLDER = ROOT / "settings"
INT8_KV = {"qwen4exp", "qwen35", "qwen35moe", "museglimmer", "inkling2"}
CONTEXT = {"qwen4exp": 262144}   # its cells beyond the first 32,768 come from the expert cache as a chat needs them
DEFAULT_CONTEXT = 131072
NO_PICTURES = {"mistral5"}   # its image encoder holds 3 GB of RAM, which 64 GB lack beside its experts: a third slower
SAYS = {"max-context": "longest chat, in tokens; less saves memory", "kv": "chat memory: int8 takes half of fp16",
        "vision": 'pictures: "dynamic" or "off"'}


def vector(path: str) -> str:
    """The first control vector (a GGUF) beside a Flash-Next pack, made for as many layers as the pack has. Empty when there is none."""
    kv = json.loads(ModelFile(path).read("meta")).get("gguf_kv") or {}
    if kv.get("general.architecture") != "qwen4exp":
        return ""
    for f in sorted(Path(os.path.abspath(path)).parent.glob("*.gguf")):
        with open(f, "rb") as g:
            head = g.read(4096)
        at = head.find(b"controlvector.layer_count")
        if head[:4] == b"GGUF" and b"controlvector" in head and at > 0:
            n = int.from_bytes(head[at + 29:at + 33], "little")     # the key, its type (4 bytes), then the count
            if n + 1 == int(kv.get("qwen4exp.block_count") or 0):
                return str(f)
    return ""


def listed(folder: str) -> list[str]:
    """start-basalt.bat's menu: every model file, a Flash-Next's "abliterated" choice right below it."""
    lines = []
    for f in sorted(Path(os.path.abspath(folder)).rglob("*.basalt"), key=lambda f: f.name.lower()):
        lines.append(f"{f}|{f.stem}|")
        try:
            v = vector(str(f))
        except (OSError, ValueError, LookupError):   # an unfinished download: the engine says what is wrong with it
            v = ""
        if v:
            lines.append(f"{f}|{f.stem}, abliterated: fewer refusals|{v}")
    return lines


def settings(path: str) -> dict:
    mf = ModelFile(path)
    kv = json.loads(mf.read("meta")).get("gguf_kv") or {}
    arch = kv.get("general.architecture", "")
    out = {"max-context": min(CONTEXT.get(arch, DEFAULT_CONTEXT), int(kv.get(f"{arch}.context_length") or DEFAULT_CONTEXT))}
    if arch in INT8_KV:
        out["kv"] = "int8"
    key = dialect_for(arch).vision_layers_key
    if kv.get(key) if key else "vision/mmproj" in mf.sections:
        out["vision"] = "off" if arch in NO_PICTURES else "dynamic"
    return out


def config_text(model: str, values: dict) -> str:
    """A settings file for one model, each value with a word on what it does."""
    lines = [f'"model": {json.dumps(model, ensure_ascii=False)}'] + [f'"{k}": {json.dumps(v)}' for k, v in values.items()]
    lines = [line + ("," if i + 1 < len(lines) else "") for i, line in enumerate(lines)]
    wide = max((len(line) for line in lines[1:]), default=0)
    entry = [lines[0]] + [f"{line:<{wide}}   // {SAYS[k]}" for line, k in zip(lines[1:], values)]
    return "\n".join([
        "{",
        "  // Settings for this model. Change them here or with the cogwheel on",
        "  // Basalt's page, then close Basalt and start it again.",
        "  // All settings: docs/configuration/index.md",
        "  // Delete this file to get the automatic settings back.",
        '  "version": 2,',
        '  "models": [',
        "    {",
        *(f"      {line}" for line in entry),
        "    }",
        "  ],",
        '  "server": {',
        '    "port": 8080   // the page: http://127.0.0.1:8080',
        "  }",
        "}", ""])


def config_file(model: Path) -> Path:
    """The model's settings file, made when there is none. One that names the model where it no longer lies is put right; anything
    else in it is its owner's. OSError when it cannot be written."""
    file = FOLDER / (re.sub(r"[^A-Za-z0-9._-]+", "_", model.stem) + ".json")     # plain letters: a batch file passes the name on
    inside = model.is_relative_to(ROOT)
    named = Path(os.path.relpath(model, FOLDER)).as_posix() if inside else model.as_posix()
    if not file.exists():
        FOLDER.mkdir(exist_ok=True)
        text = config_text(named, settings(str(model)))
    else:
        try:
            entry = read_config(str(file))["models"][0]["model"]
        except (ValueError, LookupError, TypeError):
            return file                                 # the server names what is wrong in it
        old = config_dir(str(file)) / str(entry)
        if old.exists() and (old.name != model.name or old.samefile(model)):
            return file
        with open(file, encoding="utf-8-sig", newline="") as f:
            text = edit_text(f.read(), 0, {"model": named})
    with open(file, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    return file


def words(model: str, given: list[str]) -> str:
    path = Path(os.path.abspath(model))
    if not any(g.split("=")[0] in ("--alias", "--model", "--config") for g in given):
        try:
            return f'--config "{config_file(path).relative_to(ROOT)}"'
        except OSError as e:
            print(f"No settings file for this model ({e.strerror or e}): it starts with the automatic settings.", file=sys.stderr)
    return " ".join(f"--{k} {v}" for k, v in settings(str(path)).items())


if __name__ == "__main__":
    if sys.argv[1] == "--list":
        print("\n".join(listed(sys.argv[2])))
    else:
        print(words(sys.argv[1], sys.argv[2:]))
