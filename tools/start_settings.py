#!/usr/bin/env python3
"""What start-basalt.bat starts a model with: a settings file of its own, settings/<model>.json, made at its first start with a context for
long chats, the 8-bit KV cache where the model has one, and pictures when the file holds an image encoder. The console's cogwheel edits
that file. Flags given to start-basalt.bat come after it and win.

    python tools/start_settings.py MODEL.basalt [the flags given to start-basalt.bat]
    python tools/start_settings.py --choose           asks which model to start: prints its file, "|", and the control vector to use
                                                      with it or nothing. The questions go to stderr. Prints nothing to quit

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
# at most what the model was made for (Flash-Next: 262,144). Cells beyond the first 32,768 come from the expert cache as a chat needs them, so
# a long context costs a short chat nothing; Glimmer has no experts, and 524,288 does not fit beside a desktop
CONTEXT = {"qwen4exp": 1048576, "mistral5": 1048576, "museglimmer": 262144}
DEFAULT_CONTEXT = 131072
MENU = [("Qwen3.8-Flash-Next", "Qwen3.8-Flash-Next"), ("Muse Glimmer 1.5", "Muse Glimmer 1.5"), ("Mistral-5-Nano", "Mistral 5 Nano"),
        ("Qwen4-35B-A3B", "Qwen4-35B-A3B")]     # how general.name starts, and the menu's name; other models come after these
# the chats that wait for their turn (an agent and its helpers) are kept on the SSD and read back in a second or two instead of read again
# from the start; the models that write a chat straight from the card, whatever RAM is free
SAVED = "conversation-cache-disk-mib"
SAVED_MIB = {"qwen4exp": 30720, "mistral5": 30720}
SAYS = {"max-context": "longest chat, in tokens; less saves memory", "kv": "chat memory: int8 takes half of fp16",
        "vision": 'pictures: "dynamic" or "off"', SAVED: "chats saved on the SSD, in MiB; 0: none"}
ON = ("open", "update-notice")      # the server's switches that start-basalt.bat has on, unless the settings file says no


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


def files(folder: Path, deep: int = 4) -> list[Path]:
    """The model files in a folder and `deep` levels below it."""
    found, below = [], []
    try:
        with os.scandir(folder) as entries:
            for e in entries:
                if e.name.lower().endswith(".basalt") and e.is_file():
                    found.append(Path(e.path))
                elif deep and not e.name.startswith((".", "$")) and e.is_dir():
                    below.append(Path(e.path))
    except OSError:     # a folder of the system's, or one that is gone
        pass
    return found + [f for d in below for f in files(d, deep - 1)]


def choices(folder: Path) -> list[tuple[str, str, str]]:
    """start-basalt.bat's menu: (file, what it says, control vector) in MENU's order, a Flash-Next's "abliterated" choice right below
    it. An unfinished download has no file."""
    rows = []
    for f in files(folder):
        rank, title, vec = len(MENU), f.stem, ""
        done = not f.with_name(f.name + ".aria2").exists()
        try:
            name = str((json.loads(ModelFile(str(f)).read("meta")).get("gguf_kv") or {}).get("general.name") or f.stem)
            rank, title = next(((i, t) for i, (k, t) in enumerate(MENU) if name.startswith(k)), (rank, name))
            size = settings(str(f))["max-context"] // 1024
            title = f"{title:<22}{f'{size // 1024}M' if size >= 1024 else f'{size}K'} context" if done else title
            vec = vector(str(f)) if done else ""
        except (OSError, ValueError, LookupError):      # the engine says what is wrong with it
            pass
        rows.append((rank, f.name.lower(), str(f) if done else "", title + ("" if done else "   (download not finished)"), vec))
    rows.sort()
    twice = [t for _, _, _, t, _ in rows]
    out = []
    for _, _, path, title, vec in rows:
        if twice.count(title) > 1 and path:
            title += f"   ({Path(path).name})"
        out.append((path, title, ""))
        if vec:
            out.append((path, title + ", abliterated: fewer refusals", vec))
    return out


def say(text: str = "", end: str = "\n") -> None:
    print(text, end=end, file=sys.stderr, flush=True)


def ask_folder() -> Path | None:
    """The folder with the models, as the user names it (typed, pasted or dragged into the window); None to quit."""
    say("  Where are your models? Paste the folder here, or drag it into this window, and press Enter.")
    say("  (No model yet? README.md says where to get one. Enter alone quits.)")
    while True:
        say("  Folder: ", end="")
        given = sys.stdin.readline().strip().strip('"').strip()
        if not given:
            return None
        folder = Path(os.path.abspath(os.path.expandvars(given)))
        if folder.is_file():
            folder = folder.parent
        if not folder.is_dir():
            say(f"  There is no folder {folder}")
        elif not files(folder):
            say(f"  There is no .basalt file in {folder}")
        else:
            return folder


def choose() -> tuple[str, str] | None:
    """The model to start and its control vector (or ""). The models folder beside start-basalt.bat first, else the one named last
    time, else the user is asked for one; None to quit."""
    folder, kept = ROOT / "models", FOLDER / "models-folder.txt"
    if not files(folder):
        try:
            folder = Path(kept.read_text(encoding="utf-8").strip() or folder)
        except (OSError, ValueError):
            pass
    asked = False
    while True:
        rows = choices(folder)
        if not rows:
            say(f"\n  There are no models in {folder}\n")
        if not rows or asked:
            named = ask_folder()
            if named is None:
                return None
            folder, asked = named, False
            try:
                FOLDER.mkdir(exist_ok=True)
                kept.write_text(str(folder), encoding="utf-8")
            except OSError:
                pass        # asked again next time
            continue
        say(f"\n  Basalt-4090: which model?\n  (from {folder})\n")
        for i, (_, title, _) in enumerate(rows, 1):
            say(f"  {i}  {title}")
        say("  F  Models in another folder\n  Q  Quit\n")
        while True:
            say("  Your choice [1]: ", end="")
            line = sys.stdin.readline()
            pick = line.strip().lower() or ("1" if line else "q")
            if pick == "q":
                return None
            if pick == "f":
                asked = True
                break
            if pick.isdigit() and 1 <= int(pick) <= len(rows):
                path, _, vec = rows[int(pick) - 1]
                if path:
                    return path, vec
                say("  This download is not finished: run its command once more.")
            else:
                say(f"  Type a number from 1 to {len(rows)}, F or Q.")


def for_batch(text: str) -> bytes:
    """`text` as a batch file's `for /f` reads it: in the console's code page, a path outside that by its short name."""
    if os.name != "nt":
        return text.encode()
    import ctypes
    page = f"cp{ctypes.windll.kernel32.GetConsoleOutputCP() or ctypes.windll.kernel32.GetOEMCP()}"
    out = []
    for part in text.split("|"):
        try:
            out.append(part.encode(page))
        except (UnicodeEncodeError, LookupError):
            short = ctypes.create_unicode_buffer(1024)
            ctypes.windll.kernel32.GetShortPathNameW(part, short, 1024)
            out.append((short.value or part).encode("ascii", "replace"))
    return b"|".join(out)


def settings(path: str) -> dict:
    mf = ModelFile(path)
    kv = json.loads(mf.read("meta")).get("gguf_kv") or {}
    arch = kv.get("general.architecture", "")
    out = {"max-context": min(CONTEXT.get(arch, DEFAULT_CONTEXT), int(kv.get(f"{arch}.context_length") or DEFAULT_CONTEXT))}
    if arch in INT8_KV:
        out["kv"] = "int8"
    key = dialect_for(arch).vision_layers_key
    if kv.get(key) if key else "vision/mmproj" in mf.sections:
        out["vision"] = "dynamic"
    if arch in SAVED_MIB:
        out[SAVED] = SAVED_MIB[arch]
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
        '    "port": 8080,          // the page: http://127.0.0.1:8080',
        '    "open": true,          // open the page when the model is ready',
        '    "update-notice": true  // a line in this window when GitHub has a newer version; false: never ask',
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


def unsaid(file: Path, model: Path) -> str:
    """The flags for what a settings file from an older version says nothing about: whether the page opens, the line about a newer version,
    the chats saved on the SSD."""
    try:
        config = read_config(str(file))
        said, entry = config.get("server") or {}, config["models"][0]
        flags = "".join(f" --{key}" for key in ON if key not in said)
        saved = 0 if SAVED in entry or len(config["models"]) > 1 else settings(str(model)).get(SAVED, 0)
        return flags + (f" --{SAVED} {saved}" if saved else "")
    except (ValueError, TypeError, AttributeError, LookupError):
        return ""                                       # the server names what is wrong in it


def words(model: str, given: list[str]) -> str:
    """The settings' words, and the ON flags where nothing says whether they are wanted."""
    path = Path(os.path.abspath(model))
    if not any(g.split("=")[0] in ("--alias", "--model", "--config") for g in given):
        try:
            file = config_file(path)
            return f'--config "{file.relative_to(ROOT)}"' + unsaid(file, path)
        except OSError as e:
            print(f"No settings file for this model ({e.strerror or e}): it starts with the automatic settings.", file=sys.stderr)
    return " ".join([*(f"--{k} {v}" for k, v in settings(str(path)).items()), *(f"--{key}" for key in ON)])


if __name__ == "__main__":
    if sys.argv[1] == "--choose":
        for stream in (sys.stdin, sys.stderr):
            stream.reconfigure(errors="replace")    # a letter the console cannot show or send
        got = choose()
        if got:
            sys.stdout.buffer.write(for_batch("|".join(got)) + b"\r\n")
    else:
        print(words(sys.argv[1], sys.argv[2:]))
