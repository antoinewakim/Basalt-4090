"""--update-notice: one line in the console, once the model is ready, when GitHub has a newer release than this one.

It asks github.com where its "latest release" page leads, and nothing else: no download, nothing about this computer or its chats. No
connection, no answer in time or a program that was not taken from a release (no RELEASE file): nothing is said.
"""
from __future__ import annotations

import re
import threading
import urllib.error
import urllib.request
from pathlib import Path

from serve.util.console import tagged

ROOT = Path(__file__).resolve().parents[1]
LATEST = "https://github.com/antoinewakim/Basalt-4090/releases/latest"
TIMEOUT_S = 5.0


def parts(tag: str) -> tuple[int, ...] | None:
    """v0.11.0-4090.5 as (0, 11, 0, 5); None for a tag of another form."""
    m = re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)-4090\.(\d+)", tag)
    return tuple(int(g) for g in m.groups()) if m else None


def installed(root: Path = ROOT) -> str:
    """The release this program came in (tools/package_release.py writes its tag), "" for one built from the source."""
    try:
        return (root / "RELEASE").read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return ""


class _Stay(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None                                     # where it leads is all there is to know


def latest(url: str = LATEST, timeout: float = TIMEOUT_S) -> str:
    """The newest release's tag, from the address the "latest release" page leads to. "" when there is no telling."""
    ask = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Basalt-4090"})
    try:
        urllib.request.build_opener(_Stay).open(ask, timeout=timeout).close()
    except urllib.error.HTTPError as e:
        with e:
            return (e.headers.get("Location") or "").rstrip("/").rsplit("/", 1)[-1]
    except (OSError, ValueError):
        pass
    except Exception:                                   # http.client's own errors: a proxy's odd answer is no reason to say anything
        pass
    return ""


def message(have: str, newest: str) -> str:
    """The line for a release newer than this one, "" otherwise."""
    a, b = parts(have), parts(newest)
    if a is None or b is None or b <= a:
        return ""
    if a[:3] == b[:3]:                                  # the same Basalt underneath: 4090.6 says enough
        have, newest = (t.split("-", 1)[1] for t in (have, newest))
    return f"A newer version is available: {newest} (you have {have}). Get it at {LATEST}"


def start(ready: threading.Event, have: str | None = None, ask=latest, say=None) -> threading.Thread | None:
    """Asks on a thread of its own, and says so once `ready` is set. None when there is nothing to compare."""
    have = installed() if have is None else have
    if parts(have) is None:
        return None

    def run():
        text = message(have, ask())
        if text:
            ready.wait()
            (say or (lambda line: print(line, flush=True)))(tagged("update", text))
    thread = threading.Thread(target=run, daemon=True, name="update-notice")
    thread.start()
    return thread
