"""Notifications, like the SPY bot's: on the Mac's screen, and on your phone through ntfy
(ntfy.sh) when NTFY_TOPIC is set in .env. Never raises - it's only a courtesy."""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import urllib.request


def notify(title: str, message: str) -> None:
    if sys.platform == "darwin":
        script = f"display notification {json.dumps(message)} with title {json.dumps(title)}"
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(["osascript", "-e", script], capture_output=True, timeout=10)
    if topic := os.environ.get("NTFY_TOPIC", "").strip():
        request = urllib.request.Request(
            f"{os.environ.get('NTFY_SERVER', 'https://ntfy.sh')}/{topic}",
            data=message.encode(),
            headers={"Title": title.encode("ascii", "replace").decode()},
            method="POST",
        )
        with contextlib.suppress(Exception):
            urllib.request.urlopen(request, timeout=10).close()
