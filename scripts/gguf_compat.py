"""Locate the gguf Python package for the standalone scripts.

Public checkouts do not contain the development engine tree, so `import gguf`
should come from the environment (`pip install gguf`) or from `GGUF_PY`.
The legacy local layout is still tried last.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys


def load_gguf():
    try:
        import gguf

        return gguf
    except ImportError:
        pass

    root = Path(__file__).resolve().parents[1]
    candidates: list[Path] = []
    if os.environ.get("GGUF_PY"):
        candidates.append(Path(os.environ["GGUF_PY"]))
    candidates += [
        root / "gguf-py",
        root / "llama.cpp" / "gguf-py",
        root / "scion-llama.cpp-qwen4" / "gguf-py",
    ]
    for candidate in candidates:
        if (candidate / "gguf").is_dir():
            sys.path.insert(0, str(candidate))
            import gguf

            return gguf

    raise SystemExit(
        "gguf not found. Install it with `pip install gguf`, or set "
        "GGUF_PY=/path/to/llama.cpp/gguf-py"
    )
