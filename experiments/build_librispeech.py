from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from src.dataio import DATADIR  # noqa: E402
from src.dataset_builder import N_PER, build  # noqa: E402


def main() -> int:
    manifest = os.path.join(DATADIR, "manifest.csv")
    if os.path.exists(manifest):
        print(f"manifest already exists: {manifest}")
        print("delete it (and data/clips/librispeech/) to rebuild.")
        return 0
    build(DATADIR, n_per=N_PER)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
