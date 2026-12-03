"""Self-supervised CSDI → Chronos-2, v2: SSL masks redrawn every batch.

Same pipeline as ``run_csdi_chronos2_selfsup.py`` but defaults to
``--ssl-mask-strategy mix``: each training batch gets fresh SSL targets, half
shaped like the base gaps (run lengths from the training split's missingness)
and half borrowed from another window's missingness (CSDI's historical mask).

    uv run --extra research --extra chronos python \
        scripts/run_csdi_chronos2_selfsup_v2.py \
        --data data/electricity.npz \
        --output outputs/elec_selfsup_v2_block \
        --missing-mode block --ssl-mask-rate 0.25 --device cuda
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_csdi_chronos2_selfsup import main  # noqa: E402

if __name__ == "__main__":
    argv = list(sys.argv[1:])
    if not any(a.startswith("--ssl-mask-strategy") for a in argv):
        argv = ["--ssl-mask-strategy", "mix", *argv]
    main(argv)
