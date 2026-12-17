"""Download the measured HDMI-cable S-parameter file used in the SI section.

The file is NOT redistributed in this repository: it ships with the
SignalIntegrity project (Teledyne LeCroy, now Nubis-Communications), which is
licensed GPL-3.0-or-later, while this repository is MIT. It is fetched at a
pinned commit and verified by SHA-256 into data/external/ (git-ignored).

File header (as distributed): "Measured using Teledyne LeCroy WavePulser
LCRY4096E1", single-ended 4-port, 0-20 GHz in 5 MHz steps, 50 ohm.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

COMMIT = "a0cfb37ebf318cab38a9738db6c0dca710fbd16d"
URL = (
    "https://raw.githubusercontent.com/Nubis-Communications/SignalIntegrity/"
    f"{COMMIT}/SignalIntegrity/App/Examples/HDMICable/HDMICableSENoDeembedding.s4p"
)
SHA256 = "26b571775ac99864a5c72d1decbe7f3f75f42f45e633f1fd9fe098abd43dd2fa"
DEST = Path(__file__).resolve().parents[1] / "data" / "external" / "HDMICableSENoDeembedding.s4p"


def main() -> int:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if not DEST.exists():
        print(f"downloading {URL}")
        with urllib.request.urlopen(URL, timeout=60) as r:  # noqa: S310 (fixed https URL)
            DEST.write_bytes(r.read())
    digest = hashlib.sha256(DEST.read_bytes()).hexdigest()
    if digest != SHA256:
        DEST.unlink()
        print(f"checksum mismatch ({digest}); file removed", file=sys.stderr)
        return 1
    print(f"ok: {DEST.name} sha256 {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
