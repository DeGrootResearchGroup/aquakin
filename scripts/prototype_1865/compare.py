"""Errors of saved solves against a tight-tolerance one: ``compare.py ref.npy a.npy...``.

Each state's error over the saved times, in units of the 1e-4 solve's own
tolerance (``1e-3 + 1e-4 |y|``), the root mean square over states and times and
the largest.
"""

import sys
from pathlib import Path

import numpy as np

ref = np.load(sys.argv[1])
for path in sys.argv[2:]:
    e = np.abs(np.load(path) - ref) / (1e-3 + 1e-4 * np.abs(ref))
    print(f"{Path(path).stem:24s} rms={np.sqrt((e**2).mean()):.2e} max={e.max():.2e} "
          f"at state {np.unravel_index(e.argmax(), e.shape)}")
