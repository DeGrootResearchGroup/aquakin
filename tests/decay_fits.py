"""The synthetic first-order decay the identification tests fit.

Data from ``A -> B`` at rate constant ``K`` from ``A0``, observed with noise
``SIGMA``; ``decay_params`` (``conftest.py``) is the model's parameter vector at
``K``, and ``decay_fit`` (``conftest.py``) fits ``K`` and ``A0`` to that data.
"""

K, A0, SIGMA = 0.25, 1.5, 0.01
