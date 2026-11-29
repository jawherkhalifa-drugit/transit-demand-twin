"""Origin-destination behaviour along a bus line and expected link loads."""
from __future__ import annotations

import numpy as np

from ..city import City, Line

ATTR = {
    "am": dict(cbd=3.0, business=2.5, university=2.5, mixed=1.0, residential=0.4, stadium=0.2),
    "pm": dict(cbd=0.8, business=0.6, university=0.4, mixed=1.2, residential=2.5, stadium=0.2),
    "off": dict(cbd=1.6, business=1.0, university=0.8, mixed=1.0, residential=1.0, stadium=0.3),
}


def attractiveness(kind: str, hour: float, offday: bool) -> float:
    if not offday and 6 <= hour < 10:
        return ATTR["am"][kind]
    if not offday and 15 <= hour < 20:
        return ATTR["pm"][kind]
    return ATTR["off"][kind]


def destination_probs(city: City, line: Line, offday: bool, slots: int = 96,
                      decay: float = 0.06) -> np.ndarray:
    """P[s, i, j]: probability that a passenger boarding at line position i in slot s
    alights at position j."""
    L = len(line.stops)
    kinds = [city.stops[s].kind for s in line.stops]
    pos = np.arange(L)
    dist_w = np.exp(-decay * np.abs(pos[:, None] - pos[None, :]))
    np.fill_diagonal(dist_w, 0.0)
    P = np.zeros((slots, L, L))
    for s in range(slots):
        hour = (s + 0.5) * 24 / slots
        a = np.array([attractiveness(k, hour, offday) for k in kinds])
        m = dist_w * a[None, :]
        P[s] = m / m.sum(1, keepdims=True)
    return P


def line_boardings(city: City, line: Line, node_boardings: np.ndarray) -> np.ndarray:
    """Split stop-level boardings (slots, N) to one line (slots, L): transfer stops are
    shared equally between the lines that serve them."""
    shares = np.array([1.0 / len(city.stops[s].lines) for s in line.stops])
    return node_boardings[:, line.stops] * shares[None, :]


def expected_link_loads(b: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Expected passenger volume on every link per slot.

    b: (slots, L) boardings at each line position; P: (slots, L, L).
    Returns outbound loads (slots, L-1) for link j->j+1 and inbound loads (slots, L-1)
    for link j+1->j.
    """
    S, L = b.shape
    out = np.zeros((S, L - 1))
    inn = np.zeros((S, L - 1))
    for j in range(L - 1):
        # outbound link j->j+1: boarded at i<=j, destination > j
        p_beyond = P[:, : j + 1, j + 1:].sum(-1)  # (S, j+1)
        out[:, j] = (b[:, : j + 1] * p_beyond).sum(-1)
        # inbound link j+1->j: boarded at i>=j+1, destination <= j
        p_before = P[:, j + 1:, : j + 1].sum(-1)
        inn[:, j] = (b[:, j + 1:] * p_before).sum(-1)
    return out, inn
