"""City network: stops, bus lines and the stop graph used by the graph neural network."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Stop:
    id: int
    name: str
    x: float  # km east of the city centre
    y: float  # km north of the city centre
    kind: str  # residential | mixed | business | cbd | university | stadium
    lines: list[str] = field(default_factory=list)


@dataclass
class Line:
    name: str
    stops: list[int]  # ordered stop ids (outbound direction)
    color: str


@dataclass
class City:
    stops: list[Stop]
    lines: list[Line]

    @property
    def n(self) -> int:
        return len(self.stops)

    @property
    def xy(self) -> np.ndarray:
        return np.array([[s.x, s.y] for s in self.stops])

    @property
    def kinds(self) -> list[str]:
        return [s.kind for s in self.stops]

    def distance_matrix(self) -> np.ndarray:
        xy = self.xy
        return np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)

    def line_of(self, name: str) -> Line:
        return next(l for l in self.lines if l.name == name)

    def adjacency(self, sigma: float = 1.0, radius: float = 1.2) -> np.ndarray:
        """Weighted adjacency: Gaussian kernel of distance for stops that are consecutive
        on a line or closer than ``radius`` km (captures walking transfers)."""
        d = self.distance_matrix()
        mask = d < radius
        for line in self.lines:
            for a, b in zip(line.stops[:-1], line.stops[1:]):
                mask[a, b] = mask[b, a] = True
        w = np.exp(-(d**2) / sigma**2) * mask
        np.fill_diagonal(w, 0.0)
        return w


def _kind_for(dist: float) -> str:
    if dist <= 0.9:
        return "cbd"
    if dist <= 2.0:
        return "business"
    if dist <= 3.3:
        return "mixed"
    return "residential"


def build_city(stops_per_line: int = 13, spacing_km: float = 0.8) -> City:
    """Three radial bus lines crossing at a central hub.

    Line A runs west-east, line B north-south and line C south-west to north-east.
    All share the 'Central' stop. One university and one stadium create special
    demand patterns (lecture peaks, event surges).
    """
    assert stops_per_line % 2 == 1, "use an odd number so the hub sits in the middle"
    half = stops_per_line // 2
    directions = {
        "A": (np.array([1.0, 0.0]), "#e4572e"),
        "B": (np.array([0.0, -1.0]), "#17bebb"),
        "C": (np.array([np.sqrt(0.5), np.sqrt(0.5)]), "#ffc914"),
    }
    stops: list[Stop] = []
    lines: list[Line] = []
    hub_id = None
    for lname, (vec, color) in directions.items():
        ids = []
        for k in range(stops_per_line):
            offset = (k - half) * spacing_km
            if k == half:
                if hub_id is None:
                    hub_id = len(stops)
                    stops.append(Stop(hub_id, "Central", 0.0, 0.0, "cbd", []))
                stops[hub_id].lines.append(lname)
                ids.append(hub_id)
                continue
            x, y = (vec * offset).tolist()
            sid = len(stops)
            stops.append(Stop(sid, f"{lname}{k:02d}", x, y, _kind_for(abs(offset)), [lname]))
            ids.append(sid)
        lines.append(Line(lname, ids, color))

    # special venues
    uni = lines[1].stops[2]
    stops[uni].kind, stops[uni].name = "university", "University"
    stadium = lines[2].stops[-2]
    stops[stadium].kind, stops[stadium].name = "stadium", "Stadium"
    return City(stops, lines)
