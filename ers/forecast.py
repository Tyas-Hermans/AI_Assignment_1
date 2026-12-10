"""Phase B: data for the demand forecast, and two simple reference forecasts.

The learning problem: at time t, predict for every region how many incidents
will be released in the next hour, (t, t + HORIZON]. Only incidents released
up to t (timestamp <= t), the clock and the public city graph are used.

Regions are station areas: every node belongs to the station (hospital, fire
station or police station) that reaches it fastest in expected travel time.
This uses only public data and needs no knowledge of how the generator works.

Feature vector at time t (length 3 * R + 1, with R regions in sorted station order):
    [count in (t-900, t] per region,
     count in (t-1800, t] per region,
     count in (t-3600, t] per region,
     t / DAY_LENGTH]
Target vector: count in (t, t + 3600] per region.
"""

from __future__ import annotations

import heapq
import math
from bisect import bisect_right
from typing import Callable, Dict, List, Sequence, Tuple

from ers.data_loader import Incident
from ers.graph import PlanningGraph
from ers.release import DAY_LENGTH, GeneratorSource

STATION_TYPES = ("hospital", "fire_station", "police")
WINDOWS = (900, 1800, 3600)  # look-back windows of the features (seconds)
HORIZON = 3600               # the forecast window (seconds)
STEP = 300                   # one training sample every STEP seconds

Vector = List[float]


def _travel_times_from(graph: PlanningGraph, start: str) -> Dict[str, float]:
    """Dijkstra from one node to every reachable node (expected travel times)."""
    best = {start: 0.0}
    heap = [(0.0, start)]
    while heap:
        t, node = heapq.heappop(heap)
        if t > best[node]:
            continue
        for to, cost, _ in graph.adjacency.get(node, []):
            if t + cost < best.get(to, math.inf):
                best[to] = t + cost
                heapq.heappush(heap, (t + cost, to))
    return best


def station_regions(graph: PlanningGraph) -> Dict[str, str]:
    """node id -> id of the station that reaches it fastest.

    Travel is measured *from* the station to the node, the direction a
    responder drives. On equal times the station with the smallest id wins,
    so the result never depends on dictionary order.
    """
    stations = sorted(n for n, node in graph.nodes.items() if node.type in STATION_TYPES)
    if not stations:
        raise ValueError("the graph has no stations")
    best: Dict[str, Tuple[float, str]] = {}
    for station in stations:
        for node, t in _travel_times_from(graph, station).items():
            if node not in best or t < best[node][0]:
                best[node] = (t, station)
    unreached = sorted(set(graph.nodes) - set(best))
    if unreached:
        raise ValueError(f"no station can reach node(s) {unreached}")
    return {node: station for node, (_, station) in best.items()}


class DayIndex:
    """The incidents of one day, as sorted release times per region.

    Lets features and targets be counted with binary search instead of
    scanning the whole day for every sample.
    """

    def __init__(self, incidents: Sequence[Incident], region_of: Dict[str, str]):
        self.regions: List[str] = sorted(set(region_of.values()))
        self._times: Dict[str, List[float]] = {r: [] for r in self.regions}
        for inc in incidents:
            self._times[region_of[inc.location]].append(inc.timestamp)
        for times in self._times.values():
            times.sort()

    def count(self, region: str, after: float, upto: float) -> int:
        """Number of incidents in ``region`` with after < timestamp <= upto."""
        times = self._times[region]
        return bisect_right(times, upto) - bisect_right(times, after)

    def features(self, t: float) -> Vector:
        x: Vector = []
        for window in WINDOWS:
            x.extend(float(self.count(r, t - window, t)) for r in self.regions)
        x.append(t / DAY_LENGTH)
        return x

    def target(self, t: float) -> Vector:
        return [float(self.count(r, t, t + HORIZON)) for r in self.regions]

    def samples(self) -> Tuple[List[Vector], List[Vector]]:
        """(features, targets) at t = 0, STEP, 2*STEP, ... < DAY_LENGTH."""
        times = range(0, int(DAY_LENGTH), STEP)
        return [self.features(t) for t in times], [self.target(t) for t in times]


def generated_day(seed: int, split: str, day: int) -> List[Incident]:
    """All incidents of one generated day: offline training data only.

    The planner itself never calls this; during a simulation the forecast only
    receives incidents that the release interface has already released.
    """
    return GeneratorSource(seed, split, day).release_until(DAY_LENGTH)


def dataset(seed: int, split: str, days: int, region_of: Dict[str, str]):
    """Stack the samples of days 0..days-1 of a split."""
    X: List[Vector] = []
    Y: List[Vector] = []
    for day in range(days):
        x, y = DayIndex(generated_day(seed, split, day), region_of).samples()
        X.extend(x)
        Y.extend(y)
    return X, Y


# --- Two simple reference forecasts; the MLP must beat these to be useful ---

def last_hour_forecast(x: Vector) -> Vector:
    """"The last hour repeats": the count of the last 60 minutes per region.

    Before t = 3600 the look-back window is shorter than an hour, so the count
    is scaled up to an hourly rate (at t = 0 nothing is known: predict 0).
    """
    regions = (len(x) - 1) // len(WINDOWS)
    t = x[-1] * DAY_LENGTH
    last_hour = x[2 * regions: 3 * regions]
    if t <= 0:
        return [0.0] * regions
    return [c * HORIZON / min(t, HORIZON) for c in last_hour]


class TimeOfDayAverage:
    """"The average for this time of day": per region and sample time, the mean
    target over the training days."""

    def fit(self, X: List[Vector], Y: List[Vector]) -> "TimeOfDayAverage":
        sums: Dict[int, Vector] = {}
        counts: Dict[int, int] = {}
        for x, y in zip(X, Y):
            slot = self._slot(x)
            acc = sums.setdefault(slot, [0.0] * len(y))
            for i, v in enumerate(y):
                acc[i] += v
            counts[slot] = counts.get(slot, 0) + 1
        self.mean = {s: [v / counts[s] for v in acc] for s, acc in sums.items()}
        return self

    def __call__(self, x: Vector) -> Vector:
        return list(self.mean[self._slot(x)])

    @staticmethod
    def _slot(x: Vector) -> int:
        return round(x[-1] * DAY_LENGTH / STEP)


def forecast_errors(predict: Callable[[Vector], Vector], X: List[Vector], Y: List[Vector]) -> dict:
    """MAE and RMSE per region-hour, and how often the region predicted busiest
    is really (one of) the busiest: what a repositioning rule depends on."""
    abs_sum = sq_sum = 0.0
    n = hits = 0
    for x, y in zip(X, Y):
        p = predict(x)
        for pv, yv in zip(p, y):
            abs_sum += abs(pv - yv)
            sq_sum += (pv - yv) ** 2
            n += 1
        top = max(range(len(p)), key=lambda i: (p[i], -i))
        hits += y[top] == max(y)
    return {"mae": abs_sum / n, "rmse": math.sqrt(sq_sum / n), "top_region_hit": hits / len(X)}
