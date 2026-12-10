"""Phase B: move idle responders to where the forecast expects demand.

Every ``period`` seconds the planner asks ``Repositioner.decide`` which idle
responders should drive to the station of another region (a region is a
station area, see ``ers.forecast.station_regions``).

The rule ("most expected incidents per idle responder"):

1. The forecast gives, per region, the expected number of incidents in the
   next hour, computed from the incidents released so far (never later ones).
2. The supply of a region is the number of idle responders in it, plus the
   responders already driving there.
3. The idle responders are considered one at a time (in id order). Staying is
   worth  demand[own] / supply[own]  (the responder itself is part of that
   supply); moving to region g is worth  demand[g] / (1 + supply[g]).
   The responder moves to the best region only if that is at least
   ``min_gain`` better than staying, the drive takes at most ``max_move``
   seconds, and it arrives before its shift ends. The supply counts are
   updated after every move, so the next responder sees it.

A responder with a skill that an open incident still needs is not moved: that
incident may be waiting for a team that includes it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

from ers.data_loader import Incident, Responder
from ers.forecast import DayIndex


@dataclass(frozen=True)
class RepositionConfig:
    period: float = 300.0    # seconds between repositioning decisions
    # Expected incidents per hour per responder. Frozen at 0.5: the best of
    # 0.5 / 1 / 2 / 4 on the 24 validation days (results/tuning_validation).
    min_gain: float = 0.5
    max_move: float = 600.0  # longest drive to a standby station (seconds)


class Repositioner:
    """Decides reposition moves; the simulation carries them out."""

    def __init__(self, forecast: Callable[[List[float]], List[float]],
                 region_of: Dict[str, str], config: RepositionConfig = RepositionConfig()):
        self.forecast = forecast
        self.region_of = region_of
        self.config = config
        self.regions: List[str] = sorted(set(region_of.values()))
        model_regions = getattr(forecast, "regions", None)
        if model_regions is not None and list(model_regions) != self.regions:
            raise ValueError(
                f"the forecast model was trained for regions {list(model_regions)}, "
                f"but this city has {self.regions}"
            )

    def decide(
        self,
        now: float,
        released: Iterable[Incident],
        idle_ids: Sequence[str],
        heading_to: Dict[str, str],
        locations: Dict[str, str],
        responders_by_id: Dict[str, Responder],
        open_incidents: Sequence[Incident],
        routes,
    ) -> Dict[str, Tuple[List[str], str]]:
        """Return {responder id: (path to the standby station, target region)}.

        ``idle_ids``: free, on duty, not moving and not just dispatched.
        ``heading_to``: responder id -> target region, for moves in progress.
        ``released``: the incidents released up to ``now``.
        """
        demand = self.forecast(DayIndex(list(released), self.region_of).features(now))
        demand_of = dict(zip(self.regions, demand))

        supply = {r: 0 for r in self.regions}
        for rid in idle_ids:
            supply[self.region_of[locations[rid]]] += 1
        for region in heading_to.values():
            supply[region] += 1

        needed = set()
        for inc in open_incidents:
            needed |= inc.required_capabilities

        moves: Dict[str, Tuple[List[str], str]] = {}
        for rid in sorted(idle_ids):
            responder = responders_by_id[rid]
            if responder.capabilities & needed:
                continue  # an open incident may be waiting for a team with it
            here = self.region_of[locations[rid]]
            stay = demand_of[here] / supply[here]
            shift_end = responder.shift_end(now)
            best = None  # (value, region, path)
            for region in self.regions:
                if region == here:
                    continue
                route = routes.route(locations[rid], region)  # the region id is its station
                if route is None:
                    continue
                path, travel = route
                if travel > self.config.max_move:
                    continue
                if shift_end is None or now + travel > shift_end:
                    continue
                value = demand_of[region] / (1 + supply[region])
                if best is None or value > best[0]:
                    best = (value, region, path)
            if best is not None and best[0] - stay >= self.config.min_gain:
                _, region, path = best
                moves[rid] = (path, region)
                supply[here] -= 1
                supply[region] += 1
        return moves
