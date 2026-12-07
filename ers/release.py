"""Incident releases: the planner only learns about an incident once it is released.

Both sources below offer the same method, ``release_until(t)``, with the rule of
the supplied generator: it returns each incident once, on the first call at or
after its timestamp. Times must be finite, nonnegative and nondecreasing. The
simulation only uses this method, so it cannot tell the two sources apart and
cannot see future incidents.

* ``CsvReplay``: replays the incidents of a scenario folder (incidents.csv).
* ``GeneratorSource``: wraps the supplied ``IncidentGenerator`` for one
  generated day (seed, split, day), without writing files.
"""

from __future__ import annotations

import math
import os
import sys
from typing import List

from .data_loader import Incident, incident_from_row

# The supplied generator package (incident_generator.py, demand_process.py, city/).
GENERATOR_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "generator"
)
CITY_DIR = os.path.join(GENERATOR_DIR, "city")

# Length of a generated day in seconds. Public: the README describes 12-hour
# incident days. The simulation asks for new incidents until this time.
DAY_LENGTH = 12 * 3600


class CsvReplay:
    """Release a list of incidents (e.g. from incidents.csv) by timestamp."""

    def __init__(self, incidents: List[Incident]):
        # Stable sort: incidents with the same timestamp keep their file order.
        self._incidents = sorted(incidents, key=lambda inc: inc.timestamp)
        self._index = 0
        self._time = 0.0

    def release_until(self, simulation_time: float) -> List[Incident]:
        """Return the not yet released incidents with timestamp <= simulation_time."""
        if not math.isfinite(simulation_time) or simulation_time < self._time:
            raise ValueError("simulation time must be finite, nonnegative and nondecreasing")
        released = []
        while (
            self._index < len(self._incidents)
            and self._incidents[self._index].timestamp <= simulation_time
        ):
            released.append(self._incidents[self._index])
            self._index += 1
        self._time = float(simulation_time)
        return released


class GeneratorSource:
    """Release the incidents of one generated day, straight from the generator."""

    def __init__(self, seed: int, split: str = "training", day: int = 0,
                 demand_scale: float = 1.0):
        # The generator imports its helper module (demand_process) by plain
        # name, so its folder must be on the import path.
        if GENERATOR_DIR not in sys.path:
            sys.path.insert(0, GENERATOR_DIR)
        from incident_generator import IncidentGenerator

        self._generator = IncidentGenerator(
            seed=seed, day=day, split=split, demand_scale=demand_scale, city=CITY_DIR
        )

    def release_until(self, simulation_time: float) -> List[Incident]:
        """Return the newly released incidents, converted to ``Incident`` objects."""
        return [incident_from_row(row) for row in self._generator.release_until(simulation_time)]
