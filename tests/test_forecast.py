"""Tests for the forecast data pipeline and the reference forecasts (Phase B, step B1)."""

import pytest

from ers import forecast as F
from ers.data_loader import Incident, Node
from ers.graph import PlanningGraph
from ers.release import DAY_LENGTH


def _graph(nodes, costs):
    """nodes: {id: (x, type)}; costs: {(from, to): seconds} (directed)."""
    node_objs = {n: Node(n, n, float(x), 0.0, kind) for n, (x, kind) in nodes.items()}
    adjacency = {n: [] for n in nodes}
    for (frm, to), cost in costs.items():
        adjacency[frm].append((to, cost, (frm, to)))
    return PlanningGraph(node_objs, adjacency, costs, set(), max_speed=1.0)


def _inc(iid, location, timestamp):
    return Incident(iid, location, "High", timestamp + 600, "First aid", timestamp, 300)


def test_regions_follow_travel_time_not_distance():
    # A lies next to H1 on the map, but P1 can drive there much faster.
    graph = _graph(
        {"H1": (0, "hospital"), "P1": (10, "police"), "A": (1, "normal")},
        {("H1", "A"): 100.0, ("P1", "A"): 10.0, ("A", "H1"): 1.0},
    )
    assert F.station_regions(graph) == {"H1": "H1", "P1": "P1", "A": "P1"}


def test_region_ties_go_to_the_smallest_station_id():
    graph = _graph(
        {"P1": (0, "police"), "H1": (10, "hospital"), "A": (5, "normal")},
        {("P1", "A"): 10.0, ("H1", "A"): 10.0},
    )
    assert F.station_regions(graph)["A"] == "H1"


def test_a_node_no_station_can_reach_is_an_error():
    graph = _graph({"H1": (0, "hospital"), "A": (5, "normal")}, {("A", "H1"): 1.0})
    with pytest.raises(ValueError, match="no station can reach"):
        F.station_regions(graph)


def test_feature_windows_and_target_are_half_open():
    region_of = {"A": "H1", "B": "P1"}
    day = F.DayIndex(
        [_inc("1", "A", 0), _inc("2", "A", 3000), _inc("3", "A", 3600),
         _inc("4", "B", 3601), _inc("5", "B", 7200), _inc("6", "B", 7201)],
        region_of,
    )
    assert day.regions == ["H1", "P1"]
    # Windows (t-900, t], (t-1800, t], (t-3600, t] at t = 3600; time = 3600 / 12 h.
    assert day.features(3600) == [2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 3600 / DAY_LENGTH]
    # Target (3600, 7200]: the incident at exactly t is a feature, never a target.
    assert day.target(3600) == [0.0, 2.0]


def test_features_never_look_ahead_on_a_generated_day():
    incidents = F.generated_day(42, "training", 0)
    region_of = {inc.location: "R" + inc.location for inc in incidents}  # any regions will do
    full = F.DayIndex(incidents, region_of)
    for t in (0, 1800, 7200, 20000, 43100):
        released = [inc for inc in incidents if inc.timestamp <= t]
        assert F.DayIndex(released, region_of).features(t) == full.features(t)


def test_samples_cover_the_day_every_step():
    X, Y = F.DayIndex([_inc("1", "A", 10)], {"A": "H1"}).samples()
    assert len(X) == len(Y) == DAY_LENGTH // F.STEP
    assert [x[-1] * DAY_LENGTH for x in X[:3]] == [0, F.STEP, 2 * F.STEP]


def test_last_hour_forecast_scales_short_windows_to_an_hour():
    def x(t, last_hour):
        return [0.0, 0.0, 0.0, 0.0, last_hour, 0.0, t / DAY_LENGTH]  # 2 regions
    assert F.last_hour_forecast(x(0, 0)) == [0.0, 0.0]
    assert F.last_hour_forecast(x(1800, 3)) == [6.0, 0.0]
    assert F.last_hour_forecast(x(7200, 3)) == [3.0, 0.0]


def test_time_of_day_average_is_the_mean_per_slot():
    X = [[0.0, 0.0], [0.0, 0.0], [0.0, F.STEP / DAY_LENGTH]]
    Y = [[1.0], [3.0], [10.0]]
    avg = F.TimeOfDayAverage().fit(X, Y)
    assert avg([5.0, 0.0]) == [2.0]
    assert avg([0.0, F.STEP / DAY_LENGTH]) == [10.0]


def test_forecast_errors_by_hand():
    X = [[0.0], [0.0]]
    Y = [[2.0, 2.0], [0.0, 4.0]]
    predict = lambda x: [3.0, 1.0]
    e = F.forecast_errors(predict, X, Y)
    assert e["mae"] == pytest.approx((1 + 1 + 3 + 3) / 4)
    assert e["rmse"] == pytest.approx(((1 + 1 + 9 + 9) / 4) ** 0.5)
    # Sample 1: region 0 ties for busiest -> hit. Sample 2: region 1 was busiest -> miss.
    assert e["top_region_hit"] == 0.5
