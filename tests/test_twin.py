import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twin import Network, Disruption, Action, simulate

NET = Network("ref")
SEEDS = [1, 2, 3]


def test_reproducible_crn():
    a = simulate(NET, Disruption(), Action(), SEEDS); b = simulate(NET, Disruption(), Action(), SEEDS)
    assert np.allclose(a["total_cost"], b["total_cost"])


def test_material_balance_baseline_and_disrupted():
    for dis, act in [(Disruption(), Action()), (Disruption({"PLANT_001": [0.9, 0, 30, 10]}), Action(shift=("PLANT_001",))),
                     (Disruption({"PORT_IMP_001": [0.9, 0, 14, 5]}), Action(divert=("PORT_IMP_001",))),
                     (Disruption({"PORT_EXP_001": [0.9, 0, 14, 5]}), Action(divert=("PORT_EXP_001",), expedite=("WH_000",))),
                     (Disruption({"T1_003": [1.0, 0, 40, 5]}), Action(alt=("T1_003",), realloc=("WH_001",)))]:
        r = simulate(NET, dis, act, SEEDS)
        assert np.abs(r["balance_residual"]).max() < 1e-6


def test_no_disruption_full_service():
    r = simulate(NET, Disruption(), Action(), SEEDS)
    assert r["fill_rate"].min() > 0.999 and r["backorder_cost"].max() == 0


def test_unexposed_counterfactual_equals_baseline():
    a = simulate(NET, Disruption(), Action(), SEEDS); b = simulate(NET, Disruption({}, {}), Action(), SEEDS)
    assert np.allclose(a["total_cost"], b["total_cost"])


def test_disruption_increases_backorders_and_mitigation_costs_nonnegative():
    base = simulate(NET, Disruption(), Action(), SEEDS)
    d = Disruption({"PORT_IMP_001": [0.9, 0, 30, 5]})
    h = simulate(NET, d, Action(), SEEDS); m = simulate(NET, d, Action(divert=("PORT_IMP_001",)), SEEDS)
    assert h["backorder_cost"].mean() > base["backorder_cost"].mean()
    assert m["mitigation_cost"].min() >= 25000 and m["backorder_cost"].mean() < h["backorder_cost"].mean()


def test_execution_delay_changes_timing_only():
    from twin import Twin
    d = Disruption({"PORT_IMP_001": [0.9, 0, 30, 5]}); a = Action(divert=("PORT_IMP_001",))
    r0 = Twin(NET, d, a, SEEDS, 0).run(); r7 = Twin(NET, d, a, SEEDS, 7).run()
    assert np.abs(r7["balance_residual"]).max() < 1e-6 and not np.allclose(r0["total_cost"], r7["total_cost"])


def test_zero_demand_scenario():
    import copy
    n2 = copy.copy(NET); n2.dem = NET.dem.copy(); n2.dem[n2.mk] = 0.0
    r = simulate(n2, Disruption(), Action(), SEEDS)
    assert r["backorder_cost"].max() == 0
