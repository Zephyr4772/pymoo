import numpy as np
import pytest

from pymoo.indicators.rmetric import RMetric
from pymoo.problems import get_problem


@pytest.mark.parametrize("delta", [0.05, 0.2, 0.4])
def test_rigd_of_the_pareto_front_is_zero_for_any_delta(delta):
    problem = get_problem("zdt1")
    pf = problem.pareto_front(n_pareto_points=101)
    ref_points = np.array([[0.25, 0.5]])

    rigd, _ = RMetric(problem, ref_points, delta=delta, pf=pf).do(pf)

    np.testing.assert_allclose(rigd, 0.0, atol=1e-8)


@pytest.mark.parametrize("to_weights", [list, tuple, np.array])
def test_weights(to_weights):
    problem = get_problem("zdt1")
    pf = problem.pareto_front(n_pareto_points=101)
    F = pf + 0.02
    ref_points = np.array([[0.3, 0.4], [0.8, 0.2]])

    # equal weights of one are the default
    default = RMetric(problem, ref_points, pf=pf).do(F)
    np.testing.assert_allclose(RMetric(problem, ref_points, w=to_weights([1.0, 1.0]), pf=pf).do(F), default)

    w = np.array([0.8, 0.2])
    rmetric = RMetric(problem, ref_points, w=to_weights(w), pf=pf)
    np.testing.assert_allclose(rmetric.w_points, ref_points + 2 * w)
    assert not np.allclose(rmetric.do(F), default)


def test_ref_points_as_list():
    problem = get_problem("zdt1")
    pf = problem.pareto_front(n_pareto_points=101)
    ref_points = [[0.3, 0.4], [0.8, 0.2]]

    actual = RMetric(problem, ref_points, pf=pf).do(pf + 0.02)
    np.testing.assert_allclose(actual, RMetric(problem, np.array(ref_points), pf=pf).do(pf + 0.02))
