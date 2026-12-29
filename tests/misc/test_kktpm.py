import numpy as np
import pytest

from pymoo.constraints.from_bounds import ConstraintsFromBounds
from pymoo.core.problem import Problem
from pymoo.problems import get_problem
from pymoo.indicators.kktpm import KKTPM
from pymoo.gradient.automatic import AutomaticDifferentiation
from tests.problems.test_correctness import load

SETUP = {
    "bnh": {'utopian_eps': 0.0, "ideal": np.array([-0.05, -0.05]), "rho": 0.0},
    "zdt1": {'utopian_eps': 1e-3},
    "zdt2": {'utopian_eps': 1e-4},
    "zdt3": {'utopian_eps': 1e-4, "ideal": np.array([0.0, -1.0])},
    # "osy": {'utopian_eps': 0.0, "ideal": np.array([-300, -0.05]), "rho": 0.0}
}


@pytest.mark.parametrize('str_problem,params', SETUP.items())
def test_kktpm_correctness(str_problem, params):
    problem = get_problem(str_problem)
    problem = ConstraintsFromBounds(AutomaticDifferentiation(problem))

    X, F, G, dF, dG, kktpm = load("kktpm", str_problem, attrs=["x", "f", "g", "df", "dg", "kktpm"])
    _F, _G, _dF, _dG = problem.evaluate(X, return_values_of=["F", "G", "dF", "dG"])

    dF = dF.reshape(_dF.shape)

    np.testing.assert_almost_equal(F, _F, decimal=5)
    np.testing.assert_almost_equal(dF, _dF, decimal=5)

    if problem.has_constraints():
        G = G[:, :problem.n_ieq_constr]
        dG = dG[:, :problem.n_ieq_constr * problem.n_var].reshape(_dG.shape)

        np.testing.assert_almost_equal(G, _G, decimal=5)
        np.testing.assert_almost_equal(dG, _dG, decimal=5)

    # indices = np.random.permutation(X.shape[0])[:100]
    n, _ = X.shape
    indices = np.arange(n)

    # calculate the KKTPM measure
    _kktpm = KKTPM().calc(X[indices], problem, **params)

    error = np.abs(_kktpm - kktpm)
    for i in range(len(error)):

        if error[i] > 0.0001:
            print("Error for ", str_problem)
            print("index: ", i)
            print("Error: ", error[i])
            print("X", ",".join(np.char.mod('%f', X[i])))
            print("Python: ", _kktpm[i])
            print("Correct: ", kktpm[i])

            # os._exit(1)

    # make sure the results are almost equal
    np.testing.assert_almost_equal(kktpm, _kktpm, decimal=4)
    print(str_problem, error.mean())


def test_kktpm_does_not_modify_the_ideal_point():
    problem = AutomaticDifferentiation(ConstraintsFromBounds(get_problem("zdt2", n_var=3)))
    X = np.array([[0.3, 0.1, 0.2], [0.6, 0.2, 0.3]])

    # the cached ideal point of the problem is left untouched and repeated calls agree
    ideal = problem.ideal_point().copy()
    first = KKTPM().calc(X, problem)
    second = KKTPM().calc(X, problem)
    np.testing.assert_array_equal(problem.ideal_point(), ideal)
    np.testing.assert_array_equal(first, second)

    # an explicitly passed ideal point is not modified either
    explicit = np.zeros(2)
    third = KKTPM().calc(X, problem, ideal=explicit)
    np.testing.assert_array_equal(explicit, np.zeros(2))
    np.testing.assert_array_equal(first, third)


class WithInactiveConstraint(Problem):
    """The wrapped problem with one constraint that no solution can ever violate."""

    def __init__(self, problem):
        super().__init__(n_var=problem.n_var, n_obj=problem.n_obj, n_ieq_constr=1, xl=problem.xl, xu=problem.xu)
        self.problem = problem

    def _evaluate(self, X, out, *args, **kwargs):
        self.problem._evaluate(X, out, *args, **kwargs)
        out["G"] = 0.0 * X[:, :1] - 1.0


@pytest.mark.parametrize("str_problem", ["zdt1", "zdt2", "dtlz2", "sphere"])
def test_kktpm_unconstrained(str_problem):
    problem = get_problem(str_problem)
    X = np.random.default_rng(1).uniform(problem.xl, problem.xu, (20, problem.n_var))
    ideal = np.zeros(problem.n_obj)

    # an inactive constraint does not have any influence on the measure
    expected = KKTPM().calc(X, AutomaticDifferentiation(WithInactiveConstraint(problem)), ideal=ideal)
    actual = KKTPM().calc(X, AutomaticDifferentiation(problem), ideal=ideal)

    np.testing.assert_allclose(actual, expected, atol=1e-10)


def test_kktpm_unconstrained_is_zero_for_optimal_solutions_only():
    problem = get_problem("dtlz2")
    X = np.random.default_rng(1).uniform(0.1, 0.9, (20, problem.n_var))
    optimal = X.copy()
    optimal[:, problem.n_obj - 1:] = 0.5

    problem = AutomaticDifferentiation(problem)
    assert KKTPM().calc(optimal, problem, ideal=np.zeros(3)).max() < 0.01
    assert KKTPM().calc(X, problem, ideal=np.zeros(3)).min() > 0.05
