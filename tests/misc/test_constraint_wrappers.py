"""Tests for the problem wrappers which transform the constraints or bounds of a problem."""

import numpy as np
import pytest

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.constraints.as_obj import ConstraintsAsObjective
from pymoo.constraints.as_penalty import ConstraintsAsPenalty
from pymoo.constraints.from_bounds import ConstraintsFromBounds
from pymoo.core.evaluator import Evaluator
from pymoo.core.population import Population
from pymoo.core.problem import Problem
from pymoo.optimize import minimize
from pymoo.problems import get_problem


class Constrained(Problem):
    def __init__(self, n_obj, n_ieq_constr, n_eq_constr):
        super().__init__(
            n_var=2, n_obj=n_obj, n_ieq_constr=n_ieq_constr, n_eq_constr=n_eq_constr, xl=[0.0, 1.0], xu=[2.0, 4.0]
        )

    def _evaluate(self, X, out, *args, **kwargs):
        out["F"] = np.column_stack([(k + 1) * X.sum(axis=1) for k in range(self.n_obj)])
        if self.n_ieq_constr > 0:
            out["G"] = X[:, [0]] - 1.0
        if self.n_eq_constr > 0:
            out["H"] = X[:, [1]] - 2.0


X = np.array([[0.5, 2.0], [1.5, 2.0], [0.5, 3.0], [2.0, 4.0]])

# all combinations of having inequality and equality constraints or not
CONSTRAINTS = [(0, 0), (1, 0), (0, 1), (1, 1)]


def violation(problem):
    # the default configuration allows equality constraints to be violated by 1e-4
    ieq = np.maximum(0.0, X[:, 0] - 1.0) * problem.n_ieq_constr
    eq = np.maximum(0.0, np.abs(X[:, 1] - 2.0) - 1e-4) * problem.n_eq_constr
    return (ieq + eq)[:, None]


def evaluate(problem):
    """The objectives returned by the problem directly and by the evaluator all algorithms are using."""
    direct = problem.evaluate(X, return_values_of=["F"])
    by_evaluator = Evaluator().eval(problem, Population.new(X=X)).get("F")
    np.testing.assert_array_equal(direct, by_evaluator)
    np.testing.assert_array_equal(direct, problem.evaluate(X))
    np.testing.assert_array_equal(direct[0], problem.evaluate(X[0]))
    return direct


@pytest.mark.parametrize("n_obj", [1, 2, 3])
@pytest.mark.parametrize("n_ieq_constr,n_eq_constr", CONSTRAINTS)
def test_penalty_is_added_to_each_objective(n_obj, n_ieq_constr, n_eq_constr):
    problem = Constrained(n_obj, n_ieq_constr, n_eq_constr)
    F = evaluate(ConstraintsAsPenalty(problem, penalty=10.0))
    np.testing.assert_allclose(F, problem.evaluate(X, return_values_of=["F"]) + 10.0 * violation(problem))


@pytest.mark.parametrize("n_obj", [1, 2])
@pytest.mark.parametrize("n_ieq_constr,n_eq_constr", CONSTRAINTS)
def test_violation_as_objective(n_obj, n_ieq_constr, n_eq_constr):
    problem = Constrained(n_obj, n_ieq_constr, n_eq_constr)
    CV = violation(problem)

    np.testing.assert_allclose(evaluate(ConstraintsAsObjective(problem, append=False)), CV)

    expected = np.column_stack([CV, problem.evaluate(X, return_values_of=["F"])])
    np.testing.assert_allclose(evaluate(ConstraintsAsObjective(problem, append=True)), expected)


@pytest.mark.parametrize("remove_bonds", [True, False])
@pytest.mark.parametrize("n_ieq_constr", [0, 1])
def test_constraints_from_bounds(remove_bonds, n_ieq_constr):
    problem = Constrained(2, n_ieq_constr, 0)
    wrapped = ConstraintsFromBounds(problem, remove_bonds=remove_bonds)
    assert wrapped.has_bounds() != remove_bonds

    F, G = wrapped.evaluate(X)
    np.testing.assert_array_equal(F, problem.evaluate(X, return_values_of=["F"]))
    np.testing.assert_array_equal(F, wrapped.evaluate(X, return_values_of=["F"]))
    np.testing.assert_allclose(G[:, n_ieq_constr:], np.column_stack([problem.xl - X, X - problem.xu]))
    if n_ieq_constr > 0:
        np.testing.assert_allclose(G[:, :1], X[:, [0]] - 1.0)


def test_minimize_multi_objective_with_penalty():
    problem = get_problem("bnh")
    res = minimize(ConstraintsAsPenalty(problem, penalty=100.0), NSGA2(pop_size=20), ("n_gen", 30), seed=1)
    assert res.F.shape[1] == 2
    assert problem.evaluate(res.X, return_values_of=["G"]).max() <= 0.0


def test_minimize_violation_only():
    problem = Constrained(2, 1, 0)
    res = minimize(ConstraintsAsObjective(problem, append=False), GA(pop_size=20), ("n_gen", 10), seed=1)
    np.testing.assert_allclose(res.F, 0.0)
