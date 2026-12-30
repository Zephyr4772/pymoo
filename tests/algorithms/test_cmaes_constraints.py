import numpy as np
import pytest

from pymoo.algorithms.soo.nonconvex.cmaes import BIPOPCMAES, CMAES, ConstrainedFitness, SimpleCMAES
from pymoo.core.evaluator import Evaluator
from pymoo.core.population import Population
from pymoo.optimize import minimize
from pymoo.problems import get_problem


@pytest.mark.parametrize("algorithm", [CMAES, SimpleCMAES, BIPOPCMAES])
@pytest.mark.parametrize("name, tolerance", [("g6", 1e-3), ("g9", 1e-2)])
def test_optimum_is_found_when_the_first_samples_are_infeasible(algorithm, name, tolerance):
    problem = get_problem(name)

    res = minimize(problem, algorithm(), ("n_eval", 3000), seed=1)

    optimum = problem.pareto_front().item()
    assert res.F is not None, "no feasible solution found"
    assert res.CV.item() == 0.0
    assert abs(res.F.item() - optimum) < tolerance * abs(optimum)


def test_objective_values_of_infeasible_solutions_are_kept():
    problem = get_problem("g6")

    res = minimize(problem, CMAES(), ("n_eval", 60), seed=1, save_history=True)

    for entry in res.history:
        X, F = entry.pop.get("X", "F")
        np.testing.assert_allclose(F, problem.evaluate(X, return_values_of=["F"]))


def evaluated(problem, X):
    return Evaluator().eval(problem, Population.new("X", np.array(X, dtype=float)))


def test_fitness_ranks_feasible_first_and_then_by_violation():
    pop = evaluated(get_problem("g6"), [[14.095, 0.843], [15.0, 5.0], [13.5, 5.0], [50.0, 50.0]])
    f, cv, feas = pop.get("f"), pop.get("cv"), pop.get("feas")
    assert feas.any() and (~feas).sum() > 1

    fitness = ConstrainedFitness()(pop)

    np.testing.assert_array_equal(fitness[feas], f[feas])
    assert fitness[~feas].min() > f.max()
    np.testing.assert_array_equal(np.argsort(fitness[~feas]), np.argsort(cv[~feas]))
    np.testing.assert_array_equal(pop.get("f"), f)


def test_infeasible_solutions_stay_behind_earlier_ones_and_the_target():
    problem = get_problem("g6")
    first, second = evaluated(problem, [[90.0, 90.0]]), evaluated(problem, [[13.5, 5.0]])
    assert not first.get("feas").any() and not second.get("feas").any()

    fitness = ConstrainedFitness()
    fitness(first)
    assert fitness(second).item() > first.get("f").item()

    assert ConstrainedFitness(ftarget=1e9)(second).item() > 1e9
