import numpy as np
import pytest

from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.core.duplicate import DefaultDuplicateElimination, HashDuplicateElimination
from pymoo.core.population import Population
from pymoo.operators.crossover.hux import HUX
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.operators.sampling.rnd import BinaryRandomSampling
from pymoo.optimize import minimize
from pymoo.problems.single.knapsack import create_random_knapsack_problem


def population(values):
    X = np.empty(len(values), dtype=object)
    X[:] = values
    return Population.create(*[Population.new(X=[x])[0] for x in X])


def n_unique(values, **kwargs):
    return len(HashDuplicateElimination(**kwargs).do(population(values)))


def test_same_result_as_default():
    X = np.random.default_rng(1).integers(-2, 3, size=(200, 3))
    pop, other = Population.new(X=X[:120]), Population.new(X=X[120:])

    for args in [(), (other,)]:
        expected = DefaultDuplicateElimination().do(pop, *args).get("X")
        actual = HashDuplicateElimination().do(pop, *args).get("X")
        assert 0 < len(actual) < len(pop)
        np.testing.assert_array_equal(np.unique(actual, axis=0), np.unique(expected, axis=0))
        assert len(actual) == len(expected)


def test_different_values_are_kept():
    # these have the same hash
    assert n_unique([np.array([-1]), np.array([-2])]) == 2

    # and these have the same string
    a = np.zeros(2000)
    b = a.copy()
    b[1000] = 1
    assert n_unique([a, b, a.copy()]) == 2
    assert n_unique([np.array([0.1]), np.array([0.1 + 1e-12])]) == 2


def test_variables_that_are_not_arrays_of_numbers():
    assert n_unique([np.array(["a", "b"], dtype=object), np.array(["a", "b"], dtype=object)]) == 1
    assert n_unique([{"x": 1, "y": "a"}, {"y": "a", "x": 1}, {"x": 2, "y": "a"}]) == 2


def test_custom_func():
    X = [np.array([1, 2]), np.array([1, 3]), np.array([2, 2])]
    assert n_unique(X, func=lambda ind: ind.X[0]) == 2
    assert n_unique(X, func=lambda ind: ind.X[:1]) == 2


def test_value_without_hash():
    with pytest.raises(Exception, match="Hash could not be calculated"):
        n_unique([np.array([1])], func=lambda ind: bytearray(b"a"))


def test_ga_has_no_duplicates():
    algorithm = GA(
        pop_size=40,
        sampling=BinaryRandomSampling(),
        crossover=HUX(),
        mutation=BitflipMutation(),
        eliminate_duplicates=HashDuplicateElimination(),
    )
    res = minimize(create_random_knapsack_problem(12), algorithm, ("n_gen", 10), seed=1)
    X = res.pop.get("X").astype(int)
    assert len(np.unique(X, axis=0)) == len(X)
