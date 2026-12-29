"""Tests for the adaptive epsilon constraint handling."""

import numpy as np
import pytest

from pymoo.algorithms.soo.nonconvex.de import DE
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.constraints.eps import AdaptiveEpsilonConstraintHandling
from pymoo.core.callback import Callback
from pymoo.core.evaluator import Evaluator
from pymoo.optimize import minimize
from pymoo.problems.single import G1

POP_SIZE = 20
N_GEN = 10


class Track(Callback):
    def __init__(self):
        super().__init__()
        self.n_eval, self.eps = [], []

    def notify(self, algorithm):
        self.n_eval.append(algorithm.evaluator.n_eval)
        self.eps.append(algorithm.adapted_config["cv_eps"])

        # a budget that is ignored must fail the test and not run forever
        assert algorithm.n_gen <= 2 * N_GEN, "The evaluation budget has been ignored."


def solve(algorithm, termination, **kwargs):
    algorithm = AdaptiveEpsilonConstraintHandling(algorithm, perc_eps_until=0.5)
    track = Track()
    minimize(G1(), algorithm, termination, seed=1, callback=track, **kwargs)
    return track


@pytest.mark.parametrize("clazz", [GA, DE])
def test_evaluation_budget_is_respected(clazz):
    track = solve(clazz(pop_size=POP_SIZE), ("n_eval", POP_SIZE * N_GEN))
    assert track.n_eval == [POP_SIZE * k for k in range(1, N_GEN + 1)]


def test_eps_decreases_with_the_evaluation_budget():
    by_eval = solve(GA(pop_size=POP_SIZE), ("n_eval", POP_SIZE * N_GEN))
    by_gen = solve(GA(pop_size=POP_SIZE), ("n_gen", N_GEN))

    # both runs have the same length, thus the epsilon follows the same schedule and reaches zero
    np.testing.assert_allclose(by_eval.eps, by_gen.eps)
    assert by_eval.eps[1] > 0.0
    assert by_eval.eps[-1] == 0.0


def test_provided_evaluator_counts_the_evaluations():
    evaluator = Evaluator()
    track = solve(GA(pop_size=POP_SIZE), ("n_gen", N_GEN), evaluator=evaluator)
    assert track.n_eval[-1] == evaluator.n_eval == POP_SIZE * N_GEN
