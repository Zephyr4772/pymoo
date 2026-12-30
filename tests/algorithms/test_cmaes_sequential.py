import numpy as np
import pytest

from pymoo.algorithms.soo.nonconvex.cmaes import BIPOPCMAES, CMAES
from pymoo.problems import get_problem


@pytest.mark.parametrize("algorithm", [CMAES, BIPOPCMAES])
def test_solutions_are_evaluated_one_at_a_time(algorithm):
    problem = get_problem("sphere", n_var=3)
    algorithm = algorithm(parallelize=False)
    algorithm.setup(problem, termination=("n_eval", 400), seed=1)

    sizes = []
    while algorithm.has_next():
        infills = algorithm.ask()
        sizes.append(len(infills))
        algorithm.evaluator.eval(problem, infills)
        algorithm.tell(infills=infills)

    # the first one is the sampling that x0 is selected from
    assert set(sizes[1:]) == {1}
    assert algorithm.evaluator.n_eval == 400
    assert algorithm.result().F.item() < 1e-6


def test_sequential_and_parallel_evaluation_visit_the_same_solutions():
    problem = get_problem("sphere", n_var=3)
    X = []
    for parallelize in [False, True]:
        algorithm = CMAES(parallelize=parallelize)
        algorithm.setup(problem, termination=("n_eval", 90), seed=1)
        visited = []
        while algorithm.has_next():
            infills = algorithm.ask()
            visited.extend(infills.get("X"))
            algorithm.evaluator.eval(problem, infills)
            algorithm.tell(infills=infills)
        X.append(np.array(visited)[:90])

    np.testing.assert_allclose(X[0], X[1])
