import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from inventory_sim.config import InventoryParams
from inventory_sim.experiment import full_factorial
from inventory_sim.verification import run_all_checks


def test_verification_checks_pass():
    checks = run_all_checks(InventoryParams())
    failed = [c for c in checks if not c[1]]
    assert not failed, failed


def test_full_factorial_is_orthogonal():
    X = full_factorial(5)
    assert X.shape == (32, 5)
    assert all(abs(X[:, i] @ X[:, j]) == 0 for i in range(5) for j in range(i + 1, 5))
