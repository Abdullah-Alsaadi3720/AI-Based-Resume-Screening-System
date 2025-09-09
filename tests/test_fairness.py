from src.eval.fairness import compute_fairness


def test_compute_fairness_basic():
    y_true = [0, 0, 0, 0]
    y_pred = [1, 1, 0, 0]
    sens = ["F", "M", "F", "M"]
    res = compute_fairness(y_true, y_pred, sens)
    assert "demographic_parity_difference" in res
