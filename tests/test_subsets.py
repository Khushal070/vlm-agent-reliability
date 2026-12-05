"""H1 sensitivity subset (D-05b): images with 3 distinct k across the nonzero rates."""
import pytest

from vlmtrust.config import MANIFEST_DIR, load_experiment
from vlmtrust.data.build_manifest import load_manifest
from vlmtrust.metrics.subsets import distinct_k, graded_k_image_ids

CFG = load_experiment()
RATES = CFG["error_rates"]


@pytest.mark.parametrize("n,levels", [(2, 1), (3, 2), (4, 2), (5, 3), (10, 3), (20, 3)])
def test_distinct_k(n, levels):
    # k = max(1, round_half_up(rate * n)): n=2 -> 1,1,1; n=3 -> 1,1,2; n=5 -> 1,2,3
    assert distinct_k(n, RATES) == levels


def test_zero_rate_is_ignored():
    assert distinct_k(10, [0.0, 0.1]) == 1


@pytest.mark.parametrize("domain,expected", [("coco", 14), ("aerial", 31), ("industrial", 49)])
def test_subset_sizes_on_current_manifests(domain, expected):
    """Numbers logged in D-05b. If a manifest changes, this fails and D-05b must be updated."""
    if not (MANIFEST_DIR / f"{domain}.jsonl").exists():
        pytest.skip()
    assert len(graded_k_image_ids(load_manifest(domain), RATES)) == expected


def test_config_names_discrepancy_as_primary_axis():
    a = CFG["analysis"]
    assert a["h1_primary_axis"] == "discrepancy" and a["sensitivity_graded_k"] is True
    assert set(a["h1_secondary_axes"]) == {"nominal_rate", "realized_rate"}
