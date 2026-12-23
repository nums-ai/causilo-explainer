"""Run separately from the public package suite with pytest research/."""

import pandas as pd
import pytest

from research.context_shapley import context_contributions
from tests._fixtures import ContextMean, Fit


@pytest.mark.parametrize("orders", [None, 8])
def test_research_attribution_reconstructs_score(orders):
    x = pd.DataFrame({"x": [1, 2, 3]})
    run = Fit(ContextMean()).fit(x, pd.Series([1, 3, 8])).run(x.iloc[:1])
    result = context_contributions(run, reference_positions=[0], n_permutations=orders)
    assert result.baseline == 1
    assert result.baseline + result.contributions.sum() == pytest.approx(4)
