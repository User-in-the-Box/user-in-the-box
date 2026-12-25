from types import SimpleNamespace

import numpy as np

from uitb.bm_models.effort_models import CumulativeFatigue, CumulativeFatigue3CCr


def test_cumulative_fatigue_matches_3ccr():
  """Both classes implement 3CC-r, so they must give the same muscle states under load and rest."""
  dt = 0.05
  model = SimpleNamespace(na=1)
  two_states = CumulativeFatigue(None, dt=dt)
  three_states = CumulativeFatigue3CCr(None, dt=dt)
  two_states.reset(model, None)
  three_states.reset(model, None)

  for load in (1.0, 0.0):
    data = SimpleNamespace(act=np.array([load]))
    for _ in range(int(60/dt)):
      two_states.cost(model, data)
      three_states.update(model, data)
    np.testing.assert_allclose(two_states._MA, three_states._MA, atol=1e-8)
    np.testing.assert_allclose(two_states._MR, three_states._MR, atol=1e-8)
