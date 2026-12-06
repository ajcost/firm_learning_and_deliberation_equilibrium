# Test suite

Run from the repo root (`pytest.ini` puts the root on `sys.path`, so
`from src... import ...` works without installing the package):

```bash
pytest                    # whole suite
pytest -m gp              # Gaussian-process tests only
pytest -m "not slow"      # skip full-model solves
pytest tests/reasoning -k spectrum
```

One file per module, mirroring `src/simulation/`:

| file | covers |
| --- | --- |
| `conftest.py` | the shared seed; every module's tests build their own objects |
| `belief/test_kernels.py` | `belief/kernels.py` — RBF and Laplacian values, symmetry, PSD |
| `belief/test_priors.py` | `belief/priors.py` — flow + discounted continuation |
| `belief/test_gp.py` | `belief/gp.py` — the four-term TD covariance, Schur updating, prediction |
| `reasoning/test_planner.py` | `reasoning/planner.py` — softmax, entropy, spectrum, water level, mesh weighting |
| `reasoning/test_oracle.py` | `reasoning/oracle.py` — `w'Q*` from a solved VFI agent, the priced answer noise |
| `environment/test_menu.py` | `environment/menu.py` + `EntrepreneurEnvironment.menu` — cells and their areas |
| `environment/test_investment.py` | `environment/investment.py` + `base.py` — flow by hand, (k', b') menu, features, step, partial irreversibility |
| `agents/test_experience_reasoning_agent.py` | `agents/experience_reasoning_agent.py` — a full period, buying signals, filing experience |
| `agents/test_vfi.py` | `agents/vfi.py` — k* and ω̄ vs. analytic, Q* = V at the policy, refined V ≥ discrete V, learned b' = known optimum, irreversibility, feasibility, grid warning |
| `test_driver.py` | `driver.py` — the period loop's order and its recorded path |
| `test_imports.py` | the one-way dependency graph (`belief`/`reasoning`/`environment` are leaves) |

Markers are declared in `pytest.ini` (`--strict-markers` is on, so register a new one there
before using it).
