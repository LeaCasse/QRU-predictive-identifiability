# QRU predictive identifiability

Code and data for *Hidden spectral paths and predictive identifiability in quantum data reuploading*.

Use Python 3.12.

```bash
python -m pip install -r requirements.txt
python reproduce.py checks
python reproduce.py figures
```

Figures are written to `build/figures/`. To rerun an experiment, use `python reproduce.py <target>`. Outputs go to `build/runs/`. Run `python reproduce.py --help` for the target list.

| Results | Targets |
| --- | --- |
| Path constraints and probes | `attainable-set`, `depth-family`, `control-design`, `channel-probes` |
| Forecasts and controls | `streams`, `noisy-streams`, `latent-monitoring`, `review-controls` |
| Training and observability | `branch-selection`, `shot-covariance`, `optimizer`, `observability`, `two-qubit` |
| Passive replay and hardware | `real`, `hardware-noise`, `metric-noise`, `interval-noise` |

`data/` and `results/` hold the reference inputs and outputs, including the IBM counts used by the offline diagnostics. These diagnostics run without an IBM account. The algebraic constraints target, `algebraic-fiber`, uses `requirements-symbolic.txt`.
