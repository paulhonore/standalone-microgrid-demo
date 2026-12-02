# Standalone microgrid: one fuel tank, no refilling

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24732239.svg)](https://doi.org/10.5281/zenodo.24732239)

**Live demo: https://paulhonore.github.io/standalone-microgrid-demo/**

**The microgrid is standalone (islanded): there is no connection to the power grid.**
**The fuel tank is filled only once, at the beginning of the planning period. There is no refuelling.**

Cost-optimal management of solar panels, a battery and a fuel generator over one week, computed by
stochastic optimal control. The page shows simulated weeks hour by hour, compares three strategies
and displays the optimal decision rule and the value function. The tank size (20 l benchmark, up to
100 l) and the penalty for unserved demand can be changed to see their effect on the control.

Paper: P. H. Takam and N. Fruiba, *Stochastic Optimal Control for the Cost-Optimal Management of a
Standalone Microgrid*. Preprint (earlier title): [arXiv:2511.00167](https://arxiv.org/abs/2511.00167).

Authors: Paul Honore Takam ([ORCID 0000-0002-1807-0088](https://orcid.org/0000-0002-1807-0088)) and Nathalie Fruiba.

## Solver code

[`solver/microgrid_dp.py`](solver/microgrid_dp.py) is a short dynamic programming solver of the Bellman
equation for this microgrid (parameters, solver, plots). It is a simplified version: the next battery
and fuel levels are replaced by their conditional means, so its numbers are close to, but not
identical with, those of the paper.

```
pip install -r solver/requirements.txt
python solver/microgrid_dp.py
```

## Citation

Please cite the demo and the paper; see [`CITATION.cff`](CITATION.cff) (GitHub: "Cite this repository").

Demo DOI (version 1.0.0): [10.5281/zenodo.24732239](https://doi.org/10.5281/zenodo.24732239)

## License

[MIT](LICENSE). This repository contains the demo page, its precomputed data and the simplified solver in `solver/`.
The code that produced the tables of the paper is not part of it.
