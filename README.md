# Connectivity-Constrained UAV Base-Station Placement (Antakya case study)

Code for the term paper *"Connectivity-Constrained Placement of UAV Base Stations for
Post-Earthquake Emergency Networks: A Mixed-Integer Optimization Case Study of Antakya"*.

K drone-mounted base stations must be placed over a city whose cellular network
is down after an earthquake. Each UAV covers a radius derived from an air-to-ground
channel model, serves a limited number of people, and must reach a single satellite
gateway through a multi-hop chain of other UAVs. The problem is a MILP (capacitated
maximal covering + single-commodity-flow connectivity) solved with HiGHS and compared
with greedy, simulated annealing and backhaul-agnostic baselines.

## Layout
| Path | Content |
|---|---|
| `src/uavnet/channel.py` | Al-Hourani LoS model, coverage radius |
| `src/uavnet/data.py` | OpenStreetMap building download (cached) → population cells; synthetic generator |
| `src/uavnet/instance.py` | Candidate grid, coverage sets, backhaul graph |
| `src/uavnet/milp.py` | Model (P), LP relaxation, MCLP and degree-2 variants |
| `src/uavnet/heuristics.py` | k-means, MCLP greedy, path-ratio connected greedy, simulated annealing |
| `src/uavnet/evaluate.py` | Independent evaluator (BFS connectivity + capacitated assignment LP), failure analysis |
| `experiments/config.py` | **Every parameter used in the paper** |
| `experiments/run_all.py` | Runs experiments E1–E7 → `results/raw/*.json` |
| `experiments/make_figures.py` | Figures (`results/figures`), LaTeX tables (`results/tables`) |
| `experiments/graphical_abstract.py` | Graphical abstract (`graphical_abstract/`) |
| `experiments/check_numbers.py` | Checks every number quoted in the paper text against `results/raw` |
| `tests/` | MILP vs exhaustive search on small instances |
| `paper/` | IEEE LaTeX source |

## Reproduce
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q tests                       # correctness check (~1 s)
python experiments/run_all.py --jobs 7   # all experiments + figures (~40 min on 7 cores)
python experiments/run_all.py --figures   # redraw figures/tables only
python experiments/check_numbers.py      # paper text vs raw results (77 claims)
cd paper && tectonic main.tex         # or upload paper/ + results/figures to Overleaf
```
The OSM extract used in the paper is cached in `data/raw/antakya_buildings.csv`
(© OpenStreetMap contributors, ODbL), so results do not depend on the live OSM database.

| ID | Experiment | Output |
|---|---|---|
| E1 | All methods on the default instance (K=10) | Fig. maps, Table I |
| E2 | Fleet size K = 2…20 | Fig. coverage vs K |
| E3 | Grid refinement 500→200 m, valid-inequality ablation | Fig. scaling, Table scaling |
| E4 | Sensitivity: R_b, C, altitude, gateway | Fig. sensitivity |
| E5 | Single-UAV failure robustness, degree-2 variant | Table robustness |
| E6 | Channel model | Fig. channel |
| E7 | Row generation with node-separator cuts (alternative exact method) | Text, Sec. VI-C |
