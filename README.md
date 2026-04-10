# Elevating Variational Quantum Semidefinite Programs for Polynomial Objectives

This repository contains the code, benchmark scripts, and analysis notebooks accompanying the paper **"Elevating Variational Quantum Semidefinite Programs for Polynomial Objectives"**.

The implementation focuses on **Max-3SAT** as the main worked example of the paper's **product-state lifting (PSL)** framework for extending basis-encoded variational quantum semidefinite programs (vQSDPs) from quadratic objectives to higher-degree polynomial objectives.

## What is included

At a high level, this codebase contains:

- a generator for random Max-3SAT instances in a DIMACS-like CNF format,
- a simulation of the HTAAC/QSDP-style Max-3SAT solver described in the paper,
- a classical SOS/SDP baseline for small instances,
- an analysis notebook for reproducing summary tables and loss plots from saved experiment traces,
- data folders containing saved traces and benchmark/problem-instance files.

## Repository layout

A typical layout is:

```text
.
├── htaacqsdp_max3sat.py
├── SOS_SDP.py
├── generate_max3sat.py
├── analyze_data.ipynb
├── generated_max3sat_instances/
│   └── *.cnf
├── data/
│   └── *.pt
├── classical_solutions/
│   ├── 20var_sos_solutions.csv
│   └── maxsat2016_solutions.csv
└── figures/
    └── loss_plots_v2.pdf
```

Folder names should match the hard-coded paths used in the scripts and notebook.

## Main files

### `htaacqsdp_max3sat.py`
Main simulation script for the variational Max-3SAT solver.

This script:

- parses a DIMACS-like Max-3SAT instance,
- converts each clause into the constant, quadratic, and quartic terms used by the lifted objective,
- constructs the variational circuit with TensorLy-Quantum,
- optimizes the circuit with Adam,
- records the loss, rounded objective, and unrounded objective over training,
- saves the full traces to the `data/` directory as PyTorch tensors.

The active `main()` block is configured for the **20-variable random instances** used in the paper. A second list of larger benchmark instances from the MaxSAT evaluation is included in comments and can be enabled manually.

### `SOS_SDP.py`
Classical sum-of-squares / semidefinite programming baseline for Max-3SAT.

This script:

- reads CNF instances,
- constructs the symbolic polynomial objective,
- solves the relaxation with `SumOfSquares` + `MOSEK`,
- applies a randomized rounding procedure based on sampled moment matrices,
- prints the SOS upper bound and rounded solution values.

This baseline is most practical for the smaller benchmark instances.

### `generate_max3sat.py`
Utility for generating random Max-3SAT instances.

By default, the script writes one file named according to the pattern `v<num_var>c<num_clauses>.cnf` into `generated_max3sat_instances/`.

### `analyze_data.ipynb`
Post-processing notebook for reproducing tables and plots from saved training traces.

The notebook:

- compares simulation outputs against classical heuristic MaxSAT 2016 solutions,
- compares small-instance results against classical SOS baselines,
- aggregates results across the five instances of each problem size,
- generates loss / rounded / unrounded trajectory plots,
- saves the example loss figure to `figures/loss_plots_v2.pdf`.

## Required dependencies

The scripts use standard scientific Python packages plus a few specialized optimization/quantum packages.

Core Python dependencies:

- `numpy`
- `scipy`
- `torch`
- `sympy`
- `pandas`
- `matplotlib`

Additional packages:

- `tlquantum` (TensorLy-Quantum)
- a Python-accessible `SumOfSquares` package exposing `poly_opt_prob`
- `MOSEK` (for the SOS/SDP baseline)

Depending on your local setup, you may also need a working MOSEK license for `SOS_SDP.py`.

## Input data and naming conventions

### CNF instances
Problem instances are expected under:

```text
generated_max3sat_instances/
```

Each clause should appear on its own line in a DIMACS-like format such as:

```text
1 -3 7 0
```

The scripts assume filenames like:

- `v20c80-1.cnf`
- `v20c100-3.cnf`
- `s3v110c1100-2.cnf`

### Saved training traces
`htaacqsdp_max3sat.py` saves three tensors per instance to `data/`:

- `*_all_loss_corrected(hyperparams).pt`
- `*_all_rounded_sol_corrected(hyperparams).pt`
- `*_all_unrounded_sol_corrected(hyperparams).pt`

The analysis notebook expects this naming convention unchanged.

### Classical reference files
The notebook also expects:

```text
classical_solutions/20var_sos_solutions.csv
classical_solutions/maxsat2016_solutions.csv
```

These are used to reproduce the small-instance SOS comparisons and the larger-instance heuristic comparisons.

## Running the code

### 1. Generate random instances (optional)
To generate a single random benchmark instance:

```bash
python generate_max3sat.py
```

Edit `num_var` and `num_clauses` in `generate_max3sat.py` to change the default instance size.

### 2. Run the variational Max-3SAT simulation

```bash
python htaacqsdp_max3sat.py
```

This will:

- load problem instances from `generated_max3sat_instances/`,
- run the variational optimization for each selected instance,
- save the loss and objective traces into `data/`.

### 3. Run the SOS baseline (small instances)

```bash
python SOS_SDP.py
```

This script is intended for the smaller 20-variable experiments and may become expensive for larger instances.

### 4. Reproduce analysis tables and plots
Open and run:

```text
analyze_data.ipynb
```

Make sure the required `.pt` trace files and CSV baselines are already present.

## Default hyperparameters used in the paper code

The main simulation script uses the tuple

```python
(alpha, coeff_base, reg, gate_rep, lr, num_epochs, reps)
= (0.01, 300, 10.0, 100, 0.01, 100, 20)
```

These correspond to:

- exponential coefficient `alpha = 0.01`,
- base penalty coefficient `coeff_base = 300`,
- regularization scale `reg = 10.0`,
- `gate_rep = 100` ansatz repetitions/layers,
- learning rate `lr = 0.01`,
- `num_epochs = 100`,
- `reps = 20` random initializations per problem instance.

## What the solver returns

For each run, the variational solver records:

- **loss**: the training objective used during optimization,
- **rounded objective**: the objective value after taking the sign of the real amplitudes,
- **unrounded objective**: the objective evaluated directly on the real amplitudes.

The paper reports both rounded and unrounded metrics, and the notebook aggregates both views.

## Notes and caveats

- The active `htaacqsdp_max3sat.py` configuration targets the small 20-variable benchmark set by default.
- Larger MaxSAT evaluation instances are listed in comments and can be enabled by editing `problem_names`.
- The SOS baseline relies on external optimization software and is not expected to scale the way the variational simulation does.
- The code uses hard-coded relative paths, so running scripts from the repository root is recommended.
- Some folders referenced by the scripts (`generated_max3sat_instances/`, `data/`, `classical_solutions/`, `figures/`) must exist before running the full pipeline.

## Citation

If you use this code, please cite the accompanying paper:

```text
Iria Wang, Robin Brown, Taylor L. Patti, Anima Anandkumar,
Marco Pavone, and Susanne F. Yelin,
"Elevating Variational Quantum Semidefinite Programs for Polynomial Objectives."
```

## Summary of the workflow

1. Prepare or generate Max-3SAT CNF instances.
2. Run the variational solver to save per-epoch traces.
3. Optionally run the SOS baseline for small instances.
4. Use the notebook to aggregate metrics and reproduce tables/figures.

This repository is best viewed as a reproducibility package for the Max-3SAT experiments in the PSL paper, with separate scripts for instance generation, variational simulation, classical baseline comparison, and analysis.
