# Qubit Simulation and Control

This repository contains a two-qubit simulation, recurrent black-box response model and pulse controller.

Two pulse families are included:

```text
Gaussian pulses
Hanning-window pulses
```

The MATLAB code generates the simulation data. Python converts the saved MATLAB files into ordered recurrent inputs. A TensorFlow GRU learns the direct map from pulse parameters to the final two-qubit measurement response.

A separate QuTiP path is included to check individual MATLAB examples using an independently implemented solver.

The main workflow is:

```text
MATLAB two-qubit simulation
        |
        v
Gaussian or Hanning dataset
        |
        v
Python post-processing
        |
        v
GRU-ready pulse sequence
        |
        v
TensorFlow black-box GRU
        |
        v
540 predicted measurement outcomes
        |
        v
Optional frozen-surrogate pulse controller
```

The recurrent model is black-box. It receives pulse parameters and predicts final measurement outcomes. It is not supplied with the Hamiltonian or the numerical propagator used by MATLAB.

---

## Getting started

Before starting, make sure the following are installed:

- [Git](https://git-scm.com/)
- [Python 3.11](https://www.python.org/)
- MATLAB
- A code editor such as [Visual Studio Code](https://code.visualstudio.com/)

Check Git and Python from a terminal:

```bash
git --version
python --version
```

### Clone the repository

Using SSH:

```bash
git clone git@github.com:yulemay/2qubit-simulation-and-control.git
cd 2qubit-simulation-and-control
```

Using HTTPS:

```bash
git clone https://github.com/yulemay/2qubit-simulation-and-control.git
cd 2qubit-simulation-and-control
```

### Create the Python environment

For Mac or Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev,qutip]"
```

For Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,qutip]"
```

---

## Repository structure

```text
2qubit-simulation-and-control/
├── matlab/
│   ├── generate_dataset.m
│   ├── simulate_two_qubit_example.m
│   ├── generate_gaussian_parameters.m
│   ├── generate_hanning_parameters.m
│   ├── evaluate_gaussian_pulse.m
│   └── evaluate_hanning_pulse.m
│
├── python/
│   ├── build_dataset.py
│   ├── train.py
│   ├── evaluate.py
│   ├── optimise_control.py
│   ├── verify_gaussian_qutip.py
│   └── verify_hanning_qutip.py
│
├── src/
│   └── two_qubit_control/
│       ├── controller.py
│       ├── data.py
│       ├── metrics.py
│       ├── ml_model.py
│       ├── plotting.py
│       ├── quantum_targets.py
│       └── qutip_verification.py
│
├── config/
│   ├── gaussian.json
│   └── hanning.json
│
├── docs/
│   ├── controller.md
│   ├── data_schema.md
│   ├── model.md
│   └── verification.md
│
├── tests/
├── data/
│   ├── raw/
│   │   ├── gaussian/
│   │   └── hanning/
│   └── processed/
│
└── results/
    ├── control/
    ├── figures/
    ├── models/
    └── verification/
```

The easiest way to use the repository is to follow the steps below in order.

---

## 1. Generate the two-qubit simulation data

Open MATLAB and move into the `matlab` folder:

```matlab
cd matlab
```

### Gaussian dataset

For 1000 Gaussian pulse examples:

```matlab
generate_dataset('gaussian', 1000, '../data/raw/gaussian')
```

For a quick test:

```matlab
generate_dataset('gaussian', 10, '../data/raw/gaussian')
```

### Hanning dataset

For 1000 Hanning-window examples:

```matlab
generate_dataset('hanning', 1000, '../data/raw/hanning')
```

For a quick test:

```matlab
generate_dataset('hanning', 10, '../data/raw/hanning')
```

### What is simulated?

The model contains two coupled qubits in a rotating frame.

The static Hamiltonian contains:

```text
qubit-1 detuning
qubit-2 detuning
XX + YY exchange coupling
```

Four control channels are applied:

```text
x control on qubit 1
y control on qubit 1
x control on qubit 2
y control on qubit 2
```

The MATLAB generator uses the closed two-qubit sector of the supplied simulation model. In the original `sim2QN` configuration, the bath couplings and collapse rates were set to zero. The public generator therefore omits the dynamically decoupled bath and propagates the two-qubit density matrices directly.

### Initial states and observables

Each qubit uses the six Pauli eigenstate preparations:

```text
+X
-X
+Y
-Y
+Z
-Z
```

All pairs are constructed:

```text
6 x 6 = 36 initial two-qubit states
```

The measurement set contains all two-qubit Pauli products except the joint identity:

```text
{I, X, Y, Z} x {I, X, Y, Z} \ {I x I}
```

Therefore:

```text
15 observables
```

and every pulse example produces:

```text
36 initial states x 15 observables = 540 final expectations
```

The response is flattened to:

```text
data.shape = (540,)
```

---

## 2. Gaussian pulse family

The Gaussian generator follows the supplied `sim2QN` structure.

There are:

```text
4 control channels
5 Gaussian components per channel
3 parameters per Gaussian
```

The MATLAB pulse tensor is:

```text
pulse_parameters.shape = (4, 5, 3)
```

with parameter order:

```text
[amplitude, centre, width]
```

One Gaussian width is sampled for the example and shared across all components and all four control channels.

The centres are fixed on an equally spaced grid.

The Gaussian amplitudes are sampled from the width-dependent interval:

```text
[-A_max, +A_max]
```

where:

```text
A_max = pi / (sqrt(2*pi) * sigma)
```

The four channels are ordered as:

```text
x1
y1
x2
y2
```

---

## 3. Hanning-window pulse family

The Hanning family uses:

```text
f_i(t) = sum_k 0.5 A_k^(i) [1 - cos(2*pi*k*t/T)]
```

There are:

```text
4 control channels
5 Hanning coefficients per channel
```

The MATLAB parameter array is:

```text
pulse_parameters.shape = (4, 5)
```

The four channels are again:

```text
x1
y1
x2
y2
```

The coefficient scale is chosen as:

```text
A_max = 2*pi/T
```

Under the pulse convention used here, a single Hanning basis component with coefficient `A_max` has pulse area `pi`.

The coefficients are sampled from:

```text
[-A_max, +A_max]
```

---

## 4. Build the GRU-ready datasets

The Gaussian and Hanning datasets are processed separately because their parameterisations are different.

### Gaussian

Run:

```bash
python python/build_dataset.py \
    --waveform gaussian \
    --mat-folder data/raw/gaussian \
    --out-file data/processed/gaussian_response_dataset.npz
```

A raw Gaussian example:

```text
(4, 5, 3)
```

is converted to:

```text
(5, 12)
```

For each Gaussian component, the twelve recurrent features are:

```text
A_x1, tau_x1, sigma_x1,
A_y1, tau_y1, sigma_y1,
A_x2, tau_x2, sigma_x2,
A_y2, tau_y2, sigma_y2
```

For `N` examples:

```text
data_input.shape  = (N, 5, 12)
data_target.shape = (N, 540)
```

### Hanning

Run:

```bash
python python/build_dataset.py \
    --waveform hanning \
    --mat-folder data/raw/hanning \
    --out-file data/processed/hanning_response_dataset.npz
```

A raw Hanning example:

```text
(4, 5)
```

is converted to:

```text
(5, 4)
```

For each Hanning component, the recurrent features are:

```text
A_x1, A_y1, A_x2, A_y2
```

For `N` examples:

```text
data_input.shape  = (N, 5, 4)
data_target.shape = (N, 540)
```

The dataset builder also checks:

- required MATLAB variables;
- waveform-specific tensor dimensions;
- fixed Gaussian centre ordering;
- shared Gaussian width;
- finite numerical values;
- the 540-component target length;
- Pauli expectation range.

The exact target ordering is documented in:

```text
docs/data_schema.md
```

---

## 5. Verify individual MATLAB examples with QuTiP

The QuTiP scripts reconstruct the pulse directly from the MATLAB `pulse_parameters` and solve the same two-qubit Hamiltonian independently.

They then compare:

```text
MATLAB final response
        versus
QuTiP final response
```

using:

```text
RMSE
MAE
maximum absolute error
```

### Verify a Gaussian example

```bash
python python/verify_gaussian_qutip.py \
    --mat-file data/raw/gaussian/dataset_gaussian_0001.mat
```

### Verify a Hanning example

```bash
python python/verify_hanning_qutip.py \
    --mat-file data/raw/hanning/dataset_hanning_0001.mat
```

The verification outputs are saved to:

```text
results/verification/
```

The QuTiP path is intended as an independent numerical check. MATLAB uses midpoint Liouvillian propagation. QuTiP uses its time-dependent master-equation solver. Small numerical differences are therefore expected.

---

## 6. Train the black-box GRU

The black-box recurrent model has the same stacked structure for both waveform families:

```text
pulse sequence
        |
        v
GRU, 60 units
return_sequences=True
        |
        v
GRU, 60 units
return_sequences=True
        |
        v
GRU, 540 units
activation=tanh
return_sequences=False
        |
        v
540 predicted final expectations
```

The difference between the models is the input shape.

Gaussian:

```text
(5, 12)
```

Hanning:

```text
(5, 4)
```

The final 540-unit GRU matches:

```text
36 initial states x 15 observables
```

### Train Gaussian model

```bash
python python/train.py \
    --waveform gaussian \
    --dataset data/processed/gaussian_response_dataset.npz \
    --config config/gaussian.json
```

### Train Hanning model

```bash
python python/train.py \
    --waveform hanning \
    --dataset data/processed/hanning_response_dataset.npz \
    --config config/hanning.json
```

Models are saved under waveform-specific directories:

```text
results/models/gaussian/
results/models/hanning/
```

---

## 7. Evaluate the trained recurrent model

### Gaussian

```bash
python python/evaluate.py \
    --dataset data/processed/gaussian_response_dataset.npz \
    --model results/models/gaussian/best_model.keras \
    --split-file results/models/gaussian/split_indices.npz
```

### Hanning

```bash
python python/evaluate.py \
    --dataset data/processed/hanning_response_dataset.npz \
    --model results/models/hanning/best_model.keras \
    --split-file results/models/hanning/split_indices.npz
```

Evaluation reports:

```text
global RMSE
global MAE
mean per-target R2
per-target RMSE
per-target R2
```

The purpose is to measure how accurately the black-box recurrent model predicts the 540-component response on held-out pulse examples.

---

## 8. Optimise two-qubit control pulses through the frozen surrogate

After training, the GRU can be frozen and used as a differentiable response model.

For example, to optimise a Gaussian pulse for a CNOT target:

```bash
python python/optimise_control.py \
    --waveform gaussian \
    --model results/models/gaussian/best_model.keras \
    --gate CNOT \
    --epochs 2000
```

For a Hanning pulse:

```bash
python python/optimise_control.py \
    --waveform hanning \
    --model results/models/hanning/best_model.keras \
    --gate CNOT \
    --epochs 2000
```

The predefined gates are:

```text
I
XI
IX
H1
H2
CNOT
CZ
SWAP
ISWAP
```

### Gaussian controller

The Gaussian controller optimises:

```text
4 x 5 amplitudes
1 shared Gaussian width
```

The Gaussian centres remain fixed.

### Hanning controller

The Hanning controller optimises:

```text
4 x 5 Hanning coefficients
```

The trained recurrent model remains frozen.

The controller result is saved in both NumPy and MATLAB form so the pulse can be returned to the independent simulator.

A low surrogate loss is not treated as physical verification. The exported pulse should be evaluated in MATLAB or experimentally.

---

## Reproducibility

Each MATLAB example is seeded by the example index:

```matlab
rng(idx_ex, 'twister')
```

The TensorFlow workflow records:

```text
random seed
training indices
validation indices
test indices
training history
run configuration
trained Keras model
```

The QuTiP verification scripts also save machine-readable error metrics.

---

## Tests

Run:

```bash
pytest
```

Check Python source compilation:

```bash
python -m compileall src python tests
```

GitHub Actions runs the test suite on pushes to `main` and on pull requests.

---

## Adding changes

Before committing changes:

```bash
pytest
python -m compileall src python tests
```

Then:

```bash
git add .
git commit -m "Describe the change"
git push
```

For larger changes:

```bash
git checkout -b feature/my-change
```

After testing:

```bash
git add .
git commit -m "Describe the change"
git push -u origin feature/my-change
```

Open a pull request on GitHub and merge the tested change into `main`.

---

## Additional documentation

```text
docs/data_schema.md
docs/model.md
docs/controller.md
docs/verification.md
matlab/README.md
```

---


See:

```text

THIRD_PARTY_NOTICES.md
```
