# SERA: Selective Evaluation and Region Adaptation for Antenna Design Under Imperfect Initial Bounds

## Overview

This repository provides the Python implementation of SERA and the two antenna
design examples in the accompanying manuscript.

SERA combines particle swarm optimization with Gaussian process (GP) models.
When several particles cross the same boundary, SERA expands the search region
in that direction within the physical limits. The GPs then rank the candidate
designs and select a subset for evaluation.

The **dual-band patch** example uses an analytical model to optimize impedance
matching at two frequencies. The **circularly polarized magnetoelectric (ME)
dipole** example uses Ansys HFSS to optimize matching, axial ratio, and realized
gain. Once a batch yields a design that meets all three specifications, SERA
switches to improving the feasible Pareto front.

## Code Structure

|File|Function|
|-|-|
|[patch.py](patch.py)|Analytical patch model and single-objective optimization|
|[circular.py](circular.py)|Multiobjective optimization and batch scheduling for the ME dipole|
|[geometry.py](geometry.py)|Dipole design variables, initial ranges, and physical limits|
|[acquisition.py](acquisition.py)|Candidate ranking before and after the first feasible design|
|[archive.py](archive.py)|Feasibility checks, training sample selection, and swarm archives|
|[hfss.py](hfss.py)|HFSS project management, simulation, and response extraction|
|[CP.aedt](CP.aedt)|Parameterized HFSS model of the ME dipole|

## Requirements and Installation

We recommend Python 3.10. The patch example runs on a CPU using the Python
dependencies below. The dipole example also requires Windows and a licensed
installation of Ansys Electronics Desktop (AEDT) with HFSS.

From the repository root, create a virtual environment.

```sh
python -m venv .venv
```

|Shell|Activation command|
|-|-|
|Windows PowerShell|`.\.venv\Scripts\Activate.ps1`|
|Bash or Zsh|`source .venv/bin/activate`|

Activate the environment and install the dependencies.

```sh
python -m pip install -r requirements.txt
python -m pip check
```

## Examples

Run the commands from the repository root. Choose a new output file or directory
for each run. Both examples count the initial designs toward `--budget`.

### 1. Dual-Band Patch

```sh
python patch.py --seed 42 --budget 1000 --out patch42.csv
```

SERA adjusts the patch width and length (`W`, `L`) and the feed offsets from
the patch center (`fx`, `fy`). It minimizes the larger of the two S11 values
at 1.8 and 2.4 GHz. The target is −25 dB or lower at both frequencies.

|Variables|Initial range (mm)|Physical limits (mm)|
|-|-|-|
|`W`, `L`|20–30|5–60|
|`fx`, `fy`|0.01–10|0.01–20|

The feed must also satisfy `2*fx <= W` and `2*fy <= L`. Starting with 20
particles, SERA selects up to three designs per update.

result records the evaluation number, four dimensions in
millimeters, the objective (`objective_dB`), and the best value so far (`best_dB`).

### 2. Circularly Polarized ME Dipole

The HFSS interface locates AEDT through the `ANSYSEM_ROOT*` environment
variables. To select a specific installation, set `SERA_AEDT` to the full
path of `ansysedt.exe` in PowerShell. Replace the example path below with your local path.

```powershell
$env:SERA_AEDT = "C:\AnsysEM\v231\Win64\ansysedt.exe"
```

Check the project setup, simulate the nominal design, and run the optimization.

```powershell
python circular.py check --out cp_check
python circular.py solve --out cp_single
python circular.py run --seed 42 --budget 300 --workers 1 --out cp42
```

The optimization starts with 24 Latin hypercube samples and selects up to
eight of 24 candidates per update. Set `--workers` from 1 to 8 to control how
many HFSS jobs can run concurrently. The default is 1. Choose a value that
fits your HFSS license and available memory.

A feasible design meets all three specifications at every sampled
frequency.

|Response|Specification|
|-|-|
|Maximum S11|< −10 dB|
|Maximum axial ratio|< 3 dB|
|Minimum broadside realized gain|> 5.5 dBi|

Both `solve` and `run` write the following files to the output directory.

|File|Contents|
|-|-|
|`evaluations.csv`|Design dimensions, worst-case responses, feasibility, constraint violation, and cumulative feasible hypervolume|
|`responses.csv`|S11, axial ratio, and realized gain at each frequency|
|`pareto_front.csv`|Feasible nondominated designs from the run|

Use the `evaluation` column to match each design to its frequency responses.
The terminal prints the representative design and its evaluation number.

## Citation

If you use SERA in your research, please cite the accompanying manuscript.

```bibtex
@unpublished{li_sera,
  author = {Li, Hanyue and Wu, Qi and Lu, Guangyi and Yu, Chen and
            Zhang, Qian and Hong, Wei and Wang, Haiming},
  title  = {{SERA}: Selective Evaluation and Region Adaptation for Antenna Design Under Imperfect Initial Bounds},
  note   = {Manuscript}
}
```

