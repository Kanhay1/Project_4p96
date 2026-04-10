# GA vs PSO on Selected CEC 2013 Benchmark Functions

## Overview
This project compares Genetic Algorithm (GA) and Particle Swarm Optimization (PSO) CEC 2013 benchmark functions.
- F1 and F10 - F18
The comparison focuses on final solution quality, convergence behaviour, and robustness under the same experimental budget.

## Experimental Setup
- Dimension: `10`
- Independent runs per function: `30`
- Maximum function evaluations per run: `35000`

## GA
- Population size: `75`
- Crossover rate: `0.8`
- Mutation rate: `1 / D = 0.1`
- Tournament size: `3`
- SBX distribution index: `2.0`
- Gaussian mutation sigma fraction: `0.05`

## PSO
- Swarm size: `75`
- Inertia weight: `0.6`
- Cognitive coefficient: `1.8`
- Social coefficient: `1.8`
- Velocity clamp fraction: `0.1`

## Requirements ( Install Packages)
- pip install numpy matplotlib opfunu

## How to Run
- python main.py

## Output Files
- `summary_comparison.png`
- `std_comparison.png`
- `F1_convergence.png`
- `F10_convergence.png`
- `F11_convergence.png`
- `F12_convergence.png`
- `F13_convergence.png`
- `F14_convergence.png`
- `F15_convergence.png`
- `F16_convergence.png`
- `F17_convergence.png`
- `F18_convergence.png`

## Notes
- Both algorithms use the same dimension, run count, and evaluation budget.
- Benchmark functions are accessed through the `opfunu` package.
- Results are summarized in terms of best, mean, standard deviation, and worst final fitness.