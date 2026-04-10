import time
from dataclasses import dataclass
import matplotlib.pyplot as plt
import numpy as np
from opfunu.cec_based.cec2013 import ( F12013, F102013, F112013, F122013, F132013, F142013, F152013, F162013, F172013, F182013)

# CONFIG
DIM = 10 # Problem dimensionality
RUNS = 30 # No. of independent runs per function
MAX_FES = 35000 # Max Function Evaluation per run

GA_POP_SIZE = 75 # Population size
GA_CROSSOVER_RATE = 0.8 # Crossover probability
GA_MUTATION_RATE = 1.0 / DIM # Mutation probability
GA_TOURNAMENT_K = 3 # Tournament size
GA_ETA_SBX = 2.0 # SBX Distribution Index
GA_MUTATION_SIGMA_FRAC = 0.05 # Gaussian Mutation Size

PSO_SWARM_SIZE = 75 # Number of particles
PSO_W = 0.6 # Inertia weight
PSO_C1 = 1.8 # Cognitive (personal) coefficient
PSO_C2 = 1.8 # Social (global) coefficient
PSO_VMAX_FRAC = 0.1 # velocity clamping

FUNCTION_IDS = ["F1", "F10", "F11", "F12", "F13", "F14", "F15", "F16", "F17", "F18"]

# BENCHMARK WRAPPER
CEC2013_MAP = {
    "F1": F12013,
    "F10": F102013,
    "F11": F112013,
    "F12": F122013,
    "F13": F132013,
    "F14": F142013,
    "F15": F152013,
    "F16": F162013,
    "F17": F172013,
    "F18": F182013,
}

class CountingProblem:
    def __init__(self, func_id, dim):
        if func_id not in CEC2013_MAP:
            raise ValueError(f"Unknown function id: {func_id}")
        self.func_id = func_id
        self.problem = CEC2013_MAP[func_id](ndim=dim)
        self.lb = np.array(self.problem.lb, dtype=float)
        self.ub = np.array(self.problem.ub, dtype=float)
        self.dim = dim
        self.fes = 0

    def evaluate(self, x):
        self.fes += 1
        return float(self.problem.evaluate(x))

    def clip(self, x):
        return np.clip(x, self.lb, self.ub)

@dataclass
class RunResult:
    best_fitness: any
    best_position: any
    history_fes: any
    history_best: any
    runtime_sec: any

# GA
class RealGA:
    def __init__( self, pop_size, crossover_rate, mutation_rate, tournament_k, eta_sbx, mutation_sigma_frac ):
        self.pop_size = pop_size
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.tournament_k = tournament_k
        self.eta_sbx = eta_sbx
        self.mutation_sigma_frac = mutation_sigma_frac

    # Randomly pick k individual and choose the best
    def tournament_select(self, fitness, rng):
        idx = rng.choice(len(fitness), size=self.tournament_k, replace=False)
        return idx[np.argmin(fitness[idx])]

    # Mixing parents to produce offspring
    def sbx_crossover( self, p1, p2, lb, ub, rng):
        c1 = p1.copy()
        c2 = p2.copy()

        if rng.random() > self.crossover_rate:
            return c1, c2

        for j in range(len(p1)):
            if rng.random() < 0.5:
                x1, x2 = p1[j], p2[j]
                if abs(x1 - x2) < 1e-14:
                    continue

                u = rng.random()
                if u <= 0.5:
                    beta = (2 * u) ** (1.0 / (self.eta_sbx + 1.0))
                else:
                    beta = (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (self.eta_sbx + 1.0))

                child1 = 0.5 * ((1 + beta) * x1 + (1 - beta) * x2)
                child2 = 0.5 * ((1 - beta) * x1 + (1 + beta) * x2)

                c1[j] = np.clip(child1, lb[j], ub[j])
                c2[j] = np.clip(child2, lb[j], ub[j])

        return c1, c2

    # Add small random noise to offspring
    def gaussian_mutation( self, x, lb, ub, rng,):
        y = x.copy()
        sigma = self.mutation_sigma_frac * (ub - lb)

        for j in range(len(x)):
            if rng.random() < self.mutation_rate:
                y[j] += rng.normal(0.0, sigma[j])

        return np.clip(y, lb, ub)


    def run(self, problem, seed):
        rng = np.random.default_rng(seed)
        start = time.time()

        pop = rng.uniform(problem.lb, problem.ub, size=(self.pop_size, problem.dim))
        fitness = np.array([problem.evaluate(ind) for ind in pop])

        best_idx = np.argmin(fitness)
        best_x = pop[best_idx].copy()
        best_f = float(fitness[best_idx])

        hist_fes = [problem.fes]
        hist_best = [best_f]

        while problem.fes < MAX_FES:
            new_pop = []

            # Elitism
            elite_idx = np.argmin(fitness)
            elite = pop[elite_idx].copy()

            while len(new_pop) < self.pop_size and problem.fes < MAX_FES:
                i1 = self.tournament_select(fitness, rng)
                i2 = self.tournament_select(fitness, rng)

                c1, c2 = self.sbx_crossover(pop[i1], pop[i2], problem.lb, problem.ub, rng)
                c1 = self.gaussian_mutation(c1, problem.lb, problem.ub, rng)
                c2 = self.gaussian_mutation(c2, problem.lb, problem.ub, rng)

                new_pop.append(c1)
                if len(new_pop) < self.pop_size:
                    new_pop.append(c2)

            pop = np.array(new_pop)
            if len(pop) > 0:
                pop[0] = elite

            # Evaluate new population
            fitness = np.array([problem.evaluate(ind) for ind in pop])

            # Update best solution
            gen_best_idx = np.argmin(fitness)
            if fitness[gen_best_idx] < best_f:
                best_f = float(fitness[gen_best_idx])
                best_x = pop[gen_best_idx].copy()

            hist_fes.append(problem.fes)
            hist_best.append(best_f)

        return RunResult(best_f, best_x, hist_fes, hist_best, time.time() - start)

# PSO
class PSO:
    def __init__( self, swarm_size, w, c1, c2, vmax_frac,):
        self.swarm_size = swarm_size
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.vmax_frac = vmax_frac

    def run(self, problem, seed):
        rng = np.random.default_rng(seed)
        start = time.time()

        # Initial random positions and velocities
        x = rng.uniform(problem.lb, problem.ub, size=(self.swarm_size, problem.dim))
        vmax = self.vmax_frac * (problem.ub - problem.lb)
        v = rng.uniform(-vmax, vmax, size=(self.swarm_size, problem.dim))

        # Initialize personal bests and global best
        pbest = x.copy()
        pbest_fit = np.array([problem.evaluate(ind) for ind in x])

        g_idx = np.argmin(pbest_fit)
        gbest = pbest[g_idx].copy()
        gbest_fit = float(pbest_fit[g_idx])

        hist_fes = [problem.fes]
        hist_best = [gbest_fit]

        while problem.fes < MAX_FES:
            r1 = rng.random(size=(self.swarm_size, problem.dim))
            r2 = rng.random(size=(self.swarm_size, problem.dim))

            v = (
                self.w * v
                + self.c1 * r1 * (pbest - x)
                + self.c2 * r2 * (gbest - x)
            )

            # Velocity clamping
            v = np.clip(v, -vmax, vmax)
            x = problem.clip(x + v)

            fit = np.array([problem.evaluate(ind) for ind in x])

            improved = fit < pbest_fit
            pbest[improved] = x[improved]
            pbest_fit[improved] = fit[improved]

            g_idx = np.argmin(pbest_fit)
            if pbest_fit[g_idx] < gbest_fit:
                gbest_fit = float(pbest_fit[g_idx])
                gbest = pbest[g_idx].copy()

            hist_fes.append(problem.fes)
            hist_best.append(gbest_fit)

        return RunResult(gbest_fit, gbest, hist_fes, hist_best, time.time() - start)


# EXPERIMENTS
def summarize(values):
    arr = np.array(values, dtype=float)
    return float(np.min(arr)), float(np.mean(arr)), float(np.std(arr)), float(np.max(arr))

# Run the full Experiment
def run_experiment():
    ga = RealGA(
        pop_size=GA_POP_SIZE,
        crossover_rate=GA_CROSSOVER_RATE,
        mutation_rate=GA_MUTATION_RATE,
        tournament_k=GA_TOURNAMENT_K,
        eta_sbx=GA_ETA_SBX,
        mutation_sigma_frac=GA_MUTATION_SIGMA_FRAC,
    )

    pso = PSO(
        swarm_size=PSO_SWARM_SIZE,
        w=PSO_W,
        c1=PSO_C1,
        c2=PSO_C2,
        vmax_frac=PSO_VMAX_FRAC,
    )

    seeds = list(range(1, RUNS + 1))
    summary_rows = []

    for func_id in FUNCTION_IDS:
        print(f"\n===== {func_id} =====")

        ga_results = []
        pso_results = []

        for seed in seeds:
            print(f"Run {seed}/{RUNS}...")

            ga_problem = CountingProblem(func_id, DIM)
            ga_res = ga.run(ga_problem, seed)
            ga_results.append(ga_res)

            pso_problem = CountingProblem(func_id, DIM)
            pso_res = pso.run(pso_problem, seed)
            pso_results.append(pso_res)

        ga_finals = [r.best_fitness for r in ga_results]
        pso_finals = [r.best_fitness for r in pso_results]

        ga_min, ga_mean, ga_std, ga_max = summarize(ga_finals)
        pso_min, pso_mean, pso_std, pso_max = summarize(pso_finals)

        print(f"GA  -> best={ga_min:.6f}, mean={ga_mean:.6f}, std={ga_std:.6f}, worst={ga_max:.6f}")
        print(f"PSO -> best={pso_min:.6f}, mean={pso_mean:.6f}, std={pso_std:.6f}, worst={pso_max:.6f}")

        summary_rows.append({
            "function": func_id,
            "ga_best": ga_min,
            "ga_mean": ga_mean,
            "ga_std": ga_std,
            "ga_worst": ga_max,
            "pso_best": pso_min,
            "pso_mean": pso_mean,
            "pso_std": pso_std,
            "pso_worst": pso_max,
            "ga_finals": ga_finals,
            "pso_finals": pso_finals,
        })

        # Mean convergence plot
        plot_mean_convergence(func_id, ga_results, pso_results)

    print("\n===== FINAL SUMMARY =====")
    for row in summary_rows:
        print(f"Function: {row['function']}")
        print(f"  GA  -> best={row['ga_best']:.6f}, mean={row['ga_mean']:.6f}, std={row['ga_std']:.6f}, worst={row['ga_worst']:.6f}")
        print(f"  PSO -> best={row['pso_best']:.6f}, mean={row['pso_mean']:.6f}, std={row['pso_std']:.6f}, worst={row['pso_worst']:.6f}")
        print()

    plot_summary_graph(summary_rows)
    plot_std_graph(summary_rows)
    
def interpolate_curve(fes, vals, grid):
    fes_arr = np.array(fes, dtype=float)
    vals_arr = np.array(vals, dtype=float)
    return np.interp(grid, fes_arr, vals_arr)


def plot_mean_convergence(func_id, ga_results, pso_results):
    grid = np.linspace(1, MAX_FES, 200)

    ga_curves = np.array([interpolate_curve(r.history_fes, r.history_best, grid) for r in ga_results])
    pso_curves = np.array([interpolate_curve(r.history_fes, r.history_best, grid) for r in pso_results])

    ga_mean = ga_curves.mean(axis=0)
    pso_mean = pso_curves.mean(axis=0)

    plt.figure(figsize=(8, 5))
    plt.plot(grid, ga_mean, label="GA")
    plt.plot(grid, pso_mean, label="PSO")
    plt.xlabel("Function Evaluations")
    plt.ylabel("Best-so-far Fitness")
    plt.title(f"{func_id} Mean Convergence ({RUNS} runs, D={DIM})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{func_id}_convergence.png", dpi=150)
    plt.close()


def plot_summary_graph(summary_rows):
    # Create labels and summary statistics for both algorithms
    labels = [row["function"] for row in summary_rows]
    ga_means = [row["ga_mean"] for row in summary_rows]
    ga_stds = [row["ga_std"] for row in summary_rows]
    pso_means = [row["pso_mean"] for row in summary_rows]
    pso_stds = [row["pso_std"] for row in summary_rows]

    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(12, 6))
    plt.bar(x - width / 2, ga_means, width, yerr=ga_stds, capsize=4, label="GA")
    plt.bar(x + width / 2, pso_means, width, yerr=pso_stds, capsize=4, label="PSO")
    plt.xticks(x, labels)
    plt.xlabel("Benchmark Function")
    plt.ylabel("Mean Final Fitness")
    plt.title("GA vs PSO Summary Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig("summary_comparison.png", dpi=150)
    plt.close()


# Standard deviation comparison plot
def plot_std_graph(summary_rows):
    labels = [row["function"] for row in summary_rows]
    ga_stds = [row["ga_std"] for row in summary_rows]
    pso_stds = [row["pso_std"] for row in summary_rows]

    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(12, 6))
    plt.bar(x - width / 2, ga_stds, width, label="GA Std")
    plt.bar(x + width / 2, pso_stds, width, label="PSO Std")
    plt.xticks(x, labels)
    plt.xlabel("Benchmark Function")
    plt.ylabel("Standard Deviation of Final Fitness")
    plt.title("GA vs PSO Standard Deviation Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig("std_comparison.png", dpi=150)
    plt.close()

if __name__ == "__main__":
    run_experiment()