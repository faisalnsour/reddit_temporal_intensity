"""
Hawkes Model Estimation (Scipy-Optimized) — Testing Self-Excitation and Preferential Attachment

Purpose
-------
Fit a hierarchical sequence of point process models to Reddit comment arrival
data using pure scipy optimization (no external Hawkes libraries required).

Research Questions
------------------
RQ1: Is there temporal structure in comment arrivals?
     H₀: Homogeneous Poisson (no time dependence)

RQ2: Does activity naturally decay over time?
     H₁: Inhomogeneous Poisson with exponential decay

RQ3: Does recent activity trigger more activity (viral cascades)?
     H₂: Hawkes process (self-excitation)

RQ4: Does cumulative popularity attract attention (preferential attachment)?
     H₃: Count-augmented Hawkes (rank + self-excitation)

Model Hierarchy
---------------
Model 1: Homogeneous Poisson
    λ(t) = μ
    Parameters: μ (constant rate)

Model 2: Inhomogeneous Poisson (Exponential Decay)
    λ(t) = μ × exp(-β·t)
    Parameters: μ (initial rate), β (decay rate)

Model 3: Hawkes Process (Self-Exciting)
    λ(t) = μ + Σᵢ:tᵢ<t α × exp(-β(t - tᵢ))
    Parameters: μ, α (excitation), β (decay)

Model 4: Count-Augmented Hawkes
    λ(t) = μ + γ·N(t⁻) + Σᵢ:tᵢ<t α × exp(-β(t - tᵢ))
    Parameters: μ, α, β, γ (preferential attachment)

NLL Implementation Strategy
----------------------------
Version 1 (original): Python loop, O(n²) per call — slow due to quadratic scaling
Version 2 (matrix):   NumPy (n×n) matrix, O(n²) per call — fast compute but
                      creates a new large array on every optimizer call,
                      causing memory pressure with parallel workers on laptops
Version 3 (this):     Recursive O(n) per call — numerically stable, O(1) memory
                      per call, fast due to math module C bindings

Recursive Hawkes Intensity
---------------------------
The standard Hawkes NLL requires computing at each arrival tᵢ:

    λ(tᵢ) = μ + α × Σⱼ<ᵢ exp(-β(tᵢ - tⱼ))

Naively this is O(n²). The recursive form avoids this entirely:

    A₀ = 0
    Aᵢ = exp(-β · Δtᵢ) · (1 + A_{i-1})    where Δtᵢ = tᵢ - t_{i-1}
    λ(tᵢ) = μ + α · Aᵢ

This is O(n) and numerically stable: exp() always receives -β·Δtᵢ ≤ 0,
so intermediate values stay in (0, 1]. No overflow regardless of time scale.

Implementation Details
-----------------------
- Inter-event times (dt) and compensator geometry (remaining) precomputed once
  per post OUTSIDE the NLL closure — not recomputed on every optimizer call
- Times converted to a Python list before the NLL: numpy array element access
  inside a Python loop has boxing/unboxing overhead; list access is 5-10x faster
- math.exp / math.log used instead of np.exp / np.log on scalars: bypasses
  numpy dispatch overhead, roughly 5x faster per scalar call in CPython
- Compensator stays vectorized numpy (no sequential dependency, no overflow
  since -β·remaining ≤ 0 always)
"""

import math as _math
import pandas as pd
import numpy as np
from pathlib import Path
import json
from datetime import datetime
import warnings
from tqdm import tqdm
from scipy.optimize import minimize
import multiprocessing as mp

# ============================================================================
# Configuration
# ============================================================================

DATA_DIR = Path("../data")
INPUT_PATH = DATA_DIR / "point_process_data.parquet"

OUTPUT_PATH = DATA_DIR / "hawkes_model_fits.parquet"
SUMMARY_PATH = DATA_DIR / "hawkes_summary_statistics.parquet"
METADATA_PATH = DATA_DIR / "hawkes_fit_metadata.json"

CONFIG = {
    'models_to_fit': ['homogeneous', 'inhomogeneous', 'hawkes', 'count_augmented'],

    'use_multiprocessing': True,
    'n_processes': 12,          # None = all available cores

    'max_iterations': 500,
    'convergence_tolerance': 1e-5,
    'optimization_method': 'L-BFGS-B',

    'min_events_for_hawkes': 3,
    'max_branching_ratio': 0.95,  # α/β < 0.95 for stationarity

    'test_run_sample_size': None,  # None = full dataset; e.g. 1000 for a test

    'verbose': True,
    'show_warnings': False,
}

if not CONFIG['show_warnings']:
    warnings.filterwarnings('ignore')


# ============================================================================
# Model 1: Homogeneous Poisson  (analytical — unchanged from original)
# ============================================================================

def fit_homogeneous_poisson(timestamps, T_max):
    """λ(t) = μ  —  MLE is analytical: μ̂ = n / T"""
    n = len(timestamps)
    mu = n / T_max if T_max > 0 else 0.0
    log_lik = (n * _math.log(mu) - mu * T_max) if mu > 0 else -_math.inf

    return {
        'model': 'homogeneous',
        'mu': mu, 'alpha': np.nan, 'beta': np.nan, 'gamma': np.nan,
        'log_likelihood': log_lik, 'n_params': 1, 'converged': True,
    }


# ============================================================================
# Model 2: Inhomogeneous Poisson  (already vectorized — unchanged from original)
# ============================================================================

def fit_inhomogeneous_poisson(timestamps, T_max):
    """λ(t) = μ · exp(-β·t)  —  fully vectorized, no changes needed."""
    n = len(timestamps)

    if n == 0:
        return {
            'model': 'inhomogeneous',
            'mu': 0.0, 'alpha': np.nan, 'beta': 0.0, 'gamma': np.nan,
            'log_likelihood': -np.inf, 'n_params': 2, 'converged': False,
        }

    mu_init = 2.0 * n / T_max
    median_time = float(np.median(timestamps)) if n > 0 else T_max / 2.0
    beta_init = 1.0 / median_time if median_time > 0 else 0.5

    def neg_log_likelihood(params):
        mu, beta = params
        if mu <= 0 or beta < 0:
            return 1e10
        intensities = mu * np.exp(-beta * timestamps)
        if np.any(intensities <= 0):
            return 1e10
        log_lik_arrivals = np.sum(np.log(intensities))
        compensator = (mu / beta) * (1.0 - np.exp(-beta * T_max)) if beta > 1e-10 else mu * T_max
        return -(log_lik_arrivals - compensator)

    try:
        result = minimize(
            neg_log_likelihood,
            x0=[mu_init, beta_init],
            method=CONFIG['optimization_method'],
            bounds=[(1e-6, None), (1e-6, 20.0)],
            options={'maxiter': CONFIG['max_iterations']},
        )
        mu, beta = result.x
        log_lik = -result.fun
        converged = result.success
    except Exception:
        mu, beta = mu_init, beta_init
        log_lik = -np.inf
        converged = False

    return {
        'model': 'inhomogeneous',
        'mu': mu, 'alpha': np.nan, 'beta': beta, 'gamma': np.nan,
        'log_likelihood': log_lik, 'n_params': 2, 'converged': converged,
    }


# ============================================================================
# Model 3: Hawkes Process  (recursive O(n) NLL — replaces both previous versions)
# ============================================================================

def fit_hawkes_process(timestamps, T_max):
    """
    λ(t) = μ + Σᵢ α · exp(-β(t - tᵢ))

    NLL uses the recursive formulation (O(n), O(1) allocation per call):
        A₀ = 0
        Aᵢ = exp(-β · Δtᵢ) · (1 + A_{i-1})     Δtᵢ = tᵢ - t_{i-1}
        λ(tᵢ) = μ + α · Aᵢ

    Quantities that do not depend on parameters are precomputed once per post
    outside the NLL closure (dt, remaining). math.exp/log are used instead
    of numpy equivalents for scalar speed inside the loop.
    """
    n = len(timestamps)

    if n < CONFIG['min_events_for_hawkes']:
        return {
            'model': 'hawkes',
            'mu': n / T_max if n > 0 else 0.0,
            'alpha': 0.0, 'beta': 1.0, 'gamma': np.nan,
            'log_likelihood': -np.inf, 'n_params': 3, 'converged': False,
        }

    times = np.asarray(timestamps, dtype=np.float64)

    # ------------------------------------------------------------------
    # Precompute once per post — not once per NLL call
    # ------------------------------------------------------------------
    # Inter-event times as Python list: element access in loops is faster
    # than numpy array access due to no boxing/unboxing overhead
    dt = np.diff(times).tolist()          # length n-1

    # Remaining time after each event — used in the vectorized compensator.
    # -β · remaining ≤ 0 always → exp ∈ (0,1], no overflow possible.
    remaining = np.maximum(T_max - times, 0.0)
    # ------------------------------------------------------------------

    mu_init    = 0.3 * n / T_max
    alpha_init = 0.2
    beta_init  = 2.0

    # Cache math functions as locals — avoids global lookup overhead in loop
    _exp = _math.exp
    _log = _math.log

    def neg_log_likelihood(params):
        mu, alpha, beta = params

        if mu <= 0.0 or alpha < 0.0 or beta <= 0.0:
            return 1e10
        if alpha / beta >= CONFIG['max_branching_ratio']:
            return 1e10

        # Recursive intensity — O(n), scalar math, no allocation
        A       = 0.0
        log_lik = _log(mu)          # i=0: A=0, λ(t₀) = μ

        for i in range(1, n):
            A         = _exp(-beta * dt[i - 1]) * (1.0 + A)
            intensity = mu + alpha * A
            if intensity <= 0.0:
                return 1e10
            log_lik += _log(intensity)

        # Compensator — vectorized numpy (no sequential dependency)
        compensator = (
            mu * T_max
            + (alpha / beta) * float(np.sum(1.0 - np.exp(-beta * remaining)))
        )

        return -(log_lik - compensator)

    try:
        result = minimize(
            neg_log_likelihood,
            x0=[mu_init, alpha_init, beta_init],
            method=CONFIG['optimization_method'],
            bounds=[
                (1e-6, None),   # μ > 0
                (0.0,  10.0),     # 0 ≤ α ≤ 2
                (0.1, 20.0),     # 0.1 ≤ β ≤ 10
            ],
            options={'maxiter': CONFIG['max_iterations']},
        )
        mu, alpha, beta = result.x
        log_lik  = -result.fun
        converged = result.success
        if alpha / beta >= 1.0:
            converged = False
    except Exception:
        mu, alpha, beta = mu_init, alpha_init, beta_init
        log_lik   = -np.inf
        converged = False

    return {
        'model': 'hawkes',
        'mu': mu, 'alpha': alpha, 'beta': beta, 'gamma': np.nan,
        'log_likelihood': log_lik, 'n_params': 3, 'converged': converged,
    }


# ============================================================================
# Model 4: Count-Augmented Hawkes  (recursive O(n) NLL)
# ============================================================================

def fit_count_augmented_hawkes(timestamps, T_max, init_from_hawkes=None):
    """
    λ(t) = μ + γ·N(t⁻) + Σᵢ α · exp(-β(t - tᵢ))

    Same recursive trick as Model 3 for the Hawkes term.
    Count term: N(tᵢ⁻) = i (events strictly before the i-th arrival, 0-indexed)
    so γ·N(tᵢ⁻) = γ·i — computed inline with no allocation.

    Compensator:
        baseline  μ·T
        count     γ · Σᵢ (T - tᵢ)                     [precomputed scalar]
        Hawkes    (α/β) · Σᵢ (1 - exp(-β·(T-tᵢ)))     [vectorized numpy]
    """
    n = len(timestamps)

    if n < CONFIG['min_events_for_hawkes']:
        return {
            'model': 'count_augmented',
            'mu': n / T_max if n > 0 else 0.0,
            'alpha': 0.0, 'beta': 1.0, 'gamma': 0.0,
            'log_likelihood': -np.inf, 'n_params': 4, 'converged': False,
        }

    times = np.asarray(timestamps, dtype=np.float64)

    # ------------------------------------------------------------------
    # Precompute once per post
    # ------------------------------------------------------------------
    dt         = np.diff(times).tolist()                  # inter-event times, length n-1
    remaining  = np.maximum(T_max - times, 0.0)           # (n,) for Hawkes compensator
    sum_remain = float(np.sum(T_max - times))             # scalar for count compensator
    # ------------------------------------------------------------------

    if init_from_hawkes and init_from_hawkes['converged']:
        mu_init    = init_from_hawkes['mu']    * 0.9
        alpha_init = init_from_hawkes['alpha'] * 0.8
        beta_init  = init_from_hawkes['beta']
        gamma_init = 0.01
    else:
        mu_init    = 0.25 * n / T_max
        alpha_init = 0.15
        beta_init  = 2.0
        gamma_init = 0.01

    _exp = _math.exp
    _log = _math.log

    def neg_log_likelihood(params):
        mu, gamma, alpha, beta = params

        if mu <= 0.0 or gamma < 0.0 or alpha < 0.0 or beta <= 0.0:
            return 1e10
        if alpha / beta >= CONFIG['max_branching_ratio']:
            return 1e10

        # Recursive intensity — O(n), scalar math, no allocation
        # i=0: N(t₀⁻)=0, A=0  →  λ(t₀) = μ
        A       = 0.0
        log_lik = _log(mu)

        for i in range(1, n):
            A         = _exp(-beta * dt[i - 1]) * (1.0 + A)
            intensity = mu + gamma * i + alpha * A   # N(tᵢ⁻) = i
            if intensity <= 0.0:
                return 1e10
            log_lik += _log(intensity)

        # Compensator — all three terms
        compensator = (
            mu * T_max
            + gamma * sum_remain
            + (alpha / beta) * float(np.sum(1.0 - np.exp(-beta * remaining)))
        )

        return -(log_lik - compensator)

    try:
        result = minimize(
            neg_log_likelihood,
            x0=[mu_init, gamma_init, alpha_init, beta_init],
            method=CONFIG['optimization_method'],
            bounds=[
                (1e-6, None),   # μ > 0
                (0.0,  0.1),     # 0 ≤ γ ≤ 0.1
                (0.0,  10.0),     # 0 ≤ α ≤ 2
                (0.1, 20.0),     # 0.1 ≤ β ≤ 10
            ],
            options={'maxiter': CONFIG['max_iterations']},
        )
        mu, gamma, alpha, beta = result.x
        log_lik   = -result.fun
        converged = result.success
        if alpha / beta >= 1.0:
            converged = False
    except Exception:
        mu, gamma, alpha, beta = mu_init, gamma_init, alpha_init, beta_init
        log_lik   = -np.inf
        converged = False

    return {
        'model': 'count_augmented',
        'mu': mu, 'alpha': alpha, 'beta': beta, 'gamma': gamma,
        'log_likelihood': log_lik, 'n_params': 4, 'converged': converged,
    }


# ============================================================================
# Batch Processing
# ============================================================================

def fit_all_models_for_post(post_row):
    """Fit all requested models to a single post."""
    post_id    = post_row['post_id']
    subreddit  = post_row['subreddit']
    timestamps = np.array(post_row['timestamps'])
    T_max      = post_row['observation_window']
    n_events   = len(timestamps)

    results    = []
    hawkes_fit = None

    if 'homogeneous' in CONFIG['models_to_fit']:
        fit = fit_homogeneous_poisson(timestamps, T_max)
        fit.update({'post_id': post_id, 'subreddit': subreddit,
                    'n_events': n_events, 'observation_window': T_max})
        results.append(fit)

    if 'inhomogeneous' in CONFIG['models_to_fit']:
        fit = fit_inhomogeneous_poisson(timestamps, T_max)
        fit.update({'post_id': post_id, 'subreddit': subreddit,
                    'n_events': n_events, 'observation_window': T_max})
        results.append(fit)

    if 'hawkes' in CONFIG['models_to_fit']:
        fit = fit_hawkes_process(timestamps, T_max)
        fit.update({'post_id': post_id, 'subreddit': subreddit,
                    'n_events': n_events, 'observation_window': T_max})
        results.append(fit)
        hawkes_fit = fit

    if 'count_augmented' in CONFIG['models_to_fit']:
        fit = fit_count_augmented_hawkes(timestamps, T_max, init_from_hawkes=hawkes_fit)
        fit.update({'post_id': post_id, 'subreddit': subreddit,
                    'n_events': n_events, 'observation_window': T_max})
        results.append(fit)

    for fit in results:
        if np.isfinite(fit['log_likelihood']):
            fit['AIC'] = -2 * fit['log_likelihood'] + 2 * fit['n_params']
            fit['BIC'] = -2 * fit['log_likelihood'] + fit['n_params'] * _math.log(max(n_events, 1))
        else:
            fit['AIC'] = np.inf
            fit['BIC'] = np.inf

    return results


def process_batch(batch_df):
    """Process a batch of posts (used by multiprocessing pool)."""
    results = []
    for _, row in batch_df.iterrows():
        try:
            results.extend(fit_all_models_for_post(row))
        except Exception:
            continue
    return results


# ============================================================================
# Main Execution
# ============================================================================

def main():
    print("=" * 80)
    print("Hawkes Model Estimation — Recursive O(n) NLL")
    print("=" * 80)

    print(f"\nConfiguration:")
    print(f"  Models: {CONFIG['models_to_fit']}")
    print(f"  Multiprocessing: {CONFIG['use_multiprocessing']}")
    if CONFIG['use_multiprocessing']:
        n_cpus = CONFIG['n_processes'] or mp.cpu_count()
        print(f"  Processes: {n_cpus}")
    print(f"  Max iterations: {CONFIG['max_iterations']}")
    print(f"  Test run: {CONFIG['test_run_sample_size'] or 'Full dataset'}")

    print(f"\nLoading: {INPUT_PATH}")
    df = pd.read_parquet(INPUT_PATH)
    print(f"  Total posts: {len(df):,}")

    if CONFIG['test_run_sample_size']:
        n = min(CONFIG['test_run_sample_size'], len(df))
        print(f"\nTest run: Sampling {n} posts")
        df = df.sample(n=n, random_state=42)
        print(f"  Working with {len(df):,} posts")

    print(f"\nFitting models to {len(df):,} posts...")
    all_results = []

    if CONFIG['use_multiprocessing']:
        n_processes = CONFIG['n_processes'] or mp.cpu_count()
        print(f"Using {n_processes} processes for parallel fitting...")
        batch_size = max(1, len(df) // (n_processes * 4))
        batches    = [df.iloc[i:i+batch_size] for i in range(0, len(df), batch_size)]
        print(f"Split into {len(batches)} batches of ~{batch_size} posts each")

        with mp.Pool(processes=n_processes) as pool:
            for batch_result in tqdm(
                pool.imap(process_batch, batches),
                total=len(batches),
                desc="Fitting batches",
            ):
                all_results.extend(batch_result)
    else:
        print("Using single-threaded processing...")
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Fitting"):
            try:
                all_results.extend(fit_all_models_for_post(row))
            except Exception:
                continue

    print(f"\nCreating results dataset...")
    results_df = pd.DataFrame(all_results)
    print(f"  Total fits: {len(results_df):,}")
    print(f"  Converged:  {results_df['converged'].sum():,} ({100*results_df['converged'].mean():.1f}%)")

    # Summary Statistics
    print(f"\nComputing summary statistics...")
    summary_stats = []

    for subreddit in results_df['subreddit'].unique():
        for model in results_df['model'].unique():
            sub = results_df[
                (results_df['subreddit'] == subreddit) &
                (results_df['model']     == model) &
                (results_df['converged'] == True)
            ]
            if len(sub) == 0:
                continue

            stats = {
                'subreddit': subreddit, 'model': model,
                'n_fits': len(sub), 'n_converged': sub['converged'].sum(),
                'mean_log_lik': sub['log_likelihood'].mean(),
                'mean_AIC': sub['AIC'].mean(), 'mean_BIC': sub['BIC'].mean(),
            }

            if model in ['homogeneous', 'inhomogeneous', 'hawkes', 'count_augmented']:
                stats['mean_mu']   = sub['mu'].mean()
                stats['median_mu'] = sub['mu'].median()

            if model in ['inhomogeneous', 'hawkes', 'count_augmented']:
                stats['mean_beta']   = sub['beta'].mean()
                stats['median_beta'] = sub['beta'].median()

            if model in ['hawkes', 'count_augmented']:
                stats['mean_alpha']          = sub['alpha'].mean()
                stats['median_alpha']        = sub['alpha'].median()
                stats['frac_alpha_positive'] = (sub['alpha'] > 0.01).mean()

            if model == 'count_augmented':
                stats['mean_gamma']          = sub['gamma'].mean()
                stats['median_gamma']        = sub['gamma'].median()
                stats['frac_gamma_positive'] = (sub['gamma'] > 0.001).mean()

            summary_stats.append(stats)

    summary_df = pd.DataFrame(summary_stats)
    print("\nSummary by subreddit and model:")
    print(summary_df[['subreddit', 'model', 'n_fits', 'mean_AIC']].to_string(index=False))

    # Save
    print(f"\nSaving outputs...")
    results_df.to_parquet(OUTPUT_PATH, index=False)
    print(f"  → {OUTPUT_PATH}")
    summary_df.to_parquet(SUMMARY_PATH, index=False)
    print(f"  → {SUMMARY_PATH}")

    metadata = {
        'description': 'Hawkes process model fits — recursive O(n) NLL',
        'created_timestamp': datetime.now().isoformat(),
        'script': '09_fit_hawkes_models_scipy.py',
        'nll_implementation': 'recursive (O(n) per call, O(1) allocation)',
        'configuration': CONFIG,
        'optimization_library': 'scipy',
        'total_fits': len(results_df),
        'successful_fits': int(results_df['converged'].sum()),
        'models_fit': CONFIG['models_to_fit'],
    }
    with open(METADATA_PATH, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"  → {METADATA_PATH}")

    print(f"\n{'=' * 80}")
    print("✓ Model fitting complete")
    print(f"{'=' * 80}")
    print(f"\nNext step: Run 10_compare_models.py for statistical analysis")


if __name__ == '__main__':
    mp.freeze_support()
    main()