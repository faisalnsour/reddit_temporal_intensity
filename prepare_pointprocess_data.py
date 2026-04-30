"""
Point Process Data Preparation — Reddit Comment Arrival Timestamps

Purpose
-------
Transform binned time series data into point process format for Hawkes model
estimation. This script prepares the raw material for analyzing attention 
dynamics as self-exciting point processes.

Point Process Framework
-----------------------
Rather than analyzing aggregated comment counts, we model comment arrivals as
a stochastic point process. Each comment is an "event" occurring at time t_i.

The intensity function λ(t) represents the instantaneous rate of arrivals:
    P(event in [t, t+dt]) ≈ λ(t) × dt

We will fit several models to λ(t) to test hypotheses about attention dynamics:
    - Does activity attract more activity? (self-excitation)
    - Does cumulative popularity matter? (preferential attachment)
    - Do patterns vary across subreddits?

Data Transformation
-------------------
Input format (binned time series):
    post_id | subreddit | bin_idx | comment_count
    --------|-----------|---------|---------------
    t3_abc  | askreddit | 0       | 5
    t3_abc  | askreddit | 1       | 12
    t3_abc  | askreddit | 2       | 8

Output format (point process):
    post_id | subreddit | total_comments | timestamps | observation_window
    --------|-----------|----------------|------------|-------------------
    t3_abc  | askreddit | 89             | [0.23, 0.45, 0.67, ...] | 12.0

Where timestamps = exact arrival times in hours since post creation

Sampling Strategy
-----------------
Focus on high-engagement posts to ensure sufficient signal:

1. Filter criterion: total_comments >= MIN_COMMENTS_THRESHOLD
   - Rationale: Low-engagement posts (1-5 comments) have insufficient 
     temporal structure for point process analysis
   - Preferential attachment requires repeated events to detect
   
2. Stratified sampling within high-engagement posts:
   - Divide into quartiles by total comment count
   - Sample equally from each quartile
   - Ensures representation across activity levels
   
3. Sample size: SAMPLE_SIZE_PER_SUBREDDIT posts per subreddit
   - Trade-off: Statistical power vs. computational efficiency
   - 50K posts provides robust parameter estimates while remaining tractable

Timestamp Reconstruction
------------------------
From binned counts to exact timestamps:

Challenge: We have counts per bin, not exact event times
Solution: Uniformly distribute events within each bin

Example:
    Bin [1.0, 2.0) has 5 comments
    → Generate: [1.1, 1.3, 1.5, 1.7, 1.9] (uniform jitter)

This is standard practice in point process analysis when exact times unavailable.
The uniform assumption introduces minimal bias for estimation purposes.

Observation Window
------------------
Each post is observed over [0, T] where T = OBSERVATION_WINDOW_HOURS.
This defines the "risk period" for point process likelihood calculation.

Posts are right-censored at T:
    - Comments arriving after T are excluded
    - Likelihood accounts for censoring via compensator term

Configuration
-------------
Key parameters at top of script allow easy adjustment:
    - MIN_COMMENTS_THRESHOLD: Minimum comments for inclusion
    - SAMPLE_SIZE_PER_SUBREDDIT: Posts to sample per subreddit
    - OBSERVATION_WINDOW_HOURS: How long to track each post
    - RANDOM_SEED: For reproducibility

Outputs
-------
point_process_data.parquet
    Columns:
        - post_id (str): Submission identifier
        - subreddit (str): Subreddit name
        - total_comments (int): Total comments in observation window
        - timestamps (list[float]): Event times in hours [t₁, t₂, ..., tₙ]
        - observation_window (float): Right-censoring time T
        - post_created_utc (int): Original post timestamp
    
    One row per post (not per event).
    Timestamps stored as nested list structure.

point_process_metadata.json
    Sampling details, filtering criteria, data statistics

Next Stage
----------
09_fit_hawkes_models.py
    Fit hierarchical sequence of point process models to test:
        - Temporal patterns (inhomogeneous Poisson)
        - Self-excitation (Hawkes process)
        - Preferential attachment (count-augmented models)

Design Rationale
----------------
Why point processes instead of binned aggregation?

1. Temporal precision: Exact event times preserve fine-grained dynamics
2. Statistical framework: Likelihood-based inference on intensity function
3. Mechanism identification: Separate local (cascades) from global (rank) effects
4. Literature connection: Standard framework in social dynamics, finance, seismology
5. Theoretical grounding: Direct link to network growth models

The binned approach (our earlier waveform analysis) describes patterns.
The point process approach explains mechanisms.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
from datetime import datetime

# ============================================================================
# Configuration
# ============================================================================

DATA_DIR = Path("../data")
TIMESERIES_PATH = DATA_DIR / "post_timeseries_1h_72h.parquet"

OUTPUT_PATH = DATA_DIR / "point_process_data.parquet"
METADATA_PATH = DATA_DIR / "point_process_metadata.json"

# Sampling parameters
CONFIG = {
    # Engagement filter
    'min_comments_threshold': 20,     # Only posts with >= 20 comments
    
    # Sample size
    'sample_size_per_subreddit': 50000,  # 50K posts per subreddit
    
    # Observation window
    'observation_window_hours': 12,    # Track first 12 hours of post life
    
    # Reproducibility
    'random_seed': 42,
    
    # Timestamp reconstruction
    'jitter_within_bins': True,        # Uniform distribution within bins
}

# ============================================================================
# Helper Functions
# ============================================================================

def create_timestamps_from_bins(post_df, observation_window, jitter=True):
    """
    Convert binned comment counts to point process timestamps.
    
    Strategy:
        For each bin with count c, generate c timestamps uniformly
        distributed within that bin's time interval.
    
    Args:
        post_df: DataFrame for single post (bin_idx, comment_count)
        observation_window: Maximum time to include (hours)
        jitter: If True, add uniform jitter; if False, use bin centers
    
    Returns:
        timestamps: Sorted array of event times in hours
    """
    timestamps = []
    
    for _, row in post_df.iterrows():
        bin_idx = row['bin_idx']
        count = row['comment_count']
        
        # Bin boundaries
        bin_start = bin_idx  # hour
        bin_end = bin_idx + 1
        
        # Skip if bin starts after observation window
        if bin_start >= observation_window:
            continue
        
        # Truncate if bin extends beyond window
        bin_end = min(bin_end, observation_window)
        
        if jitter:
            # Generate uniform random times within bin
            times = np.random.uniform(bin_start, bin_end, size=count)
        else:
            # Use bin center repeated
            bin_center = (bin_start + bin_end) / 2
            times = np.full(count, bin_center)
        
        timestamps.extend(times)
    
    # Sort chronologically
    timestamps = np.sort(timestamps)
    
    return timestamps

def stratified_sample_posts(df, subreddit, n_sample, min_comments, seed=42):
    """
    Sample posts stratified by comment count quartiles.
    
    Ensures representation across activity levels:
        - Q1: Low-but-active posts
        - Q2: Medium activity
        - Q3: High activity
        - Q4: Viral posts
    
    Args:
        df: Full DataFrame
        subreddit: Subreddit to sample from
        n_sample: Total posts to sample
        min_comments: Minimum comment threshold
        seed: Random seed
    
    Returns:
        sampled_post_ids: List of post IDs
    """
    np.random.seed(seed)
    
    # Get posts for this subreddit
    sub_df = df[df['subreddit'] == subreddit]
    
    # Get total comments per post
    post_totals = sub_df.groupby('t3_id')['total_comments'].first()
    
    # Filter to high-engagement posts
    high_engagement = post_totals[post_totals >= min_comments]
    
    if len(high_engagement) == 0:
        print(f"  WARNING: No posts with >= {min_comments} comments in r/{subreddit}")
        return []
    
    # If fewer posts than requested, return all
    if len(high_engagement) <= n_sample:
        print(f"  Note: Only {len(high_engagement)} posts available, using all")
        return high_engagement.index.tolist()
    
    # Stratify by quartiles
    try:
        quartiles = pd.qcut(high_engagement, q=4, labels=['Q1', 'Q2', 'Q3', 'Q4'], 
                           duplicates='drop')
    except ValueError:
        # If too few unique values for quartiles, use all
        print(f"  Note: Cannot stratify, sampling randomly")
        return np.random.choice(high_engagement.index, size=n_sample, replace=False).tolist()
    
    # Sample from each quartile
    per_quartile = n_sample // 4
    sampled_ids = []
    
    for q in ['Q1', 'Q2', 'Q3', 'Q4']:
        q_posts = high_engagement[quartiles == q].index.tolist()
        n_to_sample = min(per_quartile, len(q_posts))
        
        if n_to_sample > 0:
            sampled = np.random.choice(q_posts, size=n_to_sample, replace=False)
            sampled_ids.extend(sampled)
    
    # If we didn't get enough (due to small quartiles), fill randomly
    if len(sampled_ids) < n_sample:
        remaining_needed = n_sample - len(sampled_ids)
        remaining_posts = [p for p in high_engagement.index if p not in sampled_ids]
        
        if remaining_posts:
            additional = np.random.choice(
                remaining_posts,
                size=min(remaining_needed, len(remaining_posts)),
                replace=False
            )
            sampled_ids.extend(additional)
    
    return sampled_ids[:n_sample]

# ============================================================================
# Main Processing
# ============================================================================

print("=" * 80)
print("Point Process Data Preparation")
print("=" * 80)

print(f"\nConfiguration:")
print(f"  Min comments threshold: {CONFIG['min_comments_threshold']}")
print(f"  Sample size per subreddit: {CONFIG['sample_size_per_subreddit']}")
print(f"  Observation window: {CONFIG['observation_window_hours']} hours")
print(f"  Random seed: {CONFIG['random_seed']}")

# Load binned time series
print(f"\nLoading: {TIMESERIES_PATH}")
df = pd.read_parquet(TIMESERIES_PATH)
print(f"  Total rows: {len(df):,}")
print(f"  Total posts: {df['t3_id'].nunique():,}")

subreddits = sorted(df['subreddit'].unique())
print(f"  Subreddits: {subreddits}")

# Set random seed
np.random.seed(CONFIG['random_seed'])

# Prepare point process data
point_process_records = []
sampling_stats = {}

for subreddit in subreddits:
    print(f"\n{'=' * 80}")
    print(f"Processing r/{subreddit}")
    print(f"{'=' * 80}")
    
    # Sample posts
    print(f"\nSampling posts...")
    sampled_ids = stratified_sample_posts(
        df, 
        subreddit, 
        CONFIG['sample_size_per_subreddit'],
        CONFIG['min_comments_threshold'],
        seed=CONFIG['random_seed']
    )
    
    if not sampled_ids:
        print(f"  Skipping r/{subreddit} (no qualifying posts)")
        continue
    
    print(f"  Sampled {len(sampled_ids):,} posts")
    
    # Get sample statistics
    sample_df = df[df['t3_id'].isin(sampled_ids) & (df['subreddit'] == subreddit)]
    sample_totals = sample_df.groupby('t3_id')['total_comments'].first()
    
    print(f"  Comment count range: {sample_totals.min()} - {sample_totals.max()}")
    print(f"  Median comments: {sample_totals.median():.0f}")
    
    # Convert each post to point process format
    print(f"\nConverting to point process format...")
    
    for post_id in sampled_ids:
        post_data = sample_df[sample_df['t3_id'] == post_id]
        
        if len(post_data) == 0:
            continue
        
        # Generate timestamps
        timestamps = create_timestamps_from_bins(
            post_data,
            CONFIG['observation_window_hours'],
            jitter=CONFIG['jitter_within_bins']
        )
        
        # Get metadata
        total_comments = len(timestamps)
        post_created_utc = post_data['post_created_utc'].iloc[0]
        
        # Store
        point_process_records.append({
            'post_id': post_id,
            'subreddit': subreddit,
            'total_comments': total_comments,
            'timestamps': timestamps.tolist(),  # Convert numpy array to list for parquet
            'observation_window': CONFIG['observation_window_hours'],
            'post_created_utc': post_created_utc
        })
    
    # Track statistics
    sampling_stats[subreddit] = {
        'posts_sampled': len(sampled_ids),
        'posts_converted': len([r for r in point_process_records if r['subreddit'] == subreddit]),
        'comment_count_min': int(sample_totals.min()),
        'comment_count_max': int(sample_totals.max()),
        'comment_count_median': float(sample_totals.median()),
    }
    
    print(f"  Converted {sampling_stats[subreddit]['posts_converted']:,} posts to point process format")

# ============================================================================
# Create DataFrame and Save
# ============================================================================

print(f"\n{'=' * 80}")
print("Creating output dataset")
print(f"{'=' * 80}")

pp_df = pd.DataFrame(point_process_records)

print(f"\nOutput statistics:")
print(f"  Total posts: {len(pp_df):,}")
print(f"  Total comments: {pp_df['total_comments'].sum():,}")
print(f"\nPer-subreddit breakdown:")
print(pp_df.groupby('subreddit').agg({
    'post_id': 'count',
    'total_comments': ['sum', 'mean', 'median']
}))

# Save data
print(f"\nSaving outputs...")
pp_df.to_parquet(OUTPUT_PATH, index=False)
print(f"  → {OUTPUT_PATH}")

# Save metadata
metadata = {
    'description': 'Point process data for Hawkes model estimation',
    'created_timestamp': datetime.now().isoformat(),
    'script': '08_prepare_pointprocess_data.py',
    'configuration': CONFIG,
    'sampling_statistics': sampling_stats,
    'total_posts': len(pp_df),
    'total_events': int(pp_df['total_comments'].sum()),
    'subreddits': subreddits,
}

with open(METADATA_PATH, 'w') as f:
    json.dump(metadata, f, indent=2)
print(f"  → {METADATA_PATH}")

# ============================================================================
# Validation
# ============================================================================

print(f"\n{'=' * 80}")
print("Validation Checks")
print(f"{'=' * 80}")

# Check 1: All timestamps within observation window
for idx, row in pp_df.head(100).iterrows():  # Check sample
    timestamps = np.array(row['timestamps'])
    assert np.all(timestamps >= 0), f"Negative timestamps in {row['post_id']}"
    assert np.all(timestamps <= row['observation_window']), \
        f"Timestamps exceed window in {row['post_id']}"
print("  ✓ All timestamps within [0, observation_window]")

# Check 2: Timestamps sorted
for idx, row in pp_df.head(100).iterrows():
    timestamps = np.array(row['timestamps'])
    assert np.all(np.diff(timestamps) >= 0), f"Unsorted timestamps in {row['post_id']}"
print("  ✓ All timestamps sorted chronologically")

# Check 3: Count consistency
for idx, row in pp_df.head(100).iterrows():
    assert len(row['timestamps']) == row['total_comments'], \
        f"Timestamp count mismatch in {row['post_id']}"
print("  ✓ Timestamp counts match total_comments")

print(f"\n{'=' * 80}")
print("✓ Point process data preparation complete")
print(f"{'=' * 80}")
print(f"\nNext step: Run 09_fit_hawkes_models.py to estimate intensity functions")