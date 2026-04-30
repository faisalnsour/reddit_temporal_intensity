"""
Point Process Data Preparation — Exact Timestamps (No Binning)

Purpose
-------
Convert Reddit posts and comments into point process format for Hawkes modeling,
using exact comment timestamps from events.parquet.

This replaces the binned approach (hourly bins + jitter) with direct use of
precise comment arrival times.

Key Differences from Binned Version
------------------------------------
- Uses exact timestamps from events.parquet (no binning artifacts)
- No uniform jitter approximation needed
- More accurate inter-event times for parameter estimation
- Especially important for β (decay rate) which operates on ~10-20 minute timescales

Design
------
For each post:
1. Extract all comments from events.parquet
2. Compute time_since_post = comment_utc - post_utc (in hours, float)
3. Filter to observation_window (default: 12 hours)
4. Sort chronologically
5. Store as list of exact arrival times

Filtering Logic
---------------
- Min comments threshold (default: 20) - ensures statistical power
- Observation window (default: 12 hours) - captures 95-99% of activity
- Random sampling per subreddit (configurable) - balances dataset size

Output Schema
-------------
point_process_data.parquet:
    - post_id: str (t3_id from posts.parquet)
    - subreddit: str
    - total_comments: int (within observation window)
    - timestamps: list[float] (exact hours since post, sorted)
    - observation_window: float (12.0)
    - post_created_utc: int (Unix timestamp of post)

Contract
--------
Timestamps are EXACT, not reconstructed. No jitter, no binning artifacts.
This provides maximum fidelity for point process parameter estimation.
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
POSTS_PATH = DATA_DIR / "posts.parquet"
EVENTS_PATH = DATA_DIR / "events.parquet"

OUTPUT_PATH = DATA_DIR / "point_process_data.parquet"
METADATA_PATH = DATA_DIR / "point_process_metadata.json"

CONFIG = {
    # Filtering
    'min_comments_threshold': 20,  # Minimum comments for inclusion
    'observation_window_hours': 12.0,  # Hours to observe after post creation
    
    # Sampling (for manageable dataset size)
    'sample_size_per_subreddit': 50000,  # Set to None for all posts
    'random_seed': 42,
    
    # Target subreddits
    'subreddits': ['askreddit', 'wallstreetbets', 'news'],
}

# ============================================================================
# Load Data
# ============================================================================

print("=" * 80)
print("Point Process Data Preparation (Exact Timestamps)")
print("=" * 80)

print(f"\nConfiguration:")
print(f"  Min comments: {CONFIG['min_comments_threshold']}")
print(f"  Observation window: {CONFIG['observation_window_hours']} hours")
print(f"  Sample size per subreddit: {CONFIG['sample_size_per_subreddit'] or 'All'}")
print(f"  Subreddits: {CONFIG['subreddits']}")

print(f"\nLoading posts...")
posts_df = pd.read_parquet(POSTS_PATH)
print(f"  Total posts: {len(posts_df):,}")

# Filter to target subreddits
posts_df = posts_df[posts_df['subreddit'].isin(CONFIG['subreddits'])]
print(f"  Posts in target subreddits: {len(posts_df):,}")

# Filter by minimum comment count
posts_df = posts_df[posts_df['comment_count_observed'] >= CONFIG['min_comments_threshold']]
print(f"  Posts with ≥{CONFIG['min_comments_threshold']} comments: {len(posts_df):,}")

print(f"\nLoading comments...")
events_df = pd.read_parquet(EVENTS_PATH)
print(f"  Total comments: {len(events_df):,}")

# Filter to comments on our target posts
events_df = events_df[events_df['t3_id'].isin(posts_df['t3_id'])]
print(f"  Comments on target posts: {len(events_df):,}")

# ============================================================================
# Sample Posts (if configured)
# ============================================================================

if CONFIG['sample_size_per_subreddit']:
    print(f"\nSampling posts...")
    np.random.seed(CONFIG['random_seed'])
    
    sampled_posts = []
    for subreddit in CONFIG['subreddits']:
        sub_posts = posts_df[posts_df['subreddit'] == subreddit]
        
        if len(sub_posts) <= CONFIG['sample_size_per_subreddit']:
            sampled = sub_posts
            print(f"  r/{subreddit}: {len(sub_posts):,} posts (all, < sample size)")
        else:
            sampled = sub_posts.sample(n=CONFIG['sample_size_per_subreddit'], 
                                      random_state=CONFIG['random_seed'])
            print(f"  r/{subreddit}: Sampled {len(sampled):,} / {len(sub_posts):,} posts")
        
        sampled_posts.append(sampled)
    
    posts_df = pd.concat(sampled_posts, ignore_index=True)
    print(f"  Total sampled posts: {len(posts_df):,}")
    
    # Re-filter events
    events_df = events_df[events_df['t3_id'].isin(posts_df['t3_id'])]
    print(f"  Comments on sampled posts: {len(events_df):,}")

# ============================================================================
# Convert to Point Process Format
# ============================================================================

print(f"\nConverting to point process format...")
print(f"  Observation window: {CONFIG['observation_window_hours']} hours")

# Join posts with their comments
print("  Joining posts and comments...")
merged = events_df.merge(
    posts_df[['t3_id', 'created_utc', 'subreddit']],
    on='t3_id',
    how='inner',
    suffixes=('_comment', '_post')
)

print(f"  Merged records: {len(merged):,}")

# Compute time since post (in hours)
print("  Computing time since post...")
merged['time_since_post_seconds'] = merged['created_utc_comment'] - merged['created_utc_post']
merged['time_since_post_hours'] = merged['time_since_post_seconds'] / 3600.0

# Filter to observation window
print(f"  Filtering to {CONFIG['observation_window_hours']}h window...")
before_filter = len(merged)
merged = merged[
    (merged['time_since_post_hours'] >= 0) & 
    (merged['time_since_post_hours'] <= CONFIG['observation_window_hours'])
]
after_filter = len(merged)
print(f"    Kept {after_filter:,} / {before_filter:,} comments ({100*after_filter/before_filter:.1f}%)")

# Group by post and create timestamp arrays
print("  Creating timestamp arrays per post...")

point_process_records = []

for post_id, group in merged.groupby('t3_id'):
    # Sort by time
    timestamps = sorted(group['time_since_post_hours'].tolist())
    
    # Get post metadata
    post_info = posts_df[posts_df['t3_id'] == post_id].iloc[0]
    
    record = {
        'post_id': post_id,
        'subreddit': post_info['subreddit'],
        'total_comments': len(timestamps),
        'timestamps': timestamps,  # Exact times, not jittered
        'observation_window': CONFIG['observation_window_hours'],
        'post_created_utc': int(post_info['created_utc'])
    }
    
    point_process_records.append(record)

point_process_df = pd.DataFrame(point_process_records)

print(f"  Created {len(point_process_df):,} point process records")

# ============================================================================
# Quality Checks
# ============================================================================

print(f"\nQuality checks...")

# Check for negative timestamps (shouldn't happen)
def has_negative(timestamps):
    return any(t < 0 for t in timestamps)

negative_count = sum(point_process_df['timestamps'].apply(has_negative))
if negative_count > 0:
    print(f"  WARNING: {negative_count} posts have negative timestamps")
    # Filter them out
    point_process_df = point_process_df[~point_process_df['timestamps'].apply(has_negative)]
    print(f"  Removed, now {len(point_process_df):,} posts")

# Check for timestamps beyond observation window
def beyond_window(timestamps, window):
    return any(t > window for t in timestamps)

beyond_count = sum(point_process_df.apply(
    lambda row: beyond_window(row['timestamps'], row['observation_window']), 
    axis=1
))
if beyond_count > 0:
    print(f"  WARNING: {beyond_count} posts have timestamps beyond observation window")

# Summary statistics
print(f"\nSummary statistics:")
print(f"  Total posts: {len(point_process_df):,}")
print(f"  Total comments: {point_process_df['total_comments'].sum():,}")
print(f"  Comments per post:")
print(f"    Mean: {point_process_df['total_comments'].mean():.1f}")
print(f"    Median: {point_process_df['total_comments'].median():.1f}")
print(f"    Min: {point_process_df['total_comments'].min()}")
print(f"    Max: {point_process_df['total_comments'].max()}")

print(f"\nBy subreddit:")
for subreddit in CONFIG['subreddits']:
    sub_df = point_process_df[point_process_df['subreddit'] == subreddit]
    print(f"  r/{subreddit}:")
    print(f"    Posts: {len(sub_df):,}")
    print(f"    Comments: {sub_df['total_comments'].sum():,}")
    print(f"    Median comments/post: {sub_df['total_comments'].median():.0f}")

# ============================================================================
# Save Outputs
# ============================================================================

print(f"\nSaving outputs...")

# Save point process data
point_process_df.to_parquet(OUTPUT_PATH, index=False)
print(f"  → {OUTPUT_PATH}")
print(f"     Size: {OUTPUT_PATH.stat().st_size / 1_000_000:.1f} MB")

# Save metadata
metadata = {
    'description': 'Point process data with exact timestamps (no binning)',
    'created_timestamp': datetime.now().isoformat(),
    'script': '08b_prepare_pointprocess_exact_timestamps.py',
    'configuration': CONFIG,
    'total_posts': len(point_process_df),
    'total_comments': int(point_process_df['total_comments'].sum()),
    'timestamp_source': 'events.parquet (exact created_utc)',
    'no_jitter': True,
    'no_binning': True,
}

with open(METADATA_PATH, 'w') as f:
    json.dump(metadata, f, indent=2)
print(f"  → {METADATA_PATH}")

# ============================================================================
# Validation Report
# ============================================================================

print(f"\n{'=' * 80}")
print("VALIDATION REPORT")
print("=" * 80)

# Sample a few posts and show their timestamps
print("\nSample timestamp arrays (first 10 events):")
for i, row in point_process_df.head(3).iterrows():
    timestamps = row['timestamps'][:10]
    print(f"\n  Post {row['post_id']} (r/{row['subreddit']}):")
    print(f"    Total comments: {row['total_comments']}")
    print(f"    First 10 timestamps (hours): {[f'{t:.4f}' for t in timestamps]}")
    
    # Check sorting
    is_sorted = all(timestamps[i] <= timestamps[i+1] for i in range(len(timestamps)-1))
    print(f"    Sorted: {is_sorted}")
    
    # Check range
    min_t, max_t = min(timestamps), max(timestamps)
    print(f"    Range: [{min_t:.4f}, {max_t:.4f}] hours")

# Inter-event time statistics (for β estimation context)
print("\nInter-event time statistics (first 1000 posts):")
inter_event_times = []

for timestamps in point_process_df['timestamps'].head(1000):
    if len(timestamps) > 1:
        inter_times = [timestamps[i+1] - timestamps[i] for i in range(len(timestamps)-1)]
        inter_event_times.extend(inter_times)

if inter_event_times:
    inter_event_times = np.array(inter_event_times)
    print(f"  Mean inter-event time: {np.mean(inter_event_times):.4f} hours ({np.mean(inter_event_times)*60:.1f} min)")
    print(f"  Median inter-event time: {np.median(inter_event_times):.4f} hours ({np.median(inter_event_times)*60:.1f} min)")
    print(f"  10th percentile: {np.percentile(inter_event_times, 10):.4f} hours ({np.percentile(inter_event_times, 10)*60:.1f} min)")
    print(f"  90th percentile: {np.percentile(inter_event_times, 90):.4f} hours ({np.percentile(inter_event_times, 90)*60:.1f} min)")

print(f"\n{'=' * 80}")
print("✓ Point process data preparation complete (EXACT TIMESTAMPS)")
print("=" * 80)
print(f"\nNext step: Run 09_fit_hawkes_models_scipy.py")
print(f"  Expected runtime: ~8 minutes (with multiprocessing)")
print(f"\nKey difference from binned version:")
print(f"  - Timestamps are exact (no jitter)")
print(f"  - Inter-event times accurate to the second")
print(f"  - β estimates will be more accurate (faster decay likely)")
print(f"  - α estimates may increase (better temporal resolution)")