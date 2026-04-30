import os, json
from pathlib import Path
from collections import defaultdict, Counter
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import duckdb
from pathlib import Path

"""
Extract / Clean Stage — Reddit 2020 (Three Subreddits)

Purpose
-------
This script converts pre-filtered JSONL files (askreddit, wallstreetbets, news)
into analysis-ready Parquet tables while enforcing minimal reduction and
explicit data integrity rules.

Design Principles
-----------------
1. Minimal reduction:
   - Do NOT filter on comment count.
   - Do NOT remove deleted authors or bots.
   - Retain all structurally valid records.

2. Explicit lifecycle integrity:
   - Comments must reference a valid submission (t3_id).
   - Dangling comments (missing parent submission) are dropped.
   - Drop rates are recorded in an audit table.

3. Metadata tagging (not filtering):
   - author_deleted_flag
   - bot_flag (heuristic: username endswith "bot")

4. Boundary decisions deferred:
   - No censoring logic applied here.
   - Post/comment timestamps preserved in UTC epoch seconds.
   - Comment counts computed but not used for filtering.

Outputs
-------
posts.parquet
    One row per submission.
    Includes:
        - t3_id
        - created_utc
        - subreddit
        - author + flags
        - comment_count_observed

events.parquet
    One row per comment (joinable only).
    Includes:
        - comment_id
        - t3_id (submission pointer)
        - created_utc
        - subreddit
        - author + flags

subreddit_monthly_audit.parquet
    Per subreddit × month audit metrics:
        - posts_seen
        - comments_seen
        - comments_kept_joinable
        - comments_dropped_missing_post
        - flag counts
        - drop percentages

Contract
--------
If downstream intensity or lifecycle results look anomalous,
this stage guarantees:
    - No silent join loss
    - No implicit lifecycle shaping
    - Auditable drop accounting
"""

# ================= CONFIG =================
IN_DIR   = r"C:\projects\reddit\clean_2020"
OUT_DIR  = r"C:\repos\dissertation\data"
SUBS     = ["askreddit", "wallstreetbets", "news"]  # lowercase
YEAR     = "2020"
# ==========================================

def iter_jsonl(fp: str):
    # Input files are .jsonl (not gz)
    with open(fp, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line and line[0] == "{":
                try:
                    yield json.loads(line)
                except Exception:
                    continue

def month_from_filename(fp: Path) -> str:
    # e.g. askreddit_comments_2020-01.jsonl -> 2020-01
    stem = fp.stem  # no extension
    return stem.split("_")[-1]  # last token is YYYY-MM

def list_files(kind: str):
    # kind in {"submissions","comments"}
    out = []
    for sub in SUBS:
        out.extend(sorted(Path(IN_DIR).glob(f"{sub}_{kind}_{YEAR}-*.jsonl")))
    return sorted(out, key=lambda p: p.name)

def parquet_writer(path: str, schema: pa.schema):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return pq.ParquetWriter(path, schema=schema, compression="zstd")

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    posts_path  = os.path.join(OUT_DIR, "posts.parquet")
    events_path = os.path.join(OUT_DIR, "events.parquet")
    audit_path  = os.path.join(OUT_DIR, "subreddit_monthly_audit.parquet")

    # --- Schemas (stable contract) ---
    posts_schema = pa.schema([
        ("t3_id", pa.string()),
        ("post_id", pa.string()),
        ("subreddit", pa.string()),
        ("created_utc", pa.int64()),
        ("author", pa.string()),
        ("author_deleted_flag", pa.bool_()),
        ("bot_flag", pa.bool_()),
        ("score", pa.int64()),
        ("post_month", pa.string()),
        ("comment_count_observed", pa.int64()),  # populated after counting
    ])

    events_schema = pa.schema([
        ("comment_id", pa.string()),
        ("t3_id", pa.string()),
        ("parent_id", pa.string()),
        ("subreddit", pa.string()),
        ("created_utc", pa.int64()),
        ("author", pa.string()),
        ("author_deleted_flag", pa.bool_()),
        ("bot_flag", pa.bool_()),
        ("score", pa.int64()),
        ("comment_month", pa.string()),
    ])

    audit_schema = pa.schema([
        ("subreddit", pa.string()),
        ("month", pa.string()),
        ("posts_seen", pa.int64()),
        ("comments_seen", pa.int64()),
        ("comments_kept_joinable", pa.int64()),
        ("comments_dropped_missing_post", pa.int64()),
        ("pct_dropped_missing_post", pa.float64()),
        ("posts_author_deleted", pa.int64()),
        ("posts_bot_flag", pa.int64()),
        ("comments_author_deleted", pa.int64()),
        ("comments_bot_flag", pa.int64()),
    ])

    # --- Pass 1: stream posts -> posts.parquet (with placeholder comment_count=0) ---
    t3_set = {sub: set() for sub in SUBS}
    posts_seen_by_sub_month = Counter()
    posts_deleted_by_sub_month = Counter()
    posts_bot_by_sub_month = Counter()

    pw_posts = parquet_writer(posts_path, posts_schema)

    for fp in list_files("submissions"):
        sub = fp.name.split("_")[0].lower()
        month = month_from_filename(fp)
        batch = []

        for obj in iter_jsonl(str(fp)):
            pid = obj.get("id")
            created = obj.get("created_utc")
            if not pid or created is None:
                continue

            t3 = "t3_" + str(pid)
            t3_set[sub].add(t3)

            author = obj.get("author")
            author_deleted = (author is None) or (author == "[deleted]")
            bot_flag = isinstance(author, str) and author.lower().endswith("bot")

            posts_seen_by_sub_month[(sub, month)] += 1
            if author_deleted:
                posts_deleted_by_sub_month[(sub, month)] += 1
            if bot_flag:
                posts_bot_by_sub_month[(sub, month)] += 1

            batch.append({
                "t3_id": t3,
                "post_id": str(pid),
                "subreddit": sub,
                "created_utc": int(created),
                "author": None if author is None else str(author),
                "author_deleted_flag": bool(author_deleted),
                "bot_flag": bool(bot_flag),
                "score": int(obj.get("score", 0) or 0),
                "post_month": month,
                "comment_count_observed": 0,  # fill later
            })

        if batch:
            table = pa.Table.from_pylist(batch, schema=posts_schema)
            pw_posts.write_table(table)

    pw_posts.close()

    # --- Pass 2: stream comments -> events.parquet (dropping dangling by rule) ---
    comments_seen_by_sub_month = Counter()
    comments_kept_by_sub_month = Counter()
    comments_dropped_by_sub_month = Counter()
    comments_deleted_by_sub_month = Counter()
    comments_bot_by_sub_month = Counter()

    pw_events = parquet_writer(events_path, events_schema)

    for fp in list_files("comments"):
        sub = fp.name.split("_")[0].lower()
        month = month_from_filename(fp)
        batch = []

        for obj in iter_jsonl(str(fp)):
            comments_seen_by_sub_month[(sub, month)] += 1

            lid = obj.get("link_id")
            if not (isinstance(lid, str) and lid.startswith("t3_")):
                # malformed; treat as dangling for audit purposes
                comments_dropped_by_sub_month[(sub, month)] += 1
                continue

            if lid not in t3_set[sub]:
                comments_dropped_by_sub_month[(sub, month)] += 1
                continue

            created = obj.get("created_utc")
            if created is None:
                comments_dropped_by_sub_month[(sub, month)] += 1
                continue

            author = obj.get("author")
            author_deleted = (author is None) or (author == "[deleted]")
            bot_flag = isinstance(author, str) and author.lower().endswith("bot")

            comments_kept_by_sub_month[(sub, month)] += 1
            if author_deleted:
                comments_deleted_by_sub_month[(sub, month)] += 1
            if bot_flag:
                comments_bot_by_sub_month[(sub, month)] += 1

            batch.append({
                "comment_id": None if obj.get("id") is None else str(obj.get("id")),
                "t3_id": lid,
                "parent_id": None if obj.get("parent_id") is None else str(obj.get("parent_id")),
                "subreddit": sub,
                "created_utc": int(created),
                "author": None if author is None else str(author),
                "author_deleted_flag": bool(author_deleted),
                "bot_flag": bool(bot_flag),
                "score": int(obj.get("score", 0) or 0),
                "comment_month": month,
            })

        if batch:
            table = pa.Table.from_pylist(batch, schema=events_schema)
            pw_events.write_table(table)

    pw_events.close()

    # --- Pass 3: compute comment_count_observed and rewrite posts with counts (DuckDB, no RAM blowup) ---
    # Writes: posts_enriched.parquet then replaces posts.parquet
    posts_enriched_path = os.path.join(OUT_DIR, "posts_enriched.parquet")

    con = duckdb.connect(database=":memory:")
    con.execute("PRAGMA threads=4;")

    posts_path_norm = Path(posts_path).as_posix()
    events_path_norm = Path(events_path).as_posix()
    posts_enriched_path_norm = Path(posts_enriched_path).as_posix()

    con.execute(f"""
        CREATE VIEW posts AS
        SELECT * FROM read_parquet('{posts_path_norm}')
    """)

    con.execute(f"""
        CREATE VIEW events AS
        SELECT * FROM read_parquet('{events_path_norm}')
    """)
    # compute counts from events
    con.execute(f"""
        COPY (
            SELECT
                p.t3_id,
                p.post_id,
                p.subreddit,
                p.created_utc,
                p.author,
                p.author_deleted_flag,
                p.bot_flag,
                p.score,
                p.post_month,
                COALESCE(c.cnt, 0)::BIGINT AS comment_count_observed
            FROM posts p
            LEFT JOIN (
                SELECT t3_id, COUNT(*) AS cnt
                FROM events
                GROUP BY t3_id
            ) c
            ON p.t3_id = c.t3_id
        )
        TO '{posts_enriched_path_norm}'
        (FORMAT PARQUET, COMPRESSION ZSTD);
    """)

    # replace posts.parquet with enriched version
    os.replace(posts_enriched_path, posts_path)

    # --- Build audit parquet ---
    audit_rows = []
    for sub in SUBS:
        for m in sorted({k[1] for k in comments_seen_by_sub_month.keys() if k[0] == sub} |
                        {k[1] for k in posts_seen_by_sub_month.keys() if k[0] == sub}):
            seen_c = int(comments_seen_by_sub_month[(sub, m)])
            kept_c = int(comments_kept_by_sub_month[(sub, m)])
            drop_c = int(comments_dropped_by_sub_month[(sub, m)])
            pct = (drop_c / seen_c * 100.0) if seen_c else 0.0

            audit_rows.append({
                "subreddit": sub,
                "month": m,
                "posts_seen": int(posts_seen_by_sub_month[(sub, m)]),
                "comments_seen": seen_c,
                "comments_kept_joinable": kept_c,
                "comments_dropped_missing_post": drop_c,
                "pct_dropped_missing_post": float(pct),
                "posts_author_deleted": int(posts_deleted_by_sub_month[(sub, m)]),
                "posts_bot_flag": int(posts_bot_by_sub_month[(sub, m)]),
                "comments_author_deleted": int(comments_deleted_by_sub_month[(sub, m)]),
                "comments_bot_flag": int(comments_bot_by_sub_month[(sub, m)]),
            })

    audit_table = pa.Table.from_pylist(audit_rows, schema=audit_schema)
    pq.write_table(audit_table, audit_path, compression="zstd")

    print("Extract/Clean complete.")
    print(f"Wrote:\n  {posts_path}\n  {events_path}\n  {audit_path}")
    print("High-level comment drop rates (overall):")
    for sub in SUBS:
        seen = sum(v for (s, _), v in comments_seen_by_sub_month.items() if s == sub)
        drop = sum(v for (s, _), v in comments_dropped_by_sub_month.items() if s == sub)
        pct = (drop / seen * 100.0) if seen else 0.0
        print(f"  r/{sub}: seen={seen:,} dropped_missing_post={drop:,} ({pct:.2f}%)")

if __name__ == "__main__":
    main()
