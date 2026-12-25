"""Check whether the two time clusters in Dataset B cases 15-25 are shifted copies."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import zipfile

import pandas as pd

DEFAULT_CASES: tuple[str, ...] = (
    "15docker_001",
    "16docker_007",
    "17docker_006",
    "18docker_001",
    "19docker_001",
    "20docker_002",
    "21docker_001",
    "22docker_008",
    "23docker_004",
    "24docker_008",
    "25docker_002",
)
CLUSTER_GAP_THRESHOLD = pd.Timedelta(minutes=5)


@dataclass(frozen=True)
class ClusterCopyComparison:
    """Comparison summary between cluster 1 and cluster 2 of one case CSV."""

    case_id: str
    cluster_count: int
    cluster_1_rows: int
    cluster_2_rows: int
    cluster_1_traces: int
    cluster_2_traces: int
    shared_trace_count: int
    unique_offset_count: int
    offset_hours: float
    trace_id_mismatches: int
    source_mismatches: int
    target_mismatches: int
    succ_mismatches: int
    latency_mismatches: int
    cluster_1_zero_latency_rows: int
    cluster_2_zero_latency_rows: int
    latency_mismatches_cluster1_nonzero: int
    latency_mismatches_cluster2_zero: int
    is_exact_copy: bool


def compare_two_clusters(case_df: pd.DataFrame, case_id: str) -> ClusterCopyComparison:
    """Split a raw case DataFrame on >5-minute gaps and compare cluster 1 vs cluster 2."""
    working = case_df.copy()
    working["ts"] = pd.to_datetime(working["timestamp"], format="ISO8601", utc=True)
    working = working.sort_values("ts", kind="mergesort").reset_index(drop=True)
    working["cluster_idx"] = (working["ts"].diff() > CLUSTER_GAP_THRESHOLD).cumsum()
    cluster_count = int(working["cluster_idx"].nunique())
    if cluster_count != 2:
        raise ValueError(f"{case_id} expected 2 clusters, found {cluster_count}")

    sort_columns = ["trace_id", "ts", "source", "target", "succ", "latency"]
    cluster_1 = (
        working[working["cluster_idx"] == 0]
        .sort_values(sort_columns, na_position="first", kind="mergesort")
        .reset_index(drop=True)
    )
    cluster_2 = (
        working[working["cluster_idx"] == 1]
        .sort_values(sort_columns, na_position="first", kind="mergesort")
        .reset_index(drop=True)
    )

    trace_set_1 = set(cluster_1["trace_id"].astype(str))
    trace_set_2 = set(cluster_2["trace_id"].astype(str))
    if len(cluster_1) != len(cluster_2):
        raise ValueError(
            f"{case_id} cluster lengths differ: {len(cluster_1)} vs {len(cluster_2)}"
        )

    offset_hours_series = (cluster_2["ts"] - cluster_1["ts"]).dt.total_seconds() / 3600.0
    trace_id_mis = int((cluster_1["trace_id"].values != cluster_2["trace_id"].values).sum())
    source_mis = int(
        (cluster_1["source"].fillna("").values != cluster_2["source"].fillna("").values).sum()
    )
    target_mis = int(
        (cluster_1["target"].fillna("").values != cluster_2["target"].fillna("").values).sum()
    )
    succ_mis = int((cluster_1["succ"].values != cluster_2["succ"].values).sum())
    lat_diff_mask = cluster_1["latency"].values != cluster_2["latency"].values
    latency_mis = int(lat_diff_mask.sum())
    c1_nz_diff = int((lat_diff_mask & (cluster_1["latency"].values != 0)).sum())
    c2_z_diff = int((lat_diff_mask & (cluster_2["latency"].values == 0)).sum())

    unique_offsets = int(offset_hours_series.nunique())
    exact_copy = (
        unique_offsets == 1
        and trace_id_mis == 0
        and source_mis == 0
        and target_mis == 0
        and succ_mis == 0
        and latency_mis == 0
    )

    return ClusterCopyComparison(
        case_id=case_id,
        cluster_count=cluster_count,
        cluster_1_rows=int(len(cluster_1)),
        cluster_2_rows=int(len(cluster_2)),
        cluster_1_traces=len(trace_set_1),
        cluster_2_traces=len(trace_set_2),
        shared_trace_count=len(trace_set_1 & trace_set_2),
        unique_offset_count=unique_offsets,
        offset_hours=float(offset_hours_series.iloc[0]),
        trace_id_mismatches=trace_id_mis,
        source_mismatches=source_mis,
        target_mismatches=target_mis,
        succ_mismatches=succ_mis,
        latency_mismatches=latency_mis,
        cluster_1_zero_latency_rows=int((cluster_1["latency"] == 0).sum()),
        cluster_2_zero_latency_rows=int((cluster_2["latency"] == 0).sum()),
        latency_mismatches_cluster1_nonzero=c1_nz_diff,
        latency_mismatches_cluster2_zero=c2_z_diff,
        is_exact_copy=exact_copy,
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI options for cluster comparison."""
    parser = argparse.ArgumentParser(
        description="Compare cluster 1 vs cluster 2 in Dataset B cases 15-25."
    )
    parser.add_argument("--protocol", type=Path, default=Path("configs/dataset_b_protocol.json"))
    return parser.parse_args()


def main() -> None:
    """Run read-only cluster copy comparison for cases 15-25 from B.zip."""
    args = parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    zip_path = Path(protocol["archive_path"])
    case_prefix = str(protocol["case_zip_prefix"])

    with zipfile.ZipFile(zip_path) as archive:
        all_exact = True
        for case_id in DEFAULT_CASES:
            with archive.open(f"{case_prefix}{case_id}.csv") as stream:
                raw_df = pd.read_csv(stream)
            comp = compare_two_clusters(raw_df, case_id)
            all_exact = all_exact and comp.is_exact_copy
            print(
                f"{comp.case_id} | rows={comp.cluster_1_rows}/{comp.cluster_2_rows} "
                f"| shared_tid={comp.shared_trace_count} | offset={comp.offset_hours:.1f}h "
                f"(uniq={comp.unique_offset_count}) | mis(tid={comp.trace_id_mismatches}, "
                f"src={comp.source_mismatches}, tgt={comp.target_mismatches}, "
                f"succ={comp.succ_mismatches}, lat={comp.latency_mismatches}) "
                f"| exact={comp.is_exact_copy}"
            )
        print(f"ALL_11_EXACT_COPIES: {all_exact}")


if __name__ == "__main__":
    main()
