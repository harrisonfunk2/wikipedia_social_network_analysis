#!/usr/bin/env python3
"""
PySpark job for Wikipedia hyperlink social network analysis on Google Dataproc / Managed Spark.

Expected input: CSV edge list with two columns:
  source page title, linked/target page title

Example submit-job arguments:
  --input gs://YOUR_BUCKET/path/wiki_edges.csv \
  --output gs://YOUR_BUCKET/wiki_sna_output \
  --root "University of California, Santa Barbara" \
  --source-col source \
  --target-col target \
  --has-header true

The job writes summary tables and small plot PNGs to the output GCS folder.
"""

import argparse
import os
import re
import subprocess
from typing import List, Tuple

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql import Window


def parse_args():
    parser = argparse.ArgumentParser(description="Wikipedia hyperlink network analysis with PySpark")
    parser.add_argument("--input", required=True, help="GCS path to input CSV, e.g. gs://bucket/edges.csv")
    parser.add_argument("--output", required=True, help="GCS output folder, e.g. gs://bucket/wiki_sna_output")
    parser.add_argument("--source-col", default="source", help="Source page column name. Ignored if --has-header false.")
    parser.add_argument("--target-col", default="target", help="Target/linked page column name. Ignored if --has-header false.")
    parser.add_argument("--has-header", default="true", choices=["true", "false"], help="Whether CSV has a header row")
    parser.add_argument("--delimiter", default=",", help="CSV delimiter, default comma")
    parser.add_argument("--root", default="University of California, Santa Barbara", help="Starting/root page for BFS expansion")
    parser.add_argument("--max-depth", type=int, default=4, help="Maximum BFS expansion depth from root")
    parser.add_argument("--sample-edges-per-depth", type=int, default=0, help="Deprecated: old per-depth sample size. Use --sample-tree-edges instead.")
    parser.add_argument("--sample-tree-edges", type=int, default=500, help="Total number of BFS tree edges to sample across all depths for the tree plot")
    parser.add_argument("--top-n", type=int, default=50, help="Number of top degree pages to save")
    parser.add_argument("--run-pagerank", default="false", choices=["true", "false"], help="Run iterative PageRank; can be expensive on large graphs")
    parser.add_argument("--pagerank-iters", type=int, default=10, help="Number of PageRank iterations if enabled")
    parser.add_argument("--pagerank-damping", type=float, default=0.85, help="PageRank damping factor")
    return parser.parse_args()


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")


def write_df(df: DataFrame, path: str, partitions: int = 1):
    # coalesce is used only for small outputs. Do not use this for the giant edge list.
    df.coalesce(partitions).write.mode("overwrite").option("header", True).csv(path)


def upload_file_to_gcs(local_path: str, gcs_path: str):
    subprocess.run(["gsutil", "cp", local_path, gcs_path], check=True)


def save_text_to_gcs(text: str, local_path: str, gcs_path: str):
    with open(local_path, "w", encoding="utf-8") as f:
        f.write(text)
    upload_file_to_gcs(local_path, gcs_path)


def read_edges(spark: SparkSession, args) -> DataFrame:
    header = args.has_header.lower() == "true"
    raw = (
        spark.read.option("header", header)
        .option("inferSchema", False)
        .option("delimiter", args.delimiter)
        .option("quote", '"')
        .option("escape", '"')
        .csv(args.input)
    )

    if header:
        cols = raw.columns
        if args.source_col not in cols or args.target_col not in cols:
            raise ValueError(
                f"Could not find columns {args.source_col!r} and {args.target_col!r}. "
                f"Available columns: {cols}. Use --source-col and --target-col."
            )
        edges = raw.select(
            F.col(args.source_col).cast("string").alias("src"),
            F.col(args.target_col).cast("string").alias("dst"),
        )
    else:
        cols = raw.columns
        if len(cols) < 2:
            raise ValueError("Input must have at least two columns when --has-header false.")
        edges = raw.select(
            F.col(cols[0]).cast("string").alias("src"),
            F.col(cols[1]).cast("string").alias("dst"),
        )

    # Basic cleaning: remove null/blank edges and trim whitespace.
    edges = edges.select(F.trim("src").alias("src"), F.trim("dst").alias("dst"))
    edges = edges.filter(
        F.col("src").isNotNull()
        & F.col("dst").isNotNull()
        & (F.length("src") > 0)
        & (F.length("dst") > 0)
    )
    return edges


def create_basic_stats(edges: DataFrame, out: str) -> Tuple[DataFrame, DataFrame, DataFrame]:
    raw_edges_count = edges.count()
    distinct_edges = edges.dropDuplicates(["src", "dst"]).cache()
    distinct_edges_count = distinct_edges.count()

    vertices = (
        distinct_edges.select(F.col("src").alias("page"))
        .union(distinct_edges.select(F.col("dst").alias("page")))
        .distinct()
        .cache()
    )
    vertex_count = vertices.count()
    self_loops = distinct_edges.filter(F.col("src") == F.col("dst")).count()
    duplicate_edges = raw_edges_count - distinct_edges_count

    stats_rows = [
        ("raw_edges", raw_edges_count),
        ("distinct_edges", distinct_edges_count),
        ("duplicate_edges_removed", duplicate_edges),
        ("vertices_unique_pages", vertex_count),
        ("self_loops", self_loops),
    ]

    stats = edges.sparkSession.createDataFrame(stats_rows, ["metric", "value"])
    write_df(stats, f"{out}/tables/basic_network_stats")
    return distinct_edges, vertices, stats


def create_degree_tables(edges: DataFrame, vertices: DataFrame, out: str, top_n: int) -> DataFrame:
    out_deg = edges.groupBy("src").agg(F.count("dst").alias("out_degree")).withColumnRenamed("src", "page")
    in_deg = edges.groupBy("dst").agg(F.count("src").alias("in_degree")).withColumnRenamed("dst", "page")

    degrees = (
        vertices.join(out_deg, "page", "left")
        .join(in_deg, "page", "left")
        .fillna(0, subset=["out_degree", "in_degree"])
        .withColumn("total_degree", F.col("out_degree") + F.col("in_degree"))
        .cache()
    )

    write_df(degrees.orderBy(F.desc("total_degree")).limit(top_n), f"{out}/tables/top_total_degree")
    write_df(degrees.orderBy(F.desc("out_degree")).limit(top_n), f"{out}/tables/top_out_degree")
    write_df(degrees.orderBy(F.desc("in_degree")).limit(top_n), f"{out}/tables/top_in_degree")

    # Degree distribution table. Useful for showing heavy-tailed / hub structure.
    degree_dist = (
        degrees.groupBy("total_degree")
        .agg(F.count("page").alias("num_pages"))
        .orderBy("total_degree")
    )
    write_df(degree_dist, f"{out}/tables/degree_distribution", partitions=1)
    return degrees


def bfs_from_root(edges: DataFrame, root: str, max_depth: int, sample_tree_edges: int, out: str):
    spark = edges.sparkSession
    visited = spark.createDataFrame([(root, 0)], ["page", "depth"]).cache()
    frontier = spark.createDataFrame([(root,)], ["page"]).cache()

    layer_counts = [(0, 1)]
    candidate_tree_edges_all: List[DataFrame] = []

    for depth in range(1, max_depth + 1):
        next_edges = (
            frontier.join(edges, frontier.page == edges.src, "inner")
            .select(F.col("src"), F.col("dst"))
            .dropDuplicates(["src", "dst"])
        )

        next_pages = (
            next_edges.select(F.col("dst").alias("page"))
            .join(visited.select("page"), "page", "left_anti")
            .dropDuplicates(["page"])
            .cache()
        )

        count_new = next_pages.count()
        layer_counts.append((depth, count_new))

        # Candidate BFS tree edges: edges from the current frontier into newly reached pages.
        # We do NOT take a fixed number per depth here. Instead, after all depths are built,
        # we take one overall sample across all candidate tree edges. That preserves the
        # sampled depth distribution more naturally.
        candidate_tree_edges = (
            next_edges.join(next_pages, next_edges.dst == next_pages.page, "inner")
            .select("src", "dst")
            .withColumn("depth", F.lit(depth))
        )
        candidate_tree_edges_all.append(candidate_tree_edges)

        next_with_depth = next_pages.withColumn("depth", F.lit(depth))
        visited = visited.unionByName(next_with_depth).dropDuplicates(["page"]).cache()
        frontier = next_pages.cache()

        if count_new == 0:
            break

    layer_df = spark.createDataFrame(layer_counts, ["depth", "new_pages_reached"])
    write_df(layer_df, f"{out}/tables/bfs_layer_counts")
    write_df(visited, f"{out}/tables/bfs_visited_pages", partitions=10)

    if candidate_tree_edges_all:
        candidates = candidate_tree_edges_all[0]
        for df in candidate_tree_edges_all[1:]:
            candidates = candidates.unionByName(df)

        # One total sample across all depths, instead of N per depth.
        sampled = candidates.orderBy(F.rand(seed=135)).limit(sample_tree_edges).cache()
        write_df(sampled, f"{out}/tables/bfs_sampled_tree_edges")

        sampled_depth_counts = (
            sampled.groupBy("depth")
            .agg(F.count("*").alias("sampled_edges"))
            .orderBy("depth")
        )
        write_df(sampled_depth_counts, f"{out}/tables/bfs_sampled_tree_depth_distribution")
    else:
        sampled = spark.createDataFrame([], "src string, dst string, depth int")
        write_df(sampled, f"{out}/tables/bfs_sampled_tree_edges")

    return layer_df, sampled


def run_pagerank(edges: DataFrame, vertices: DataFrame, out: str, iters: int, damping: float, top_n: int):
    spark = edges.sparkSession
    n = vertices.count()
    if n == 0:
        return

    out_deg = edges.groupBy("src").agg(F.count("dst").alias("out_degree"))
    links = edges.join(out_deg, "src", "inner").cache()

    ranks = vertices.select(F.col("page"), F.lit(1.0 / n).alias("rank")).cache()
    base = (1.0 - damping) / n

    for i in range(iters):
        contribs = (
            links.join(ranks, links.src == ranks.page, "inner")
            .select(F.col("dst").alias("page"), (F.col("rank") / F.col("out_degree")).alias("contrib"))
            .groupBy("page")
            .agg(F.sum("contrib").alias("sum_contrib"))
        )
        ranks = (
            vertices.join(contribs, "page", "left")
            .fillna(0.0, subset=["sum_contrib"])
            .select("page", (F.lit(base) + F.lit(damping) * F.col("sum_contrib")).alias("rank"))
            .cache()
        )

    write_df(ranks.orderBy(F.desc("rank")).limit(top_n), f"{out}/tables/top_pagerank")


def make_plots(out: str, root: str, top_n_plot: int = 20):
    """Collects only small saved result tables and creates PNG plots on the driver."""
    import pandas as pd
    import matplotlib.pyplot as plt

    # Spark writes CSV folders; read small tables back through Spark then convert to pandas.
    spark = SparkSession.builder.getOrCreate()

    local_dir = "/tmp/wiki_sna_plots"
    os.makedirs(local_dir, exist_ok=True)

    def read_csv_folder(path: str):
        return spark.read.option("header", True).csv(path).toPandas()

    # 1. BFS expansion plot.
    try:
        bfs = read_csv_folder(f"{out}/tables/bfs_layer_counts")
        bfs["depth"] = bfs["depth"].astype(int)
        bfs["new_pages_reached"] = bfs["new_pages_reached"].astype(float)
        plt.figure(figsize=(8, 5))
        plt.plot(bfs["depth"], bfs["new_pages_reached"], marker="o")
        plt.yscale("log")
        plt.xlabel("BFS depth from root page")
        plt.ylabel("New pages reached, log scale")
        plt.title(f"Wikipedia network expansion from {root}")
        plt.tight_layout()
        p = os.path.join(local_dir, "bfs_expansion.png")
        plt.savefig(p, dpi=200)
        plt.close()
        upload_file_to_gcs(p, f"{out}/plots/bfs_expansion.png")
    except Exception as e:
        print(f"Could not create BFS expansion plot: {e}")

    # 2. Top in-degree bar plot.
    try:
        top_in = read_csv_folder(f"{out}/tables/top_in_degree").head(top_n_plot)
        top_in["in_degree"] = top_in["in_degree"].astype(float)
        plt.figure(figsize=(10, 6))
        plt.barh(top_in["page"][::-1], top_in["in_degree"][::-1])
        plt.xlabel("In-degree")
        plt.title("Top pages by number of incoming links")
        plt.tight_layout()
        p = os.path.join(local_dir, "top_in_degree.png")
        plt.savefig(p, dpi=200)
        plt.close()
        upload_file_to_gcs(p, f"{out}/plots/top_in_degree.png")
    except Exception as e:
        print(f"Could not create top in-degree plot: {e}")

    # 3. Top out-degree bar plot.
    try:
        top_out = read_csv_folder(f"{out}/tables/top_out_degree").head(top_n_plot)
        top_out["out_degree"] = top_out["out_degree"].astype(float)
        plt.figure(figsize=(10, 6))
        plt.barh(top_out["page"][::-1], top_out["out_degree"][::-1])
        plt.xlabel("Out-degree")
        plt.title("Top pages by number of outgoing links")
        plt.tight_layout()
        p = os.path.join(local_dir, "top_out_degree.png")
        plt.savefig(p, dpi=200)
        plt.close()
        upload_file_to_gcs(p, f"{out}/plots/top_out_degree.png")
    except Exception as e:
        print(f"Could not create top out-degree plot: {e}")

    # 4. Degree distribution log-log plot.
    try:
        dd = read_csv_folder(f"{out}/tables/degree_distribution")
        dd["total_degree"] = dd["total_degree"].astype(float)
        dd["num_pages"] = dd["num_pages"].astype(float)
        dd = dd[dd["total_degree"] > 0]
        plt.figure(figsize=(8, 5))
        plt.scatter(dd["total_degree"], dd["num_pages"], s=8)
        plt.xscale("log")
        plt.yscale("log")
        plt.xlabel("Total degree, log scale")
        plt.ylabel("Number of pages, log scale")
        plt.title("Degree distribution of Wikipedia hyperlink network")
        plt.tight_layout()
        p = os.path.join(local_dir, "degree_distribution_loglog.png")
        plt.savefig(p, dpi=200)
        plt.close()
        upload_file_to_gcs(p, f"{out}/plots/degree_distribution_loglog.png")
    except Exception as e:
        print(f"Could not create degree distribution plot: {e}")

    # 5. Sampled BFS tree diagram. This is intentionally sampled; the full graph is too large to draw.
    try:
        tree = read_csv_folder(f"{out}/tables/bfs_sampled_tree_edges")
        if len(tree) > 0:
            tree["depth"] = tree["depth"].astype(int)
            # Build a compact node list with approximate layered positions.
            nodes = set([root])
            for _, r in tree.iterrows():
                nodes.add(r["src"])
                nodes.add(r["dst"])

            depth_map = {root: 0}
            for _, r in tree.sort_values("depth").iterrows():
                depth_map.setdefault(r["src"], int(r["depth"]) - 1)
                depth_map.setdefault(r["dst"], int(r["depth"]))

            levels = {}
            for node, depth in depth_map.items():
                levels.setdefault(depth, []).append(node)

            pos = {}
            for depth, level_nodes in levels.items():
                level_nodes = level_nodes[:250]
                m = len(level_nodes)
                for i, node in enumerate(level_nodes):
                    y = 0 if m == 1 else i / (m - 1)
                    pos[node] = (depth, y)

            plt.figure(figsize=(14, 9))
            for _, r in tree.iterrows():
                s, d = r["src"], r["dst"]
                if s in pos and d in pos:
                    xs = [pos[s][0], pos[d][0]]
                    ys = [pos[s][1], pos[d][1]]
                    plt.plot(xs, ys, linewidth=0.5, alpha=0.35)
            if root in pos:
                plt.scatter([pos[root][0]], [pos[root][1]], s=80)
                plt.text(pos[root][0], pos[root][1], root[:40], fontsize=9, va="bottom")
            plt.xlabel("Depth from root page")
            plt.ylabel("Sampled pages within depth")
            plt.title("Sampled BFS tree from root page; full network is summarized in tables")
            plt.tight_layout()
            p = os.path.join(local_dir, "sampled_bfs_tree.png")
            plt.savefig(p, dpi=200)
            plt.close()
            upload_file_to_gcs(p, f"{out}/plots/sampled_bfs_tree.png")
    except Exception as e:
        print(f"Could not create sampled BFS tree plot: {e}")


def main():
    args = parse_args()
    spark = (
        SparkSession.builder.appName("WikipediaHyperlinkSocialNetworkAnalysis")
        .config("spark.sql.shuffle.partitions", "800")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    out = args.output.rstrip("/")

    edges_raw = read_edges(spark, args).cache()
    edges, vertices, stats = create_basic_stats(edges_raw, out)

    # Remove self-loops for centrality/BFS tables. Keep original self-loop count in stats.
    edges_no_self = edges.filter(F.col("src") != F.col("dst")).cache()

    degrees = create_degree_tables(edges_no_self, vertices, out, args.top_n)
    layer_df, sampled_tree = bfs_from_root(
        edges_no_self, args.root, args.max_depth, args.sample_tree_edges, out
    )

    if args.run_pagerank.lower() == "true":
        run_pagerank(edges_no_self, vertices, out, args.pagerank_iters, args.pagerank_damping, args.top_n)

    # Short README for outputs.
    notes = f"""
Wikipedia Hyperlink Social Network Analysis Outputs

Input: {args.input}
Root page for BFS: {args.root}

Main output folders:
- tables/basic_network_stats: edge count, distinct edge count, vertex count, self-loops
- tables/top_in_degree: pages with most incoming hyperlinks
- tables/top_out_degree: pages with most outgoing hyperlinks
- tables/top_total_degree: highest total-degree pages
- tables/degree_distribution: total-degree distribution for log-log plot
- tables/bfs_layer_counts: number of new pages reached at each depth from root
- tables/bfs_visited_pages: pages reached from root up to max depth
- tables/bfs_sampled_tree_edges: one total sample of BFS tree edges across all depths for readable tree diagram
- tables/bfs_sampled_tree_depth_distribution: how many sampled tree edges came from each depth
- plots/: PNG plots copied from the cluster driver

Note on visualization:
The full graph is too large to draw directly. A graph with hundreds of thousands of pages and 166M edges would be unreadable and likely crash a plotting library. The job therefore creates full-size summary statistics and a single overall sampled BFS tree visualization from the UCSB/root page. The sample is drawn across all BFS depths rather than forcing the same number of edges from each depth.
"""
    save_text_to_gcs(notes, "/tmp/wiki_sna_output_readme.txt", f"{out}/README.txt")

    make_plots(out, args.root)
    spark.stop()


if __name__ == "__main__":
    main()
