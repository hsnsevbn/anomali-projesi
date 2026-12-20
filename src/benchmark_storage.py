"""
benchmark_storage.py
====================
Depolama Yapisi (3NF Iliskisel Tablo vs JSONB Dokuman) ve
B-Tree Indeks Performans Benchmark Betigi.

Olculen deneyler:
1. Iliskisel tablodan (JOIN) 100.000 satiri cekip DataFrame'e donusturme suresi
   vs ayni 100.000 satiri JSONB dokuman tablosundan cekip parse etme suresi.
2. Filtreli sorgu hizi (indeksli iliskisel sutun vs JSONB alan erisimi).
3. Disk alani karsilastirmasi (pg_total_relation_size).
4. EXPLAIN (ANALYZE, BUFFERS) ile B-Tree Indeksli Sorgu vs Sequential Scan.

Sonuclar outputs/benchmark_results.json ve outputs/storage_benchmark.png olarak kaydedilir.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sqlalchemy import text

from db_config import get_engine


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

RELATIONAL_FULL_SQL = """
SELECT
    l.log_id,
    p.datacenter_region,
    p.server_type,
    p.cooling_type,
    p.energy_source_primary,
    l.time_of_day,
    l.maintenance_status,
    l.server_age_years,
    l.rack_u_position,
    l.workload_intensity,
    l.cpu_utilization,
    l.gpu_utilization,
    l.memory_utilization,
    l.storage_utilization,
    l.disk_io_iops,
    l.network_throughput_gbps,
    l.network_latency_ms,
    l.virtual_machines_count,
    l.ambient_temperature_c,
    l.humidity_percentage,
    l.inlet_temperature_c,
    l.exhaust_temperature_c,
    l.fan_speed_rpm,
    l.airflow_cfm,
    l.cooling_efficiency,
    l.power_supply_efficiency,
    l.ups_battery_health,
    l.power_consumption_kw,
    l.pue,
    l.wue,
    l.carbon_intensity_gco2_kwh,
    l.renewable_energy_ratio,
    l.carbon_emission_kg,
    l.compute_cost_usd,
    l.is_anomaly
FROM raw_telemetry_logs AS l
INNER JOIN server_profiles AS p ON l.profile_id = p.profile_id;
"""

JSONB_CREATE_AND_POPULATE_SQL = """
DROP TABLE IF EXISTS benchmark_telemetry_jsonb;
CREATE TABLE benchmark_telemetry_jsonb (
    doc_id  BIGSERIAL PRIMARY KEY,
    payload JSONB NOT NULL
);

INSERT INTO benchmark_telemetry_jsonb (payload)
SELECT jsonb_build_object(
    'log_id', l.log_id,
    'datacenter_region', p.datacenter_region,
    'server_type', p.server_type,
    'cooling_type', p.cooling_type,
    'energy_source_primary', p.energy_source_primary,
    'time_of_day', l.time_of_day,
    'maintenance_status', l.maintenance_status,
    'server_age_years', l.server_age_years,
    'rack_u_position', l.rack_u_position,
    'workload_intensity', l.workload_intensity,
    'cpu_utilization', l.cpu_utilization,
    'gpu_utilization', l.gpu_utilization,
    'memory_utilization', l.memory_utilization,
    'storage_utilization', l.storage_utilization,
    'disk_io_iops', l.disk_io_iops,
    'network_throughput_gbps', l.network_throughput_gbps,
    'network_latency_ms', l.network_latency_ms,
    'virtual_machines_count', l.virtual_machines_count,
    'ambient_temperature_c', l.ambient_temperature_c,
    'humidity_percentage', l.humidity_percentage,
    'inlet_temperature_c', l.inlet_temperature_c,
    'exhaust_temperature_c', l.exhaust_temperature_c,
    'fan_speed_rpm', l.fan_speed_rpm,
    'airflow_cfm', l.airflow_cfm,
    'cooling_efficiency', l.cooling_efficiency,
    'power_supply_efficiency', l.power_supply_efficiency,
    'ups_battery_health', l.ups_battery_health,
    'power_consumption_kw', l.power_consumption_kw,
    'pue', l.pue,
    'wue', l.wue,
    'carbon_intensity_gco2_kwh', l.carbon_intensity_gco2_kwh,
    'renewable_energy_ratio', l.renewable_energy_ratio,
    'carbon_emission_kg', l.carbon_emission_kg,
    'compute_cost_usd', l.compute_cost_usd,
    'is_anomaly', l.is_anomaly
)
FROM raw_telemetry_logs AS l
INNER JOIN server_profiles AS p ON l.profile_id = p.profile_id;

ANALYZE benchmark_telemetry_jsonb;
"""


def run_explain_analyze(engine, sql: str, disable_indexes: bool = False) -> dict:
    """EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) calistirir ve plan ozetini dondurur."""
    with engine.begin() as conn:
        if disable_indexes:
            conn.execute(text("SET LOCAL enable_indexscan = off;"))
            conn.execute(text("SET LOCAL enable_bitmapscan = off;"))
            conn.execute(text("SET LOCAL enable_indexonlyscan = off;"))
        plan_json = conn.execute(
            text(f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) {sql}")
        ).scalar_one()

    root = plan_json[0]
    plan_node = root["Plan"]

    def collect_node_types(node: dict) -> list[str]:
        types = [node.get("Node Type", "")]
        if node.get("Index Name"):
            types[-1] += f" ({node['Index Name']})"
        for child in node.get("Plans", []):
            types.extend(collect_node_types(child))
        return types

    return {
        "execution_time_ms": round(float(root["Execution Time"]), 3),
        "planning_time_ms": round(float(root["Planning Time"]), 3),
        "actual_rows": int(plan_node.get("Actual Rows", 0)),
        "shared_hit_blocks": int(plan_node.get("Shared Hit Blocks", 0)),
        "shared_read_blocks": int(plan_node.get("Shared Read Blocks", 0)),
        "plan_nodes": collect_node_types(plan_node),
    }


def save_benchmark_chart(results: dict) -> None:
    """Iliskisel vs JSONB ve Indeksli vs Seq Scan surelerini gorsellestirir."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Sol grafik: 100k satir DataFrame okuma suresi (Relational vs JSONB)
    labels_a = ["Iliskisel Tablo\n(3NF JOIN -> DataFrame)", "JSONB Dokuman\n(JSONB -> Parse -> DataFrame)"]
    vals_a = [
        results["full_fetch_dataframe"]["relational_mean_ms"],
        results["full_fetch_dataframe"]["jsonb_mean_ms"],
    ]
    bars_a = axes[0].bar(labels_a, vals_a, color=["#1f77b4", "#d62728"], width=0.52)
    axes[0].set_title("100.000 Satir Okuma & DataFrame Donusumu", fontweight="bold", pad=12)
    axes[0].set_ylabel("Ortalama Sure (ms)")
    axes[0].bar_label(bars_a, fmt="%.1f ms", padding=4, fontweight="bold")
    axes[0].set_ylim(0, max(vals_a) * 1.2)
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    # Sag grafik: EXPLAIN ANALYZE - Top-50 Yuksek Skorlu Anomali JOIN
    labels_b = ["B-Tree Indeksli\n(Index Scan + JOIN)", "Indekssiz\n(Seq Scan + Sort)"]
    vals_b = [
        results["explain_analyze"]["top_anomalies_join"]["with_index"]["execution_time_ms"],
        results["explain_analyze"]["top_anomalies_join"]["without_index"]["execution_time_ms"],
    ]
    bars_b = axes[1].bar(labels_b, vals_b, color=["#2ca02c", "#ff7f0e"], width=0.52)
    axes[1].set_title("EXPLAIN ANALYZE: Top-50 Anomali JOIN Sorgusu", fontweight="bold", pad=12)
    axes[1].set_ylabel("Calisma Suresi (ms)")
    axes[1].bar_label(bars_b, fmt="%.3f ms", padding=4, fontweight="bold")
    axes[1].set_ylim(0, max(vals_b) * 1.25)
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "storage_benchmark.png", dpi=200)
    plt.close(fig)


def main() -> None:
    print("=" * 72)
    print("ADIM 3: DEPOLAMA YAPISI (ILISKISEL vs JSONB) & INDEKS BENCHMARK")
    print("=" * 72)

    engine = get_engine()

    # 1. Ayni 100.000 veriyi gecici JSONB tablosuna kopyala
    t0 = time.perf_counter()
    raw_conn = engine.raw_connection()
    try:
        with raw_conn.cursor() as cur:
            cur.execute(JSONB_CREATE_AND_POPULATE_SQL)
        raw_conn.commit()
    finally:
        raw_conn.close()
    jsonb_build_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[1/5] benchmark_telemetry_jsonb (100,000 JSONB dokuman) olusturuldu ({jsonb_build_ms:.1f} ms)")

    # 2. Disk alani karsilastirmasi (MB)
    with engine.connect() as conn:
        size_rel_bytes = conn.execute(
            text(
                "SELECT pg_total_relation_size('raw_telemetry_logs') "
                "+ pg_total_relation_size('server_profiles');"
            )
        ).scalar_one()
        size_rel_table_only = conn.execute(
            text(
                "SELECT pg_relation_size('raw_telemetry_logs') "
                "+ pg_relation_size('server_profiles');"
            )
        ).scalar_one()
        size_jsonb_bytes = conn.execute(
            text("SELECT pg_total_relation_size('benchmark_telemetry_jsonb');")
        ).scalar_one()
        size_jsonb_table_only = conn.execute(
            text("SELECT pg_relation_size('benchmark_telemetry_jsonb');")
        ).scalar_one()

    rel_total_mb = round(size_rel_bytes / (1024 * 1024), 2)
    rel_heap_mb = round(size_rel_table_only / (1024 * 1024), 2)
    jsonb_total_mb = round(size_jsonb_bytes / (1024 * 1024), 2)
    jsonb_heap_mb = round(size_jsonb_table_only / (1024 * 1024), 2)
    print(
        f"[2/5] Disk Boyutu -> Iliskisel (3NF + Indeks): {rel_total_mb} MB "
        f"(Veri: {rel_heap_mb} MB) | JSONB: {jsonb_total_mb} MB (Veri: {jsonb_heap_mb} MB)"
    )

    # 3. 100.000 satir tam cekim + DataFrame olusturma (3 tekrar)
    rel_runs_ms = []
    jsonb_runs_ms = []
    n_repeats = 3

    for i in range(n_repeats):
        t0 = time.perf_counter()
        with engine.connect() as conn:
            df_rel = pd.read_sql(text(RELATIONAL_FULL_SQL), conn)
        rel_runs_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        raw_conn = engine.raw_connection()
        try:
            with raw_conn.cursor() as cur:
                cur.execute("SELECT payload FROM benchmark_telemetry_jsonb;")
                rows = [r[0] for r in cur.fetchall()]
            df_jsonb = pd.DataFrame.from_records(rows)
        finally:
            raw_conn.close()
        jsonb_runs_ms.append((time.perf_counter() - t0) * 1000.0)

    rel_mean = round(statistics.mean(rel_runs_ms), 2)
    jsonb_mean = round(statistics.mean(jsonb_runs_ms), 2)
    speedup_df = round(jsonb_mean / rel_mean, 2)
    print(
        f"[3/5] 100k Satir -> DataFrame ({n_repeats} tekrar ortalama): "
        f"Iliskisel={rel_mean:.2f} ms | JSONB={jsonb_mean:.2f} ms | "
        f"Iliskisel {speedup_df:.2f}x daha hizli (satirlar: {len(df_rel):,} vs {len(df_jsonb):,})"
    )

    # 4. Filtreli SQL sorgusu (Anomali + GPU sunucu filtresi)
    rel_filter_sql = """
        SELECT l.log_id, p.datacenter_region, l.pue, l.inlet_temperature_c, l.ups_battery_health
        FROM raw_telemetry_logs AS l
        INNER JOIN server_profiles AS p ON l.profile_id = p.profile_id
        WHERE l.is_anomaly = 1 AND p.server_type = 'GPU' AND l.pue > 1.15;
    """
    jsonb_filter_sql = """
        SELECT
            (payload->>'log_id')::bigint AS log_id,
            payload->>'datacenter_region' AS datacenter_region,
            (payload->>'pue')::double precision AS pue,
            (payload->>'inlet_temperature_c')::double precision AS inlet_temperature_c,
            (payload->>'ups_battery_health')::double precision AS ups_battery_health
        FROM benchmark_telemetry_jsonb
        WHERE (payload->>'is_anomaly')::int = 1
          AND payload->>'server_type' = 'GPU'
          AND (payload->>'pue')::double precision > 1.15;
    """

    rel_filter_explain = run_explain_analyze(engine, rel_filter_sql, disable_indexes=False)
    jsonb_filter_explain = run_explain_analyze(engine, jsonb_filter_sql, disable_indexes=False)
    filter_speedup = round(
        jsonb_filter_explain["execution_time_ms"] / max(rel_filter_explain["execution_time_ms"], 0.001),
        2,
    )
    print(
        f"[4/5] Filtreli Sorgu (EXPLAIN ANALYZE): "
        f"Iliskisel={rel_filter_explain['execution_time_ms']:.3f} ms | "
        f"JSONB={jsonb_filter_explain['execution_time_ms']:.3f} ms ({filter_speedup:.2f}x hiz farki)"
    )

    # 5. B-Tree Indeks Performans Deneyi (EXPLAIN ANALYZE: Index ON vs Index OFF)
    top_anomalies_sql = """
        SELECT
            ap.prediction_id,
            ap.log_id,
            ap.anomaly_score,
            p.datacenter_region,
            p.server_type,
            l.pue,
            l.inlet_temperature_c
        FROM anomaly_predictions AS ap
        INNER JOIN raw_telemetry_logs AS l ON ap.log_id = l.log_id
        INNER JOIN server_profiles AS p ON l.profile_id = p.profile_id
        WHERE ap.predicted_label = 1
        ORDER BY ap.anomaly_score DESC
        LIMIT 50;
    """
    profile_anomaly_sql = """
        SELECT log_id, cpu_utilization, pue, inlet_temperature_c
        FROM raw_telemetry_logs
        WHERE profile_id = 1 AND is_anomaly = 1;
    """

    top_with_idx = run_explain_analyze(engine, top_anomalies_sql, disable_indexes=False)
    top_without_idx = run_explain_analyze(engine, top_anomalies_sql, disable_indexes=True)
    top_speedup = round(
        top_without_idx["execution_time_ms"] / max(top_with_idx["execution_time_ms"], 0.001),
        2,
    )

    prof_with_idx = run_explain_analyze(engine, profile_anomaly_sql, disable_indexes=False)
    prof_without_idx = run_explain_analyze(engine, profile_anomaly_sql, disable_indexes=True)
    prof_speedup = round(
        prof_without_idx["execution_time_ms"] / max(prof_with_idx["execution_time_ms"], 0.001),
        2,
    )

    print("[5/5] EXPLAIN ANALYZE Indeks Karsilastirmasi:")
    print(
        f"      Top-50 Anomali JOIN -> Indeksli: {top_with_idx['execution_time_ms']:.3f} ms | "
        f"Seq Scan: {top_without_idx['execution_time_ms']:.3f} ms ({top_speedup:.2f}x hizlanma)"
    )
    print(
        f"      Profil + Anomali    -> Indeksli: {prof_with_idx['execution_time_ms']:.3f} ms | "
        f"Seq Scan: {prof_without_idx['execution_time_ms']:.3f} ms ({prof_speedup:.2f}x hizlanma)"
    )

    # Gecici JSONB benchmark tablosunu temizle (ana 4 tabloluk 3NF sema temiz kalsin)
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS benchmark_telemetry_jsonb;"))

    benchmark_payload = {
        "row_count": int(len(df_rel)),
        "repeats": n_repeats,
        "storage_footprint_mb": {
            "relational_3nf_total_with_indexes_mb": rel_total_mb,
            "relational_3nf_heap_only_mb": rel_heap_mb,
            "jsonb_total_mb": jsonb_total_mb,
            "jsonb_heap_only_mb": jsonb_heap_mb,
            "jsonb_vs_relational_size_ratio": round(jsonb_total_mb / max(rel_total_mb, 0.01), 2),
        },
        "full_fetch_dataframe": {
            "relational_runs_ms": [round(x, 2) for x in rel_runs_ms],
            "relational_mean_ms": rel_mean,
            "jsonb_runs_ms": [round(x, 2) for x in jsonb_runs_ms],
            "jsonb_mean_ms": jsonb_mean,
            "relational_speedup_factor": speedup_df,
        },
        "filtered_query_comparison": {
            "relational_indexed": rel_filter_explain,
            "jsonb_document_scan": jsonb_filter_explain,
            "relational_speedup_factor": filter_speedup,
        },
        "explain_analyze": {
            "top_anomalies_join": {
                "with_index": top_with_idx,
                "without_index": top_without_idx,
                "index_speedup_factor": top_speedup,
            },
            "profile_anomaly_filter": {
                "with_index": prof_with_idx,
                "without_index": prof_without_idx,
                "index_speedup_factor": prof_speedup,
            },
        },
    }

    (OUTPUTS_DIR / "benchmark_results.json").write_text(
        json.dumps(benchmark_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    save_benchmark_chart(benchmark_payload)
    print("      Sonuclar outputs/benchmark_results.json ve outputs/storage_benchmark.png olarak kaydedildi.")
    print("=" * 72)


if __name__ == "__main__":
    main()
