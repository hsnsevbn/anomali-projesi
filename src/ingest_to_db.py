"""
ingest_to_db.py
===============
Tek seferlik ETL (Extract - Transform - Load) betigi.
Ham veri setini (data/green_ai_datacenter.csv) SADECE BIR KEZ okur,
3NF iliskisel semayi (sql/schema.sql) PostgreSQL 16 veritabaninda olusturur,
boyut tablosunu (server_profiles) ve ana telemetri tablosunu
(raw_telemetry_logs) yuksek performansli COPY protokolu ile yukler.
"""

from __future__ import annotations

import io
import time
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from db_config import get_engine


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "green_ai_datacenter.csv"
SCHEMA_PATH = PROJECT_ROOT / "sql" / "schema.sql"

PROFILE_COLS = [
    "datacenter_region",
    "server_type",
    "cooling_type",
    "energy_source_primary",
]

TELEMETRY_COLS = [
    "profile_id",
    "time_of_day",
    "maintenance_status",
    "server_age_years",
    "rack_u_position",
    "workload_intensity",
    "cpu_utilization",
    "gpu_utilization",
    "memory_utilization",
    "storage_utilization",
    "disk_io_iops",
    "network_throughput_gbps",
    "network_latency_ms",
    "virtual_machines_count",
    "ambient_temperature_c",
    "humidity_percentage",
    "inlet_temperature_c",
    "exhaust_temperature_c",
    "fan_speed_rpm",
    "airflow_cfm",
    "cooling_efficiency",
    "power_supply_efficiency",
    "ups_battery_health",
    "power_consumption_kw",
    "pue",
    "wue",
    "carbon_intensity_gco2_kwh",
    "renewable_energy_ratio",
    "carbon_emission_kg",
    "compute_cost_usd",
    "energy_efficiency_class",
    "failure_risk_level",
    "is_anomaly",
]


def apply_schema(engine) -> None:
    """sql/schema.sql dosyasini PostgreSQL uzerinde calistirir."""
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    raw_conn = engine.raw_connection()
    try:
        with raw_conn.cursor() as cur:
            cur.execute(schema_sql)
        raw_conn.commit()
    finally:
        raw_conn.close()


def bulk_copy_dataframe(engine, df: pd.DataFrame, table_name: str, columns: list[str]) -> None:
    """PostgreSQL COPY FROM STDIN kullanarak DataFrame'i hizlica tabloya yazar."""
    buffer = io.StringIO()
    df[columns].to_csv(buffer, index=False, header=False, na_rep="\\N")
    buffer.seek(0)

    col_list = ", ".join(columns)
    copy_sql = f"COPY {table_name} ({col_list}) FROM STDIN WITH (FORMAT CSV, NULL '\\N')"

    raw_conn = engine.raw_connection()
    try:
        with raw_conn.cursor() as cur:
            cur.copy_expert(copy_sql, buffer)
        raw_conn.commit()
    finally:
        raw_conn.close()


def main() -> None:
    total_start = time.perf_counter()
    print("=" * 72)
    print("ADIM 1: ETL - HAM VERININ POSTGRESQL VERITABANINA AKTARIMI")
    print("=" * 72)

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Veri dosyasi bulunamadi: {DATA_PATH}")

    # 1. Ham CSV okuma
    # Not: datacenter_region sutunundaki 'NA' (North America) degerinin
    # pandas tarafindan eksik veri (NaN) olarak yorumlanmamasi icin
    # keep_default_na=False kullanilir.
    t0 = time.perf_counter()
    df = pd.read_csv(
        DATA_PATH,
        keep_default_na=False,
        na_values=["", "null", "NULL", "None"],
    )
    csv_read_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[1/5] CSV okundu: {DATA_PATH.name} | Satir: {len(df):,} | Sutun: {df.shape[1]} ({csv_read_ms:.1f} ms)")

    # Eksik veri kontrolu
    null_total = int(df.isna().sum().sum())
    print(f"      Bos (NULL) hucre sayisi: {null_total}")
    if null_total > 0:
        df = df.dropna().reset_index(drop=True)
        print(f"      NULL satirlar temizlendi. Kalan satir: {len(df):,}")

    # Ikili hedef etiketleme (failure_risk_level == 'High' -> 1, Low/Medium -> 0)
    df["is_anomaly"] = (df["failure_risk_level"] == "High").astype(int)
    anomaly_count = int(df["is_anomaly"].sum())
    normal_count = len(df) - anomaly_count
    print(
        f"      Hedef dagilimi -> Normal (0: Low/Medium): {normal_count:,} "
        f"({normal_count / len(df) * 100:.2f}%) | "
        f"Anomali (1: High): {anomaly_count:,} ({anomaly_count / len(df) * 100:.2f}%)"
    )

    # 2. Veritabani semasini uygula
    engine = get_engine()
    t0 = time.perf_counter()
    apply_schema(engine)
    schema_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[2/5] 3NF sema uygulandi: {SCHEMA_PATH.name} ({schema_ms:.1f} ms)")

    # 3. Boyut tablosu (server_profiles) olustur ve yukle
    t0 = time.perf_counter()
    profiles_df = (
        df[PROFILE_COLS]
        .drop_duplicates()
        .sort_values(PROFILE_COLS)
        .reset_index(drop=True)
    )
    bulk_copy_dataframe(engine, profiles_df, "server_profiles", PROFILE_COLS)

    # Veritabanindan atanan profile_id degerlerini cek
    with engine.connect() as conn:
        db_profiles = pd.read_sql(
            text(
                "SELECT profile_id, datacenter_region, server_type, "
                "cooling_type, energy_source_primary FROM server_profiles"
            ),
            conn,
        )
    profile_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[3/5] server_profiles yuklendi: {len(db_profiles):,} benzersiz profil ({profile_ms:.1f} ms)")

    # 4. Ana telemetri tablosunu profile_id ile birlestir ve bulk COPY ile yukle
    t0 = time.perf_counter()
    merged_df = df.merge(db_profiles, on=PROFILE_COLS, how="left")
    if merged_df["profile_id"].isna().any():
        raise RuntimeError("profile_id eslestirmesinde beklenmeyen NULL olustu!")

    merged_df["profile_id"] = merged_df["profile_id"].astype(int)
    bulk_copy_dataframe(engine, merged_df, "raw_telemetry_logs", TELEMETRY_COLS)

    # Planner istatistiklerini guncelle (EXPLAIN ANALYZE dogrulugu icin)
    with engine.begin() as conn:
        conn.execute(text("ANALYZE server_profiles;"))
        conn.execute(text("ANALYZE raw_telemetry_logs;"))

    load_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[4/5] raw_telemetry_logs yuklendi: {len(merged_df):,} satir ({load_ms:.1f} ms)")

    # 5. Veritabanindan dogrulama sayimlari
    with engine.connect() as conn:
        n_profiles = conn.execute(text("SELECT COUNT(*) FROM server_profiles")).scalar_one()
        n_logs = conn.execute(text("SELECT COUNT(*) FROM raw_telemetry_logs")).scalar_one()
        n_anom = conn.execute(
            text("SELECT COUNT(*) FROM raw_telemetry_logs WHERE is_anomaly = 1")
        ).scalar_one()

    total_ms = (time.perf_counter() - total_start) * 1000.0
    print("[5/5] PostgreSQL Dogrulama:")
    print(f"      server_profiles    : {n_profiles:,} satir")
    print(f"      raw_telemetry_logs : {n_logs:,} satir (Anomali: {n_anom:,})")
    print(f"      Toplam ETL suresi  : {total_ms:.1f} ms ({total_ms / 1000.0:.2f} sn)")
    print("=" * 72)


if __name__ == "__main__":
    main()
