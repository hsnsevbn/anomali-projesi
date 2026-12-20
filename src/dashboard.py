"""
dashboard.py
============
Yalnizca PostgreSQL 16 veritabanina baglanan (CSV'ye hic dokunmayan)
canli Sunucu/Veri Merkezi Anomali Tespiti izleme arayuzu (Streamlit).

Calistirma:
    streamlit run src/dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st
from sqlalchemy import text

from db_config import get_engine


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DOCS_DIR = PROJECT_ROOT / "docs"

st.set_page_config(
    page_title="Veri Merkezi Anomali Tespiti | PostgreSQL + ML",
    layout="wide",
)


@st.cache_resource
def get_db_engine():
    return get_engine()


@st.cache_data(ttl=30)
def load_summary_metrics() -> dict:
    engine = get_db_engine()
    with engine.connect() as conn:
        total_logs = conn.execute(text("SELECT COUNT(*) FROM raw_telemetry_logs")).scalar_one()
        total_profiles = conn.execute(text("SELECT COUNT(*) FROM server_profiles")).scalar_one()
        total_preds = conn.execute(text("SELECT COUNT(*) FROM anomaly_predictions")).scalar_one()
        detected_anomalies = conn.execute(
            text("SELECT COUNT(*) FROM anomaly_predictions WHERE predicted_label = 1")
        ).scalar_one()
        best_run = conn.execute(
            text(
                """
                SELECT model_name, accuracy, precision_score, recall_score,
                       f1_score, roc_auc, sql_fetch_ms, train_time_ms
                FROM model_runs
                WHERE is_best_model = TRUE
                ORDER BY run_id DESC
                LIMIT 1
                """
            )
        ).mappings().first()

    return {
        "total_logs": int(total_logs),
        "total_profiles": int(total_profiles),
        "total_preds": int(total_preds),
        "detected_anomalies": int(detected_anomalies),
        "best_run": dict(best_run) if best_run else {},
    }


@st.cache_data(ttl=30)
def load_model_runs() -> pd.DataFrame:
    engine = get_db_engine()
    query = text(
        """
        SELECT
            run_id,
            model_name,
            model_type,
            train_size,
            test_size,
            ROUND(accuracy::numeric, 4)        AS accuracy,
            ROUND(precision_score::numeric, 4) AS precision,
            ROUND(recall_score::numeric, 4)    AS recall,
            ROUND(f1_score::numeric, 4)        AS f1_score,
            ROUND(roc_auc::numeric, 4)         AS roc_auc,
            true_positives  AS tp,
            false_positives AS fp,
            false_negatives AS fn,
            true_negatives  AS tn,
            ROUND(sql_fetch_ms::numeric, 1)    AS sql_fetch_ms,
            ROUND(train_time_ms::numeric, 1)   AS train_time_ms,
            is_best_model
        FROM model_runs
        ORDER BY f1_score DESC;
        """
    )
    with engine.connect() as conn:
        return pd.read_sql(query, conn)


@st.cache_data(ttl=30)
def load_filter_options() -> tuple[list[str], list[str]]:
    engine = get_db_engine()
    with engine.connect() as conn:
        regions = [
            r[0]
            for r in conn.execute(
                text("SELECT DISTINCT datacenter_region FROM server_profiles ORDER BY 1")
            ).fetchall()
        ]
        server_types = [
            r[0]
            for r in conn.execute(
                text("SELECT DISTINCT server_type FROM server_profiles ORDER BY 1")
            ).fetchall()
        ]
    return regions, server_types


def query_filtered_anomalies(
    min_score: float,
    selected_regions: list[str],
    selected_types: list[str],
    only_predicted_anomalies: bool,
    only_mismatches: bool,
    limit_rows: int,
) -> pd.DataFrame:
    engine = get_db_engine()
    conditions = ["ap.anomaly_score >= :min_score"]
    params: dict = {"min_score": float(min_score), "limit_rows": int(limit_rows)}

    if selected_regions:
        conditions.append("p.datacenter_region = ANY(:regions)")
        params["regions"] = selected_regions
    if selected_types:
        conditions.append("p.server_type = ANY(:server_types)")
        params["server_types"] = selected_types
    if only_predicted_anomalies:
        conditions.append("ap.predicted_label = 1")
    if only_mismatches:
        conditions.append("ap.predicted_label <> ap.actual_label")

    where_clause = " AND ".join(conditions)
    sql = text(
        f"""
        SELECT
            ap.prediction_id,
            ap.log_id,
            ROUND(ap.anomaly_score::numeric, 4) AS anomaly_score,
            ap.actual_label,
            ap.predicted_label,
            p.datacenter_region,
            p.server_type,
            p.cooling_type,
            l.server_age_years,
            ROUND(l.pue::numeric, 3)                     AS pue,
            ROUND(l.inlet_temperature_c::numeric, 2)     AS inlet_temp_c,
            ROUND(l.exhaust_temperature_c::numeric, 2)   AS exhaust_temp_c,
            ROUND(l.ups_battery_health::numeric, 2)      AS ups_health_pct,
            ROUND(l.power_supply_efficiency::numeric, 3) AS psu_efficiency,
            ROUND(l.cpu_utilization::numeric, 2)         AS cpu_pct
        FROM anomaly_predictions AS ap
        INNER JOIN raw_telemetry_logs AS l ON ap.log_id = l.log_id
        INNER JOIN server_profiles    AS p ON l.profile_id = p.profile_id
        WHERE {where_clause}
        ORDER BY ap.anomaly_score DESC
        LIMIT :limit_rows;
        """
    )
    with engine.connect() as conn:
        return pd.read_sql(sql, conn, params=params)


def main() -> None:
    st.title("Veri Merkezi Anomali Tespiti - PostgreSQL 16 + ML")
    st.caption(
        "İki yönlü entegrasyon (PostgreSQL -> Python ML -> PostgreSQL) canlı izleme paneli. "
        "Tüm tablolar doğrudan `anomaly_db` veritabanından SQL JOIN sorgularıyla çekilir."
    )

    try:
        summary = load_summary_metrics()
        runs_df = load_model_runs()
        regions, server_types = load_filter_options()
    except Exception as exc:
        st.error(
            f"PostgreSQL bağlantısı kurulamadı. Docker konteynerinin çalıştığını kontrol edin: {exc}"
        )
        return

    best = summary["best_run"]

    # 1. Veritabani Ozet Kartlari
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric(
        "Toplam Telemetri Kaydı",
        f"{summary['total_logs']:,}",
        f"{summary['total_profiles']} 3NF Profil",
        delta_color="off",
        delta_arrow="off",
    )
    col2.metric("Test Tahmin Kaydı", f"{summary['total_preds']:,}")
    col3.metric(
        "Tespit Edilen Anomali",
        f"{summary['detected_anomalies']:,}",
        f"%{summary['detected_anomalies'] / max(summary['total_preds'], 1) * 100:.2f}",
        delta_color="off",
        delta_arrow="off",
    )
    col4.metric(
        "En İyi Model F1 Skoru",
        f"{best.get('f1_score', 0.0):.4f}",
        best.get("model_name", "-"),
        delta_color="off",
        delta_arrow="off",
    )
    col5.metric(
        "En İyi ROC-AUC",
        f"{best.get('roc_auc', 0.0):.4f}",
        f"SQL Çekim: {best.get('sql_fetch_ms', 0.0):.0f} ms",
        delta_color="off",
        delta_arrow="off",
    )

    st.divider()

    # 2. Sekmeler
    tab_models, tab_explorer, tab_charts, tab_bench = st.tabs(
        [
            "Model Kıyaslaması (model_runs)",
            "Canlı Anomali Sorgulama (SQL JOIN)",
            "ML Analiz Grafikleri",
            "Depolama Benchmark & Mimari",
        ]
    )

    with tab_models:
        st.subheader("`model_runs` Tablosu - Algoritma Performans Kıyaslaması")
        st.dataframe(runs_df, use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        comp_img = OUTPUTS_DIR / "model_comparison.png"
        cm_img = OUTPUTS_DIR / "confusion_matrix.png"
        if comp_img.exists():
            c1.image(str(comp_img), caption="Algoritma Metrik Karşılaştırması", use_container_width=True)
        if cm_img.exists():
            c2.image(str(cm_img), caption="En İyi Model Karışıklık Matrisi", use_container_width=True)

    with tab_explorer:
        st.subheader("3 Tablolu SQL JOIN - İnteraktif Anomali Filtreleme")
        st.caption(
            "Bu tablo `anomaly_predictions`, `raw_telemetry_logs` ve `server_profiles` tablolarını "
            "B-Tree indeksli `JOIN` ile anlık olarak PostgreSQL'den sorgular."
        )

        f1, f2, f3, f4 = st.columns([2, 2, 2, 1.5])
        min_score = f1.slider("Minimum Anomali Skoru (anomaly_score)", 0.0, 1.0, 0.85, 0.05)
        sel_regions = f2.multiselect("Veri Merkezi Bölgesi", regions, default=regions)
        sel_types = f3.multiselect("Sunucu Tipi", server_types, default=server_types)
        limit_rows = f4.selectbox("Maksimum Satır", [50, 100, 250, 500], index=1)

        c_chk1, c_chk2 = st.columns(2)
        only_anom = c_chk1.checkbox("Sadece Anomali Tahminleri (predicted_label = 1)", value=True)
        only_err = c_chk2.checkbox("Sadece Hatalı Tahminler (FP / FN)", value=False)

        filtered_df = query_filtered_anomalies(
            min_score=min_score,
            selected_regions=sel_regions,
            selected_types=sel_types,
            only_predicted_anomalies=only_anom,
            only_mismatches=only_err,
            limit_rows=limit_rows,
        )
        st.write(f"Sorgu sonucu gösterilen kayıt: **{len(filtered_df):,}**")
        st.dataframe(filtered_df, use_container_width=True, hide_index=True)

    with tab_charts:
        st.subheader("Özellik Önem Dereceleri ve Anomali Skoru Dağılımı")
        c1, c2 = st.columns(2)
        fi_img = OUTPUTS_DIR / "feature_importance.png"
        dist_img = OUTPUTS_DIR / "anomaly_score_distribution.png"
        if fi_img.exists():
            c1.image(str(fi_img), caption="Random Forest En Önemli 15 Özellik", use_container_width=True)
        if dist_img.exists():
            c2.image(str(dist_img), caption="Anomali Skoru Olasılık Dağılımı", use_container_width=True)

    with tab_bench:
        st.subheader("3NF İlişkisel Tablo vs JSONB ve B-Tree İndeks Benchmark'ı")
        bench_path = OUTPUTS_DIR / "benchmark_results.json"
        if bench_path.exists():
            bench = json.loads(bench_path.read_text(encoding="utf-8"))
            b1, b2, b3, b4 = st.columns(4)
            b1.metric(
                "3NF Disk Boyutu",
                f"{bench['storage_footprint_mb']['relational_3nf_total_with_indexes_mb']} MB",
                f"JSONB: {bench['storage_footprint_mb']['jsonb_total_mb']} MB",
                delta_color="off",
                delta_arrow="off",
            )
            b2.metric(
                "100k DataFrame Çekimi (3NF)",
                f"{bench['full_fetch_dataframe']['relational_mean_ms']} ms",
                f"JSONB'den {bench['full_fetch_dataframe']['relational_speedup_factor']}x hızlı",
                delta_color="off",
                delta_arrow="off",
            )
            b3.metric(
                "Top-50 Anomali JOIN (İndeksli)",
                f"{bench['explain_analyze']['top_anomalies_join']['with_index']['execution_time_ms']} ms",
                f"Seq Scan'den {bench['explain_analyze']['top_anomalies_join']['index_speedup_factor']}x hızlı",
                delta_color="off",
                delta_arrow="off",
            )
            b4.metric(
                "Filtreli Sorgu (İndeksli)",
                f"{bench['filtered_query_comparison']['relational_indexed']['execution_time_ms']} ms",
                f"JSONB'den {bench['filtered_query_comparison']['relational_speedup_factor']}x hızlı",
                delta_color="off",
                delta_arrow="off",
            )

        bench_img = OUTPUTS_DIR / "storage_benchmark.png"
        if bench_img.exists():
            st.image(str(bench_img), caption="Depolama Yapısı ve İndeks Performans Kıyaslaması", use_container_width=True)

        arch_img = DOCS_DIR / "architecture_diagram.png"
        if arch_img.exists():
            st.subheader("Sistem Mimarisi Diyagramı")
            st.image(str(arch_img), caption="Uçtan Uca Sistem Mimarisi", use_container_width=True)


if __name__ == "__main__":
    main()
