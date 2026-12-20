"""
train_predict.py
================
Iki yonlu veritabani-ML entegrasyonu (PostgreSQL -> Python ML -> PostgreSQL).
ONEMLI KURAL: Bu betik diskteki HICBIR CSV veya JSON dosyasini OKUMAZ.
Veriyi dogrudan PostgreSQL'den SQL SELECT + JOIN ile ceker, veri sizintisi
(data leakage) olmadan on isleme uygular, uc modeli egitip kiyaslar,
metrikleri `model_runs` tablosuna ve en iyi modelin test tahminlerini
`anomaly_predictions` tablosuna geri yazar, grafikleri `outputs/` altina kaydeder.
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy import text

from db_config import get_engine


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

CATEGORICAL_FEATURES = [
    "datacenter_region",
    "server_type",
    "cooling_type",
    "energy_source_primary",
    "time_of_day",
    "maintenance_status",
]

NUMERIC_FEATURES = [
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
]

# Sizinti (leakage) veya kimlik/etiket niteliginde oldugu icin model disi birakilan sutunlar:
# - log_id, profile_id, ingested_at (kimlik / zaman damgasi)
# - failure_risk_level, is_anomaly (hedef degiskenin kendisi)
# - energy_efficiency_class (veri setindeki diger turetilmis siniflandirma etiketi)

FETCH_SQL = """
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
INNER JOIN server_profiles AS p ON l.profile_id = p.profile_id
ORDER BY l.log_id;
"""


def fetch_data_from_postgres(engine) -> tuple[pd.DataFrame, float]:
    """PostgreSQL'den JOIN sorgusuyla tum egitim/test verisini ceker."""
    t0 = time.perf_counter()
    with engine.connect() as conn:
        df = pd.read_sql(text(FETCH_SQL), conn)
    fetch_ms = (time.perf_counter() - t0) * 1000.0
    return df, fetch_ms


def build_preprocessor() -> ColumnTransformer:
    """
    Sayisal ve kategorik ozellikler icin leakage-free ColumnTransformer olusturur.
    fit_transform SADECE X_train uzerinde, transform ise X_test uzerinde cagirilir.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def evaluate_predictions(
    y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray
) -> dict:
    """Standart ikili siniflandirma ve anomali tespiti metriklerini hesaplar."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_score": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_score": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def bulk_insert_predictions(engine, pred_df: pd.DataFrame) -> float:
    """Test seti tahminlerini PostgreSQL COPY ile anomaly_predictions tablosuna yazar."""
    t0 = time.perf_counter()
    cols = ["log_id", "run_id", "actual_label", "predicted_label", "anomaly_score"]
    buffer = io.StringIO()
    pred_df[cols].to_csv(buffer, index=False, header=False)
    buffer.seek(0)

    copy_sql = (
        "COPY anomaly_predictions "
        "(log_id, run_id, actual_label, predicted_label, anomaly_score) "
        "FROM STDIN WITH (FORMAT CSV)"
    )
    raw_conn = engine.raw_connection()
    try:
        with raw_conn.cursor() as cur:
            cur.copy_expert(copy_sql, buffer)
        raw_conn.commit()
    finally:
        raw_conn.close()

    with engine.begin() as conn:
        conn.execute(text("ANALYZE model_runs;"))
        conn.execute(text("ANALYZE anomaly_predictions;"))

    return (time.perf_counter() - t0) * 1000.0


def save_plots(
    results: list[dict],
    best_model_name: str,
    y_test: np.ndarray,
    best_preds: np.ndarray,
    best_scores: np.ndarray,
    feature_names: list[str],
    rf_importances: np.ndarray,
) -> None:
    """outputs/ klasorune 4 adet yuksek cozunurluklu analiz grafigi kaydeder."""
    sns.set_theme(style="whitegrid", font_scale=1.05)

    # 1. Confusion Matrix (En iyi model)
    cm = confusion_matrix(y_test, best_preds)
    cm_pct = cm / cm.sum() * 100.0
    annot = np.array(
        [
            [f"{cm[i, j]:,}\n({cm_pct[i, j]:.2f}%)" for j in range(2)]
            for i in range(2)
        ]
    )
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=True,
        xticklabels=["Normal (0)", "Anomali (1)"],
        yticklabels=["Normal (0)", "Anomali (1)"],
        ax=ax,
        annot_kws={"size": 12, "weight": "bold"},
    )
    ax.set_title(f"Karisiklik Matrisi - {best_model_name} (Test Seti: {len(y_test):,})", pad=14, fontweight="bold")
    ax.set_xlabel("Tahmin Edilen Sinif")
    ax.set_ylabel("Gercek Sinif")
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "confusion_matrix.png", dpi=200)
    plt.close(fig)

    # 2. Model Comparison (Accuracy, Precision, Recall, F1, ROC-AUC)
    metric_keys = ["accuracy", "precision_score", "recall_score", "f1_score", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    plot_rows = []
    for r in results:
        for mk, ml in zip(metric_keys, metric_labels):
            plot_rows.append({"Model": r["model_name"], "Metrik": ml, "Skor": r[mk]})
    comp_df = pd.DataFrame(plot_rows)

    fig, ax = plt.subplots(figsize=(10, 5.8))
    palette = ["#1f77b4", "#2ca02c", "#ff7f0e"]
    sns.barplot(data=comp_df, x="Metrik", y="Skor", hue="Model", palette=palette, ax=ax)
    ax.set_ylim(0.0, 1.08)
    ax.set_title("Algoritma Performans Karsilastirmasi (PostgreSQL Test Seti)", pad=14, fontweight="bold")
    ax.set_ylabel("Skor (0.0 - 1.0)")
    ax.set_xlabel("")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8.5, padding=3)
    ax.legend(title="Algoritma", loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "model_comparison.png", dpi=200)
    plt.close(fig)

    # 3. Feature Importance (Random Forest Top 15)
    imp_df = (
        pd.DataFrame({"feature": feature_names, "importance": rf_importances})
        .sort_values("importance", ascending=False)
        .head(15)
    )
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    sns.barplot(
        data=imp_df,
        x="importance",
        y="feature",
        hue="feature",
        palette="viridis",
        legend=False,
        ax=ax,
    )
    ax.set_title("En Onemli 15 Telemetri Ozelligi (Random Forest)", pad=14, fontweight="bold")
    ax.set_xlabel("Ozellik Onem Skoru (Gini Importance)")
    ax.set_ylabel("Ozellik Adi")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.4f", fontsize=8.5, padding=4)
    ax.set_xlim(0, imp_df["importance"].max() * 1.15)
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "feature_importance.png", dpi=200)
    plt.close(fig)

    # 4. Anomaly Score Distribution
    fig, ax = plt.subplots(figsize=(9, 5.5))
    normal_scores = best_scores[y_test == 0]
    anom_scores = best_scores[y_test == 1]
    ax.hist(normal_scores, bins=40, alpha=0.65, label="Gercek Normal (0)", color="#2b8cbe", density=True)
    ax.hist(anom_scores, bins=40, alpha=0.65, label="Gercek Anomali (1)", color="#e34a33", density=True)
    ax.axvline(0.5, color="#222222", linestyle="--", linewidth=1.8, label="Karar Esigi (0.50)")
    ax.set_title(f"Anomali Skoru Dagilimi - {best_model_name}", pad=14, fontweight="bold")
    ax.set_xlabel("Tahmin Edilen Anomali Olasiligi (anomaly_score)")
    ax.set_ylabel("Yogunluk (Density)")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "anomaly_score_distribution.png", dpi=200)
    plt.close(fig)


def main() -> None:
    print("=" * 72)
    print("ADIM 2: POSTGRESQL -> ML EGITIMI -> POSTGRESQL TAHMIN YAZIMI")
    print("=" * 72)

    engine = get_engine()

    # 1. Veriyi dogrudan PostgreSQL'den cek (CSV'ye kesinlikle dokunulmaz)
    df, sql_fetch_ms = fetch_data_from_postgres(engine)
    print(f"[1/6] PostgreSQL'den veri cekildi: {len(df):,} satir, {df.shape[1]} sutun ({sql_fetch_ms:.1f} ms)")

    null_count = int(df.isna().sum().sum())
    print(f"      NULL hucre sayisi: {null_count}")

    # 2. Ozellik matrisi, hedef vektor ve log_id ayirma (Data Leakage onlemi)
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols]
    y = df["is_anomaly"].to_numpy(dtype=int)
    log_ids = df["log_id"].to_numpy(dtype=np.int64)

    X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
        X,
        y,
        log_ids,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )
    print(
        f"[2/6] Stratified Train/Test Split tamamlandi -> "
        f"Egitim: {len(X_train):,} | Test: {len(X_test):,} | "
        f"Test anomali orani: {y_test.mean() * 100:.2f}%"
    )

    # 3. Leakage-free on isleme: fit_transform SADECE X_train uzerinde!
    preprocessor = build_preprocessor()
    t_prep = time.perf_counter()
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    prep_ms = (time.perf_counter() - t_prep) * 1000.0
    feature_names = [
        name.replace("num__", "").replace("cat__", "")
        for name in preprocessor.get_feature_names_out()
    ]
    print(
        f"[3/6] On isleme (StandardScaler + OneHotEncoder) tamamlandi -> "
        f"Ozellik boyutu: {X_train_proc.shape[1]} ({prep_ms:.1f} ms)"
    )

    # 4. Uc algoritmanin egitimi ve degerlendirilmesi
    print("[4/6] Modeller egitiliyor ve test ediliyor...")
    results: list[dict] = []
    model_artifacts: dict[str, dict] = {}

    # Model A: Random Forest Classifier (Denetimli - Agac Toplulugu)
    t0 = time.perf_counter()
    rf_model = RandomForestClassifier(
        n_estimators=150,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(X_train_proc, y_train)
    rf_train_ms = (time.perf_counter() - t0) * 1000.0
    rf_scores = rf_model.predict_proba(X_test_proc)[:, 1]
    rf_preds = (rf_scores >= 0.5).astype(int)
    rf_metrics = evaluate_predictions(y_test, rf_preds, rf_scores)
    rf_metrics.update(
        {
            "model_name": "RandomForestClassifier",
            "model_type": "Supervised",
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "sql_fetch_ms": round(sql_fetch_ms, 2),
            "train_time_ms": round(rf_train_ms, 2),
        }
    )
    results.append(rf_metrics)
    model_artifacts["RandomForestClassifier"] = {
        "preds": rf_preds,
        "scores": rf_scores,
        "importances": rf_model.feature_importances_,
    }

    # Model B: Logistic Regression (Denetimli - Dogrusal Referans Modeli)
    t0 = time.perf_counter()
    lr_model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )
    lr_model.fit(X_train_proc, y_train)
    lr_train_ms = (time.perf_counter() - t0) * 1000.0
    lr_scores = lr_model.predict_proba(X_test_proc)[:, 1]
    lr_preds = (lr_scores >= 0.5).astype(int)
    lr_metrics = evaluate_predictions(y_test, lr_preds, lr_scores)
    lr_metrics.update(
        {
            "model_name": "LogisticRegression",
            "model_type": "Supervised",
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "sql_fetch_ms": round(sql_fetch_ms, 2),
            "train_time_ms": round(lr_train_ms, 2),
        }
    )
    results.append(lr_metrics)
    model_artifacts["LogisticRegression"] = {
        "preds": lr_preds,
        "scores": lr_scores,
    }

    # Model C: Isolation Forest (Denetimsiz - Anomali Tespiti)
    contamination = float(np.clip(y_train.mean(), 0.01, 0.49))
    t0 = time.perf_counter()
    iso_model = IsolationForest(
        n_estimators=150,
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    iso_model.fit(X_train_proc)
    iso_train_ms = (time.perf_counter() - t0) * 1000.0
    iso_raw_pred = iso_model.predict(X_test_proc)
    iso_preds = (iso_raw_pred == -1).astype(int)
    # decision_function: dusuk deger = daha anormal -> isareti cevirip [0, 1] araligina olcekle
    iso_raw_score = -iso_model.decision_function(X_test_proc)
    iso_scores = (iso_raw_score - iso_raw_score.min()) / (
        iso_raw_score.max() - iso_raw_score.min() + 1e-12
    )
    iso_metrics = evaluate_predictions(y_test, iso_preds, iso_scores)
    iso_metrics.update(
        {
            "model_name": "IsolationForest",
            "model_type": "Unsupervised",
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "sql_fetch_ms": round(sql_fetch_ms, 2),
            "train_time_ms": round(iso_train_ms, 2),
        }
    )
    results.append(iso_metrics)
    model_artifacts["IsolationForest"] = {
        "preds": iso_preds,
        "scores": iso_scores,
    }

    # En iyi modeli F1-Score'a gore sec
    best_result = max(results, key=lambda r: r["f1_score"])
    for r in results:
        r["is_best_model"] = r["model_name"] == best_result["model_name"]

    # Sonuclari terminale tablo olarak yazdir
    print("\n--- MODEL PERFORMANS KARSILASTIRMASI ---")
    for r in results:
        tag = " [EN IYI]" if r["is_best_model"] else ""
        print(
            f"  {r['model_name']:24s} ({r['model_type']:12s}) | "
            f"Acc={r['accuracy']:.4f} | Prec={r['precision_score']:.4f} | "
            f"Rec={r['recall_score']:.4f} | F1={r['f1_score']:.4f} | "
            f"AUC={r['roc_auc']:.4f} | Train={r['train_time_ms']:.1f} ms{tag}"
        )

    # 5. Sonuclari PostgreSQL'e geri yaz (model_runs + anomaly_predictions)
    print("\n[5/6] Model metrikleri ve en iyi model tahminleri PostgreSQL'e yaziliyor...")
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE anomaly_predictions, model_runs RESTART IDENTITY CASCADE;"))
        insert_run_sql = text(
            """
            INSERT INTO model_runs (
                model_name, model_type, train_size, test_size,
                accuracy, precision_score, recall_score, f1_score, roc_auc,
                true_negatives, false_positives, false_negatives, true_positives,
                sql_fetch_ms, train_time_ms, is_best_model
            ) VALUES (
                :model_name, :model_type, :train_size, :test_size,
                :accuracy, :precision_score, :recall_score, :f1_score, :roc_auc,
                :true_negatives, :false_positives, :false_negatives, :true_positives,
                :sql_fetch_ms, :train_time_ms, :is_best_model
            ) RETURNING run_id;
            """
        )
        for r in results:
            run_id = conn.execute(insert_run_sql, r).scalar_one()
            r["run_id"] = int(run_id)

    best_run_id = best_result["run_id"]
    best_name = best_result["model_name"]
    best_preds = model_artifacts[best_name]["preds"]
    best_scores = model_artifacts[best_name]["scores"]

    pred_df = pd.DataFrame(
        {
            "log_id": ids_test,
            "run_id": best_run_id,
            "actual_label": y_test,
            "predicted_label": best_preds,
            "anomaly_score": np.round(best_scores, 6),
        }
    )
    pred_write_ms = bulk_insert_predictions(engine, pred_df)
    print(
        f"      model_runs yazildi          : {len(results)} model kaydi"
    )
    print(
        f"      anomaly_predictions yazildi : {len(pred_df):,} tahmin satiri "
        f"(run_id={best_run_id}, {best_name}) ({pred_write_ms:.1f} ms)"
    )

    # 6. Grafikleri ve ozet JSON dosyasini uret
    save_plots(
        results=results,
        best_model_name=best_name,
        y_test=y_test,
        best_preds=best_preds,
        best_scores=best_scores,
        feature_names=feature_names,
        rf_importances=model_artifacts["RandomForestClassifier"]["importances"],
    )

    top_features = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "importance": model_artifacts["RandomForestClassifier"]["importances"],
            }
        )
        .sort_values("importance", ascending=False)
        .head(15)
        .to_dict(orient="records")
    )

    summary_payload = {
        "total_rows_fetched": int(len(df)),
        "sql_fetch_ms": round(sql_fetch_ms, 2),
        "preprocessing_ms": round(prep_ms, 2),
        "predictions_write_ms": round(pred_write_ms, 2),
        "feature_count_encoded": int(X_train_proc.shape[1]),
        "best_model": best_name,
        "best_run_id": best_run_id,
        "models": results,
        "top_15_features": top_features,
    }
    (OUTPUTS_DIR / "ml_results.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("[6/6] 4 grafik ve ml_results.json outputs/ klasorune kaydedildi.")
    print("=" * 72)


if __name__ == "__main__":
    main()
