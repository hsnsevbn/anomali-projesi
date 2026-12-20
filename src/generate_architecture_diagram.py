"""
generate_architecture_diagram.py
================================
Sistem mimarisi diyagramini hem Mermaid kaynak kodu (docs/architecture.mmd)
hem de yuksek cozunurluklu profesyonel PNG (docs/architecture_diagram.png)
olarak uretir.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)


MERMAID_SOURCE = """flowchart LR
    subgraph SRC["1. Veri Kaynagi (Yerel Dosya)"]
        CSV["green_ai_datacenter.csv\\n100.000 Satir | 35 Sutun"]
    end

    subgraph ETL["2. Tek Seferlik ETL"]
        INGEST["src/ingest_to_db.py\\nPandas + psycopg2 COPY"]
    end

    subgraph DOCKER["3. Docker Ortami (docker-compose.yml)"]
        subgraph PG["anomali_postgres (PostgreSQL 16 | TCP/5432)"]
            T1[("server_profiles\\n120 Profil (3NF)")]
            T2[("raw_telemetry_logs\\n100.000 Satir + B-Tree")]
            T3[("model_runs\\n3 Model Metrikleri")]
            T4[("anomaly_predictions\\n20.000 Test Tahmini")]
            T1 --- T2
            T2 --- T4
            T3 --- T4
        end
        PGADMIN["anomali_pgadmin (pgAdmin 4)\\nHTTP/5050"]
        PGADMIN <-->|"Docker Bridge / TCP:5432"| PG
    end

    subgraph ML["4. Iki Yonlu Python ML & Benchmark Katmani"]
        TRAIN["src/train_predict.py\\nStandardScaler + OneHotEncoder\\nRF | LogReg | IsolationForest"]
        BENCH["src/benchmark_storage.py\\n3NF vs JSONB & EXPLAIN ANALYZE"]
    end

    subgraph UI["5. Sunum & Izleme Katmani"]
        DASH["src/dashboard.py (Streamlit)\\nHTTP/8501"]
        OUT["outputs/*.png & *.json\\nGrafikler ve Benchmark"]
    end

    CSV -->|"Tek Seferlik Okuma"| INGEST
    INGEST -->|"COPY FROM STDIN (TCP/5432)"| PG
    PG -->|"SQL SELECT + JOIN (TCP/5432)"| TRAIN
    TRAIN -->|"INSERT model_runs & COPY predictions (TCP/5432)"| PG
    TRAIN -->|"Grafik & Metrik"| OUT
    PG <-->|"EXPLAIN ANALYZE / JSONB Testi (TCP/5432)"| BENCH
    BENCH -->|"benchmark_results.json"| OUT
    PG -->|"Salt-Okunur SQL JOIN (TCP/5432)"| DASH
    OUT -->|"Gorseller"| DASH
"""


def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    facecolor: str,
    edgecolor: str,
    title_color: str = "#102030",
    title_size: float = 10.5,
    sub_size: float = 8.4,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.018",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=2.0,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h * 0.67,
        title,
        ha="center",
        va="center",
        fontsize=title_size,
        fontweight="bold",
        color=title_color,
        zorder=4,
    )
    ax.text(
        x + w / 2,
        y + h * 0.30,
        subtitle,
        ha="center",
        va="center",
        fontsize=sub_size,
        color="#2c3e50",
        linespacing=1.32,
        zorder=4,
    )


def draw_arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    label: str = "",
    color: str = "#2c3e50",
    rad: float = 0.0,
    label_offset: tuple[float, float] = (0.0, 0.02),
    style: str = "-|>",
) -> None:
    arrow = FancyArrowPatch(
        start,
        end,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=style,
        mutation_scale=15,
        linewidth=2.0,
        color=color,
        zorder=5,
    )
    ax.add_patch(arrow)
    if label:
        mx = (start[0] + end[0]) / 2 + label_offset[0]
        my = (start[1] + end[1]) / 2 + label_offset[1]
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color=color,
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor="white",
                edgecolor=color,
                alpha=0.92,
                linewidth=0.9,
            ),
            zorder=6,
        )


def generate_png() -> None:
    fig, ax = plt.subplots(figsize=(16, 9.2), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#f8fafc")

    # Ust Baslik
    ax.text(
        0.5,
        0.955,
        "Veritabani ve Makine Ogrenmesi Entegrasyonu - Sistem Mimarisi",
        ha="center",
        va="center",
        fontsize=16,
        fontweight="bold",
        color="#0f172a",
    )
    ax.text(
        0.5,
        0.918,
        "Iki Yonlu Veri Akisi: CSV (Tek Seferlik ETL) -> PostgreSQL 16 (3NF) <-> Python ML Pipeline -> pgAdmin 4 & Streamlit",
        ha="center",
        va="center",
        fontsize=10.5,
        color="#475569",
    )

    # Docker Kapsayici Arka Plan Kutusu
    docker_bg = FancyBboxPatch(
        (0.325, 0.30),
        0.35,
        0.56,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor="#eef6ff",
        edgecolor="#2563eb",
        linewidth=2.2,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(docker_bg)
    ax.text(
        0.50,
        0.838,
        "DOCKER ENGINE (docker-compose.yml)",
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
        color="#1d4ed8",
        zorder=2,
    )

    # 1. Veri Kaynagi (Sol Ust)
    draw_box(
        ax,
        0.03,
        0.64,
        0.22,
        0.18,
        "1. Ham Veri Kaynagi",
        "data/green_ai_datacenter.csv\n100.000 Satir | 35 Sutun\nKaggle Veri Merkezi Telemetrisi",
        facecolor="#fff7ed",
        edgecolor="#ea580c",
    )

    # 2. Tek Seferlik ETL (Sol Orta)
    draw_box(
        ax,
        0.03,
        0.35,
        0.22,
        0.19,
        "2. Tek Seferlik ETL",
        "src/ingest_to_db.py\n3NF Normalizasyon + Etiketleme\nPostgreSQL COPY FROM STDIN",
        facecolor="#fef3c7",
        edgecolor="#d97706",
    )

    # 3A. PostgreSQL 16 (Orta Ust - Docker ici)
    draw_box(
        ax,
        0.35,
        0.52,
        0.30,
        0.29,
        "3. PostgreSQL 16 (anomali_postgres)",
        "Veritabani: anomaly_db | Protokol: TCP/5432\n"
        "• server_profiles (120 profil - 3NF Boyut)\n"
        "• raw_telemetry_logs (100.000 satir + B-Tree)\n"
        "• model_runs (3 model metrikleri)\n"
        "• anomaly_predictions (20.000 test tahmini)",
        facecolor="#dbeafe",
        edgecolor="#1d4ed8",
        title_size=10.2,
        sub_size=8.3,
    )

    # 3B. pgAdmin 4 (Orta Alt - Docker ici)
    draw_box(
        ax,
        0.35,
        0.32,
        0.30,
        0.13,
        "pgAdmin 4 (anomali_pgadmin)",
        "Web Yonetim Arayuzu | HTTP/5050\nsql/demo_queries.sql & EXPLAIN ANALYZE",
        facecolor="#e0e7ff",
        edgecolor="#4338ca",
    )

    # 4. Iki Yonlu ML Pipeline (Sag Ust)
    draw_box(
        ax,
        0.74,
        0.54,
        0.23,
        0.28,
        "4. Python ML Pipeline",
        "src/train_predict.py\n(CSV OKUMAZ - Sadece SQL!)\n"
        "StandardScaler + OneHotEncoder\n"
        "Random Forest | LogReg | IsoForest\n"
        "Metrik & Tahmin -> DB Geri Yazim",
        facecolor="#dcfce7",
        edgecolor="#15803d",
        sub_size=8.2,
    )

    # 5. Depolama & Indeks Benchmark (Sag Orta-Alt)
    draw_box(
        ax,
        0.74,
        0.30,
        0.23,
        0.16,
        "5. Performans Benchmark",
        "src/benchmark_storage.py\n3NF Iliskisel vs JSONB Deneyi\nEXPLAIN ANALYZE + outputs/",
        facecolor="#f3e8ff",
        edgecolor="#7e22ce",
    )

    # 6. Streamlit Dashboard (Alt Orta)
    draw_box(
        ax,
        0.35,
        0.06,
        0.30,
        0.16,
        "6. Canli Izleme Arayuzu (Streamlit)",
        "src/dashboard.py | HTTP/8501\nSalt-Okunur PostgreSQL JOIN Sorgulari\nAnomali Skor Filtreleme & Grafikler",
        facecolor="#ecfeff",
        edgecolor="#0891b2",
    )

    # 7. Cikti ve Raporlar (Alt Sag)
    draw_box(
        ax,
        0.74,
        0.06,
        0.23,
        0.16,
        "7. Grafikler & Ciktilar",
        "outputs/*.png (ML & Benchmark)\noutputs/ml_results.json\noutputs/benchmark_results.json",
        facecolor="#f1f5f9",
        edgecolor="#475569",
    )

    # Oklar ve Protokol Etiketleri
    # CSV -> ETL
    draw_arrow(
        ax,
        (0.14, 0.64),
        (0.14, 0.54),
        label="Tek Seferlik\nCSV Okuma",
        color="#c2410c",
        label_offset=(0.0, 0.0),
    )

    # ETL -> PostgreSQL
    draw_arrow(
        ax,
        (0.25, 0.45),
        (0.35, 0.63),
        label="COPY / INSERT\nTCP/5432",
        color="#b45309",
        rad=-0.12,
        label_offset=(-0.01, 0.03),
    )

    # PostgreSQL -> ML Pipeline (Okuma - Ust Yay)
    draw_arrow(
        ax,
        (0.65, 0.72),
        (0.74, 0.72),
        label="SQL SELECT JOIN\nTCP/5432",
        color="#1d4ed8",
        rad=-0.18,
        label_offset=(0.0, 0.055),
    )

    # ML Pipeline -> PostgreSQL (Yazma - Alt Yay)
    draw_arrow(
        ax,
        (0.74, 0.62),
        (0.65, 0.62),
        label="Tahmin & Metrik\nTCP/5432",
        color="#15803d",
        rad=-0.16,
        label_offset=(0.0, -0.042),
    )

    # PostgreSQL <-> pgAdmin
    draw_arrow(
        ax,
        (0.50, 0.52),
        (0.50, 0.45),
        label="Docker Bridge\nTCP/5432",
        color="#4338ca",
        style="<|-|>",
        label_offset=(0.095, 0.0),
    )

    # PostgreSQL <-> Benchmark
    draw_arrow(
        ax,
        (0.65, 0.535),
        (0.74, 0.39),
        label="SQL / JSONB\nTCP/5432",
        color="#7e22ce",
        style="<|-|>",
        rad=0.14,
        label_offset=(-0.008, -0.032),
    )

    # PostgreSQL -> Streamlit
    draw_arrow(
        ax,
        (0.35, 0.56),
        (0.35, 0.14),
        label="SQL JOIN\nTCP/5432",
        color="#0891b2",
        rad=0.35,
        label_offset=(-0.085, 0.0),
    )

    # ML & Benchmark -> Outputs
    draw_arrow(
        ax,
        (0.955, 0.54),
        (0.955, 0.22),
        label="PNG / JSON",
        color="#475569",
        rad=-0.24,
        label_offset=(-0.035, 0.085),
    )
    draw_arrow(
        ax,
        (0.855, 0.30),
        (0.855, 0.22),
        label="",
        color="#475569",
    )

    # Outputs -> Streamlit
    draw_arrow(
        ax,
        (0.74, 0.14),
        (0.65, 0.14),
        label="Grafikler",
        color="#475569",
        label_offset=(0.0, 0.03),
    )

    # Alt bilgi kutusu (Protokol Ozeti)
    ax.text(
        0.03,
        0.09,
        "Ag ve Protokol Ozeti:\n"
        "• PostgreSQL 16 : localhost:5432 (TCP / libpq)\n"
        "• pgAdmin 4     : http://localhost:5050 (HTTP)\n"
        "• Streamlit UI  : http://localhost:8501 (HTTP)\n"
        "• Veri Akisi    : Iki Yonlu (DB -> ML -> DB)",
        ha="left",
        va="center",
        fontsize=8.5,
        color="#334155",
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor="#ffffff",
            edgecolor="#cbd5e1",
            linewidth=1.2,
        ),
    )

    fig.savefig(DOCS_DIR / "architecture_diagram.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    (DOCS_DIR / "architecture.mmd").write_text(MERMAID_SOURCE, encoding="utf-8")
    generate_png()
    print(f"Olusturuldu: {DOCS_DIR / 'architecture.mmd'}")
    print(f"Olusturuldu: {DOCS_DIR / 'architecture_diagram.png'}")


if __name__ == "__main__":
    main()
