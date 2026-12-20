-- ============================================================================
-- Veritabani Yonetim Sistemleri Projesi
-- Sunucu / Veri Merkezi Anomali Tespiti - 3NF Iliskisel Veritabani Semasi
-- Veri Seti: Enhanced Green AI Data Center Telemetry (green_ai_datacenter.csv)
-- DBMS: PostgreSQL 16
-- ============================================================================

-- Temiz kurulum icin bagimli tablolari sirayla kaldir
DROP TABLE IF EXISTS anomaly_predictions CASCADE;
DROP TABLE IF EXISTS model_runs CASCADE;
DROP TABLE IF EXISTS raw_telemetry_logs CASCADE;
DROP TABLE IF EXISTS server_profiles CASCADE;

-- ============================================================================
-- 1. BOYUT TABLOSU (3NF): server_profiles
-- Tekrarlanan statik veri merkezi/sunucu altyapi ozelliklerini (120 benzersiz
-- kombinasyon) ayirarak 100.000 satirlik ana tabloda metin tekrarini ve
-- guncelleme anomalilerini ortadan kaldirir.
-- ============================================================================
CREATE TABLE server_profiles (
    profile_id            SERIAL PRIMARY KEY,
    datacenter_region     VARCHAR(16) NOT NULL,
    server_type           VARCHAR(32) NOT NULL,
    cooling_type          VARCHAR(32) NOT NULL,
    energy_source_primary VARCHAR(32) NOT NULL,
    CONSTRAINT uq_server_profile UNIQUE (
        datacenter_region,
        server_type,
        cooling_type,
        energy_source_primary
    )
);

-- ============================================================================
-- 2. ANA TELEMETRI TABLOSU: raw_telemetry_logs
-- Ham veri setindeki tum sayisal ve operasyonel telemetri olcumlerini tutar.
-- profile_id Foreign Key ile server_profiles tablosuna baglanir.
-- is_anomaly: failure_risk_level = 'High' ise 1 (Anomali),
--             'Low' veya 'Medium' ise 0 (Normal).
-- ============================================================================
CREATE TABLE raw_telemetry_logs (
    log_id                     BIGSERIAL PRIMARY KEY,
    profile_id                 INTEGER NOT NULL REFERENCES server_profiles(profile_id) ON DELETE RESTRICT,
    time_of_day                VARCHAR(16) NOT NULL,
    maintenance_status         VARCHAR(16) NOT NULL,
    server_age_years           SMALLINT NOT NULL,
    rack_u_position            SMALLINT NOT NULL,
    workload_intensity         DOUBLE PRECISION NOT NULL,
    cpu_utilization            DOUBLE PRECISION NOT NULL,
    gpu_utilization            DOUBLE PRECISION NOT NULL,
    memory_utilization         DOUBLE PRECISION NOT NULL,
    storage_utilization        DOUBLE PRECISION NOT NULL,
    disk_io_iops               DOUBLE PRECISION NOT NULL,
    network_throughput_gbps    DOUBLE PRECISION NOT NULL,
    network_latency_ms         DOUBLE PRECISION NOT NULL,
    virtual_machines_count     INTEGER NOT NULL,
    ambient_temperature_c      DOUBLE PRECISION NOT NULL,
    humidity_percentage        DOUBLE PRECISION NOT NULL,
    inlet_temperature_c        DOUBLE PRECISION NOT NULL,
    exhaust_temperature_c      DOUBLE PRECISION NOT NULL,
    fan_speed_rpm              DOUBLE PRECISION NOT NULL,
    airflow_cfm                DOUBLE PRECISION NOT NULL,
    cooling_efficiency         DOUBLE PRECISION NOT NULL,
    power_supply_efficiency    DOUBLE PRECISION NOT NULL,
    ups_battery_health         DOUBLE PRECISION NOT NULL,
    power_consumption_kw       DOUBLE PRECISION NOT NULL,
    pue                        DOUBLE PRECISION NOT NULL,
    wue                        DOUBLE PRECISION NOT NULL,
    carbon_intensity_gco2_kwh  DOUBLE PRECISION NOT NULL,
    renewable_energy_ratio     DOUBLE PRECISION NOT NULL,
    carbon_emission_kg         DOUBLE PRECISION NOT NULL,
    compute_cost_usd           DOUBLE PRECISION NOT NULL,
    energy_efficiency_class    VARCHAR(16) NOT NULL,
    failure_risk_level         VARCHAR(16) NOT NULL,
    is_anomaly                 SMALLINT NOT NULL CHECK (is_anomaly IN (0, 1)),
    ingested_at                TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- ============================================================================
-- 3. MODEL CALISTIRMA METRIKLERI TABLOSU: model_runs
-- Egitilen her makine ogrenmesi algoritmasinin performans metriklerini,
-- karisiklik matrisi degerlerini ve SQL cekme / egitim surelerini saklar.
-- ============================================================================
CREATE TABLE model_runs (
    run_id           SERIAL PRIMARY KEY,
    model_name       VARCHAR(64) NOT NULL,
    model_type       VARCHAR(32) NOT NULL,
    train_size       INTEGER NOT NULL,
    test_size        INTEGER NOT NULL,
    accuracy         DOUBLE PRECISION NOT NULL,
    precision_score  DOUBLE PRECISION NOT NULL,
    recall_score     DOUBLE PRECISION NOT NULL,
    f1_score         DOUBLE PRECISION NOT NULL,
    roc_auc          DOUBLE PRECISION NOT NULL,
    true_negatives   INTEGER NOT NULL,
    false_positives  INTEGER NOT NULL,
    false_negatives  INTEGER NOT NULL,
    true_positives   INTEGER NOT NULL,
    sql_fetch_ms     DOUBLE PRECISION NOT NULL,
    train_time_ms    DOUBLE PRECISION NOT NULL,
    is_best_model    BOOLEAN NOT NULL DEFAULT FALSE,
    created_at       TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- ============================================================================
-- 4. ANOMALI TAHMIN SONUCLARI TABLOSU: anomaly_predictions
-- ML pipeline'inin test seti uzerinde urettigi tahminleri PostgreSQL'e geri
-- yazar (Iki yonlu akis: PostgreSQL -> ML Modeli -> PostgreSQL).
-- ============================================================================
CREATE TABLE anomaly_predictions (
    prediction_id   BIGSERIAL PRIMARY KEY,
    log_id          BIGINT NOT NULL REFERENCES raw_telemetry_logs(log_id) ON DELETE CASCADE,
    run_id          INTEGER NOT NULL REFERENCES model_runs(run_id) ON DELETE CASCADE,
    actual_label    SMALLINT NOT NULL CHECK (actual_label IN (0, 1)),
    predicted_label SMALLINT NOT NULL CHECK (predicted_label IN (0, 1)),
    anomaly_score   DOUBLE PRECISION NOT NULL,
    created_at      TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uq_prediction_log_run UNIQUE (log_id, run_id)
);

-- ============================================================================
-- B-TREE INDEKS TANIMLARI
-- Sik sorgulanan Foreign Key, sinif etiketi ve anomali skoru sutunlarinda
-- sorgu ve JOIN performansini optimize eder.
-- ============================================================================
CREATE INDEX idx_logs_profile_id         ON raw_telemetry_logs (profile_id);
CREATE INDEX idx_logs_target             ON raw_telemetry_logs (is_anomaly);
CREATE INDEX idx_logs_risk_level         ON raw_telemetry_logs (failure_risk_level);
CREATE INDEX idx_predictions_log_id      ON anomaly_predictions (log_id);
CREATE INDEX idx_predictions_run_id      ON anomaly_predictions (run_id);
CREATE INDEX idx_predictions_label       ON anomaly_predictions (predicted_label);
CREATE INDEX idx_predictions_score_desc  ON anomaly_predictions (anomaly_score DESC);
