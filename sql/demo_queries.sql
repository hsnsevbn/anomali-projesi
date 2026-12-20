-- ============================================================================
-- pgAdmin 4 Query Tool - Canli Demo ve Mulakat SQL Sorgulari
-- Veritabani: anomaly_db (PostgreSQL 16 - Docker)
-- Kullanim: Her sorguyu tek tek secip F5 (Execute) ile calistirabilirsiniz.
-- ============================================================================

-- ----------------------------------------------------------------------------
-- SORGU 1: Tum Tablolardaki Kayit Sayilari (Iki Yonlu Akisin Kaniti)
-- Amac: 3NF boyut tablosu, 100.000 ham telemetri kaydi, 3 ML model kosumu ve
--       20.000 test tahmininin veritabaninda eksiksiz bulundugunu gostermek.
-- ----------------------------------------------------------------------------
SELECT 'server_profiles'     AS tablo_adi, COUNT(*) AS satir_sayisi FROM server_profiles
UNION ALL
SELECT 'raw_telemetry_logs'  AS tablo_adi, COUNT(*) AS satir_sayisi FROM raw_telemetry_logs
UNION ALL
SELECT 'model_runs'          AS tablo_adi, COUNT(*) AS satir_sayisi FROM model_runs
UNION ALL
SELECT 'anomaly_predictions' AS tablo_adi, COUNT(*) AS satir_sayisi FROM anomaly_predictions;


-- ----------------------------------------------------------------------------
-- SORGU 2: Algoritma Performans Karsilastirmasi (model_runs)
-- Amac: Denetimli (RandomForest, LogisticRegression) ve Denetimsiz
--       (IsolationForest) modellerin metriklerini, karisiklik matrisi
--       sayilarini ve SQL cekme / egitim surelerini kiyaslamak.
-- ----------------------------------------------------------------------------
SELECT
    run_id,
    model_name,
    model_type,
    train_size,
    test_size,
    ROUND(accuracy::numeric, 4)        AS accuracy,
    ROUND(precision_score::numeric, 4) AS precision_score,
    ROUND(recall_score::numeric, 4)    AS recall_score,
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


-- ----------------------------------------------------------------------------
-- SORGU 3: 3 Tablolu JOIN ile Tespit Edilen En Yuksek Skorlu Ilk 20 Anomali
-- Amac: ML modelinin PostgreSQL'e geri yazdigi tahminleri, ham telemetri ve
--       3NF sunucu profili bilgileriyle birlestirerek operasyon ekibine
--       oncelikli uyari listesi sunmak.
-- ----------------------------------------------------------------------------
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
    ROUND(l.power_supply_efficiency::numeric, 3) AS psu_eff
FROM anomaly_predictions AS ap
INNER JOIN raw_telemetry_logs AS l ON ap.log_id = l.log_id
INNER JOIN server_profiles    AS p ON l.profile_id = p.profile_id
WHERE ap.predicted_label = 1
ORDER BY ap.anomaly_score DESC
LIMIT 20;


-- ----------------------------------------------------------------------------
-- SORGU 4: Bolge ve Sunucu Tipine Gore Anomali Yogunlugu & Fiziksel Metrikler
-- Amac: Hangi veri merkezi bolgesi ve donanim tipinde ariza riskinin
--       yogunlastigini GROUP BY analiziyle ortaya koymak.
-- ----------------------------------------------------------------------------
SELECT
    p.datacenter_region,
    p.server_type,
    COUNT(*)                                                AS toplam_kayit,
    SUM(l.is_anomaly)                                       AS anomali_sayisi,
    ROUND(AVG(l.is_anomaly) * 100.0, 2)                     AS anomali_orani_pct,
    ROUND(AVG(l.pue)::numeric, 3)                           AS ort_pue,
    ROUND(AVG(l.inlet_temperature_c)::numeric, 2)           AS ort_giris_sicaklik_c,
    ROUND(AVG(l.ups_battery_health)::numeric, 2)            AS ort_ups_sagligi_pct
FROM raw_telemetry_logs AS l
INNER JOIN server_profiles AS p ON l.profile_id = p.profile_id
GROUP BY p.datacenter_region, p.server_type
ORDER BY anomali_orani_pct DESC;


-- ----------------------------------------------------------------------------
-- SORGU 5: Karisiklik Matrisi Hata Analizi (TP, FP, FN, TN Profil Ozeti)
-- Amac: Modelin yanlis pozitif (FP) ve yanlis negatif (FN) urettigi sinir
--       vakalarin ortalama telemetri degerlerini incelemek.
-- ----------------------------------------------------------------------------
SELECT
    CASE
        WHEN ap.actual_label = 1 AND ap.predicted_label = 1 THEN 'TP (Dogru Anomali)'
        WHEN ap.actual_label = 0 AND ap.predicted_label = 1 THEN 'FP (Yanlis Alarm)'
        WHEN ap.actual_label = 1 AND ap.predicted_label = 0 THEN 'FN (Kacirilan Anomali)'
        ELSE 'TN (Dogru Normal)'
    END AS tahmin_durumu,
    COUNT(*)                                       AS kayit_sayisi,
    ROUND(AVG(ap.anomaly_score)::numeric, 4)       AS ort_anomali_skoru,
    ROUND(AVG(l.pue)::numeric, 3)                  AS ort_pue,
    ROUND(AVG(l.server_age_years)::numeric, 2)     AS ort_sunucu_yasi,
    ROUND(AVG(l.ups_battery_health)::numeric, 2)   AS ort_ups_sagligi,
    ROUND(AVG(l.exhaust_temperature_c)::numeric, 2) AS ort_egzoz_sicaklik
FROM anomaly_predictions AS ap
INNER JOIN raw_telemetry_logs AS l ON ap.log_id = l.log_id
GROUP BY 1
ORDER BY kayit_sayisi DESC;


-- ----------------------------------------------------------------------------
-- SORGU 6: EXPLAIN (ANALYZE, BUFFERS) ile B-Tree Indeks Kullanim Kaniti
-- Amac: idx_predictions_score_desc, raw_telemetry_logs_pkey ve
--       server_profiles_pkey B-Tree indekslerinin sorguyu ~0.4 ms'ye
--       dusurdugunu (Seq Scan'e kiyasla ~54x hizlanma) canli kanitlamak.
-- ----------------------------------------------------------------------------
EXPLAIN (ANALYZE, BUFFERS)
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
INNER JOIN server_profiles    AS p ON l.profile_id = p.profile_id
WHERE ap.predicted_label = 1
ORDER BY ap.anomaly_score DESC
LIMIT 50;
