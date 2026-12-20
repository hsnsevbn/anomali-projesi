# Veri Merkezi Anomali Tespiti (PostgreSQL 16 + Python ML)

## 1. Proje Özeti

Bu proje, Veritabanı Yönetim Sistemleri dersi kapsamında hazırlanmış iki yönlü veritabanı ve makine öğrenmesi entegrasyonu uygulamasıdır. Amaç, veri merkezi telemetri kayıtlarındaki yüksek arıza risklerini (anomali) tespit etmek ve tüm veri akışını düz dosyalar yerine PostgreSQL 16 üzerinden yürütmektir.

Sistemde iki yönlü bir veri akışı (`PostgreSQL -> Python ML -> PostgreSQL`) uygulanmıştır:
- Ham veri seti (`data/green_ai_datacenter.csv`, 100.000 satır, 35 sütun) yalnızca `src/ingest_to_db.py` ile bir kez okunup veritabanına aktarılır.
- Makine öğrenmesi betiği (`src/train_predict.py`) ve canlı arayüz (`src/dashboard.py`) diskteki CSV dosyasına erişmez. Veriyi PostgreSQL'den SQL `JOIN` ile çeker, model metriklerini (`model_runs`) ve test seti tahminlerini (`anomaly_predictions`) tekrar PostgreSQL'e yazar.
- Veri setindeki 3 sınıflı `failure_risk_level` (`Low`, `Medium`, `High`) sütunu ikili hedefe dönüştürülmüştür: `High` sınıfı `1` (Anomali: 16.268 kayıt, %16.27), `Low` ve `Medium` sınıfları `0` (Normal: 83.732 kayıt, %83.73) olarak etiketlenmiştir.

Veri seti (Enhanced Green AI Data Center Telemetry) boyutu nedeniyle repoya dahil edilmemiştir; Kaggle'dan indirilen `green_ai_datacenter.csv` dosyasını proje kök dizininde oluşturacağınız `data/` klasörünün içine kopyalamanız yeterlidir.

## 2. Mimari

![Sistem Mimarisi](docs/architecture_diagram.png)

Sistem bileşenleri ve portlar:
- **PostgreSQL 16 (`anomali_postgres`):** Docker üzerinde çalışır, tüm uygulama betikleri `TCP/5432` üzerinden bağlanır.
- **pgAdmin 4 (`anomali_pgadmin`):** Veritabanı yönetimi ve `sql/demo_queries.sql` sorgularının çalıştırılması için `http://localhost:5050` adresinden erişilir.
- **Python ETL, ML ve Benchmark Betikleri:** `SQLAlchemy` ve `psycopg2` aracılığıyla PostgreSQL ile haberleşir.
- **Streamlit Arayüzü (`src/dashboard.py`):** Salt-okunur SQL sorgularıyla `http://localhost:8501` üzerinden tahmin sonuçlarını ve grafikleri gösterir.

## 3. Veritabanı Şeması

Şema (`sql/schema.sql`), Üçüncü Normal Form (3NF) ilkelerine göre 4 ilişkili tablo ve 7 açık B-Tree indeksi ile tasarlanmıştır. Ham verideki 100.000 satır boyunca tekrar eden 4 altyapı sütunu (`datacenter_region`, `server_type`, `cooling_type`, `energy_source_primary`) yalnızca 120 benzersiz kombinasyon içerdiği için ayrı bir boyut tablosuna alınmıştır.

| Tablo Adı | Satır Sayısı | Açıklama |
| --- | ---: | --- |
| `server_profiles` | 120 | 3NF boyut tablosu. Bölge, sunucu tipi, soğutma tipi ve enerji kaynağı kombinasyonlarını `UNIQUE` kısıtı ile tutar. |
| `raw_telemetry_logs` | 100.000 | Ana telemetri tablosu. `profile_id` (FK) ile `server_profiles` tablosuna bağlanır; donanım, sıcaklık, güç ve `is_anomaly` sütunlarını saklar. |
| `model_runs` | 3 | Eğitilen her modelin Accuracy, Precision, Recall, F1, ROC-AUC, karışıklık matrisi ve çalışma sürelerini (`sql_fetch_ms`, `train_time_ms`) tutar. |
| `anomaly_predictions` | 20.000 | En iyi modelin test seti tahminlerini (`actual_label`, `predicted_label`, `anomaly_score`) `log_id` ve `run_id` Foreign Key'leri ile saklar. |

Tanımlı B-Tree indeksleri: `idx_logs_profile_id`, `idx_logs_target`, `idx_logs_risk_level`, `idx_predictions_log_id`, `idx_predictions_run_id`, `idx_predictions_label`, `idx_predictions_score_desc`.

## 4. Kullanılan Teknolojiler

| Bileşen | Sürüm / Araç |
| --- | --- |
| Konteyner Ortamı | Docker & Docker Compose (`docker-compose.yml`) |
| Veritabanı | PostgreSQL 16 (`postgres:16`) |
| Veritabanı Arayüzü | pgAdmin 4 (`dpage/pgadmin4`) |
| Programlama Dili | Python 3.12 |
| Veri ve ML Kütüphaneleri | `pandas 3.1.2`, `numpy 2.5.5`, `scikit-learn 1.10.0` |
| Veritabanı Sürücüsü | `SQLAlchemy 2.1.10`, `psycopg2-binary 2.9.13` |
| Görselleştirme ve Arayüz | `matplotlib 3.11.2`, `seaborn 0.13.2`, `streamlit 1.68.0` |

## 5. Kurulum ve Çalıştırma Adımları

1. **Veri setini yerleştirin:**
   Kaggle'dan indirdiğiniz `green_ai_datacenter.csv` dosyasını `data/green_ai_datacenter.csv` yoluna kopyalayın.

2. **Docker konteynerlerini başlatın:**
   ```bash
   docker compose up -d
   docker ps
   ```
   - PostgreSQL: `localhost:5432` (db: `anomaly_db`, user: `postgres`, password: `123456`)
   - pgAdmin 4: `http://localhost:5050` (`admin@admin.com` / `admin`)

3. **Python sanal ortamını kurun ve paketleri yükleyin:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

4. **Betikleri sırasıyla çalıştırın:**
   ```bash
   # 1. 3NF semayi uygula ve 100.000 satiri PostgreSQL'e yukle
   python src/ingest_to_db.py

   # 2. Veriyi PostgreSQL'den cek, 3 modeli egit, sonuclari DB'ye yaz ve grafikleri uret
   python src/train_predict.py

   # 3. 3NF vs JSONB ve B-Tree EXPLAIN ANALYZE benchmark'ini calistir
   python src/benchmark_storage.py
   ```

5. **Streamlit arayüzünü başlatın:**
   ```bash
   streamlit run src/dashboard.py
   ```
   Uygulama `http://localhost:8501` adresinde açılır. Ayrıca `sql/demo_queries.sql` içindeki 6 hazır SQL sorgusu pgAdmin Query Tool üzerinden çalıştırılabilir.

## 6. Model Sonuçları

Veriler PostgreSQL'den `780.12 ms` içinde çekilmiş, `%80 / %20` stratified olarak ayrılmış (`80.000` eğitim, `20.000` test) ve ön işleme (`StandardScaler` + `OneHotEncoder`, 48 özellik, `300.82 ms`) veri sızıntısını önlemek için yalnızca eğitim seti üzerinde `fit` edilmiştir. En iyi model olan `RandomForestClassifier` tahminleri `297.99 ms` içinde `anomaly_predictions` tablosuna yazılmıştır.

| Model | Tür | Accuracy | Precision | Recall | F1-Score | ROC-AUC | TP | FP | FN | TN | Eğitim Süresi (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RandomForestClassifier** | Supervised | **0.9918** | **0.9576** | 0.9935 | **0.9753** | **0.9997** | 3.233 | 143 | 21 | 16.603 | 2244.01 |
| LogisticRegression | Supervised | 0.9891 | 0.9380 | **0.9991** | 0.9676 | 0.9997 | 3.251 | 215 | 3 | 16.531 | 397.85 |
| IsolationForest | Unsupervised | 0.7334 | 0.1844 | 0.1865 | 0.1855 | 0.4585 | 607 | 2.685 | 2.647 | 14.061 | 505.34 |

Random Forest modeline göre arıza riskini en çok etkileyen ilk 5 özellik: `power_supply_efficiency` (0.1637), `ups_battery_health` (0.1561), `server_age_years` (0.1416), `exhaust_temperature_c` (0.1304) ve `cooling_efficiency` (0.0950).

## 7. 3NF vs JSONB ve B-Tree Benchmark Özeti

Aynı 100.000 kayıt üzerinde `src/benchmark_storage.py` ile (3 tekrar ortalaması ve `EXPLAIN (ANALYZE, BUFFERS)` ölçümleri) alınan sonuçlar aşağıdadır:

| Test | 3NF İlişkisel (İndeksli) | Karşılaştırılan Yöntem | Fark |
| --- | ---: | ---: | --- |
| Disk Boyutu (Toplam / Veri) | 32.62 MB (28.29 MB) | 132.43 MB (130.21 MB) - JSONB | 4.06x daha az disk |
| 100.000 Satır -> DataFrame (3 tekrar ort.) | 816.42 ms | 1578.65 ms - JSONB | 1.93x daha hızlı |
| Filtreli Sorgu (`GPU` + `PUE > 1.15` + Anomali) | 12.119 ms | 18.192 ms - JSONB | 1.50x daha hızlı |
| Top-50 Anomali JOIN (`EXPLAIN ANALYZE`) | 0.521 ms | 18.659 ms - Seq Scan | 35.81x daha hızlı |
| Profil + Anomali Filtresi (`EXPLAIN ANALYZE`) | 5.701 ms | 11.492 ms - Seq Scan | 2.02x daha hızlı |
