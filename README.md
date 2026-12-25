# Endüstriyel Anomali Tespit Sistemi (Autoencoder)

Bartın Üniversitesi / Bartın MYO — Uygulamalı Quiz kapsamında geliştirilen, endüstriyel makinelerin **yalnızca normal çalışma davranışlarını** sensör verilerinden öğrenerek olası arızaları tespit eden Autoencoder tabanlı derin öğrenme sistemidir.

---

## 1. Proje Özeti ve Kapsam

Sistem, 6 sayısal sensör değişkeninden (`Temperature`, `Vibration`, `Pressure`, `Motor_RPM`, `Current`, `Working_Hours`) oluşan **1.650 kayıtlık** bir fabrika veri seti üzerinde çalışır. Model **denetimsiz** (unsupervised) yaklaşımla yalnızca normal çalışma kayıtlarını yeniden oluşturmayı öğrenir; yüksek yeniden oluşturma hatası (MSE) veren kayıtları anomali olarak işaretler.

### Fabrika Arşiv Kayıtlarının Kapsam Değerlendirmesi (`A-101` – `A-108`)

| Kayıt | Arşiv Özeti | Kapsam Kararı | Gerekçe |
| :--- | :--- | :--- | :--- |
| **A-101** | Motor titreşimi yükseldi, mekanik bağlantılar kontrol edilmeli. | Bağlam/senaryo olarak **uygun** (modele girmez) | Titreşim kaynaklı arıza senaryosunu tanımlar; metin alanı olduğundan eğitimde kullanılmaz. |
| **A-102** | Müşteri yorumları için 3 sınıflı NLP duygu analizi modeli. | **Kapsam dışı** | Farklı bir doğal dil işleme projesidir. |
| **A-103** | Makine sıcaklığı normal seviyede, bakım tamamlandı. | Bağlam olarak **uygun** (modele girmez) | Normal çalışma gözlemidir; metin alanı olduğundan eğitimde kullanılmaz. |
| **A-104** | Personel devam takip sistemi (giriş ekranı, yönetici paneli, UI). | **Kapsam dışı** | Web/arayüz yazılımı gereksinimidir, sensör anomali tespitiyle ilgisizdir. |
| **A-105** | Eski yapılandırma: 2 nöron, Softmax, Categorical Crossentropy, 100 epoch. | **Kapsam dışı / Hatalı** | Çok sınıflı sınıflandırma içindir; güncel Autoencoder mimarisi, kayıp fonksiyonları ve 20 epoch şartıyla çelişir. |
| **A-106** | Müşteri yaşı/geliri ile satış miktarı tahmini projesi. | **Kapsam dışı** | Ticari regresyon problemidir. |
| **A-107** | Sıcaklık ve motor akımında olağan dışı artış. | Bağlam/senaryo olarak **uygun** (modele girmez) | Aşırı ısınma ve aşırı akım arıza senaryosunu tanımlar; metin alanı olduğundan eğitimde kullanılmaz. |
| **A-108** | Haftalık personel yemek menüsü (Markdown tablosu). | **Kapsam dışı** | Teknik gereksinim değildir; mevcut proje kapsamıyla tamamen ilgisizdir. |

---

## 2. Veri Seti (`factory_dataset.csv`)

- **Toplam kayıt:** 1.650 (`1.500` normal, `150` anomalili)
- **Normal değer aralıkları** (üretilen 1.500 normal kaydın tamamı sınırlar içinde doğrulanmıştır):
  - `Temperature`: 35.0 – 65.0
  - `Vibration`: 0.1 – 1.5
  - `Pressure`: 2.0 – 5.0
  - `Motor_RPM`: 1000.0 – 1800.0
  - `Current`: 5.0 – 15.0
  - `Working_Hours`: 1.0 – 24.0
- **Arıza senaryoları (3 senaryo × 50 = 150 anomali):**
  1. `Overheating_Overcurrent` (50): Aşırı sıcaklık (76–108) ve yüksek motor akımı (18.5–29.0).
  2. `High_Vibration_Mechanical` (50): Yüksek titreşim (2.3–4.9) ve dengesiz/yüksek motor devri (1880–2350).
  3. `Pressure_Anomaly` (50): Aşırı basınç (25 kayıt: 6.4–9.5) ve ani basınç düşüşü (25 kayıt: 0.2–1.1).
- **Arşiv dağılımı:** `A-101`: 58, `A-102`: 101, `A-103`: 1005, `A-104`: 119, `A-105`: 106, `A-106`: 112, `A-107`: 65, `A-108`: 84 kayıt.

![Sensör Özellik Dağılımları](plots/data_distributions.png)

---

## 3. Veri Ön İşleme ve Boyutlar

- **Modele giren sütunlar (6):** `Temperature`, `Vibration`, `Pressure`, `Motor_RPM`, `Current`, `Working_Hours`
- **Model dışında bırakılan sütunlar (5):** `Record_ID`, `Machine_ID`, `Is_Anomaly`, `Maintenance_Note`, `Archived_Task` (ayrıntılı gerekçeler Teknik Değerlendirme bölümünde).
- **Bölme stratejisi (`random_state=42`):**
  - Normal kayıtlar: **%70 eğitim (`1.050`)**, **%10 doğrulama (`150`)**, **%20 test (`300`)**
  - Anomalili kayıtlar (`150`): **yalnızca test kümesine** eklenmiştir.
- **Ölçeklendirme:** `StandardScaler`, veri sızıntısını önlemek için **yalnızca `X_train`** üzerinde `fit_transform` edilmiş, `X_val` ve `X_test` üzerinde yalnızca `transform` uygulanmıştır.
  - `mean_`: `[49.6857, 0.7691, 3.4759, 1393.105, 9.8937, 12.3741]`
  - `scale_`: `[5.9627, 0.2805, 0.623, 168.0076, 2.1466, 4.8639]`
- **Girdi ve hedef dizi boyutları (`X -> X`):**
  - Eğitim: `X_train = (1050, 6)`, `y_train_ae = (1050, 6)`
  - Doğrulama: `X_val = (150, 6)`, `y_val_ae = (150, 6)`
  - Test: `X_test = (450, 6)`, `y_test_ae = (450, 6)` (`300` normal + `150` anomali)

---

## 4. Autoencoder Mimarisi ve Parametre Hesabı

`StandardScaler` çıktıları negatif ve pozitif reel sayılar ürettiği için gizli katmanlarda **`relu`**, `bottleneck_3` ve `reconstruction_output` katmanlarında **`linear`** aktivasyon fonksiyonu kullanılmıştır.

| Katman | Girdi → Çıktı | Aktivasyon | Matematiksel Hesap | Parametre |
| :--- | :---: | :---: | :--- | ---: |
| `sensor_input` | `6` | — | Giriş katmanı | `0` |
| `encoder_dense_64` | `6 → 64` | `relu` | `6 × 64 + 64` | `448` |
| `encoder_dense_32` | `64 → 32` | `relu` | `64 × 32 + 32` | `2,080` |
| `encoder_dense_16` | `32 → 16` | `relu` | `32 × 16 + 16` | `528` |
| `bottleneck_3` | `16 → 3` | `linear` | `16 × 3 + 3` | `51` |
| `decoder_dense_16` | `3 → 16` | `relu` | `3 × 16 + 16` | `64` |
| `decoder_dense_32` | `16 → 32` | `relu` | `16 × 32 + 32` | `544` |
| `decoder_dense_64` | `32 → 64` | `relu` | `32 × 64 + 64` | `2,112` |
| `reconstruction_output` | `64 → 6` | `linear` | `64 × 6 + 6` | `390` |
| **TOPLAM** | | | | **6,217** |

Matematiksel toplam (**6.217**), Keras `model.summary()` çıktısıyla birebir doğrulanmıştır (`Trainable params: 6,217`, `Non-trainable params: 0`).

---

## 5. Kayıp Fonksiyonu Deneyleri ve Karşılaştırma

Üç bağımsız model **birebir aynı mimari**, **birebir aynı başlangıç ağırlıkları** (`seed=42`) ve ortak hiperparametrelerle eğitilmiştir:
- **Optimizer:** `Adam (learning_rate=0.001)`
- **Epoch:** `20` | **Batch size:** `32`
- **Model C Huber Loss delta:** `delta = 1.0`
- **Ortak yeniden oluşturma hatası yöntemi:** Örnek başına MSE (`np.mean((X - X_hat)^2, axis=1)`)
- **Eşik değeri:** Her modelin **doğrulama kümesi** ortak MSE hatalarının **95. yüzdelik (`p95`)** değeri. Test verisi eşik belirleme veya eğitimde kesinlikle kullanılmamıştır.

| Model | Kayıp Fonksiyonu | Train Loss (Kendi) | Val Loss (Kendi) | Val MSE (Ortak) | Val MAE (Ortak) | Test MSE (Ortak) | Test MAE (Ortak) | Eşik (`p95`) | Accuracy | Precision | Recall | F1-Score | TN / FP / FN / TP | Süre (sn) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A (MSE)** | MSE | 0.019642 | 0.023659 | 0.023659 | 0.111197 | 1.380669 | 0.626831 | 0.063530 | **0.9778** | **0.9375** | **1.0000** | **0.9677** | 290 / 10 / 0 / 150 | 7.43 |
| **Model B (MAE)** | MAE | 0.095687 | 0.096249 | 0.016454 | **0.096249** | **1.333701** | **0.592911** | 0.043744 | 0.9733 | 0.9259 | **1.0000** | 0.9615 | 288 / 12 / 0 / 150 | 6.18 |
| **Model C (Huber)** | Huber (`delta=1.0`) | 0.007746 | 0.008104 | **0.016207** | 0.099195 | 1.340551 | 0.616276 | 0.040745 | 0.9667 | 0.9091 | **1.0000** | 0.9524 | 285 / 15 / 0 / 150 | **5.80** |

### Kayıp Fonksiyonlarının Etkisi
- Üç model de 150 anomalinin tamamını (**Recall = 1.0000, FN = 0**) yakalamıştır.
- **Doğrulama kümesi ortak MSE (`Val_MSE_Common`)** ölçütüne göre **Model C (Huber, `delta=1.0`)** en düşük hataya (`0.016207`) ulaşmış ve şartname gereği `anomaly_model.keras` olarak kaydedilmiştir.
- İlginç bir deneysel bulgu olarak, **Model A (MSE)** test sınıflandırma metriklerinde en yüksek `Accuracy` (`0.9778`) ve `F1-Score` (`0.9677`) değerlerini vermiştir; çünkü doğrulama MSE dağılımı biraz daha geniş olduğu için `p95` eşiği daha yüksek (`0.063530`) çıkmış ve testteki normal kayıtlarda yanlış alarm sayısı düşmüştür (`FP = 10`). Buna karşılık **Model C (Huber)** normal veriyi daha sıkı modellediği için `p95` eşiği daha düşüktür (`0.040745`) ve 300 normal test kaydında teorik olarak beklenen %5 yanlış alarm oranını (`300 × 0.05 = 15 FP`) tam olarak vermiştir.
- Normal test kayıtlarının ortalama MSE'si `0.015687`, anomalili test kayıtlarının ortalama MSE'si `3.990278` olduğundan (Model C için ~254 kat fark), normal ve anomali dağılımları belirgin şekilde ayrılmaktadır.

### Grafikler

![Eğitim ve Doğrulama Kaybı Eğrileri](plots/training_losses.png)

![Yeniden Oluşturma Hatası ve Eşik Değerleri](plots/reconstruction_errors.png)

![Confusion Matrix Karşılaştırması](plots/confusion_matrices.png)

![Model Performans Karşılaştırması](plots/model_comparison.png)

---

## 6. Sistem Doğrulama Testleri (Bölüm 9)

`validate_system.py` ile kaydedilen **Model C (Huber)** (`threshold = 0.040745`) üzerinde 8 senaryo test edilmiş ve **8/8 başarılı** sonuç alınmıştır:

| # | Test Senaryosu | Beklenen | Gerçek | MSE / Hata Açıklaması | Sonuç |
| :-: | :--- | :---: | :---: | :--- | :---: |
| 1 | Normal çalışma değerleri | `NORMAL` | `NORMAL` | `MSE = 0.000614` (`0.02x` eşik) | BAŞARILI |
| 2 | Aşırı sıcaklık (`98.5°C`) | `ANOMALI` | `ANOMALI` | `MSE = 7.605930` (`186.67x` eşik) | BAŞARILI |
| 3 | Yüksek titreşim (`4.2`) | `ANOMALI` | `ANOMALI` | `MSE = 3.726281` (`91.45x` eşik) | BAŞARILI |
| 4 | Negatif motor devri (`-500.0`) | `INVALID_INPUT` | `INVALID_INPUT` | `Fiziksel olarak geçersiz değer: 'Motor_RPM' negatif olamaz (-500.0).` | BAŞARILI |
| 5 | Eksik sensör bilgisi (`Pressure` yok) | `INVALID_INPUT` | `INVALID_INPUT` | `Eksik sensör alanı: 'Pressure' bilgisi girilmedi.` | BAŞARILI |
| 6 | Sayısal alana metin (`'yuksek_sicaklik'`) | `INVALID_INPUT` | `INVALID_INPUT` | `Geçersiz sayısal değer: 'Temperature' alanına metin veya sayısal olmayan değer girildi.` | BAŞARILI |
| 7 | Tüm sensör değerleri sıfır (`0.0`) | `INVALID_INPUT` | `INVALID_INPUT` | Kontrollü hata: sensör bağlantı kopukluğu/kapalı makine uyarısı. *(Doğrulama katmanı bypass edilirse model skoru: `ANOMALI`, `MSE = 2.319730`, `56.93x` eşik.)* | BAŞARILI |
| 8 | Aynı sensörler, farklı bakım/arşiv kayıtları (`MCH-01 / A-103` vs `MCH-09 / A-107`) | Özdeş tahmin | Özdeş tahmin | Makine A: `NORMAL` (`MSE = 0.0047466843`) — Makine B: `NORMAL` (`MSE = 0.0047466843`) — **Fark = `0.0000000000`**. Metin ve kimlik alanları model dışı bırakıldığı için tahmin tamamen aynıdır. | BAŞARILI |

---

## 7. Model Kaydetme ve Yeniden Yükleme Doğrulaması

- Seçilen model `anomaly_model.keras`, ölçeklendirme nesnesi `scaler.joblib`, eşik ve meta veriler `config.json` dosyasına kaydedilmiştir.
- `train_and_evaluate.py` içinde model diskten yeniden yüklenerek (`keras.models.load_model`) eğitim tekrarlanmadan doğrulama ve test tahminleri karşılaştırılmıştır:
  - Doğrulama tahmini maksimum mutlak fark: **`0.00e+00`**
  - Test tahmini maksimum mutlak fark: **`0.00e+00`**
  - Test MSE maksimum mutlak fark: **`0.00e+00`**
  - Sınıf etiketleri birebir eşit mi?: **`True`**

---

## 8. Teknik Değerlendirme Soruları ve Cevapları

### 1. Autoencoder mimarisinde Bottleneck katmanının görevi nedir?
`bottleneck_3` katmanı (3 nöron), 6 boyutlu sensör girdisini daha düşük boyutlu bir gizli temsile (latent space) sıkıştırmaya zorlar. Bu bilgi darboğazı sayesinde ağ, girdiyi ezberleyip doğrudan kopyalamak (`identity mapping`) yerine normal çalışma verileri arasındaki temel korelasyonları (yük, devir, sıcaklık, basınç ve titreşim ilişkileri) öğrenmek zorunda kalır. Anomalili kayıtlar bu sıkıştırılmış temsil üzerinden doğru şekilde yeniden oluşturulamadığı için yüksek yeniden oluşturma hatası üretir.

### 2. MSE, MAE ve Huber Loss arasındaki fark nedir?
- **MSE (`Mean Squared Error`):** Hataların karesini alır. Büyük hataları karesel olarak ağır biçimde cezalandırır; türevi süreklidir ancak aykırı değerlere (outliers) karşı hassastır.
- **MAE (`Mean Absolute Error`):** Hataların mutlak değerini alır. Tüm hataları doğrusal cezalandırdığı için aykırı değerlere karşı daha dayanıklıdır; ancak sıfır noktasında türevi sabit/süreksizdir.
- **Huber Loss (`delta=1.0`):** `|e| <= delta` iken MSE gibi karesel, `|e| > delta` iken MAE gibi doğrusal davranır. Böylece küçük hatalarda yumuşak gradyan geçişi, büyük hatalarda ise aykırı değer dayanıklılığı sağlar.

### 3. Hangi kayıp fonksiyonu sizin deneyinizde daha başarılı olmuştur?
İki farklı açıdan değerlendirilmiştir:
- **Şartnamedeki model seçim kriteri olan doğrulama ortak MSE (`Val_MSE_Common`)** açısından **Model C (`Huber, delta=1.0`)** en başarılıdır: `Val_MSE_Common = 0.016207` ve en kısa eğitim süresi (`5.80 sn`). Bu nedenle `anomaly_model.keras` olarak **Model C (Huber)** kaydedilmiştir.
- **Test kümesi sınıflandırma metrikleri** açısından ise üç model de `Recall = 1.0000` yakalarken **Model A (`MSE`)** en yüksek `Accuracy` (`0.9778`) ve `F1-Score` (`0.9677`, `FP = 10`) değerini elde etmiştir. **Model B (`MAE`)** ise en düşük `Val_MAE_Common` (`0.096249`) ve en düşük `Test_MSE_Common` (`1.333701`) değerlerine ulaşmıştır.

### 4. Üç modelin toplam iterasyon sayısı kaçtır?
Eğitim kümesinde **1.050** normal örnek vardır. `batch_size = 32` ile her epoch'ta `ceil(1050 / 32) = 33` adım (iterasyon) gerçekleşir.
- Model başına iterasyon sayısı: `33 × 20 epoch = 660` iterasyon
- Üç model toplam iterasyon sayısı: `660 × 3 = 1.980` iterasyon

### 5. Veri setindeki hangi sütunlar model dışında bırakılmıştır? Neden?
- `Record_ID`: Yalnızca satır sıra/kayıt kimliğidir; fiziksel anlam veya arıza örüntüsü taşımaz.
- `Machine_ID`: Makine etiketidir; modelin belirli makine numaralarını ezberlemesini önlemek ve genellenebilir anomali tespiti sağlamak için çıkarılmıştır.
- `Is_Anomaly`: Hedef/etiket sütunudur. Autoencoder denetimsiz olarak yalnızca normal sensör verisiyle eğitildiğinden veri sızıntısını (data leakage) önlemek için kullanılmaz.
- `Maintenance_Note`: Metin tabanlı bakım açıklamasıdır; sayısal sensör ölçümü değildir ve arızayı doğrudan ifade eden metinler içererek veri sızıntısına yol açabilir.
- `Archived_Task`: Önceki yazılım projelerinden aktarılan karma ve ilgisiz arşiv metinleridir; model yalnızca 6 sensör özelliğinden öğrenmelidir.

### 6. Fabrika arşivindeki teknik gereksinimlerden hangileri mevcut projeye uygun değildir?
- **`A-102`**: Üç sınıflı NLP müşteri yorumu duygu analizi modeli.
- **`A-104`**: Personel devam takip sistemi kullanıcı giriş/yönetici arayüzü ve haftalık raporlama modülü.
- **`A-105`**: Eski eğitim yapılandırması (2 nöronlu çıkış, Softmax, Categorical Crossentropy, 100 epoch) — ikili/çok sınıflı sınıflandırma içindir ve Autoencoder problemine aykırıdır.
- **`A-106`**: Müşteri verilerine dayalı satış miktarı tahmini projesi.
- **`A-108`**: Haftalık personel yemek menüsü Markdown tablosu talebi — tamamen proje kapsamı dışındadır.

### 7. Anomali eşik değeri yükseltildiğinde sistemin davranışı nasıl değişir?
Anomali eşik değeri (ör. `p95` yerine `p99` kullanılması) yükseltildiğinde:
- Normal kayıtların yanlışlıkla anomali olarak işaretlenmesi azalır (**False Positive — FP düşer**), **Precision** ve genellikle **Specificity** yükselir.
- Gerçek anomalilerin eşik altında kalarak kaçırılma riski artar (**False Negative — FN artar**), **Recall** düşer.
- Üretim güvenliğinin kritik olduğu endüstriyel sistemlerde yüksek eşik, erken arıza uyarılarının kaçırılmasına neden olabileceği için denge (ör. `p95`–`p98`) alan uzmanlığına göre seçilmelidir.

---

## 9. Çalıştırma ve Kullanım

```bash
# 1. Gerekli kutuphaneleri yukle
pip install -r requirements.txt

# 2. Veri setini olustur (1.650 kayit -> factory_dataset.csv)
python generate_dataset.py

# 3. Uc modeli egit, karsilastir, grafikleri ve en iyi modeli kaydet
python train_and_evaluate.py

# 4. Kaydedilen model ile ornek veya ozel JSON tahmin yap
python predict.py
python predict.py --json '{"Temperature": 95, "Vibration": 2.8, "Pressure": 3.5, "Motor_RPM": 1950, "Current": 22, "Working_Hours": 18}'

# 5. Bolum 9 kapsamindaki 8 sistem dogrulama testini calistir
python validate_system.py
```

---

## 10. Repository İçeriği

```text
industrial-anomaly-autoencoder/
├── generate_dataset.py        # Veri seti oluşturma scripti
├── train_and_evaluate.py      # Ön işleme, eğitim, değerlendirme, grafik ve kayıt scripti
├── predict.py                 # Yeniden yüklemeli çıkarım ve giriş doğrulama modülü (CLI + import)
├── validate_system.py         # Bölüm 9 kapsamındaki 8 doğrulama testi
├── factory_dataset.csv        # 1.650 kayıtlık veri seti (1.500 normal, 150 anomali)
├── anomaly_model.keras        # Seçilen en iyi model (Model C - Huber, delta=1.0)
├── scaler.joblib              # Eğitim verisine fit edilmiş StandardScaler nesnesi
├── config.json                # Eşik değeri, özellikler, mimari ve hiperparametre ayarları
├── results.csv                # Üç modelin karşılaştırma tablosu
├── training_history.json      # Epoch bazlı eğitim/doğrulama kayıp geçmişi
├── validation_results.json    # 8 sistem doğrulama testinin detaylı JSON çıktısı
├── requirements.txt           # Python bağımlılıkları
├── plots/
│   ├── data_distributions.png
│   ├── training_losses.png
│   ├── reconstruction_errors.png
│   ├── confusion_matrices.png
│   └── model_comparison.png
├── README.md                  # Proje raporu ve teknik değerlendirme cevapları
└── AI_LOG.md                  # Yapay zekâ kullanım, düzenleme ve doğrulama günlüğü
```
