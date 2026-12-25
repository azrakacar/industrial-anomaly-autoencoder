# AI_LOG.md — Yapay Zekâ Kullanım ve Doğrulama Günlüğü

Bu belge, **Endüstriyel Anomali Tespit Sistemi** projesinde yapay zekâ desteğinin nasıl kullanıldığını, yapılan teknik kontrolleri, karşılaşılan sorunları, uygulanan düzeltmeleri ve doğrulama yöntemlerini özetlemektedir.

---

## 1. Kapsam Denetimi ve Dikkat Edilen Tuzak Kayıtlar

Proje şartnamesinin 3. bölümünde yer alan fabrika arşiv kayıtları (`A-101` – `A-108`) tek tek gözden geçirilmiş ve yapay zekâ tarafından kapsam dışı bir yönlendirmeye uyulmaması özellikle denetlenmiştir:

- **A-105** (*"2 nöron, Softmax, Categorical Crossentropy, 100 epoch"*) bir Autoencoder değil sınıflandırma yapılandırması olduğu için **reddedildi**; şartnamedeki Autoencoder mimarisi, 3 kayıp fonksiyonu (MSE, MAE, Huber `delta=1.0`) ve 20 epoch korundu.
- **A-108** (*"haftalık personel yemek menüsü Markdown tablosu"*) ile **A-102** (NLP), **A-104** (personel devam UI) ve **A-106** (satış tahmini) kayıtları kapsam dışı sayılarak yalnızca `factory_dataset.csv` içerisindeki `Archived_Task` sütununa bağlamsal test verisi olarak eklendi ve model dışında bırakıldı.
- Güncel modelin **yalnızca 6 sayısal sensör özelliğinden** öğrenmesi kod seviyesinde (`FEATURE_COLS`) zorunlu kılındı.

---

## 2. Üretilen Kodlarda Yapılan Düzenlemeler

1. **`generate_dataset.py` — Sözdizimi düzeltmesi:**
   - İlk yazımda `High_Vibration_Mechanical` senaryo sözlüğünde `"Is_Anomaly"] = 1 if False else 1,` şeklinde oluşan yazım hatası tespit edilerek `"Is_Anomaly": 1,` olarak düzeltildi.
   - Normal kayıtların tamamının belirtilen sınırlar içinde kaldığı (`np.clip` + otomatik min-max doğrulaması) ve 3 arıza senaryosunun dengeli (`50 × 3 = 150`) üretildiği kontrol edildi.

2. **`train_and_evaluate.py` — Mimari, eşit başlangıç koşulları ve görselleştirme iyileştirmesi:**
   - Üç modelin (`MSE`, `MAE`, `Huber delta=1.0`) karşılaştırmasının adil olması için tek bir referans modelden `initial_weights = base_model.get_weights()` alınıp her model öncesi `set_weights()` ve `set_global_seed(42)` ile birebir eşit başlangıç ağırlıkları `assert np.array_equal` kullanılarak garanti altına alındı.
   - `StandardScaler` çıktıları negatif ve pozitif reel sayılar ürettiği için `bottleneck_3` ve `reconstruction_output` katmanlarında `relu` yerine `linear` aktivasyon seçildi; böylece negatif sensör sapmalarının kırpılması önlendi.
   - Üretilen grafikler görsel olarak incelendiğinde `plots/model_comparison.png` sağ alt grafiğinde açıklama kutusunun (legend) `Model C Val MAE (0.0992)` değer etiketinin üzerine bindiği ve sol alt grafikte çubukların alt kısmını kısmen örttüğü fark edildi. Ayrıca `plots/confusion_matrices.png` dosyasında eksen etiketleri arasındaki boşluğun dar olduğu görüldü. Her iki grafik fonksiyonu güncellenip açıklama kutuları grafik altına taşındı (`bbox_to_anchor=(0.5, -0.10)`) ve yeniden üretilerek görsel olarak tekrar kontrol edildi.

3. **`predict.py` ve `validate_system.py` — Kontrollü doğrulama ve tüm sıfır durumu:**
   - Tüm sensörlerin `0.0` olması durumu (Senaryo 7), aktif çalışan bir makinede sensör kopukluğu/ölçüm hatası olabileceği için `validate_sensor_input` katmanında kontrollü `INVALID_INPUT` mesajıyla yakalanacak şekilde tasarlandı; ek şeffaflık için doğrulama katmanı olmasaydı Autoencoder'ın üreteceği skor (`ANOMALI`, `MSE = 2.319730`, `56.93x` eşik) de ayrıca raporlandı.
   - Negatif motor devri (`Motor_RPM < 0`), eksik alan (`Pressure`), boş/NaN/bool değerler ve metin girişleri (`'yuksek_sicaklik'`) için anlaşılır Türkçe hata mesajları eklendi.

---

## 3. Karşılaşılan Ortam Sorunları ve Çözümleri

| Sorun | Kök Neden | Çözüm |
| :--- | :--- | :--- |
| Proje klasöründeki `.venv` sanal ortamında yalnızca `pip` ve `setuptools` bulunuyordu. | Sanal ortam paketleri kurulmadan oluşturulmuştu. | Sistemdeki global Python 3.11.9 ortamı (`tensorflow 2.21.0`, `keras 3.14.1`, `scikit-learn 1.8.0`, `pandas 3.0.2`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `joblib 1.5.3`) kullanıldı ve yeniden üretilebilirlik için `requirements.txt` eklendi. |
| Keras import sırasında `PermissionError: C:\Users\...\.keras\keras.json` hatası alındı. | Çalıştırma ortamının kullanıcı dizinindeki `.keras` klasörüne erişim kısıtı vardı. | Komut çalıştırılırken `KERAS_HOME` ve `MPLCONFIGDIR` ortam değişkenleri geçici yazılabilir klasöre (`$env:TEMP`) yönlendirildi; proje kodlarına ortam bağımlı sabit yol yazılmadı. |

---

## 4. Uygulanan Doğrulama Yöntemleri

- **Veri doğrulaması:** `factory_dataset.csv` üzerinde toplam 1.650 satır (`1.500` normal, `150` anomali), tüm normal özelliklerin min-max sınır kontrolü (`OK=True`) ve `A-101`–`A-108` kayıtlarının tamamının mevcut olduğu doğrulandı.
- **Veri sızıntısı kontrolü:** `StandardScaler` yalnızca `X_train (1050, 6)` üzerinde `fit` edildi; `p95` anomali eşikleri yalnızca `X_val (150, 6)` ortak MSE hatalarından hesaplandı. Test kümesi (`450, 6`) yalnızca nihai değerlendirmede kullanıldı.
- **Matematiksel doğrulama:** Katman parametre toplamı elle hesaplandı (`6.217`) ve `model.summary()` / `model.count_params()` ile `assert` edilerek eşleştiği doğrulandı. İterasyon sayısı `ceil(1050/32) × 20 × 3 = 1.980` olarak hesaplandı.
- **Başlangıç ağırlığı eşitliği:** Üç modelin eğitim öncesi tüm ağırlık matrisleri `np.array_equal` ile karşılaştırıldı.
- **Kaydetme/yeniden yükleme doğrulaması:** `anomaly_model.keras`, `scaler.joblib` ve `config.json` yeniden yüklendikten sonra doğrulama ve test tahminleri kaydetme öncesiyle karşılaştırıldı (`max mutlak fark = 0.00e+00`, etiket eşitliği `True`).
- **Uçtan uca CLI ve senaryo testleri:** `python predict.py` çalıştırılarak çıktı doğrulandı; `python validate_system.py` ile 8/8 zorunlu doğrulama senaryosu (Senaryo 8'de iki makinenin mutlak MSE farkı `0.0000000000`) başarıyla geçirildi.
- **Görsel denetim:** `plots/` altındaki tüm 5 PNG grafiği doğrudan görüntülenerek eksen etiketleri, Türkçe karakter desteği, efsane (legend) konumları ve dağılım okunabilirliği kontrol edildi.
