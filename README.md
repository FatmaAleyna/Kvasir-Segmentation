# Kvasir-Segmentation: U-Net ile Polip Segmentasyonu

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
MobileNetV2 omurgalı U-Net mimarisi kullanarak kolonoskopi görüntülerinde otomatik polip tespiti ve segmentasyonu için tıbbi görüntü işleme projesi.
## 📋 İçindekiler

- [Genel Bakış](#-genel-bakış)
- [Veri Seti](#-veri-seti)
- [Model Mimarisi](#️-model-mimarisi)
- [Sonuçlar](#-sonuçlar)
- [Kurulum](#-kurulum)
- [Kullanım](#-kullanım)
- [Proje Yapısı](#-proje-yapısı)
- [Teknik Detaylar](#-teknik-detaylar)
- [Lisans](#-lisans)

## 🔍 Genel Bakış
Bu proje, derin öğrenme kullanarak otomatik polip segmentasyon sistemi geliştirmektedir. Poliplerin erken tespiti kolorektal kanserin önlenmesi için kritik öneme sahiptir ve otomatik segmentasyon, tıp profesyonellerinin polipleri daha verimli bir şekilde tanımlamasına ve analiz etmesine yardımcı olabilir.
### Ana Özellikler

- MobileNetV2 kodlayıcılı U-Net mimarisi
- Transfer öğrenme için ImageNet üzerinde ön-eğitilmiş
- Aşırı öğrenmeyi önlemek için agresif veri artırma
- Dengesiz segmentasyon için birleşik BCE + Dice Loss
- Doğrulama setinde %86+ Dice Katsayısı başarımı

## 📊 Veri Seti
Bu proje, 1000 polip görüntüsü ve bunlara karşılık gelen gerçek zemin maskelerini içeren Kvasir-SEG veri setini kullanmaktadır.
**Veri Seti Linki:** [Kaggle'da Kvasir-SEG](https://www.kaggle.com/datasets/fkarimovv/kvasir-seg)

### Veri Seti Yapısı
```
Kvasir-SEG/
├── images/         # 1000 kolonoskopi görüntüsü
└── masks/          # 1000 karşılık gelen gerçek zemin maskesi
```

### İndirme Talimatları

1. Veri setini Kaggle'dan indirin
2. `data/Kvasir-SEG/` dizinine çıkarın
3. Yapının yukarıdaki ile eşleştiğini doğrulayın

## 🏗️ Model Mimarisi
**Mimari:** MobileNetV2 Kodlayıcılı U-Net

### Neden U-Net?

- Tıbbi görüntü segmentasyonu için mükemmel
- Kodlayıcı-kod çözücü yapısı hem yerel hem de global özellikleri yakalar
- Atlama bağlantıları ince taneli detayları korur

### Neden MobileNetV2?

- Hafif ve verimli (~2-3M parametre)
- ImageNet üzerinde ön-eğitilmiş (transfer öğrenme)
- Kaynak kısıtlı ortamlarda dağıtım için uygun

### Ana Bileşenler

- **Kodlayıcı:** MobileNetV2 (ImageNet üzerinde ön-eğitilmiş)
- **Kod Çözücü:** Batch normalizasyon ile U-Net kod çözücü
- **Kayıp Fonksiyonu:** BCE + Dice Loss (dengesiz segmentasyon için optimal)
- **Optimizer:** 1e-5 öğrenme hızıyla Adam
- **Metrikler:** Dice Katsayısı, IoU, İkili Doğruluk

## 📈 Sonuçlar

| Metrik | Skor |
|--------|------|
| Dice Katsayısı | %86.04 |
| IoU (Jaccard) | %75.48 |
| İkili Doğruluk | %97.83 |

### Örnek Tahminler
Örnek tahminler `results/sample_masks/` dizininde mevcuttur.
## 🚀 Kurulum

### Ön Gereksinimler

- Python 3.8 veya üzeri
- Eğitim için GPU önerilir (CUDA uyumlu)

### Kurulum Adımları

1. **Repository'yi klonlayın**
```bash
git clone https://github.com/kullaniciadi/Kvasir-Segmentation.git
cd Kvasir-Segmentation
```

2. **Sanal ortam oluşturun (önerilir)**
```bash
python -m venv venv
source venv/bin/activate  # Windows'ta: venv\Scripts\activate
```

3. **Bağımlılıkları yükleyin**
```bash
pip install -r requirements.txt
```

4. **Veri setini indirin**
   - Kaggle'dan indirin: https://www.kaggle.com/datasets/fkarimovv/kvasir-seg
   - `data/Kvasir-SEG/` dizinine çıkarın

## 💻 Kullanım

### Eğitim
Varsayılan parametrelerle modeli eğitin:
```bash
python src/train.py
```

Özel eğitim parametreleri:
```bash
python src/train.py --batch-size 16 --epochs 100 --model-path models/modelim.keras
```

**Argümanlar:**
- `--batch-size`: Batch boyutu (varsayılan: 8)
- `--epochs`: Epoch sayısı (varsayılan: 100)
- `--model-path`: Modeli kaydetme yolu (varsayılan: models/best_model.keras)

### Değerlendirme
Eğitilmiş modeli doğrulama setinde değerlendirin:
```bash
python src/evaluate.py
```

Özel değerlendirme:
```bash
python src/evaluate.py --model-path models/best_model.keras
```

### Tahmin
Örnek tahminler oluşturun:
```bash
python src/inference.py --num-samples 10
```

**Argümanlar:**
- `--num-samples`: Görselleştirilecek örnek sayısı (varsayılan: 5)
- `--model-path`: Eğitilmiş model yolu
- `--output-dir`: Tahminleri kaydetme dizini (varsayılan: results/sample_masks/)
- `--threshold`: Tahmin eşiği (varsayılan: 0.5)

## 📁 Proje Yapısı
```
Kvasir-Segmentation/
├── src/
│   ├── __init__.py           # Paket başlatma
│   ├── config.py             # Yapılandırma ve hiperparametreler
│   ├── data_loader.py        # Veri yükleme ve artırma
│   ├── metrics.py            # Özel metrikler ve kayıp fonksiyonları
│   ├── model.py              # U-Net model tanımı
│   ├── train.py              # Eğitim scripti
│   ├── evaluate.py           # Değerlendirme scripti
│   └── inference.py          # Tahmin ve görselleştirme
├── data/
│   └── README.md             # Veri seti indirme talimatları
├── models/
│   └── .gitkeep              # Eğitilmiş modeller için placeholder
├── notebooks/
│   └── Kvasir.ipynb          # Orijinal Colab notebook
├── results/
│   └── sample_masks/         # Örnek tahmin görselleştirmeleri
├── docs/
│   └── Kvasir_Projesi.docx   # Proje raporu
├── .gitignore                # Git ignore dosyası
├── requirements.txt          # Python bağımlılıkları
├── LICENSE                   # MIT Lisansı
└── README.md                 # Bu dosya
```
## 🔧 Teknik Detaylar

### Veri Ön İşleme

- **Yeniden Boyutlandırma:** Tüm görüntüler 256×256'ya yeniden boyutlandırılır
- **Normalizasyon:** Piksel değerleri [0, 1] aralığına normalize edilir
- **İkili Maskeler:** Gerçek zemin ikili formata (0 veya 1) dönüştürülür

### Veri Artırma
Yalnızca eğitim verisine uygulanır:

- Yatay çevirme (p=0.5)
- Dikey çevirme (p=0.5)
- Döndürme (±35°, p=0.7)
- Elastik dönüşüm (p=0.5)

### Eğitim Stratejisi

- **Eğitim/Doğrulama Ayrımı:** 80/20 (800/200 görüntü)
- **Batch Boyutu:** 8
- **Öğrenme Hızı:** 1e-5 (stabilite için çok yavaş)
- **Erken Durdurma:** 20 epoch sabır
- **Checkpoint:** Doğrulama Dice skoruna göre en iyi modeli kaydeder

### Kayıp Fonksiyonu
```python
Birleşik Kayıp = Binary Cross-Entropy + Dice Loss
```

- **BCE:** Piksel bazında sınıflandırma doğruluğu
- **Dice Loss:** Segmentasyon kalitesi için örtüşme tabanlı metrik
- **Faydalar:** Sınıf dengesizliğini etkili bir şekilde ele alır

### Metrikler

- **Dice Katsayısı:** Segmentasyon kalitesi için birincil metrik
- **IoU (Jaccard İndeksi):** Alternatif örtüşme metriği
- **İkili Doğruluk:** Piksel bazında sınıflandırma doğruluğu

## 📚 Kaynaklar

- **U-Net Makalesi:** [Ronneberger ve ark., 2015](https://arxiv.org/abs/1505.04597)
- **MobileNetV2:** [Sandler ve ark., 2018](https://arxiv.org/abs/1801.04381)
- **Kvasir-SEG Veri Seti:** [Jha ve ark., 2020](https://arxiv.org/abs/1911.07069)

## 🙏 Teşekkürler

- **Veri Seti:** Jha ve arkadaşları tarafından Kvasir-SEG veri seti
- **Framework:** TensorFlow ve Keras
- **Segmentasyon Modelleri:** [qubvel/segmentation_models](https://github.com/qubvel/segmentation_models)
- **Artırma:** [Albumentations](https://github.com/albumentations-team/albumentations) kütüphanesi

## 📝 Lisans
Bu proje MIT Lisansı altında lisanslanmıştır - detaylar için [LICENSE](LICENSE) dosyasına bakın.

## 👤 Yazar
**Gökhan**
- Bilgisayar Mühendisliği Öğrencisi
- Yazılım Geliştirici

## 🤝 Katkıda Bulunma
Katkılar, sorunlar ve özellik istekleri hoş karşılanır! Issues sayfasını kontrol edebilirsiniz.

## ⭐ Desteğinizi Gösterin
Bu proje size yardımcı olduysa bir ⭐️ verin!

---

**Not:** Bu proje bir tıbbi görüntü işleme dersi projesi kapsamında geliştirilmiştir. Eğitilmiş model araştırma düzeyinde performans elde etmektedir ve polip segmentasyon görevleri için temel oluşturabilir.