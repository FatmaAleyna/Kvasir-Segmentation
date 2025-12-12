# Veri Seti Dizini

Bu dizin Kvasir-SEG veri setini içermelidir.

## İndirme Talimatları

1. Kaggle veri seti sayfasını ziyaret edin:
   https://www.kaggle.com/datasets/fkarimovv/kvasir-seg

2. Veri setini indirin (Kaggle hesabı gerekir)

3. Veri setini aşağıdaki yapıyla buraya çıkarın:

```
data/
└── Kvasir-SEG/
    ├── images/
    │   ├── cju0q.jpg
    │   ├── cju0r.jpg
    │   └── ... (toplam 1000 görüntü)
    └── masks/
        ├── cju0q.jpg
        ├── cju0r.jpg
        └── ... (toplam 1000 maske)
```

## Veri Seti Bilgileri

- **İsim:** Kvasir-SEG
- **Boyut:** Gerçek zemin maskeleriyle 1000 polip görüntüsü
- **Görüntü Formatı:** JPG
- **Görüntü Boyutu:** Değişken (eğitim sırasında 256x256'ya yeniden boyutlandırılacak)
- **Görev:** Kolonoskopi görüntülerinde poliplerin semantik segmentasyonu

## Alıntı

Bu veri setini kullanırsanız, lütfen alıntı yapın:

```
@inproceedings{jha2020kvasir,
  title={Kvasir-seg: A segmented polyp dataset},
  author={Jha, Debesh and Smedsrud, Pia H and Riegler, Michael A and Halvorsen, P{\aa}l and others},
  booktitle={International Conference on Multimedia Modeling},
  pages={451--462},
  year={2020},
  organization={Springer}
}
```

## Not

Veri seti boyutu nedeniyle bu repository'ye DAHİL DEĞİLDİR. Kaggle'dan ayrıca indirmeniz gerekmektedir.