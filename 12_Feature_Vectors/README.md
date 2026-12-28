# Öznitelik Vektörü Oluşturma

C++17 ve OpenCV 4 ile [kahve fotoğrafından](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coffee) dört bölge seçtim. A ve B masanın iki farklı bölgesi, C fincanın içi, D kaşık ve tabağın bir kısmı. [Bölge koordinatlarını](data/regions.csv) x, y, genişlik ve yükseklik olarak kaydettim.

## Çalıştırma

```bash
g++ -std=c++17 -O2 main.cpp -o vectors $(pkg-config --cflags --libs opencv4)
./vectors
```

## Öznitelikler

- Her bölgeyi 128×128 piksele getirdim. RGB kanallarını sekizer aralığa ayırarak 8×8×8 = 512 elemanlı ortak [renk histogramı](outputs/color.csv) oluşturdum.
- [LBP histogramı](outputs/lbp.csv) sekiz komşudan üretilen 256 kodun dağılımını gösteriyor. [HOG](outputs/hog.csv) için 8×8 piksel hücreler, 2×2 hücrelik örtüşen bloklar ve 9 yön kullandım. 15×15 bloktan 8.100 değer çıktı.
- Üç vektörü ayrı ayrı L2 normuna böldüm. Renk, LBP ve HOG sırasıyla birleştirip tekrar normalize ettim. [Birleşik vektörün](outputs/vectors.csv) her satırında bölge kimliğinden sonra 8.868 sayı var. Ek olarak [16 aralıklı gri seviye histogramını](outputs/gray.csv) ayrı tuttum.

## Karşılaştırma

[Öklid uzaklığını](vectors.hpp) eleman farklarının karelerini toplayıp karekökünü alarak hesapladım. Küçük değer daha yakın iki vektör anlamına geliyor. Sonuçları OpenCV ile kontrol ettim.

- HOG’a göre en yakın iki bölge A ve B oldu (0,6955). İkisinde de ahşabın çapraz çizgileri var.
- Birleşik vektörde B–D (0,9364) ile A–C (0,9367) birbirine çok yakın çıktı. B–D çiftinin LBP uzaklığı en düşük olsa da renkleri belirgin biçimde farklı. Bu örnekte en yakın vektör her zaman aynı malzemeyi göstermiyor.
