# Nesne sınıflandırma sonuçları

**Doğrusal SVM**, üç öznitelik birlikte kullanıldığında 147 test fotoğrafından **137** tanesini doğru sınıflandırdı (**%93,20**).

## Model seçimi

Uçak, motosiklet, saat ve bonsai sınıflarının her birini 70 eğitim ve 30 test örneğine ayırdım. Kelebek sınıfında 64 eğitim ve 27 test örneği var. Tohum 42. Her fotoğrafın tamamını 128×128 piksele ölçekledim.

İlk aşamada 275 örnekle eğitim yaptım. Kalan 69 eğitim örneğindeki doğrulukla model seçtim. SVM için OpenCV trainAuto ile üç katlı çapraz doğrulama kullandım. C ve RBF için γ adayları 0,1, 1 ve 10 idi. Doğrusal çekirdekte γ kullanılmıyor. RTrees için en fazla 16 seviye ve 100 ağaç kullandım.

Sonra bütün modelleri her öznitelik grubu için 344 örnekte yeniden eğittim. Test görüntülerini ancak modelleri kaydettikten sonra okudum. Tahminleri OpenCV 4.6.0 ile modelleri diskten yükleyerek aldım.

## Birleşik vektörle karşılaştırma

| Yöntem | Doğrulama | Test | Test doğruluğu |
|:--|--:|--:|--:|
| Doğrusal SVM | 64/69 | 137/147 | %93,20 |
| RBF SVM | 61/69 | 135/147 | %91,84 |
| RTrees | 63/69 | 131/147 | %89,12 |
| Kendi k-NN kodum  ·  k = 1 | 47/69 | 110/147 | %74,83 |
| Kendi k-NN kodum  ·  k = 3 | 47/69 | 108/147 | %73,47 |
| Kendi k-NN kodum  ·  k = 5 | 47/69 | 104/147 | %70,75 |
| OpenCV k-NN  ·  k = 1 | 47/69 | 110/147 | %74,83 |
| OpenCV k-NN  ·  k = 3 | 47/69 | 108/147 | %73,47 |
| OpenCV k-NN  ·  k = 5 | 47/69 | 104/147 | %70,75 |

k = 1, 3 ve 5 için kendi k-NN kodum ile OpenCV her test fotoğrafında aynı sınıfı tahmin etti. Oylar eşitse küçük sınıf numarasını seçtim.

![Dokuz karışıklık matrisi](confusion.png)

## Özniteliklerin etkisi · Doğrusal SVM

| Öznitelik | Boyut | Doğru | Test doğruluğu |
|:--|--:|--:|--:|
| Renk | 512 | 77/147 | %52,38 |
| LBP | 256 | 91/147 | %61,90 |
| HOG | 8100 | 135/147 | %91,84 |
| Renk + LBP + HOG | 8868 | 137/147 | %93,20 |

Birleşik vektör ile yalnız HOG arasındaki doğru sayısı farkı +2. Bu fark tek bir veri bölünmesine ait.

## Hata incelemesi · 10 yanlış tahmin

Soldaki etiket gerçek sınıfı, sağdaki tahmini gösteriyor. Aşağıdaki olası nedenler fotoğraflardaki görsel ipuçlarına dayanıyor. Etkilerini sınamak için aynı bölünmede yalnız nesne çevresini kırparak deneyi tekrarlamak gerekir.

![Yanlış tahminler](errors.png)

1. **[Saat → Kelebek](../data/watch/image_0184.jpg)** — Kadran solda kalıyor. Metal kayıştaki tekrarlanan parlak kenarlar, kanat üzerindeki desenlere benzeyebilir.
2. **[Kelebek → Bonsai](../data/butterfly/image_0026.jpg)** — Çiçeğin sapı, üstündeki kanatlarla birlikte ince bir gövde ve geniş bir ağaç tepesi görünümü oluşturuyor.
3. **[Saat → Kelebek](../data/watch/image_0109.jpg)** — Küçük dikdörtgen kadranın üstündeki denizyıldızı ve desenli kayış, saatten daha belirgin kenarlar oluşturuyor.
4. **[Kelebek → Saat](../data/butterfly/image_0061.jpg)** — Çizimdeki ince çizgiler açık ve düz zeminde merkezden dışarı uzanıyor. Bunlar saat ibrelerine benzeyebilir.
5. **[Kelebek → Saat](../data/butterfly/image_0046.jpg)** — Çizimin çevresindeki geometrik çerçeve ve merkezden çıkan doğrular, kadrandaki bölmelere benziyor.
6. **[Uçak → Kelebek](../data/airplanes/image_0355.jpg)** — Uçağın gövdesi ağaçlarla benzer tonda. Duman alt sınırı örtüyor ve iki yana açılan kanatlar daha belirgin kalıyor.
7. **[Bonsai → Kelebek](../data/bonsai/image_0028.jpg)** — Çiçek desenli örtü görüntünün büyük bölümünü kaplıyor. Örtünün renk ve dokusu ağacın siluetini ayırt etmeyi zorlaştırabilir.
8. **[Kelebek → Bonsai](../data/butterfly/image_0038.jpg)** — Geniş yeşil yapraklar görüntüye hâkim. Üstteki kelebeğin çevresinde bonsai örneklerindeki gibi yoğun bitki dokusu var.
9. **[Saat → Bonsai](../data/watch/image_0085.jpg)** — Saat, geniş ve açık renkli bir alanın ortasında kalıyor. Kadrandaki ayrıntılar küçültme sırasında kaybolabilir.
10. **[Saat → Bonsai](../data/watch/image_0007.jpg)** — Koyu zemin ve eğik kutu görüntünün çoğunu kaplıyor. Küçük, parlak kadranın içindeki çizgiler zor seçiliyor.

[Doğruluklar](accuracy.csv) · [Tüm matrisler](confusion.csv) · [SVM parametreleri](params.csv) · [Tahminler](predictions.csv) · [Veri kaynağı ve lisans](../README.md)
