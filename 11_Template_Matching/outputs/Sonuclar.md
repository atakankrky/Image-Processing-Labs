# Şablon eşleştirme sonuçları

OpenCV 5.1.0 ve NumPy 2.4.6. Koordinatlar piksel cinsinden. Cep numaraları sol üstten başlayarak satır satır 1–24, video kareleri ise 0–599 aralığında.

## 1. Fikstür A üzerinde en iyi konum

Haritalarda açık ton daha iyi eşleşmeyi, artı işareti seçilen sol üst köşeyi gösterir. Her haritanın renk aralığı ayrıdır. SQDIFF ailesinde en küçük, diğer dört yöntemde en büyük skor seçildi.

![Altı skor haritası](skorlar.png)

- **SQDIFF** → (66, 396), cep 19, dogru.
- **SQDIFF_NORMED** → (66, 396), cep 19, dogru.
- **CCORR** → (396, 176), cep 10, dogru.
- **CCORR_NORMED** → (66, 286), cep 13, dogru.
- **CCOEFF** → (176, 176), cep 8, dogru.
- **CCOEFF_NORMED** → (66, 396), cep 19, dogru.

Temiz ışıkta altı yöntem de doğru yönlü bir parça buldu. Aynı parçanın birçok kopyası olduğu için farklı cepler geçerli. CCORR ham çarpımları topladığı için parlaklığa duyarlı. CCOEFF ortalamayı çıkarıyor. Normalizasyon kontrast farkının etkisini de azaltıyor.

![Yeşil kutular her yöntemin seçtiği parçayı gösteriyor](konumlar.png)

## 2. Doluluk kontrolü

Önce düz şablonla TM_CCOEFF_NORMED haritasının yerel tepeleri bulundu. NMSBoxes ile örtüşme oranı 0,30’u aşan tekrarlı kutular elendi. Ardından her cepte açı ve merkez deliği kontrol edildi.

**Fikstür A** · 20 doğru, 3 boş, 1 ters/eğik, 0 kusurlu. Cevap anahtarıyla uyum 24/24.

- 9. cepte düz şablon skoru 0.496. Şablon 90° döndürülünce skor 0.982 oldu.

![Fikstür A](fikstur_A.png)

**Fikstür B** · 17 doğru, 4 boş, 2 ters/eğik, 1 kusurlu. Cevap anahtarıyla uyum 24/24.

- 4. cepte düz şablon skoru 0.879. Şablon 6° döndürülünce skor 0.965 oldu.
- 15. cepte düz şablon skoru 0.492. Şablon 35° döndürülünce skor 0.950 oldu.

![Fikstür B](fikstur_B.png)

A’da her iki eşikte de 20 aday kaldı. B’de 0,6 eşiği 19, 0,8 eşiği 18 aday verdi. 23. cepteki deliksiz parçanın skoru 0,683 olduğu için ikinci eşikte elendi. 4. cepteki 6° eğik parçanın skoru 0,879 olduğu için iki eşiği de geçti. Açı kontrolünden sonra 17 doğru parça kaldı. [Cep kayıtları](cepler.csv) · [NMS sonuçları](doluluk.csv)

## 3. NumPy ve OpenCV karşılaştırması

Bir ısınma turundan sonra üç çalıştırmanın ortanca süresi alındı. MAE, iki skor haritasının tüm geçerli konumlarındaki ortalama mutlak farktır. Son sütun seçilen iki konumun Öklid uzaklığıdır.

| Görüntü | Yöntem | NumPy (ms) | OpenCV (ms) | MAE | En büyük fark | Konum farkı (px) |
|---|---|---:|---:|---:|---:|---:|
| A | my_ssd | 51.491 | 13.668 | 0.422 | 4 | 0.0 |
| A | my_ncc | 60.315 | 17.096 | 1.83e-06 | 5.03e-05 | 0.0 |
| B | my_ssd | 51.445 | 19.789 | 0.624 | 4 | 0.0 |
| B | my_ncc | 59.048 | 22.918 | 1.5e-06 | 2.4e-05 | 0.0 |

Kare fark toplamı ile normalize korelasyonun ölçekleri farklı. NumPy 64 bit kayan nokta ile hesaplıyor. OpenCV skor haritası 32 bit olduğu için işlem sırası ve yuvarlama küçük farklar oluşturabiliyor. [Tam ölçümler](sureler.csv)

B’de her iki uygulama da en iyi eşleşmeyi aynı doğru parçada buldu. Işığın etkisini görmek için her cebin en iyi skorunu sıraladım. Referansta 17 doğru yönlü parça var. İlk 17 sırada SSD ile 14, NCC ile 17 doğru parça yer aldı. Bu sıralama yalnızca değerlendirme için kullanıldı.

Örneğin karanlık köşedeki sağlam 19. cep, SSD sıralamasında deliksiz 23. cebin gerisinde kaldı. NCC skorları sırasıyla 0,931 ve 0,683 oldu. NCC pencerenin ortalamasını çıkarıp kontrastı normalize ettiği için yavaş değişen aydınlatmadan daha az etkileniyor. Pencere içindeki sert gölgeler yine de skoru değiştirebilir.

## 4. Konveyörde sayım

Her karede parça merkezleri önceki izlerle eşleştirildi. Bir iz ilk defa x < 480 konumundan x ≥ 480 konumuna geldiğinde sayaç arttı. Cevap dosyaları tahminlerden sonra açıldı. Geçişler ±1 kare toleransla bire bir eşleştirildi.

- [konveyor_kolay videosu](konveyor_kolay_sayim.mp4) · 19 sayım, 19 hedef.
- [konveyor_zor videosu](konveyor_zor_sayim.mp4) · 14 sayım, 14 hedef.

- konveyor_kolay için 419. karede merkez x = 479.8, ölçüm x = 480.0. Referans geçişi 420. karede.
- konveyor_zor için 124. karede merkez x = 479.9, ölçüm x = 480.0. Referans geçişi 125. karede.

Tam piksel koordinatına yuvarlama bu iki geçişi birer kare erkene taşıdı. Sayım değişmedi. [Tüm geçişler](gecisler.csv)

## 5. Zor videoda eşik ve şablon deneyi

| Şablon | Eşik | Sayım | Doğru hedef | Kare pul | Somun | Kaçan hedef |
|---|---:|---:|---:|---:|---:|---:|
| konveyor | 0.5 | 21 | 14 | 4 | 3 | 0 |
| konveyor | 0.6 | 18 | 14 | 4 | 0 | 0 |
| konveyor | 0.7 | 18 | 14 | 4 | 0 | 0 |
| konveyor | 0.8 | 14 | 14 | 0 | 0 | 0 |
| konveyor | 0.9 | 10 | 10 | 0 | 0 | 4 |
| fikstur | 0.8 | 0 | 0 | 0 | 0 | 14 |

- 0,9 eşiğinde 209, 261, 396 ve 482. karelerde geçen dört hedef kaçtı. 0,8 bu beş deneme içinde tüm hedefleri hatasız sayan tek eşik oldu.
- Eşik 0,7’ye inince dört kare pul da sayıldı. 0,6’da sonuç aynı kaldı. 0,5’te üç somun da sayıldı.
- Fikstür şablonuyla en yüksek skor 0.745 oldu. 0,8 eşiğinde hiç geçiş algılanmadı. 68×68 fikstür şablonunda yuva kenarı var. 66×66 konveyör şablonunda parçanın çevresinde bant görünüyor. Boyut ve arka plan farkı piksel eşleşmesini zayıflattı.

Bu sonuçlar ders veri setindeki iki videoya ait. Farklı bir bant ve ışıkta eşik yeniden denenmeli. [Sayım sonuçları](sayim.csv)
