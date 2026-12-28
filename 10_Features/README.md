# Öznitelikler

C++17 / OpenCV 4.4 ve üzeri.

```bash
g++ -std=c++17 -O2 main.cpp -o features $(pkg-config --cflags --libs opencv4)
./features
```

[600×400 piksellik kahve fotoğrafı](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coffee) gri tonlamaya çevrildi. Yerel histogram, LBP ve HOG hesaplamaları [features.hpp](features.hpp) dosyasında, SIFT ve ORB işlemleri [main.cpp](main.cpp) dosyasında yer alıyor.

- Yerel histogram için her pikselin 5×5 komşuluğundaki parlaklık değerleri 8 aralığa ayrıldı. En fazla piksel içeren aralığın indeksi 32 ile çarpıldı. Örneğin 96–127 aralığı kazanırsa çıktı 96 olur. Eşitlikte küçük indeks seçildi.
- LBP için sol üst komşudan başlanarak saat yönünde 8 komşu merkezle karşılaştırıldı. Merkezden büyük veya eşit olanlar 1, diğerleri 0 olarak kodlandı. Her iki yöntemde de görüntü sınırları yansıtılarak tamamlandı.
- HOG için 8×8 piksellik hücrelerde 9 yön aralığı kullanıldı. 2×2 hücrelik bloklar bir hücre kaydırılarak L2-Hys ile normalize edildi. Çizgilerin yönü parlaklık değişiminin yönünü, parlaklığı ise o yöndeki oy miktarını gösterir.
- SIFT ve ORB için OpenCV ile anahtar noktalar ve tanımlayıcılar çıkarıldı. Görsellerde üst üste gelen işaretler azaltıldı ve çember boyutları sınırlandı. CSV dosyalarında tüm noktalar orijinal değerleriyle saklandı.

## Test sonuçları

- Yerel histogramın sonucu 240.000 pikselin tamamında doğrudan sayımla aynı çıktı. En sık seçilen aralık 96–127 oldu. Bu aralığı temsil eden 96 değeri 54.129 piksele yazıldı.
- LBP histogramında 256 farklı kod görüldü. Frekansların toplamı 240.000 oldu. Ahşap yüzeydeki ince çizgiler LBP görüntüsünde belirginleşti.
- HOG için 75×50 hücreden 74×49 örtüşen blok oluştu. Her blokta 36 değer olduğu için toplam 130.536 değer elde edildi. Fincan ve tabak kenarlarında gradyan yönleri belirginleşti.
- SIFT 632 anahtar nokta buldu. Her nokta için 128 kayan noktalı sayı saklandı. ORB ayarlanan 500 nokta sınırına ulaştı ve her noktayı 32 baytla tanımladı. Bu nedenle yalnızca nokta sayılarına bakarak iki yöntemin başarısı karşılaştırılamaz.