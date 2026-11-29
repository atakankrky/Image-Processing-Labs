# Kenar Tespit Filtreleri

C++17 / OpenCV 4.

```bash
g++ -std=c++17 -O2 main.cpp -o edges $(pkg-config --cflags --libs opencv4)
./edges input.png outputs
```

Girdi: scikit-image `data.camera()` (512×512). Prewitt ve Sobel için x, y ve gradyan büyüklüğü görüntüleri; Laplacian ve 7×7 LoG için mutlak yanıt görüntüleri; tüm yöntemler için ikili kenar haritaları kaydedilir. Ham ve Gauss ile yumuşatılmış girişler karşılaştırılır. LoG kendi Gauss yumuşatma etkisini içerir. Manuel Canny ayrı fonksiyonlarda 5×5 Gauss, Sobel gradyanı, non-maximum suppression ve histerezis uygular. OpenCV Canny ile sonuçlar birebir aynı olmak zorunda değildir.

`measurements.csv`: beş tekrarın medyan süresi (girdi/çıktı dosya işlemleri hariç), kenar piksel sayısı ve kontrollü gürültülü sentetik dikdörtgende iki piksel toleranslı precision/recall/F1. Bu son ölçüler gerçek fotoğrafın doğruluğu değildir; sentetik örnek ve seçilen eşiklerle sınırlıdır. Prewitt/Sobel büyüklük eşikleri sırasıyla 75/100, Laplacian/LoG sıfır geçiş fark eşikleri 15/25, Canny alt/üst eşikleri 50/100 olarak örnek amaçlı seçilmiştir.

Raporlar: Prewitt-Sobel bir sayfalık karşılaştırma; Laplacian ile karşılaştırma; LoG ve Gauss ön işlemi karşılaştırması; Canny hız ve doğruluk karşılaştırması. Canny adımlarının neden gerekli olduğunu tartışan ayrı belge öğretmenin talebi gereği öğrenci tarafından AI kullanılmadan yazılmalıdır. 

Test Sonuçları:
- Test görüntüsü: 512×512 piksel.
- Gauss filtresi Prewitt, Sobel ve Laplacian sonuçlarını iyileştirdi.
- Gauss sonrasında Sobel ve Prewitt birbirine yakın sonuçlar verdi.
- LoG filtresi kullanılan eşiklerle düşük F1 skoru verdi.
- OpenCV Canny 1.88 ms ile en hızlı yöntem oldu.
- Manuel Canny 41.40 ms sürede çalıştı.
- Her iki Canny yöntemi sentetik testte 1.00 F1 skoru elde etti.
- F1 sonuçları kontrollü sentetik görüntüye aittir.
- Kod Google Colab üzerinde başarıyla derlendi ve çalıştırıldı.
