# Canny Kenar Tespiti: Hız ve Doğruluk Karşılaştırması

| Yöntem | Medyan süre (ms) | Kenar pikseli | Sentetik F1 |
|---|---:|---:|---:|
| Prewitt + Gauss | 26.4547 | 19948 | 0.999608 |
| Sobel + Gauss | 26.2911 | 20007 | 0.999804 |
| Laplacian + Gauss | 32.8633 | 15496 | 0.829268 |
| LoG 7×7 | 39.1476 | 52647 | 0.0568758 |
| OpenCV Canny | 1.87884 | 10483 | 1.0 |
| Manuel Canny | 41.4043 | 10410 | 1.0 |

OpenCV Canny bu uygulamada manuel Canny'den yaklaşık 22 kat daha hızlı çalışmıştır. Bu fark, kütüphane ve manuel kodun gerçekleştirim biçiminden etkilenmektedir; yalnızca algoritmanın teorik karmaşıklığına bağlanamaz. Her iki Canny yöntemi de sentetik testte 1.0 F1 skoru vermiştir. Ancak bu, gerçek görüntüde kusursuz veya birebir aynı kenar haritaları üretildiğini göstermez.

Süreler `camera` görüntüsünde beş tekrarın medyanıdır ve dosya işlemlerini içermez. Kenar piksel sayıları gerçek test görüntüsüne, F1 skorları ise iki piksel toleranslı gürültülü sentetik dikdörtgene aittir. Bu nedenle karşılaştırma bu deneyin girişlerine, eşiklerine ve gerçekleştirimlerine özgüdür.

İlgili çıktılar: [OpenCV Canny](outputs/canny_opencv.png), [Manuel Canny](outputs/canny_manual.png), [Ölçüm tablosu](outputs/measurements.csv).

*AI yardımıyla hazırlanmış performans karşılaştırması taslağıdır. Hocanın AI kullanılmadan yazılmasını istediği Canny aşamalarının gerekçeleri belgesi değildir.*
