# Laplacian of Gaussian (LoG) Karşılaştırması

LoG, Gauss yumuşatma ve Laplacian işlemlerini tek çekirdekte birleştiren ikinci türev tabanlı bir yöntemdir. Bu uygulamada 7×7 çekirdek, sigma 1.2 ve sıfır geçiş fark eşiği 25 kullanılmıştır. Ayrık çekirdeğin toplamının sıfıra yakın olması için ortalaması çıkarılmıştır.

| Yöntem | Medyan süre (ms) | Kenar pikseli | Sentetik F1 |
|---|---:|---:|---:|
| Prewitt | 12.5849 | 34441 | 0.812932 |
| Prewitt + Gauss | 26.4547 | 19948 | 0.999608 |
| Sobel | 12.7103 | 36103 | 0.717991 |
| Sobel + Gauss | 26.2911 | 20007 | 0.999804 |
| Laplacian | 30.3050 | 106800 | 0.091639 |
| Laplacian + Gauss | 32.8633 | 15496 | 0.829268 |
| LoG 7×7 | 39.1476 | 52647 | 0.0568758 |

LoG, bu deneyde en düşük sentetik F1 skorunu üretmiştir. Çekirdek ölçeği, sıfır geçiş eşiği ve gürültü düzeyi bu sonucu etkilemiş olabilir. Bu etkenler ayrı deneylerle değiştirilmediği için düşük skorun kesin nedeni belirlenmemiştir. 7×7 çekirdek, doğrudan hesaplamada 3×3 çekirdekten daha fazla komşuluk işlemi gerektirir; ölçülen toplam süre de daha yüksektir.

Gauss ön işlemi Prewitt, Sobel ve Laplacian'ın F1 skorlarını artırmıştır. LoG'nin bu ayarlarla düşük F1 vermesi, yöntemin genel olarak başarısız olduğu anlamına gelmez. Daha adil bir karşılaştırma için eşik taraması ve farklı gürültü seviyeleri kullanılabilir.

Süreler `camera` görüntüsünde beş tekrarın medyanıdır; F1 skorları iki piksel toleranslı sentetik dikdörtgen testine aittir. 

İlgili çıktılar: [LoG yanıtı](outputs/09_log_response.png), [LoG kenar haritası](outputs/log_7x7.png), [Sentetik LoG](outputs/synthetic_log_7x7.png).

*AI yardımıyla hazırlanmış, gerçek ölçümlere dayalı rapor taslağıdır. Görsel sonuçlar ayrıca incelenmelidir.*
