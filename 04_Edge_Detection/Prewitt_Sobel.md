# Prewitt ve Sobel Operatörlerinin Karşılaştırılması

## Amaç ve yöntem

Bu çalışmada 3×3 Prewitt ve Sobel filtreleri 512×512 piksellik `camera` gri tonlamalı görüntüsüne yatay ve dikey yönlerde uygulanmıştır. Her iki operatör için ham görüntü ve 5×5 Gauss filtresiyle yumuşatılmış görüntü ayrı ayrı değerlendirilmiştir. Yönlü yanıtların yanında gradyan büyüklüğü ve eşiklenmiş kenar haritaları elde edilmiştir.

Prewitt operatöründe türev yönüne dik doğrultudaki ağırlıklar eşitken Sobel operatörü merkez satıra veya sütuna daha fazla ağırlık verir. Bu fark, operatörlerin kenar yanıtlarının büyüklüğünü ve gürültüye karşı davranışını etkiler. Bu deneyde büyüklük eşikleri Prewitt için 75, Sobel için 100 olarak seçilmiştir.

## Deney sonuçları

| Yöntem | Medyan süre (ms) | Kenar pikseli | Sentetik F1 |
|---|---:|---:|---:|
| Prewitt | 12.5849 | 34441 | 0.812932 |
| Prewitt + Gauss | 26.4547 | 19948 | 0.999608 |
| Sobel | 12.7103 | 36103 | 0.717991 |
| Sobel + Gauss | 26.2911 | 20007 | 0.999804 |

Süreler beş çalıştırmanın medyanıdır; dosya okuma ve yazma işlemleri hariçtir. Kenar piksel sayıları `camera` görüntüsüne, F1 skorları ise bilinen referans kenarlara sahip gürültülü sentetik dikdörtgene aittir. F1 hesaplamasında iki piksel toleransı kullanılmıştır.

## Değerlendirme

Ham görüntüde Prewitt, bu deneydeki eşiklerle Sobel'den daha yüksek F1 skoru vermiştir. Gauss ön işlemi sonrasında her iki yöntemin de F1 skoru yaklaşık 1'e yükselmiş, işaretlenen kenar pikseli sayısı azalmıştır. Bu durum sentetik örnekte gürültü kaynaklı yanıtların baskılanmasıyla uyumludur. Ancak yumuşatma ek işlem gerektirdiğinden toplam süre de artmıştır.

Gauss sonrasında Sobel'in F1 skoru çok az daha yüksektir; bu fark genel üstünlük sonucuna varmak için yeterli değildir. İki yöntemin çalışma süreleri de birbirine yakındır. Eşikler, gürültü şiddeti ve görüntü içeriği değiştiğinde sonuçlar farklılaşabilir.

İlgili çıktılar: [Prewitt büyüklüğü](outputs/04_prewitt_magnitude.png), [Sobel büyüklüğü](outputs/07_sobel_magnitude.png), [Prewitt + Gauss](outputs/prewitt_gaussian.png), [Sobel + Gauss](outputs/sobel_gaussian.png).

*Rapor taslağı AI yardımıyla, Colab üzerinde elde edilen deney ölçümlerinden hazırlanmıştır. Görsel gözlemler ayrıca doğrulanmalıdır.*
