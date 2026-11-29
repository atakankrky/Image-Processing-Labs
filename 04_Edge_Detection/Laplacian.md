# Laplacian, Prewitt ve Sobel Karşılaştırması

Laplacian, Prewitt ve Sobel'in birinci türev yaklaşımından farklı olarak ikinci uzamsal türevi yaklaşık hesaplar. Bu deneyde 3×3 dört komşulu Laplacian çekirdeği ve sıfır geçişi yöntemi kullanılmıştır. Laplacian için sıfır geçiş fark eşiği 15'tir. Ham görüntü ve 5×5 Gauss ile yumuşatılmış görüntü ayrı ayrı denenmiştir.

| Yöntem | Medyan süre (ms) | Kenar pikseli | Sentetik F1 |
|---|---:|---:|---:|
| Laplacian | 30.3050 | 106800 | 0.091639 |
| Laplacian + Gauss | 32.8633 | 15496 | 0.829268 |
| Prewitt + Gauss | 26.4547 | 19948 | 0.999608 |
| Sobel + Gauss | 26.2911 | 20007 | 0.999804 |

Ham Laplacian yönteminin F1 skoru düşükken Gauss ön işlemiyle 0.829268'e çıkmıştır. Kenar olarak işaretlenen piksel sayısı da 106800'den 15496'ya düşmüştür. İkinci türev işlemi yüksek frekanslı gürültüye duyarlı olduğundan bu sonuç yumuşatmanın önemini göstermektedir.

Bu uygulamada Gauss ile birlikte Prewitt ve Sobel daha yüksek F1 skorları ve daha kısa süreler vermiştir. Bununla birlikte farklı eşikler, çekirdekler ve uygulamalarla sonuç değişebilir. Kenar sayısının tek başına doğruluk göstergesi olmadığı unutulmamalıdır.

Süreler `camera` görüntüsünde beş tekrarın medyanıdır; F1 skorları iki piksel toleranslı sentetik dikdörtgen testine aittir.

İlgili çıktılar: [Laplacian yanıtı](outputs/08_laplacian_response.png), [Ham Laplacian](outputs/laplacian_raw.png), [Gauss + Laplacian](outputs/laplacian_gaussian.png).

*AI yardımıyla hazırlanmış, gerçek ölçümlere dayalı rapor taslağıdır. Görsel sonuçlar ayrıca incelenmelidir.*
