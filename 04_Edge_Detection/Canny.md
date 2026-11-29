Canny Kenar Tespit Algoritması

1. Gaussian Filter

İlk olarak görüntüdeki gürültüyü azaltmak için 5×5 boyutunda Gauss filtresi kullandım. Çünkü görselde her parlaklık değişiminin bir kenar olmaması. Gürültü azaltılmadan kenar tespiti yapılırsa bazı pikseller yanlışlıkla kenar olarak algılanabilir.

2. Sobel Gradient

Burada Sobel filtresi kullanarak pikseller arasında parlaklık farkı hesaplanır. Bu sayede kenarların hem büyüklüğü hem de yönü belirlenebilir. Parlaklık değişiminin yüksek olduğu bölgelerin kenar olma ihtimali daha yüksek.

3. Non-Maximum Suppression

Sobel işleminden sonra elde edilen kenarlar, bazen daha kalın olabilir. Bu işlemde gradyan yönünde en güçlü noktalar korunup diğerleri elenir. Böylece daha ince ve belirgin kenarlar elde edilir.

4. Hysteresis Thresholding

Bu aşamada iki farklı eşik değeri kullanılır. Güçlü ve zayıf kenarları belirlenir. Güçlü kenarlarla bağlantısı olan zayıf kenarlar korunur. Bağlantısı olmayanlar elenir. Bunun amacı hem gerçek kenarların kopmasını önlemek hem de yanlış kenar tespitlerini azaltmak.

Sonuç

Yapılan testlerde hazır Canny fonksiyonu 1.88 ms, manuel olarak yapılan Canny algoritması ise 41.40 ms sürede çalıştı. İki yöntem de görüntü üzerinde aynı F1 skorunu elde etti. Aradaki süre farkının önemli nedenlerinden biri, hazır Canny fonksiyonlarının daha iyi optimize edildiği için olduğunu düşünüyorum.
