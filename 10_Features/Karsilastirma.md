# Öznitelik yöntemlerinin karşılaştırılması

Bir görüntüde hangi noktaya bakılacağını belirlemek ile o noktanın çevresini sayısal olarak tanımlamak iki farklı işlemdir. Örneğin FAST köşeyi bulur. BRIEF ise verilen noktanın çevresini ikili bir diziyle tanımlar.

## FAST

- Çevredeki pikselleri merkez pikselin parlaklığıyla karşılaştırarak köşeleri hızlı bulur. Video takibinde kullanılabilir.
- Eşik seçimi ve görüntüdeki gürültü sonucu etkiler. Noktaları başka bir görüntüde eşleştirmek için ek bir tanımlayıcı gerekir.

## BRIEF

- Küçük bir bölgedeki piksel çiftlerinin parlaklıklarını karşılaştırır. İkili sonuçlar az yer kaplar ve Hamming uzaklığıyla hızlı karşılaştırılır.
- Anahtar noktaları kendi başına bulmaz. Görüntü döndüğünde aynı piksel çiftleri farklı bölgelere denk gelebilir.

## ORB

- FAST noktalarına yön bilgisi ekler ve BRIEF karşılaştırmalarını bu yöne göre döndürür. Çok ölçekli çalışır ve ikili tanımlayıcıları az yer kaplar.
- Tekrarlayan desenlerde benzer tanımlayıcılar oluşabilir. Büyük bakış açısı değişimlerinde doğru eşleşme sayısı düşebilir.

## HOG

- Komşu hücrelerdeki parlaklık değişimlerini yönlerine göre gruplar. Nesnenin dış hatlarını ve bu hatların konumlarını korur. Blok normalizasyonu kontrast değişimlerinin etkisini azaltır.
- Sabit hücre düzeni nedeniyle nesnenin dönmesi veya yer değiştirmesi vektörü değiştirebilir. Küçük hücreler vektörü büyütür.

## SIFT

- Farklı ölçeklerde anahtar noktalar arar ve her bölgeyi baskın yönüne göre tanımlar. Aynı nesnenin farklı büyüklüklerdeki görüntülerini eşleştirmeye uygundur.
- Ölçekler boyunca arama yapmak işlem yükü getirir. Bu uygulamada nokta başına 128 adet 32 bitlik değer 512 bayt tutar. ORB tanımlayıcısı ise nokta başına 32 bayt tutar.

## LBP

- Yerel parlaklık sıralamasına göre çalışır. Ahşap ve kumaş gibi dokuları düşük maliyetle tanımlar. Sıralamayı koruyan parlaklık değişimlerine dayanıklıdır.
- Birbirine yakın parlaklık değerlerinde küçük bir gürültü bile bazı bitleri değiştirebilir. Buradaki temel sürümde görüntüyü döndürmek bit sırasını değiştirir.

## Renk histogramı

- Renklerin görüntüde ne kadar yer kapladığını özetler. Nesne yer değiştirdiğinde renk dağılımı korunuyorsa benzer sonuç verir.
- Renklerin konumunu göstermez. Aynı sayıda kırmızı ve mavi piksel içeren yatay ve dikey çizgili iki görüntünün histogramları aynı olabilir.

## Kahve fotoğrafındaki gözlemler

LBP ahşabın ince çizgilerini, HOG ise fincanın çevresindeki yön değişimlerini gösterdi. Kaşığın parlak bölgelerinde hem SIFT hem ORB noktaları oluştu. Nokta sayısı tek başına eşleştirme başarısını göstermez. Bunun için ikinci bir görüntüdeki eşleşmeleri de doğrulamak gerekir.

## Kaynaklar

- OpenCV — [FAST](https://docs.opencv.org/4.x/df/d0c/tutorial_py_fast.html), [BRIEF](https://docs.opencv.org/4.x/dc/d7d/tutorial_py_brief.html), [ORB](https://docs.opencv.org/4.x/d1/d89/tutorial_py_orb.html), [SIFT](https://docs.opencv.org/4.x/da/df5/tutorial_py_sift_intro.html)
- scikit-image — [HOG](https://scikit-image.org/docs/stable/auto_examples/features_detection/plot_hog.html), [LBP](https://scikit-image.org/docs/stable/auto_examples/features_detection/plot_local_binary_pattern.html)
- Stanford — [Histogram-Based Color Image Retrieval](https://acorn.stanford.edu/psych221/projects/2002/sojeong/)
