# Stereo Matching

C++17 / OpenCV 4.

```bash
g++ -std=c++17 -O2 main.cpp -o stereo $(pkg-config --cflags --libs opencv4)
./stereo
```

[Tsukuba](https://vision.middlebury.edu/stereo/data/scenes2001/data/tsukuba/) veri setindeki hizalanmış 1. ve 3. görüntüler kullanıldı. Referans haritası 3. görüntüye ait olduğu için eşleşmeler bu görüntü üzerinde gösterildi. İki kamera aralığı için referans değerleri 2/16 ile çarpıldı. Sıfır değerleri değerlendirmeye alınmadı. Aynı satırda 0–31 piksel arası kaymalar arandı.

- StereoBM ve StereoSGBM ile fark haritaları oluşturuldu. Manuel blok eşleştirmede 7×7 pencereler karşılaştırıldı. [Kodda](matching.hpp) üç maliyet fonksiyonu aynı parametreleri alıyor ve fonksiyon işaretçisiyle seçiliyor.
- Kırmızıya yakın renkler büyük kaymayı ve yakın nesneleri, maviye yakın renkler küçük kaymayı ve uzak nesneleri gösteriyor. Örneğin lamba arka duvardan daha yakın. Siyah alanlarda geçerli eşleşme yok.
- Harita göreli derinliği gösterir. Metre cinsinden derinlik için odak uzaklığı ve kameralar arası mesafe gerekir. Hizalanmış kameralarda derinlik Z = fB/d ile hesaplanır.

## Blok eşleştirme yöntemleri

- SAD mutlak farkları toplar. Hesaplaması kolaydır ancak parlaklık değişimlerinden etkilenir.
- SSD farkların karelerini toplar. Büyük farkları daha fazla cezalandırdığı için aykırı pikseller sonucu bozabilir.
- ZNCC parlaklık ve kontrast değişimlerine daha dayanıklıdır. Hesaplaması daha uzun sürer ve tüm piksellerin aynı değerde olduğu bloklarda tanımsızdır.

## Yumuşatma

Yönergedeki SGBC ifadesi, ilk maddede geçen SGBM olarak yorumlandı. Manuel uygulamada SAD maliyetleri 8 yönde toplandı. Komşu pikseller arasındaki kayma farkı 1 ise P1, daha büyükse P2 cezası uygulandı. Yüksek cezalar gürültüyü azaltabilir ancak ince nesnelerin sınırlarını silebilir.

## Test Sonuçları

- Tsukuba görüntüleri 384×288 pikseldir. Ayrı bir sentetik testte 12 piksellik kayma doğrulandı.
- P1 ve P2 değerleri 2 ve 12’den 6 ve 48’e çıkarıldığında ortalama mutlak hata 1,139’dan 0,985 piksele düştü.
- Seyrek SAD yalnızca iki görüntüdeki Canny kenarlarını eşleştirdi. Geçerli referans alanının %13,2’sinde sonuç verdi.
- Yoğun SAD 505,720 ms, seyrek SAD 14,481 ms sürdü. Seyrek yöntem yaklaşık 34,92 kat hızlı çalıştı.
- Tüm yöntemlerin sonuç verdiği 9.309 kenar pikselinde en düşük ortalama mutlak hata 0,727 piksel ile manuel SGM (6, 48) yönteminde ölçüldü.
- Aynı 11.572 noktada yoğun SAD hatası 1,808 piksel, seyrek SAD hatası 2,293 piksel oldu.
