# Renk Uzayları

C++17 / OpenCV 4.

```bash
g++ -std=c++17 -O2 main.cpp -o colors $(pkg-config --cflags --libs opencv4)
./colors input.png outputs xray_inputs
```

- `input.png`: scikit-image `data.coffee()` renkli test görüntüsü. OpenCV görüntüleri BGR kanal sırasıyla okur.
- B, G ve R histogramları hem manuel döngüler hem OpenCV calcHist ile hesaplanır, CSV ve grafik olarak kaydedilir.
- Gri dönüşüm manuel ağırlıklı toplam ve OpenCV ile karşılaştırılır. Sabit noktalı yuvarlama kullanılır.
- RGB, HSV, YCrCb ve YUV dönüşümleri manuel piksel fonksiyonları ve fonksiyon pointer'ı ile uygulanır. Kanallar ayrı gri görüntüler olarak saklanır; böylece HSV gibi renk uzayları yanlışlıkla BGR görüntü olarak yorumlanmaz.
- Dönüşüm hataları SAD (mutlak farklar toplamı), MAE (kanal/piksel başına ortalama mutlak fark) ve en büyük fark olarak ölçülür. Beklenen sıfır fark ayrıca test edilir; sonuçlar önceden varsayılmaz. HSV H kanalı 0–179 aralığındadır.
- X-ray verisi: https://www.kaggle.com/datasets/orvile/hums-x-ray-dataset — ThreadsRGB klasöründen seçilen 5 görüntü `xray_inputs` dizinine yerleştirilirse gri ton ve Viridis renk haritası çıktıları üretilir. Viridis yoğunluk sıralamasını görsel olarak ayırt etmeyi kolaylaştıran bir palettir; kaybedilen renk/malzeme bilgisini geri getirmez. Renk farkının MAE değeri bir güvenlik tespit doğruluğu ölçümü değildir.
- Referans: https://docs.opencv.org/4.x/de/d25/imgproc_color_conversions.html

Test Sonuçları:
- Test görüntüsü: 600×400 piksel.
- Her renk kanalında 240000 piksel bulundu.
- Manuel histogram ve OpenCV histogram sonuçları aynı çıktı.
- Manuel gri tonlama işleminde hata değeri 0 olarak hesaplandı.
- RGB, HSV, YCrCb ve YUV dönüşümlerinde hata değeri 0 olarak hesaplandı.
- Manuel dönüşümlerde function pointer kullanıldı.
- Kod Google Colab üzerinde başarıyla derlendi ve çalıştırıldı.
- Renk dönüşümleri belirtilen renk uzaylarıyla sınırlıdır.
- HUMS X-ray veri setinden 5 görüntü seçildi ve başarıyla işlendi.
- Görüntüler gri tonlamaya dönüştürülerek Viridis renk paletiyle renklendirildi.
- Viridis renk paleti, parlaklık farklarının daha kolay ayırt edilebilmesi için tercih edildi.
- CUDA uygulaması gerçekleştirildi ve CPU sonuçlarıyla karşılaştırıldı.