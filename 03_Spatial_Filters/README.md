# Uzamsal Filtreler

C++17 / OpenCV 4.

```bash
g++ -std=c++17 -O2 -pthread main.cpp -o spatial $(pkg-config --cflags --libs opencv4)
./spatial input.png outputs
```

`input.png`: scikit-image `data.camera()` standart gri görüntüsü (512×512). Düşük kontrastlı, Gauss gürültülü ve salt-and-pepper gürültülü girişler bu görüntüden kontrollü olarak üretilir (seed 42). 

1. Minimum/maksimum döngü ile bulunur, doğrusal kontrast germe elle yapılır.
2. 256 kutulu histogram, CDF ve CDF-min tabanlı histogram eşitleme elle yapılır. CSV kaydedilir.
3. OpenCV CLAHE ve manuel CLAHE (8×8 grid, clip limit 2) karşılaştırılır. Yuvarlama ve sınır davranışı nedeniyle küçük fark olabilir.
4. Gauss gürültülü görüntüye elle 3×3 ortalama konvolüsyonu uygulanır.
5. Salt-and-pepper görüntüsünde OpenCV ve elle 5×5 medyan filtre karşılaştırılır.

Test Sonuçları:
- Test görüntüsü: 512×512 piksel.
- Minimum ve maksimum piksel değerleri 60 ve 188 olarak hesaplandı.
- Histogram toplamı 262144 olarak doğrulandı.
- Manuel CLAHE ve OpenCV CLAHE arasındaki hata 0.005516 olarak ölçüldü.
- Manuel medyan filtre ve OpenCV medyan filtre aynı sonucu verdi.
- Ortalama filtresi Gauss gürültüsünü azalttı.
- Medyan filtre Salt-and-Pepper gürültüsünü azalttı.
- Tekli ve çoklu thread çıktıları arasında fark bulunmadı.
- Kod Google Colab üzerinde başarıyla derlendi ve çalıştırıldı.
- CUDA uygulaması gerçekleştirildi ve CPU sonuçlarıyla karşılaştırıldı.