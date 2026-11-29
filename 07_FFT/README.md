# FFT / DFT

C++17 / OpenCV 4.

```bash
g++ -std=c++17 -O2 main.cpp -o fft $(pkg-config --cflags --libs opencv4)
./fft input.png outputs
```

- `fft.hpp`: radix-2 Cooley–Tukey algoritmasıyla DFT ve ters DFT; satır/sütun ayrıştırmasıyla 2B DFT. OpenCV FFT fonksiyonu kullanılmaz. Girdi boyutları 2'nin kuvveti olmalıdır.
- 512 örnek, 512 Hz örnekleme, 50 Hz / genlik 12 ve 30 Hz / genlik 5 sinüs sinyalleri. Gürültü oranı 0.30 (tepe genliğine bağlı düzgün dağılımlı rastgele gürültü), seed 42. 1B Gauss ve medyan filtreler 5 örnekli pencerelerle uygulanır. Temiz/gürültülü sinyaller, toplam sinyal, harmonikler ve CSV verileri kaydedilir.
- Frekans alanında genliği 1'in altındaki bileşenler sıfırlanıp ters dönüşümle sinyal üretilir. Eşik tek taraflı genlik ölçeğine göre ve simetrik uygulanır.
- `input.png`: scikit-image camera, 512×512. Gauss (sigma 20) ve salt-and-pepper (%10) gürültüleri ayrı eklenir. Logaritmik, merkezlenmiş spektrum görselleri karşılaştırma amaçlı ayrı ayrı ölçeklenir.
- Ters DFT tek başına gürültüyü kaldırmaz; gürültülü görüntüyü geri üretir. Gürültü azaltımı için frekans maskesi gerekir.
- İdeal low-pass (25), high-pass (80), band-pass (25–80), band-reject (25–80) maskeleri uygulanır; eşikler frekans kutusu birimindedir. High-pass/band-pass görüntülerine görselleştirme için 128 ofseti eklenir. Metrikler ofsetsiz kayan noktalı değerlerden hesaplanır; kaydedilen PNG ile aynı olmak zorunda değildir. İdeal filtreler ringing oluşturabilir.
- `image_metrics.csv`: ZNCC (ortalama çıkarıldıktan sonra korelasyon; 1 en yüksek pozitif benzerlik, sabit görüntüde tanımsız), MAE (mutlak fark ortalaması; düşük daha iyi), MSE (kare fark ortalaması; büyük hatalara duyarlı), PSNR (255 tepe değerli logaritmik MSE ölçüsü; yüksek daha iyi) ve ortalama parlaklık. ZNCC parlaklık ofsetine ve pozitif ölçeklemeye duyarsız olabilir; MAE/MSE/PSNR piksel farklarını ölçer, algısal kaliteyi tam temsil etmez.

Test Sonuçları:
- Test görüntüsü: 512×512 piksel.
- 50 Hz ve 30 Hz sinyallerinin genlikleri sırasıyla 12 ve 5 olarak doğrulandı.
- Gauss filtresi sinyal MAE değerini 1.7741'den 1.60412'ye düşürdü.
- Medyan filtre bu sinyalde hata değerini artırdı.
- Frekans eşikleme ile orijinal sinyallere yakın sonuçlar elde edildi.
- Orijinal görüntünün ters DFT sonucunda ZNCC 1 ve MAE 0 olarak hesaplandı.
- Ters DFT işleminin tek başına gürültüyü gidermediği görüldü.
- Low-pass filtresi Gauss gürültüsündeki MAE değerini azalttı.
- High-pass ve band-pass filtreleri belirli frekans bileşenlerini ön plana çıkardı.
- Low-pass, high-pass, band-pass ve band-reject filtreleri test edildi.
- Kod Google Colab üzerinde başarıyla derlendi ve çalıştırıldı.