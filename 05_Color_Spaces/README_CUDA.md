# Renk Uzayları – CUDA

CPU sürümündeki sabit noktalı dönüşüm katsayıları kullanılır. BGR girişte kanal başına histogram GPU üzerinde atomicAdd ile hesaplanır; gri tonlama ve RGB, HSV, YCrCb, YUV dönüşümleri piksel başına CUDA thread ile yapılır. HSV bölme tabloları CPU'da hazırlanır. GPU kernel seçimi mod parametresiyle yapılır; CPU sürümünde ayrı olarak fonksiyon pointer'ları bulunur.

```bash
nvcc -std=c++17 -O2 -arch=sm_75 --fmad=false colors_cuda.cu -o colors_cuda $(pkg-config --cflags --libs opencv4)
./colors_cuda input.png cuda_outputs xray_inputs
```

- Histogram CPU seri referansıyla; renk dönüşümleri OpenCV CPU fonksiyonlarıyla karşılaştırılır.
- HUMS X-ray veri setinden önceki CPU deneyinde kullanılan beş ThreatsRGB görüntüsü gerekir. Viridis LUT'u OpenCV ile CPU'da bir kez oluşturulur; görüntüye uygulanması ve gri tonlama GPU'da yapılır. CPU referansı ile piksel farkları ölçülür. Orijinal renkli görüntü ile palet arasındaki MAE tespit doğruluğu değildir.
- Dosya işlemleri, kanal ayırma, histogram grafiği çizimi ve sayısal karşılaştırmalar CPU'dadır. Standart OpenCV ile özel CUDA kernel'leri kullanılır; CUDA destekli OpenCV derlemesi değildir. Süre ölçümü bu sürümde yoktur.

Test Sonuçları:
- NVIDIA Tesla T4 GPU kullanıldı.
- CPU ve GPU histogram sonuçları aynı çıktı.
- Gri tonlama işleminde hata değeri 0 olarak hesaplandı.
- RGB, HSV, YCrCb ve YUV dönüşümlerinde hata değeri 0 olarak hesaplandı.
- HUMS X-ray veri setinden 5 görüntü başarıyla işlendi.
- X-ray gri tonlama ve renklendirme işlemlerinde CPU ve GPU sonuçları aynı çıktı.
- Bütün CPU ve GPU karşılaştırmaları başarılı oldu.
- Kod Google Colab üzerinde başarıyla derlendi ve çalıştırıldı.
- CUDA performans süresi ölçülmedi.