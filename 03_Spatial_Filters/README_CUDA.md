# Uzamsal Filtreler – CUDA

CPU `main.cpp` dosyası karşılaştırma amacıyla dahil edilir (main fonksiyonu makro ile yeniden adlandırılır). Aynı giriş görüntüsü ve seed 42 kullanılır.

```bash
nvcc -std=c++17 -O2 -arch=sm_75 --fmad=false -Xcompiler -pthread spatial_cuda.cu -o spatial_cuda $(pkg-config --cflags --libs opencv4)
./spatial_cuda input.png cuda_outputs
```

- GPU: histogram ve min/max (atomic işlemler), CDF ve eşitleme LUT'u (tek GPU thread), kontrast germe ve LUT uygulaması (piksel başına thread).
- CLAHE: 8×8 tile, blok başına paylaşımlı histogram, tile başına seri kırpma/CDF, piksel başına paralel bilinear interpolasyon.
- 3×3 ortalama ve 5×5 medyan: piksel başına thread; CPU sürümüyle aynı sınır davranışı.
- Gürültülü girişler CPU'da üretilir; dosya işlemleri ve CPU referans hesaplamaları CPU'dadır. Standart OpenCV ve özel CUDA kernel'leri kullanılır; CUDA destekli OpenCV kurulumu değildir.

Test Sonuçları:
- NVIDIA Tesla T4 GPU kullanıldı.
- Minimum ve maksimum piksel değerleri 60 ve 188 olarak hesaplandı.
- CPU ve GPU histogram sonuçları aynı çıktı.
- CPU ve GPU CDF sonuçları aynı çıktı.
- Kontrast germe, histogram eşitleme ve CLAHE işlemlerinde hata değeri 0 olarak ölçüldü.
- Ortalama ve medyan filtrelerde CPU ve GPU sonuçları aynı çıktı.
- Kod Google Colab üzerinde başarıyla derlendi ve çalıştırıldı.
- CUDA performans süresi ölçülmedi.