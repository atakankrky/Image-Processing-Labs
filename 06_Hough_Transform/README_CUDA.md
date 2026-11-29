# Hough Line – CUDA

CPU sürümüyle aynı 320×320 test görüntüsü, Canny eşikleri (50,120), 180 açı ve rho çözünürlüğü (1 piksel) kullanılır. Sin/cos değerleri CPU'da bir kez hesaplanıp GPU'ya aktarılır. Her CUDA iş parçacığı bir (kenar pikseli, açı) çifti için `atomicAdd` ile oylama yapar. Tepe seçimi ve çizim CPU'dadır. CUDA oylama matrisi aynı girdide seri CPU oylama matrisiyle hücre hücre karşılaştırılır.

```bash
nvcc -std=c++17 -O2 -arch=sm_75 --fmad=false hough_cuda.cu -o hough_cuda $(pkg-config --cflags --libs opencv4)
./hough_cuda input.png cuda_outputs
```

T4 için sm_75 kullanılır. Bir ısınma turu ve 11 ölçümün medyanı hesaplanır. CUDA çekirdek süresi ve kopyalamalar/başlatma dahil oylama süresi ayrı verilir. Bellek tahsisi, Canny, tepe seçimi, görüntü dosyası işlemleri ve trigonometrik tablo hazırlığı ölçümlerin dışındadır. Bu yüzden tam uygulama hızlanması değil oylama hızlanması raporlanır. Ölçümler çalıştırıldığında oluşturulur. Standart OpenCV ile özel CUDA çekirdeği kullanılır; CUDA destekli OpenCV kurulumu iddiası yoktur. 

Test Sonuçları:
- NVIDIA Tesla T4 GPU kullanıldı.
- CPU oylama süresi 2.042674 ms olarak ölçüldü.
- CUDA kernel süresi 0.094016 ms olarak ölçüldü.
- Veri aktarımı dahil GPU süresi 0.347330 ms olarak ölçüldü.
- CUDA ile oylama işleminde 5.88 kat hızlanma elde edildi.
- CPU ve GPU oylama matrisleri aynı sonucu verdi.
- Toplam 624780 oy ve 4 doğru tespit edildi.
- Kod Google Colab üzerinde başarıyla derlendi ve çalıştırıldı.
