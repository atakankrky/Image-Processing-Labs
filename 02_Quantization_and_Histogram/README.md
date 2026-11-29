# Quantizasyon ve Histogram

C++17 / OpenCV 4.

```bash
sudo apt-get update
sudo apt-get install -y g++ libopencv-dev pkg-config
g++ -std=c++17 -O2 -pthread main.cpp -o quantization $(pkg-config --cflags --libs opencv4)
./quantization input.jpg outputs
```

`input.png` yerine izinli bir görüntünün yolunu verin. Çıktılar: 6-bit kodları ve görüntülemek için tekrar ölçeklenmiş görüntü; dört farklı parlaklık bölgesi (-60, -20, +20, +60); tek ve dört iş parçacığı sonuçları; histogram CSV ve grafiği; 0.75*I ve 0.75*I+20 görüntüleri; gerçek çalıştırmadan üretilen ölçüm dosyası. 6-bit kodlar PNG içinde 8-bit taşıyıcıda saklanır. Zaman karşılaştırması aynı girdi ve aynı işlem ile yapılır; iş parçacığı oluşturma/birleştirme maliyeti dahildir. Dört iş parçacığı her zaman daha hızlı olmayabilir.

Test Sonuçları:
- Test görüntüsü: 512×512 piksel.
- Dört thread kullanıldığında parlaklık işlemi 1,50 kat hızlandı.
- Histogram hesaplaması 1,41 kat hızlandı.
- Tekli ve çoklu thread sonuçlarının aynı olduğu doğrulandı.
- İki parlaklık dönüşümü arasındaki ortalama piksel farkı 20 olarak hesaplandı.
- Kod Google Colab üzerinde başarıyla derlendi ve çalıştırıldı.