# Nesne Sınıflandırma

Caltech-101’den 491 fotoğraf seçtim. Uçak, motosiklet, saat ve bonsai sınıflarının her birinden 100, kelebek sınıfından 91 fotoğraf kullandım. Her sınıfı kendi içinde karıştırıp 344 görüntüyü eğitime, 147 görüntüyü teste ayırdım. [Dosya listesinde](split.csv) her fotoğrafın hangi grupta olduğu görülebilir. Rastgelelik tohumu 42.

- Her fotoğrafı 128×128 piksele getirdim. Önceki çalışmadaki [renk, LBP ve HOG vektörlerini](vectors.hpp) normalize edip birleştirdim. Her satırda 8.868 değer var.
- Öklid uzaklığıyla [k-NN](models.hpp) yazıp k = 1, 3 ve 5 için OpenCV ile karşılaştırdım. Doğrusal SVM, RBF SVM ve RTrees modellerini de aynı örneklerle denedim.
- Eğitim grubunun içinden 69 fotoğrafı model seçimi için ayırdım. Sonra 344 fotoğrafın tamamıyla modelleri yeniden eğittim. Testte [kaydettiğim modelleri](models) dosyadan yükledim.

## Çalıştırma

C++17, OpenCV 4, Python 3, NumPy, Pillow ve Matplotlib gerekiyor. Görüntüler pakete dahil.

```bash
g++ -std=c++17 -O3 main.cpp -o classify $(pkg-config --cflags --libs opencv4)
./classify
python3 report.py
```
