# Hough Transform

C++17 / OpenCV 4.

```bash
g++ -std=c++17 -O2 main.cpp -o hough $(pkg-config --cflags --libs opencv4)
./hough input.png outputs
```

- Girdi: 320×320 sentetik görüntü; dört doğru, (125,130) merkezli 35 ve 55 piksel yarıçaplı eş merkezli halkalar ve (244,245) merkezli 30 piksel yarıçaplı halka içerir. Çizgiler kesişebilir.
- Canny sonrası 3×3 medyan uygulanır. HoughLines ve HoughLinesP bu çıktı ve ham Canny üzerinde ayrı ayrı test edilir; medyan ince kenarları silebilir.
- Manuel doğru oylamasında sin/cos önceden hesaplanır; rho-theta matrisi oluşturulur, görselleştirilir ve eşik + yakın tepe bastırma ile doğrular çizilir.
- OpenCV HoughCircles medyan uygulanmış kenar ve gri görüntü üzerinde ayrı ayrı denenir. HoughCircles kendi gradyan/kenar aşamasını içerdiği için gri giriş ek karşılaştırmadır.
- Manuel çember oylamasında (r,y,x) matrisi kullanılır. Çember merkezine, her kenar noktası ve yarıçap için sin/cos tablosuyla oy verilir. Birikim matrisinin yarıçap boyunca maksimum izdüşümü kaydedilir.
- Eş merkezli çift için 20 piksel yarıçap farkı varsayılır (sentetik giriş için). Oy yalnızca iç çember kenarı ve aynı açıdaki dış çember kenarı (1 piksel komşuluk toleransı) birlikte desteklediğinde verilir. Bu, sonradan çemberleri gruplamak değildir. Yöntem sabit yarıçap farkı varsayımına bağlıdır; genel eş merkezli çember problemi için fark aralığı da aranmalıdır.
- `detections.csv` bulunan adayların parametrelerini içerir. Eşikler örnek girişe göre seçilmiştir; yanlış pozitifler ve kaçırılan şekiller olabilir.

Test Sonuçları:
- Test görüntüsü: 320×320 piksel.
- Canny ile 3471 kenar pikseli tespit edildi.
- Medyan filtre sonrasında kenar piksel sayısı 298'e düştü.
- Medyan filtre ince kenarların kaybolmasına neden oldu.
- Manuel Hough algoritması 4 doğru ve 3 çember tespit etti.
- OpenCV gri görüntü üzerinde 6 çember adayı tespit etti.
- 20 piksel yarıçap farkına sahip 1 eş merkezli çember çifti bulundu.
- Kod Google Colab üzerinde başarıyla derlendi ve çalıştırıldı.
- Hough doğru oylamasının CUDA uygulaması gerçekleştirildi ve test edildi.