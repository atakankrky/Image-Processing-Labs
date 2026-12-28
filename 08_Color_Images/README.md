# Renkli Görüntüler

C++17 / OpenCV 4.

```bash
g++ -std=c++17 -O2 main.cpp -o lab $(pkg-config --cflags --libs opencv4)
./lab test
./lab still
./lab camera 0
./lab signs ../signs/dataset
```

- `./lab still --show` renkli ve gri BMP görüntülerini ekranda gösterir.
- HSV, YUV ve Lab dönüşümleri OpenCV ile yapıldı. HSI dönüşümü RGB değerlerinden manuel olarak hesaplandı. Sonuçlar BMP formatında kaydedildi.
- RGB, YCrCb ve HSV ile ten rengi tespit edildi. [Ten dışındaki bölgeler](outputs/skin_compare.jpg) kırmızıya boyandı.
- Kamera modunda ardışık karelerin farkı alınır. Yalnızca hareketli bölgelerde (ROI) YCrCb ile ten rengi aranır ve bulunan pikseller yeşile boyanır.
- Trafik levhalarında HSV ve Lab ile kırmızı bölgeler belirlendi. Çemberleri bulmak için `HoughCircles` kullanıldı.

## Renk uzayları

- **RGB** görüntüleme için pratiktir ancak ışık değişimlerinden etkilenir.
- **Gri tonlama** hareket tespitinde işlem yükünü azaltır ancak renk bilgisi kaybolur.
- **HSV** renk ayrımını kolaylaştırır. Düşük doygunlukta renk tonu güvenilirliğini kaybeder.
- **HSI** yoğunluğu ayrı incelemeyi sağlar. Gri piksellerde renk tonu tanımsızdır.
- **YUV** videoda parlaklık ve renk bilgisini ayırır. 8 bitlik dönüşümde bazı değerler kırpılabilir.
- **YCbCr** ten tespitinde parlaklığı ayrı tutar ancak beyaz dengesinden etkilenir.
- **CIE Lab** algılanan renk farklarını karşılaştırmaya uygundur. Dönüşümü basit RGB eşiklemesine göre daha maliyetlidir.

## Test Sonuçları

- 1000×1000 piksel BMP, üç kanaldan tek kanala çevrildiğinde dosya boyutu %66,6 azaldı.
- [8K görüntünün](outputs/8K_BMP.zip) tüm kanal değerleri ikiye bölündü. [İşlem süresi](outputs/measurements.md) dosya okuma ve yazma hariç 7 ölçümün medyanı olarak hesaplandı.
- Sentetik hareket testinde 50×50 piksellik bölgenin tamamı seçildi. Hareket durduğunda seçilen piksel sayısı sıfıra düştü.
- [2.614 levha fotoğrafının](outputs/sign_report.md) 625’inde kırmızı çember adayı bulundu. Bu sayı doğruluk oranını göstermez.