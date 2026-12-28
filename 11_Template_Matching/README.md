# Şablon Eşleştirme

Python, OpenCV ve NumPy. Ders veri setindeki iki fikstür ve iki konveyör videosu kullanıldı.

```bash
python -m pip install numpy matplotlib opencv-python-headless
python main.py
```

- Fikstür A’da altı yöntem de doğru yönlü bir parça buldu. [Skor haritaları](outputs/skorlar.png) ve [eşleşen konumlar](outputs/konumlar.png) ayrı gösterildi.
- [Fikstür A](outputs/fikstur_A.png) üzerinde 20, [fikstür B](outputs/fikstur_B.png) üzerinde 17 doğru yönlü parça bulundu. Boş, eğik ve kusurlu parçaları ayırmak için açı ve merkez deliği de kontrol edildi.
- [my_ssd ve my_ncc](matching.py) NumPy ile yazıldı. Eğimli ışıkta NCC daha iyi sıralama verdi. [Süre ve piksel farkları](outputs/sureler.csv) üç ölçümün ortanca süresini içeriyor.
- Parça merkezinin x = 480 çizgisini soldan sağa ilk geçişi sayıldı. 0,8 eşiğinde [kolay videoda](outputs/konveyor_kolay_sayim.mp4) 19, [zor videoda](outputs/konveyor_zor_sayim.mp4) 14 hedef sayıldı.
