# Ölçümler

OpenCV 4.6.0 • CPU

- 1000 × 1000 renkli BMP (3 kanal) 3000054 bayt, gri BMP (1 kanal) 1001078 bayt.
- Çözünürlük sabitken dosya boyutu %66.631 azaldı. Ham piksel verileri 3.000.000 ve 1.000.000 bayt. Farkın geri kalanı başlık ve gri paletle ilgili.
- 7680 × 4320 BMP için kanal değerlerini ikiye bölme süresi 82.890 ms (7 tekrarın ortancası, aralık 79.433–84.432 ms). Okuma, yazma ve bellek ayırma ölçümün dışında.
- Tekrar açılan çıktıda 99532800 kanal değerinin tamamı tam sayı bölmesiyle eşleşti.

## Ten maskeleri

| Yöntem | Piksel | Görüntüdeki payı |
|---|---:|---:|
| RGB | 59500 | %19.368 |
| YCrCb | 61497 | %20.019 |
| HSV | 53752 | %17.497 |

Bu oranlar yalnızca seçilen alanı gösterir. Elle etiketlenmiş ten maskesi olmadığı için doğruluk ölçümü yapılmadı.
