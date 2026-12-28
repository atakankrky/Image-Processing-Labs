# Stereo eşleştirme sonuçları

Tsukuba • 384×288 • OpenCV 4.6.0 • CPU, tek iş parçacığı

## Hız ve kapsama

Her yöntem için bir ısınma ve beş ölçüm yapıldı. Süreler medyandır. Okuma, çizim ve kaydetme hariç, seyrek yöntemde iki görüntünün kenar tespiti dahildir.

| Yöntem | Süre (ms) | Geçerli piksel | Kapsama (%) | MAE (px) | Hata > 1 px (%) |
|---|---:|---:|---:|---:|---:|
| StereoBM | 7.191 | 69044 | 78.731 | 1.286 | 15.393 |
| StereoSGBM | 28.314 | 81666 | 93.124 | 0.811 | 8.767 |
| SAD | 505.720 | 87696 | 100.000 | 1.728 | 23.792 |
| SSD | 436.855 | 87696 | 100.000 | 1.819 | 24.430 |
| ZNCC | 667.042 | 87696 | 100.000 | 2.071 | 25.214 |
| SGM_2_12 | 371.414 | 87696 | 100.000 | 1.139 | 13.777 |
| SGM_6_48 | 362.954 | 87696 | 100.000 | 0.985 | 11.881 |
| Sparse_SAD | 14.481 | 11572 | 13.196 | 2.293 | 28.362 |

Kapsama, referansı geçerli 87696 pikselden kaçında tahmin yapıldığını gösterir. İlk tablodaki hata değerleri her yöntemin kendi geçerli piksellerine aittir.

## Aynı kenarlarda doğruluk

Her yöntemin sonuç verdiği 9309 ortak kenar pikseli kullanıldı. MAE, tahmin ile referans arasındaki mutlak farkın ortalamasıdır. Düşük değer daha iyidir.

| Yöntem | MAE (px) | Hata > 1 px (%) |
|---|---:|---:|
| StereoBM | 1.246 | 14.814 |
| StereoSGBM | 0.761 | 9.056 |
| SAD | 1.199 | 16.672 |
| SSD | 1.303 | 17.521 |
| ZNCC | 1.280 | 15.050 |
| SGM_2_12 | 0.898 | 12.687 |
| SGM_6_48 | 0.727 | 9.346 |
| Sparse_SAD | 1.699 | 22.322 |

## Yorum

- Yoğun SAD / seyrek SAD süre oranı 34.924. Seyrek yöntemde yalnızca iki karede de kenar olan adaylar taranır.
- İki SAD yönteminin eşleştiği 11572 pikselde yoğun MAE 1.808 px, seyrek MAE 2.293 px. Kenar dışındaki alanlar seyrek haritada boş kalır. Doğru aday diğer görüntüde kenar olarak bulunmazsa yanlış eşleşme olabilir.
- Yumuşatma cezaları (2, 12) iken MAE 1.139 px, (6, 48) iken 0.985 px. Fazla yumuşatma ince nesnelerin sınırlarını silebilir.
- Bu ölçümler tek sahneye ve kullanılan CPU’ya aittir. Örtülen bölgeler ayrıca maskelenmedi.

[Sayısal sonuçlar](metrics.csv) · [Renkli haritalar](comparison.png)
