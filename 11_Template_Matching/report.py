import cv2 as cv
import numpy as np
from collections import Counter

def report(out,methods,pockets,counts,metrics,videos,events):
    lines=[]
    add=lines.append
    add('# Şablon eşleştirme sonuçları\n')
    add(f'OpenCV {cv.__version__} ve NumPy {np.__version__}. Koordinatlar piksel cinsinden. Cep numaraları sol üstten başlayarak satır satır 1–24, video kareleri ise 0–599 aralığında.\n')
    add('## 1. Fikstür A üzerinde en iyi konum\n')
    add('Haritalarda açık ton daha iyi eşleşmeyi, artı işareti seçilen sol üst köşeyi gösterir. Her haritanın renk aralığı ayrıdır. SQDIFF ailesinde en küçük, diğer dört yöntemde en büyük skor seçildi.\n')
    add('![Altı skor haritası](skorlar.png)\n')
    for r in methods:
        add(f"- **{r['yontem']}** → ({r['x']}, {r['y']}), cep {r['cep']}, {r['referans']}.")
    add('\nTemiz ışıkta altı yöntem de doğru yönlü bir parça buldu. Aynı parçanın birçok kopyası olduğu için farklı cepler geçerli. CCORR ham çarpımları topladığı için parlaklığa duyarlı. CCOEFF ortalamayı çıkarıyor. Normalizasyon kontrast farkının etkisini de azaltıyor.\n')
    add('![Yeşil kutular her yöntemin seçtiği parçayı gösteriyor](konumlar.png)\n')
    add('## 2. Doluluk kontrolü\n')
    add('Önce düz şablonla TM_CCOEFF_NORMED haritasının yerel tepeleri bulundu. NMSBoxes ile örtüşme oranı 0,30’u aşan tekrarlı kutular elendi. Ardından her cepte açı ve merkez deliği kontrol edildi.\n')
    for name in 'AB':
        group=[p for p in pockets if p['fikstur']==name]
        c=Counter(p['tahmin'] for p in group)
        add(f"**Fikstür {name}** · {c['dogru']} doğru, {c['bos']} boş, {c['ters/egik']} ters/eğik, {c['kusurlu']} kusurlu. Cevap anahtarıyla uyum {sum(p['uyum'] for p in group)}/{len(group)}.\n")
        for p in group:
            if p['tahmin']=='ters/egik':
                add(f"- {p['cep']}. cepte düz şablon skoru {p['skor']:.3f}. Şablon {p['aci']}° döndürülünce skor {p['donuk_skor']:.3f} oldu.")
        add(f"\n![Fikstür {name}](fikstur_{name}.png)\n")
    add('A’da her iki eşikte de 20 aday kaldı. B’de 0,6 eşiği 19, 0,8 eşiği 18 aday verdi. 23. cepteki deliksiz parçanın skoru 0,683 olduğu için ikinci eşikte elendi. 4. cepteki 6° eğik parçanın skoru 0,879 olduğu için iki eşiği de geçti. Açı kontrolünden sonra 17 doğru parça kaldı. [Cep kayıtları](cepler.csv) · [NMS sonuçları](doluluk.csv)\n')
    add('## 3. NumPy ve OpenCV karşılaştırması\n')
    add('Bir ısınma turundan sonra üç çalıştırmanın ortanca süresi alındı. MAE, iki skor haritasının tüm geçerli konumlarındaki ortalama mutlak farktır. Son sütun seçilen iki konumun Öklid uzaklığıdır.\n')
    add('| Görüntü | Yöntem | NumPy (ms) | OpenCV (ms) | MAE | En büyük fark | Konum farkı (px) |')
    add('|---|---|---:|---:|---:|---:|---:|')
    for r in metrics:
        add(f"| {r['fikstur']} | {r['yontem']} | {r['numpy_ms']:.3f} | {r['opencv_ms']:.3f} | {r['ort_fark']:.3g} | {r['maks_fark']:.3g} | {r['uzaklik_px']} |")
    add('\nKare fark toplamı ile normalize korelasyonun ölçekleri farklı. NumPy 64 bit kayan nokta ile hesaplıyor. OpenCV skor haritası 32 bit olduğu için işlem sırası ve yuvarlama küçük farklar oluşturabiliyor. [Tam ölçümler](sureler.csv)\n')
    b=[p for p in pockets if p['fikstur']=='B']
    n=sum(p['referans']=='dogru' for p in b)
    def hit(key,reverse):
        ranked=sorted(b,key=lambda p:p[key],reverse=reverse)
        return sum(p['referans']=='dogru' for p in ranked[:n])
    add(f"B’de her iki uygulama da en iyi eşleşmeyi aynı doğru parçada buldu. Işığın etkisini görmek için her cebin en iyi skorunu sıraladım. Referansta {n} doğru yönlü parça var. İlk {n} sırada SSD ile {hit('my_ssd',False)}, NCC ile {hit('my_ncc',True)} doğru parça yer aldı. Bu sıralama yalnızca değerlendirme için kullanıldı.\n")
    add('Örneğin karanlık köşedeki sağlam 19. cep, SSD sıralamasında deliksiz 23. cebin gerisinde kaldı. NCC skorları sırasıyla 0,931 ve 0,683 oldu. NCC pencerenin ortalamasını çıkarıp kontrastı normalize ettiği için yavaş değişen aydınlatmadan daha az etkileniyor. Pencere içindeki sert gölgeler yine de skoru değiştirebilir.\n')
    add('## 4. Konveyörde sayım\n')
    add('Her karede parça merkezleri önceki izlerle eşleştirildi. Bir iz ilk defa x < 480 konumundan x ≥ 480 konumuna geldiğinde sayaç arttı. Cevap dosyaları tahminlerden sonra açıldı. Geçişler ±1 kare toleransla bire bir eşleştirildi.\n')
    for r in videos:
        if r['sablon']=='konveyor' and r['esik']==.8:
            add(f"- [{r['video']} videosu]({r['video']}_sayim.mp4) · {r['sayim']} sayım, {r['referans']} hedef.")
    add('')
    for e in events:
        if e['sablon']=='konveyor' and e['esik']==.8 and e.get('kare_farki'):
            add(f"- {e['video']} için {e['kare']}. karede merkez x = {e['gercek_x']}, ölçüm x = {e['x']}. Referans geçişi {e['referans_kare']}. karede.")
    add('\nTam piksel koordinatına yuvarlama bu iki geçişi birer kare erkene taşıdı. Sayım değişmedi. [Tüm geçişler](gecisler.csv)\n')
    add('## 5. Zor videoda eşik ve şablon deneyi\n')
    add('| Şablon | Eşik | Sayım | Doğru hedef | Kare pul | Somun | Kaçan hedef |')
    add('|---|---:|---:|---:|---:|---:|---:|')
    for r in videos:
        if r['video']=='konveyor_zor':
            add(f"| {r['sablon']} | {r['esik']:.1f} | {r['sayim']} | {r['hedef']} | {r['kare_pul']} | {r['somun']} | {r['kacan']} |")
    add('\n- 0,9 eşiğinde 209, 261, 396 ve 482. karelerde geçen dört hedef kaçtı. 0,8 bu beş deneme içinde tüm hedefleri hatasız sayan tek eşik oldu.')
    add('- Eşik 0,7’ye inince dört kare pul da sayıldı. 0,6’da sonuç aynı kaldı. 0,5’te üç somun da sayıldı.')
    add(f"- Fikstür şablonuyla en yüksek skor {videos[-1]['tepe']:.3f} oldu. 0,8 eşiğinde hiç geçiş algılanmadı. 68×68 fikstür şablonunda yuva kenarı var. 66×66 konveyör şablonunda parçanın çevresinde bant görünüyor. Boyut ve arka plan farkı piksel eşleşmesini zayıflattı.\n")
    add('Bu sonuçlar ders veri setindeki iki videoya ait. Farklı bir bant ve ışıkta eşik yeniden denenmeli. [Sayım sonuçları](sayim.csv)')
    (out/'Sonuclar.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
