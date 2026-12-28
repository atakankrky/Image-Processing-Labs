"""C++ tahminlerinden ölçümleri ve hata örneklerini yeniden üretir."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

out = Path('outputs')
classes = ['airplanes', 'Motorbikes', 'watch', 'bonsai', 'butterfly']
labels = ['Uçak', 'Motosiklet', 'Saat', 'Bonsai', 'Kelebek']
modes = {'color':'Renk', 'lbp':'LBP', 'hog':'HOG', 'all':'Renk + LBP + HOG'}
names = {'SVM_linear':'Doğrusal SVM', 'SVM_RBF':'RBF SVM', 'RTrees':'RTrees'}
for key, name in [('Manual','Kendi k-NN kodum'), ('OpenCV','OpenCV k-NN')]:
    for k in [1,3,5]:
        names[f'{key}_{k}'] = f'{name}  ·  k = {k}'

def read(p):
    with open(p, encoding='utf8') as f:
        return list(csv.DictReader(f))

def pct(n, total=147):
    return ('%'+format(100*n/total,'.2f')).replace('.',',')

split = read('split.csv')
assert len(split) == len({r['path'] for r in split}) == len({r['sha256'] for r in split}) == 491
test = {r['path']:r['label'] for r in split if r['split']=='test'}
assert len(test)==147
val = {r['model']:int(r['correct']) for r in read(out/'validation.csv')}
best = (out/'selected.txt').read_text().strip()
assert val[best]==max(val.values())
pred = read(out/'predictions.csv')
groups = {m:[r for r in pred if r['features']==m] for m in modes}
assert len(pred)==588
scores, matrices = {}, {}
with open(out/'confusion.csv','w',newline='') as mf, open(out/'accuracy.csv','w',newline='') as af:
    mc, ac = csv.writer(mf), csv.writer(af)
    mc.writerow(['features','model','actual']+classes)
    ac.writerow(['features','model','correct','total','accuracy'])
    for mode, rows in groups.items():
        assert len(rows)==147 and {r['path']:r['actual'] for r in rows}==test
        for key in names:
            mat = np.zeros((5,5),dtype=int)
            for r in rows:
                i,j = int(r['actual']),int(r[key])
                assert 0<=i<5 and 0<=j<5
                mat[i,j]+=1
            assert mat.sum(1).tolist()==[30,30,30,30,27]
            matrices[mode,key]=mat
            hits=scores[mode,key]=int(mat.trace())
            ac.writerow([mode,key,hits,len(rows),round(hits/len(rows),8)])
            for i,row in enumerate(mat):
                mc.writerow([mode,key,classes[i],*row])

def plot_matrices():
    fig, axes = plt.subplots(3,3,figsize=(12.7,11.3))
    fig.subplots_adjust(top=.865,bottom=.055,left=.055,right=.985,hspace=.45,wspace=.25)
    fig.text(.045,.952,'Karışıklık matrisleri',fontsize=21,weight='bold',color='#102c44')
    fig.text(.045,.916,'Renk + LBP + HOG    /    Satırlar gerçek sınıfı, sütunlar tahmini gösterir. Her hücre bir görüntü sayısıdır.',fontsize=12,color='#37566c')
    cmap=LinearSegmentedColormap.from_list('ton',['#eff5f7','#8dd6c6','#147f87','#143456'])
    for ax,key in zip(axes.flat,names):
        mat=matrices['all',key]
        ax.imshow(mat,cmap=cmap,vmin=0,vmax=30,aspect='auto')
        ax.set_title(names[key]+'    '+pct(scores['all',key]),fontsize=11,weight='bold',pad=8,color='#143456')
        ax.set_xticks(range(5),labels,fontsize=8)
        ax.set_yticks(range(5),labels,fontsize=9)
        ax.tick_params(length=0,pad=5)
        for s in ax.spines.values(): s.set_visible(False)
        for (i,j),v in np.ndenumerate(mat):
            ink='white' if v>=17 else '#102c44' if v else '#8196a1'
            ax.text(j,i,str(v),ha='center',va='center',color=ink,weight='bold' if v else 'normal')
    fig.savefig(out/'confusion.png',dpi=140)
    plt.close(fig)

# Gözlemler dosya ve tahmin çiftine bağlı. Farklı çalıştırmada yanlış yorum eşleştirilmez.
notes = {
('watch','0184',4):'Kadran solda kalıyor. Metal kayıştaki tekrarlanan parlak kenarlar, kanat üzerindeki desenlere benzeyebilir.',
('butterfly','0026',3):'Çiçeğin sapı, üstündeki kanatlarla birlikte ince bir gövde ve geniş bir ağaç tepesi görünümü oluşturuyor.',
('watch','0109',4):'Küçük dikdörtgen kadranın üstündeki denizyıldızı ve desenli kayış, saatten daha belirgin kenarlar oluşturuyor.',
('butterfly','0061',2):'Çizimdeki ince çizgiler açık ve düz zeminde merkezden dışarı uzanıyor. Bunlar saat ibrelerine benzeyebilir.',
('butterfly','0046',2):'Çizimin çevresindeki geometrik çerçeve ve merkezden çıkan doğrular, kadrandaki bölmelere benziyor.',
('airplanes','0355',4):'Uçağın gövdesi ağaçlarla benzer tonda. Duman alt sınırı örtüyor ve iki yana açılan kanatlar daha belirgin kalıyor.',
('bonsai','0028',4):'Çiçek desenli örtü görüntünün büyük bölümünü kaplıyor. Örtünün renk ve dokusu ağacın siluetini ayırt etmeyi zorlaştırabilir.',
('butterfly','0038',3):'Geniş yeşil yapraklar görüntüye hâkim. Üstteki kelebeğin çevresinde bonsai örneklerindeki gibi yoğun bitki dokusu var.',
('watch','0085',3):'Saat, geniş ve açık renkli bir alanın ortasında kalıyor. Kadrandaki ayrıntılar küçültme sırasında kaybolabilir.',
('watch','0007',3):'Koyu zemin ve eğik kutu görüntünün çoğunu kaplıyor. Küçük, parlak kadranın içindeki çizgiler zor seçiliyor.'
}
errors=[r for r in groups['all'] if r['actual']!=r[best]]
def examples():
    shown=errors[:10]
    if not shown: return []
    h=(len(shown)+1)//2
    fig,axes=plt.subplots(h,2,figsize=(10,3.12*h),squeeze=False)
    fig.subplots_adjust(top=1-.18/h,bottom=.07/h,hspace=.38,wspace=.08)
    comments=[]
    for ax in axes.flat: ax.axis('off')
    for num,(ax,r) in enumerate(zip(axes.flat,shown),1):
        p=Path(r['path'])
        i,j=int(r['actual']),int(r[best])
        with Image.open(p) as photo: ax.imshow(photo.convert('RGB'))
        pair=f'{labels[i]} → {labels[j]}'
        ax.set_title(f'{num:02d}    {pair}    /    {p.name}',color='#143456',fontsize=11,weight='bold')
        note=notes.get((classes[i],p.stem[-4:],j),'Tüm kareden çıkarılan öznitelikler arka planın desenlerini de içeriyor. Nesneyi kırparak bu etki sınanabilir.')
        comments.append(f'{num}. **[{pair}](../{p.as_posix()})** — {note}')
    fig.savefig(out/'errors.png',dpi=125,bbox_inches='tight')
    plt.close(fig)
    return comments

plot_matrices()
comments=examples()
v=(out/'version.txt').read_text().strip()
hits=scores['all',best]
report=['# Nesne sınıflandırma sonuçları','',
    f'**{names[best]}**, üç öznitelik birlikte kullanıldığında 147 test fotoğrafından **{hits}** tanesini doğru sınıflandırdı (**{pct(hits)}**).','',
    '## Model seçimi','',
    'Uçak, motosiklet, saat ve bonsai sınıflarının her birini 70 eğitim ve 30 test örneğine ayırdım. Kelebek sınıfında 64 eğitim ve 27 test örneği var. Tohum 42. Her fotoğrafın tamamını 128×128 piksele ölçekledim.','',
    'İlk aşamada 275 örnekle eğitim yaptım. Kalan 69 eğitim örneğindeki doğrulukla model seçtim. SVM için OpenCV trainAuto ile üç katlı çapraz doğrulama kullandım. C ve RBF için γ adayları 0,1, 1 ve 10 idi. Doğrusal çekirdekte γ kullanılmıyor. RTrees için en fazla 16 seviye ve 100 ağaç kullandım.','',
    f'Sonra bütün modelleri her öznitelik grubu için 344 örnekte yeniden eğittim. Test görüntülerini ancak modelleri kaydettikten sonra okudum. Tahminleri OpenCV {v} ile modelleri diskten yükleyerek aldım.','',
    '## Birleşik vektörle karşılaştırma','',
    '| Yöntem | Doğrulama | Test | Test doğruluğu |','|:--|--:|--:|--:|']
for key,name in names.items():
    n=scores['all',key]
    report.append(f'| {name} | {val[key]}/69 | {n}/147 | {pct(n)} |')
diffs=[sum(r[f'Manual_{k}']!=r[f'OpenCV_{k}'] for r in groups['all']) for k in (1,3,5)]
agreement = 'k = 1, 3 ve 5 için kendi k-NN kodum ile OpenCV her test fotoğrafında aynı sınıfı tahmin etti.' if not any(diffs) else f'k = 1, 3 ve 5 için farklı tahmin sayıları sırasıyla {diffs[0]}, {diffs[1]} ve {diffs[2]}.'
report+=['',agreement+' Oylar eşitse küçük sınıf numarasını seçtim.','',
    '![Dokuz karışıklık matrisi](confusion.png)','',
    f'## Özniteliklerin etkisi · {names[best]}','',
    '| Öznitelik | Boyut | Doğru | Test doğruluğu |','|:--|--:|--:|--:|']
for mode,dim in zip(modes,[512,256,8100,8868]):
    n=scores[mode,best]
    report.append(f'| {modes[mode]} | {dim} | {n}/147 | {pct(n)} |')
delta=hits-scores['hog',best]
report+=['',f'Birleşik vektör ile yalnız HOG arasındaki doğru sayısı farkı {delta:+d}. Bu fark tek bir veri bölünmesine ait.','',
         f'## Hata incelemesi · {len(errors)} yanlış tahmin','',
         'Soldaki etiket gerçek sınıfı, sağdaki tahmini gösteriyor. Aşağıdaki olası nedenler fotoğraflardaki görsel ipuçlarına dayanıyor. Etkilerini sınamak için aynı bölünmede yalnız nesne çevresini kırparak deneyi tekrarlamak gerekir.','']
if comments: report+=['![Yanlış tahminler](errors.png)','',*comments,'']
report+=['[Doğruluklar](accuracy.csv) · [Tüm matrisler](confusion.csv) · [SVM parametreleri](params.csv) · [Tahminler](predictions.csv) · [Veri kaynağı ve lisans](../README.md)']
(out/'results.md').write_text('\n'.join(report)+'\n',encoding='utf8')
print('\n'.join(report[:5]),'\n',matrices['all',best])
