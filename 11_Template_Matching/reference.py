"""Bu modül yalnızca tahminlerden sonra çalışır. JSON etiketleri tespitte kullanılmaz."""
import json
from collections import Counter

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def evaluate_fixture(folder,pockets,counts,methods,shape):
    for name in 'AB':
        truth=read(folder/f'fikstur_{name}_dogru_cevap.json')
        by_cell={(r['satir']+1,r['sutun']+1):r for r in truth['cepler']}
        group=[r for r in pockets if r['fikstur']==name]
        assert len(group)==len(by_cell)
        for r in group:
            ref=by_cell[r['satir'],r['sutun']]
            x,y=ref['merkez_xy']
            assert abs(x-r['x'])<=5 and abs(y-r['y'])<=5
            angle=ref.get('aci_derece',0)
            label=ref['durum']
            if label=='dolu':
                label='ters/egik' if angle else 'dogru'
            r.update(referans=label,referans_aci=angle if label!='bos' else '',uyum=int(label==r['tahmin']))
        for r in counts:
            if r['fikstur']!=name: continue
            key='nms_06' if r['esik']==.6 else 'nms_08'
            correct=sum(p[key] for p in group if p['referans']=='dogru')
            r.update(dogru_yonlu_tespit=correct,diger_aday=r['nms']-correct,
                     kacan_dogru=truth['dolu_dogru_yonlu']-correct,
                     son_etiket_uyumu=sum(p['uyum'] for p in group),toplam_cep=len(group))
    h,w=shape
    for r in methods:
        x,y=r['x']+w/2,r['y']+h/2
        p=min((p for p in pockets if p['fikstur']=='A'),key=lambda p:(p['x']-x)**2+(p['y']-y)**2)
        if abs(p['x']-x)<=5 and abs(p['y']-y)<=5:
            r.update(cep=p['cep'],referans=p['referans'])
        else: r.update(cep='',referans='cep disi')

def evaluate_video(folder,videos,events):
    for r in videos:
        name=r['video']
        data=read(folder/(name+'_dogru_cevap.json'))
        boxes=read(folder/(name+'_kare_kutulari.json'))['kareler']
        assert len(boxes)==data['kare_sayisi']==r['kare_sayisi']
        pending=list(data['gecisler'])
        hits=Counter()
        for ev in events:
            if any(ev[k]!=r[k] for k in ('video','sablon','esik')): continue
            # Tam piksele yuvarlanan kutu merkezi geçişi bir kare kaydırabilir.
            match=min(pending,key=lambda ref:abs(ref['kare']-ev['kare']),default=None)
            if match and abs(match['kare']-ev['kare'])<=1:
                pending.remove(match)
                obj=min(boxes[ev['kare']],key=lambda b:abs(b['merkez_xy'][0]-480))
                ev.update(tur=match['tur'],referans_kare=match['kare'],kare_farki=ev['kare']-match['kare'],
                          gercek_x=obj['merkez_xy'][0])
            else:
                ev['tur']='diger'
            hits[ev['tur']]+=1
        target=data['cizgiyi_gecen_hedef_parca']
        missed=[str(e['kare']) for e in pending if e['tur']=='hedef']
        assert sum(hits.values())==r['sayim'] and len(missed)==target-hits['hedef']
        r.update(referans=target,hedef=hits['hedef'],kare_pul=hits['square'],somun=hits['hex'],
                 diger=hits['diger'],kacan=len(missed),fark=r['sayim']-target,kacan_kareler=' '.join(missed))
