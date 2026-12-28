from pathlib import Path
import csv
import cv2 as cv
from matching import measure,my_ncc,my_ssd
from fixture import grid,panel,inspect_fixture,draw
from conveyor import video
from reference import evaluate_fixture,evaluate_video
from report import report

def save(file,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with file.open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def run(folder,out):
    cv.setNumThreads(1)
    out.mkdir(exist_ok=True,parents=True)
    def load(name):
        a=cv.imread(str(folder/name),cv.IMREAD_GRAYSCALE)
        if a is None: raise ValueError(name)
        return a
    imgs=[load('fikstur_'+name+'.png') for name in 'AB']
    t=load('sablon_parca.png')
    belt=load('sablon_konveyor.png')
    xs,ys=grid(imgs,t)
    print('Cep merkezleri',xs,ys)
    assert len(xs)==6 and len(ys)==4
    methods=panel(imgs[0],t,out)
    pockets,counts,metrics=[],[],[]
    for name,a in zip('AB',imgs):
        rows,stats=inspect_fixture(a,t,name,xs,ys,out)
        draw(a,rows,name,out)
        pockets.extend(rows)
        counts.extend(stats)
        for method,fn in [('SQDIFF',my_ssd),('CCOEFF_NORMED',my_ncc)]:
            metrics.append(dict(fikstur=name,**measure(a,t,method,fn)))
    videos,events=[],[]
    for mode in ['kolay','zor']:
        print('Video işleniyor',mode,flush=True)
        rows,ev=video(folder/('konveyor_'+mode+'.mp4'),belt,t if mode=='zor' else None,out)
        videos.extend(rows)
        events.extend(ev)
    evaluate_fixture(folder,pockets,counts,methods,t.shape)
    evaluate_video(folder,videos,events)
    for file,rows in [('tek_parca',methods),('cepler',pockets),('doluluk',counts),
                      ('sureler',metrics),('sayim',videos),('gecisler',events)]:
        save(out/(file+'.csv'),rows)
    report(out,methods,pockets,counts,metrics,videos,events)
    print('Doğru cep etiketi',sum(p['uyum'] for p in pockets),'/',len(pockets))
    for r in videos:
        print(r['video'],r['sablon'],r['esik'],'sayılan',r['sayim'],'kaçan',r['kacan'])

if __name__=='__main__':
    run(Path('data'),Path('outputs'))
