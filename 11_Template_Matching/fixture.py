from matching import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter

def panel(a,t,out):
    h,w=t.shape
    fig,axes=plt.subplots(2,3,figsize=(16,8),layout='constrained')
    rows=[]
    for ax,name in zip(axes.flat,METHODS):
        scores=cv.matchTemplate(a,t,getattr(cv,'TM_'+name))
        (x,y),value=best(scores,name)
        # Her harita kendi aralığında. En iyi değer her yöntemde açık renkte.
        good=-scores if name.startswith('SQDIFF') else scores
        ax.imshow(good,cmap='magma')
        ax.plot(x,y,'+',color='#27ffff',ms=15,mew=2)
        ax.set_title(f'{name}   ({x}, {y})',fontsize=12)
        ax.axis('off')
        rows.append(dict(yontem=name,x=x,y=y,skor=value))
    fig.savefig(out/'skorlar.png',dpi=120)
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(16,8),layout='constrained')
    for ax,r in zip(axes.flat,rows):
        ax.imshow(a,cmap='gray',vmin=0,vmax=255)
        ax.add_patch(plt.Rectangle((r['x'],r['y']),w,h,ec='#26faaa',lw=2,fill=False))
        ax.set_title(r['yontem'])
        ax.axis('off')
    fig.savefig(out/'konumlar.png',dpi=120)
    plt.close(fig)
    return rows

def cluster(vals,r):
    groups=[]
    for v in sorted(vals):
        if not groups or v-np.median(groups[-1])>r: groups.append([])
        groups[-1].append(v)
    keep=max(1,int(max(map(len,groups),default=0)*.35))
    return [int(np.median(g)) for g in groups if len(g)>=keep]

def grid(images,t):
    # A ve B aynı ızgaradaysa eksik cepler iki görüntüden tamamlanabilir.
    points=[]
    for a in images:
        for angle,turned in rotations(t):
            if angle%15==0:
                points+=detections(cv.matchTemplate(a,turned,cv.TM_CCOEFF_NORMED),t.shape,.72)
    h,w=t.shape
    return cluster([p[0] for p in points],w*.50),cluster([p[1] for p in points],h*.50)

def rotations(t):
    h,w=t.shape
    for angle in range(-180,180,5):
        M=cv.getRotationMatrix2D(((w-1)/2,(h-1)/2),angle,1)
        yield angle,cv.warpAffine(t,M,(w,h),borderMode=cv.BORDER_REPLICATE)

def orientation(patch,t,templates):
    # Önce 5 derece aralıklarla ara, sonra en iyi açının çevresini daralt.
    h,w=t.shape
    def score(u):
        return float(cv.matchTemplate(patch,u,cv.TM_CCOEFF_NORMED).max())
    peak,coarse=max((score(u),d) for d,u in templates)
    best_angle=coarse
    for d in range(coarse-4,coarse+5):
        M=cv.getRotationMatrix2D(((w-1)/2,(h-1)/2),d,1)
        s=score(cv.warpAffine(t,M,(w,h),borderMode=cv.BORDER_REPLICATE))
        if s>peak: peak,best_angle=s,d
    return peak,best_angle

def inspect_fixture(a,t,name,xs,ys,out):
    h,w=t.shape
    scores=cv.matchTemplate(a,t,cv.TM_CCOEFF_NORMED)
    ssd=my_ssd(a,t)
    ncc=my_ncc(a,t)
    templates=list(rotations(t))
    points={e:detections(scores,t.shape,e) for e in [.6,.8]}
    rows=[]
    for i,y in enumerate(ys):
        for j,x in enumerate(xs):
            # Her cep için merkez çevresinde küçük kaymalara izin ver.
            u,v=x-w//2,y-h//2
            sl=np.s_[v-4:v+5,u-4:u+5]
            patch=a[v-4:v+h+4,u-4:u+w+4]
            direct=float(scores[sl].max())
            peak,angle=orientation(patch,t,templates)
            center=a[y-5:y+5,x-5:x+5].mean()
            contrast=float(a[y-12:y+13,x-12:x+13].mean()-center)
            found={e:int(any(abs(X-x)<w*.4 and abs(Y-y)<h*.4 for X,Y,_ in pts))
                   for e,pts in points.items()}
            if peak<.40:
                status='bos'
            elif contrast<20:
                status='kusurlu'
            elif abs(angle)>=4 and peak>direct+.025:
                status='ters/egik'
            elif found[.8]:
                status='dogru'
            else:
                status='kusurlu'
            rows.append(dict(fikstur=name,cep=i*len(xs)+j+1,satir=i+1,sutun=j+1,x=x,y=y,
                  nms_06=found[.6],nms_08=found[.8],skor=round(direct,6),aci=angle if status!='bos' else '',
                  donuk_skor=round(peak,6),merkez_kontrasti=round(contrast,2),tahmin=status,
                  my_ssd=round(float(ssd[sl].min()),4),my_ncc=round(float(ncc[sl].max()),7)))
    return rows,[dict(fikstur=name,esik=e,nms=len(pts)) for e,pts in points.items()]

def draw(a,rows,name,out):
    colors={'dogru':'#006b4d','bos':'#41445d','ters/egik':'#a24f00','kusurlu':'#b31540'}
    label=dict(zip(colors,['Doğru','Boş','Eğik','Kusurlu']))
    fig,ax=plt.subplots(figsize=(10,7.5),layout='constrained')
    ax.imshow(a,cmap='gray',vmin=0,vmax=255)
    ax.set_title(f'Fikstür {name}  •  Cep durumu ve düz şablon skoru',pad=12,fontsize=15)
    for row in rows:
        x,y=row['x'],row['y']
        key=row['tahmin']
        title=label[key] if key!='ters/egik' else str(row['aci'])+'°'
        ax.add_patch(plt.Rectangle((x-35,y-35),70,70,fill=False,edgecolor=colors[key],lw=2))
        ax.text(x,y+44,f"{title}  {row['skor']:.3f}",ha='center',va='center',fontsize=9.5,
                color='white',bbox=dict(facecolor=colors[key],edgecolor='none',boxstyle='round,pad=.27'))
    ax.axis('off')
    fig.savefig(out/f'fikstur_{name}.png',dpi=135)
    plt.close(fig)
