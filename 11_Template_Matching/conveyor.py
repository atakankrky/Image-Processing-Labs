from matching import detections
import numpy as np
import cv2 as cv

LINE = 480
LEVELS = [i/10 for i in range(5,10)]
BASE = 0.8

class Counter:
    def __init__(self,shape):
        self.h,self.w = shape
        self.live = {}
        self.next_id = 0
        self.events = []

    def step(self,frame,points):
        # Eşleştirmeden önce kısa bir süre kaybolan izleri de koru.
        self.live = {i:v for i,v in self.live.items() if frame-v[2]<=4}
        pairs = []
        for i,(x,y,last,vx,done) in self.live.items():
            dt = frame-last
            for j,(u,v,s) in enumerate(points):
                if -(0.22*self.w)<=u-x<=max(30,self.w*.85)*dt and abs(y-v)<=self.h*.48:
                    pairs.append((abs(u-x-vx*dt)+2*abs(y-v),i,j))
        used,assigned = set(),{}
        for cost,i,j in sorted(pairs):
            if i not in used and j not in assigned:
                used.add(i)
                assigned[j] = i
        visible = []
        for j,(x,y,s) in enumerate(points):
            if j in assigned:
                i = assigned[j]
                px,py,last,speed,done = self.live[i]
                vx = (x-px)/(frame-last)
                if not done and px<LINE<=x:
                    done = True
                    self.events.append(dict(kare=frame,iz=i,x=x,y=y,skor=round(s,5)))
            else:
                i = self.next_id
                self.next_id += 1
                vx,done = 0,False
            self.live[i] = (x,y,frame,vx,done)
            visible.append((x,y,i,s))
        return visible

def video(path,template,alternate,out):
    cap = cv.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(str(path))
    fps = cap.get(cv.CAP_PROP_FPS) or 25
    W,H = [int(cap.get(c)) for c in [cv.CAP_PROP_FRAME_WIDTH,cv.CAP_PROP_FRAME_HEIGHT]]
    if W<=LINE:
        raise ValueError('Video x=480 çizgisi için çok dar.')
    name = path.stem
    dest = out/(name+'_sayim.mp4')
    writer = cv.VideoWriter(str(dest),cv.VideoWriter_fourcc(*'mp4v'),fps,(W,H))
    if not writer.isOpened():
        raise RuntimeError('MP4 kaydı başlatılamadı.')
    h,w = template.shape
    levels = LEVELS if alternate is not None else [BASE]
    tracks = {e: Counter(template.shape) for e in levels}
    if alternate is not None:
        tracks['fikstur'] = Counter(alternate.shape)
    n = 0
    best_score = -1
    alt_score = -1
    first = None
    try:
        while True:
            ok,bgr = cap.read()
            if not ok: break
            n += 1  # JSON dosyalarında kareler sıfırdan başlıyor.
            gray = cv.cvtColor(bgr,cv.COLOR_BGR2GRAY)
            scores = cv.matchTemplate(gray,template,cv.TM_CCOEFF_NORMED)
            best_score = max(best_score,float(scores.max()))
            candidates = detections(scores,template.shape,min(levels))
            for e in levels:
                tr = tracks[e]
                before = len(tr.events)
                current = tr.step(n-1,[p for p in candidates if p[2]>=e])
                if e==BASE: visible=current
                if alternate is not None and len(tr.events)>before:
                    for ev in tr.events[before:]:
                        x,y = int(ev['x']),int(ev['y'])
                        crop=bgr[max(0,y-h):y+h,max(0,x-w):x+w]
                        folder=out/'gecisler'
                        folder.mkdir(exist_ok=True)
                        ev['kesit']=f"gecisler/{n-1:05d}_{x}_{y}.jpg"
                        cv.imwrite(str(out/ev['kesit']),crop)
            if alternate is not None:
                other = cv.matchTemplate(gray,alternate,cv.TM_CCOEFF_NORMED)
                alt_score = max(alt_score,float(other.max()))
                tracks['fikstur'].step(n-1,detections(other,alternate.shape,BASE))
            cv.line(bgr,(LINE,0),(LINE,H-1),(40,200,255),2)
            cv.putText(bgr,'x = 480',(LINE+10,30),0,.6,(40,200,255),2,cv.LINE_AA)
            for x,y,i,s in visible:
                x0,y0=int(x-w/2),int(y-h/2)
                cv.rectangle(bgr,(x0,y0),(x0+w,y0+h),(80,240,70),2)
                cv.putText(bgr,f'#{i} {s:.2f}',(x0,max(16,y0-5)),0,.45,(40,240,140),1,cv.LINE_AA)
            count = len(tracks[BASE].events)
            cv.rectangle(bgr,(0,0),(295,40),(32,30,22),-1)
            cv.putText(bgr,f'Sayim: {count}   |   Esik: {BASE}',(10,28),0,.75,(240,250,255),2,cv.LINE_AA)
            writer.write(bgr)
            if first is None or (count and first[0]==0):
                first = count,bgr.copy()
    finally:
        writer.release()
        cap.release()
    if n!=600: raise ValueError(f'600 kare bekleniyordu, {n} kare okundu.')
    cv.imwrite(str(out/(name+'_ornek.jpg')),first[1])
    check = cv.VideoCapture(str(dest))
    assert check.isOpened() and int(check.get(cv.CAP_PROP_FRAME_COUNT))==n and check.read()[0]
    check.release()
    rows,events=[],[]
    for e,tr in tracks.items():
        alt = e=='fikstur'
        key = dict(video=name,sablon='fikstur' if alt else 'konveyor',esik=BASE if alt else e)
        rows.append(dict(**key,kare_sayisi=n,sayim=len(tr.events),tepe=round(alt_score if alt else best_score,5)))
        events.extend([{**key,**ev} for ev in tr.events])
    # Tarayıcıda oynatmak için varsa FFmpeg ile H.264 biçimine dönüştür.
    import shutil, subprocess
    if shutil.which('ffmpeg'):
        tmp=dest.with_suffix('.tmp.mp4')
        cmd=['ffmpeg','-loglevel','error','-y','-i',str(dest),'-an','-c:v','libx264','-threads','3',
             '-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
        if subprocess.run(cmd).returncode==0:
            tmp.replace(dest)
        else:
            tmp.unlink(missing_ok=True)
    return rows,events
