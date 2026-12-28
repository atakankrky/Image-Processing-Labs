"""Gri görüntülerde şablon eşleştirme. Koordinatlar sol üst köşeye aittir."""
import cv2 as cv
import numpy as np
from time import perf_counter

METHODS = ['SQDIFF','SQDIFF_NORMED','CCORR','CCORR_NORMED','CCOEFF','CCOEFF_NORMED']

def window_sum(a, h, w):
    s = np.pad(a, ((1,0),(1,0))).cumsum(0).cumsum(1)
    return s[h:,w:] - s[:-h,w:] - s[h:,:-w] + s[:-h,:-w]

def cross(a,t):
    # Geçerli konumlarda dairesel sarma yok. Ters FFT'den sadece bu alanı al.
    h,w = t.shape
    H,W = a.shape
    if h>H or w>W:
        raise ValueError('Şablon görüntüden büyük.')
    ft = np.fft.rfft2(t, s=a.shape, axes=(0,1))
    raw = np.fft.irfft2(np.fft.rfft2(a)*ft.conj(), s=a.shape, axes=(0,1))
    return raw[:H-h+1,:W-w+1]

def my_ssd(image,template):
    a,t = image.astype(float),template.astype(float)
    # Toplam (I-T)^2 = toplam I^2 + toplam T^2 - 2 toplam IT
    return np.maximum(window_sum(a*a,*t.shape) + (t*t).sum() - 2*cross(a,t),0)

def my_ncc(image,template):
    a,t = image.astype(float),template.astype(float)
    t -= t.mean()
    if not np.any(t):
        return np.ones((a.shape[0]-t.shape[0]+1,a.shape[1]-t.shape[1]+1))
    energy = window_sum(a*a,*t.shape) - window_sum(a,*t.shape)**2/t.size
    denom = np.sqrt(np.maximum(energy,0)*(t*t).sum())
    # Ortalama çıkarılmış şablonun toplamı sıfır, payda sabit pencere için sıfır olur.
    num = cross(a,t)
    return np.clip(np.divide(num,denom,out=np.zeros_like(num),where=denom>1e-9),-1,1)

def best(scores,name):
    low,high,p,q = cv.minMaxLoc(scores)
    return (p,low) if name.startswith('SQDIFF') else (q,high)

def measure(a,t,method,fn):
    def timed(f):
        result = f()
        times = []
        for _ in range(3):
            start = perf_counter()
            result = f()
            times.append((perf_counter()-start)*1000)
        return result, round(float(np.median(times)),3)
    ref,tc = timed(lambda:cv.matchTemplate(a,t,getattr(cv,'TM_'+method)))
    own,tn = timed(lambda:fn(a,t))
    assert own.shape==ref.shape and np.isfinite(own).all()
    p,_ = best(ref,method)
    q,_ = best(own,method)
    diff = np.abs(own-ref)
    return dict(yontem=fn.__name__,opencv_ms=tc,numpy_ms=tn,opencv_xy=p,numpy_xy=q,
                uzaklik_px=round(float(np.linalg.norm(np.subtract(p,q))),3),
                ort_fark=float(diff.mean()),maks_fark=float(diff.max()))

def detections(scores,shape,threshold):
    h,w = shape
    peaks = cv.dilate(scores,np.ones((5,5),np.uint8))
    ys,xs = np.where((scores>=threshold)&(scores==peaks))
    if not len(xs):
        return []
    boxes = [[int(x),int(y),w,h] for x,y in zip(xs,ys)]
    values = scores[ys,xs].tolist()
    keep = cv.dnn.NMSBoxes(boxes,values,threshold-1e-6,0.3)
    return [(boxes[i][0]+w/2,boxes[i][1]+h/2,values[i]) for i in np.ravel(keep)]
