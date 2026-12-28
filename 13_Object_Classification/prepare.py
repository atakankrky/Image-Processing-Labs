"""Ders için seçilen örnekleri resmî Caltech-101 ZIP dosyasından yeniden üretir."""
import csv, hashlib, random, sys, tarfile, zipfile
from pathlib import Path

CLASSES = ['airplanes','Motorbikes','watch','bonsai','butterfly']
SEED = 42

def prepare(archive):
    with open(archive,'rb') as f:
        if hashlib.md5(f.read()).hexdigest() != '3138e1922a9193bfa496528edbbc45d0':
            raise ValueError('Caltech-101 v1.0 dosya doğrulaması başarısız.')
    images={name:{} for name in CLASSES}
    with zipfile.ZipFile(archive) as z, z.open('caltech-101/101_ObjectCategories.tar.gz') as f:
        with tarfile.open(fileobj=f,mode='r|gz') as tar:
            for item in tar:
                p=Path(item.name)
                cls=p.parent.name
                if cls in images and item.isfile() and p.match('image_*.jpg'):
                    images[cls][p.name]=tar.extractfile(item).read()
    rng=random.Random(SEED)
    rows=[]
    unique=set()
    for label,name in enumerate(CLASSES):
        files=sorted(images[name])
        rng.shuffle(files)
        chosen=[]
        for file in files:
            content=images[name][file]
            key=hashlib.sha256(content).hexdigest()
            if key in unique: continue
            unique.add(key)
            dest=Path('data')/name/file
            dest.parent.mkdir(exist_ok=True,parents=True)
            dest.write_bytes(content)
            chosen.append((label,name,dest.as_posix(),key))
            if len(chosen)==100: break
        n=round(.7*len(chosen))
        v=round(.2*n)
        for i,t in enumerate(chosen):
            rows.append((*t,'train' if i<n else 'test','fit' if i<n-v else 'validation' if i<n else 'test'))
        print(name,len(chosen),n,len(chosen)-n)
    rng.shuffle(rows)
    with open('split.csv','w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['label','class','path','sha256','split','selection'])
        writer.writerows(rows)

if __name__=='__main__': prepare(sys.argv[1])
