import pickle,numpy as np,cv2,os
from PIL import Image
from scipy import ndimage as ndi
im=cv2.cvtColor(cv2.imread('../../../reference/mockup-v3.png'),cv2.COLOR_BGR2RGB)
masks={m[0]:m for m in pickle.load(open('masks.pkl','rb')) if m[0].endswith('R')}
cut={}
os.makedirs('spr',exist_ok=True)
sheet=Image.new('RGBA',(1500,300),(60,70,60,255)); x=0
for n,(nm,x0,y0,fg) in masks.items():
    fg=fg.copy()
    if n=='batR': fg[int(fg.shape[0]*0.8):]=False
    if n in cut:
        rows=np.where(fg.any(1))[0]; hgt=rows.max()-rows.min()
        fg[rows.max()-int(hgt*cut[n]):]=False
    op=ndi.binary_opening(fg,structure=np.ones((3,3)),iterations=3)
    lab,k=ndi.label(op); s=ndi.sum(op,lab,range(1,k+1)); op=lab==(1+int(np.argmax(s)))
    fg=ndi.binary_dilation(op,iterations=3)&fg
    fg=ndi.binary_fill_holes(fg)
    fe=ndi.binary_erosion(fg,iterations=1)
    al=cv2.GaussianBlur(fe.astype(np.float32),(0,0),0.8)
    if n in cut:  # soft fade at feet
        ys=np.where(fe.any(1))[0]; yb=ys.max()
        for d in range(6): al[yb-d]*= (d+1)/7
    rgba=np.dstack([im[y0:y0+fg.shape[0],x0:x0+fg.shape[1]],(al*255).astype(np.uint8)])
    ys,xs=np.where(al>0.02); rgba=rgba[ys.min():ys.max()+1,xs.min():xs.max()+1]
    Image.fromarray(rgba).save(f'spr/{n}.png')
    t=Image.fromarray(rgba); t.thumbnail((190,280)); sheet.paste(t,(x,0),t); x+=t.width+8
    print(n,rgba.shape[:2])
sheet.save('spr/sheet.png')
