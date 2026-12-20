import numpy as np, cv2, math, pickle
from scipy import ndimage as ndi
im=cv2.cvtColor(cv2.imread('../../../reference/mockup-v3.png'),cv2.COLOR_BGR2RGB)
h,w=im.shape[:2]
X0,Y0T,Y0B=int(w*0.5),int(h*0.14),int(h*0.66)
# right panel (flood method) boxes in full coords
rp=[('goblinR','t',0,86,30,185),('mushR','t',88,172,30,185),('skelR','t',176,268,25,185),('bruteR','t',260,392,45,185),
('batR','t',392,490,60,185),('iceGR','t',488,628,15,185),('lavaR','t',622,782,0,185),
('elfR','b',0,190,10,258),('witchR','b',192,372,20,258),('dwarfR','b',362,590,10,258),('iceMR','b',592,785,0,258)]
# board boxes (board coords, +80 y)
bd=[('redA',130,185,245,285),('iceK',385,180,490,285),('elfA',570,185,640,290),('mush1',470,265,525,330),('gobP',360,120,415,175),
('gobS',690,345,745,405),('brutes',45,365,165,480),('gob2',245,425,300,515),('gob3',470,465,545,530),('witchC',335,380,445,465),
('witchR2',625,390,715,500),('golemB',325,470,460,570),('elfL',160,550,260,665),('knightG',285,555,385,680),('iceM2',545,565,635,680),('mush2',585,695,640,755)]
masks=[]  # (name, x0,y0,mask(bool,box))
def clean(m):
    m=ndi.binary_opening(m,iterations=1)
    lab,n=ndi.label(m)
    if n>1:
        s=ndi.sum(m,lab,range(1,n+1)); m=np.isin(lab,[i+1 for i,v in enumerate(s) if v>0.05*s.max()])
    return ndi.binary_fill_holes(m)
for name,row,x0,x1,y0,y1 in rp:
    oy=Y0T if row=='t' else Y0B
    c=im[oy+y0:oy+y1,X0+x0:X0+x1].astype(float)
    bord=np.concatenate([c[0],c[-1],c[:,0],c[:,-1]]); bg=np.median(bord,axis=0)
    cand=np.abs(c-bg).sum(2)<34
    lab,n=ndi.label(cand)
    edge=set(np.unique(np.concatenate([lab[0],lab[-1],lab[:,0],lab[:,-1]])))-{0}
    fg=clean(~np.isin(lab,list(edge)))
    masks.append((name,X0+x0,oy+y0,fg))
for name,x0,y0,x1,y1 in bd:
    y0+=80;y1+=80
    sub=np.ascontiguousarray(im[y0:y1,x0:x1][...,::-1])
    m=np.zeros(sub.shape[:2],np.uint8); bgd=np.zeros((1,65)); fgd=np.zeros((1,65))
    rect=(4,4,sub.shape[1]-8,sub.shape[0]-8)
    cv2.grabCut(sub,m,rect,bgd,fgd,6,cv2.GC_INIT_WITH_RECT)
    fg=clean((m==1)|(m==3))
    masks.append((name,x0,y0,fg))
pickle.dump(masks,open('masks.pkl','wb'))
ov=im.copy()
for name,x0,y0,fg in masks:
    reg=ov[y0:y0+fg.shape[0],x0:x0+fg.shape[1]]
    reg[~fg]=(reg[~fg]*0.35).astype(np.uint8)
cv2.imwrite('ov_board.png',cv2.cvtColor(ov[80:900,0:800],cv2.COLOR_RGB2BGR))
cv2.imwrite('ov_right.png',cv2.cvtColor(ov[130:930,800:1606],cv2.COLOR_RGB2BGR))
print(len(masks))
