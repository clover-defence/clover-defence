import cv2,numpy as np
b=cv2.imread('board_shift.png'); orig=cv2.imread('board_orig.png')
def feather(h,w,r=4):
    m=np.zeros((h,w),np.float32); cv2.rectangle(m,(r,r),(w-r-1,h-r-1),1,-1)
    return cv2.GaussianBlur(m,(0,0),r/1.6)[...,None]
T=(303,383,480,535); tpl=b[T[1]:T[3],T[0]:T[2]]
for (x0,y0,x1,y1) in [(97,203,253,355),(303,203,480,355),(527,203,693,355),(73,570,245,725),(297,573,488,725),(543,568,730,725)]:
    w,h=x1-x0,y1-y0
    t=cv2.resize(tpl,(w,h),interpolation=cv2.INTER_CUBIC)
    m=feather(h,w,5)
    reg=b[y0:y1,x0:x1].astype(np.float32)
    b[y0:y1,x0:x1]=(t*m+reg*(1-m)).astype(np.uint8)
def patch(src,dst,w,h):
    sx,sy=src; dx,dy=dst
    p=b[sy:sy+h,sx:sx+w].astype(np.float32); m=feather(h,w,6)
    reg=b[dy:dy+h,dx:dx+w].astype(np.float32)
    b[dy:dy+h,dx:dx+w]=(p*m+reg*(1-m)).astype(np.uint8)
patch((252,595),(252,432),44,95)       # lane A mid-left artifacts
patch((492,610),(492,432),40,95)       # lane B artifacts? 
patch((252,595),(252,300),44,80)       # lane A upper (arrow remnants)
# small NS inpaint for hat/crystal/etc
mk=np.zeros(b.shape[:2],np.uint8)
for (x,y,r) in [(375,366,16),(535,575,18),(125,186,9),(300,335,12),(655,213,10)]:
    cv2.circle(mk,(x,y),r,255,-1)
b=cv2.inpaint(b,mk,5,cv2.INPAINT_TELEA)
cv2.imwrite('board_final.png',b)
cv2.imwrite('board_final.jpg',b,[cv2.IMWRITE_JPEG_QUALITY,88])
b=cv2.imread('board_final.png')
def patch2(src,dst,w,h,r=5):
    sx,sy=src; dx,dy=dst
    p=b[sy:sy+h,sx:sx+w].astype(np.float32); m=feather(h,w,r)
    reg=b[dy:dy+h,dx:dx+w].astype(np.float32)
    b[dy:dy+h,dx:dx+w]=(p*m+reg*(1-m)).astype(np.uint8)
patch2((487,390),(482,236),46,98)
patch2((560,538),(300,541),110,34)
patch2((560,538),(410,541),70,34)
cv2.imwrite('board_final.png',b); cv2.imwrite('board_final.jpg',b,[cv2.IMWRITE_JPEG_QUALITY,88])
