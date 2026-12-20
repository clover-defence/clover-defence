import cv2,numpy as np,time
board=cv2.imread('board_orig.png')
U=[(130,185,245,285),(385,180,490,285),(570,185,640,290),(470,265,525,330),(360,120,415,175),(690,345,745,405),(45,365,165,480),
(245,425,300,515),(470,465,545,530),(335,380,445,465),(625,390,715,500),(325,470,460,570),(160,550,260,665),(285,555,385,680),(545,565,635,680),(585,695,640,755)]
mk=np.zeros(board.shape[:2],np.uint8)
for x0,y0,x1,y1 in U:
    cv2.ellipse(mk,((x0+x1)//2,(y0+y1)//2),((x1-x0)//2,(y1-y0)//2+4),0,0,360,255,-1)
cv2.line(mk,(180,235),(365,150),255,14); cv2.line(mk,(580,232),(690,350),255,14)
mk=cv2.dilate(mk,np.ones((7,7),np.uint8))
mk2=(mk>0).astype(np.uint8)*255
for name,flag in (('shift',cv2.xphoto.INPAINT_SHIFTMAP),):
    t=time.time()
    out=np.zeros_like(board)
    cv2.xphoto.inpaint(board,255-mk2,out,flag)
    print(name,time.time()-t)
    cv2.imwrite(f'board_{name}.png',out)
