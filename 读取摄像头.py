import os
import time

import cv2
ca=cv2.VideoCapture(1,)
save='./readResult'
os.makedirs(save,exist_ok=True)
target_width,target_height=1920,1080
while  True:
    ret,frame=ca.read()
    if not ret:
        continue
    frame=frame[:,::-1,:]
    frame = cv2.resize(frame, (target_width, target_height))
    cv2.imshow('Window',frame)

    if  cv2.waitKey(1) == ord('q'):
        break

    if cv2.waitKey(1) == ord('p') or cv2.waitKey(1) == ord('P'):
        t0=time.time()
        # 转为本地时间元组（秒级时间戳）
        t0 = time.localtime(t0)

        # 格式化为字符串
        t0 = time.strftime("%Y%m%d_%H_%M_%S", t0)
        print(t0)
        save_path=os.path.join(save,f'{t0}.jpg')
        cv2.imwrite(save_path,frame)
        print('已保存图片：',f'{t0}.jpg')
ca.release()