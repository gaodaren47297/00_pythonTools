import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

import matplotlib
matplotlib.use('TkAgg')


def show_drawimg(plotedimg,orig_path='image',  wait=10,Window_w=640,Window_h=480):
    """Display an image in a window using OpenCV imshow()."""
    windname = os.path.split(orig_path)[-1] if isinstance(orig_path, str) else "webcame" if orig_path in (0,"0") else str(orig_path)
    # img = plotedimg if plotedimg is not None else srcimg
    prop = cv2.getWindowProperty(windname, cv2.WND_PROP_VISIBLE)   #whether windowname is exist。prop>=0存在
    if prop<=0:
        cv2.destroyAllWindows()
        cv2.namedWindow(windname, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)  # allow window resize (Linux)
    # else:
    #     cv2.namedWindow(windname, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)  # allow window resize (Linux)
    cv2.moveWindow(windname, x=0, y=0)
    # cv2.resizeWindow(windname, (img.shape[1], img.shape[0]))
    cv2.resizeWindow(windname, (Window_w, Window_h))
    cv2.imshow(windname, plotedimg)
    cv2.waitKey(wait)


def balance_img(img):

    #白平衡化
    imglab=cv2.cvtColor(img,cv2.COLOR_BGR2LAB)
    avg_a=np.average(imglab[:,:,1],)
    avg_b=np.average(imglab[:,:,2])
    avg_a = avg_a.astype(dtype=np.float64)
    imglab[:,:,1]=imglab[:,:,1]-(avg_a-128)*(imglab[:,:,0]/255.0)*1.1
    imglab[:,:,2]=imglab[:,:,2]-(avg_b-128)*(imglab[:,:,0]/255.0)*1.1
    img=cv2.cvtColor(imglab,cv2.COLOR_LAB2BGR)

    #颜色均衡化
    img=cv2.equalizeHist(img)

    # imgYUV=cv2.cvtColor(img,cv2.COLOR_BGR2YUV)
    # imgYUV[...,0]=cv2.equalizeHist(imgYUV[...,0])
    # img = cv2.cvtColor(imgYUV, cv2.COLOR_YUV2BGR)

    #对比度、亮度均衡化
    alpha=1.3 #对比度调整因子
    belt=15    #亮度调整因子
    img=cv2.convertScaleAbs(img,belt,alpha)
    return img

if __name__=='__main__':
    path=r'C:\Users\EDY\Desktop\arguimgtest\dark.jpg'
    image=cv2.imread(path)
    img=balance_img(image)
    imgs=np.hstack((image[...,::-1],img[...,::-1]))
    # plt.figure()
    plt.imshow(imgs)
    plt.show()
