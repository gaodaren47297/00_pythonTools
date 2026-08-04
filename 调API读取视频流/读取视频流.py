import time

import cv2
import os
def show_drawimg(orig_path, plotedimg, wait=10,Window_w=640,Window_h=480):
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

if __name__=='__main__':

    # cameraid=31011500991320005859  #民乐
    cameraid=31011500991320005702

    stream=fr'http://qiniuiot.elevatorsafety.cn:1360/3nm4x1a7zjgwq/{cameraid}.flv'
    stream=fr'http://qiniuiot.elevatorsafety.cn:1360/3nm4x1a7zjgwq/{cameraid}.m3u8'
    t0=time.time()
    cap=cv2.VideoCapture(stream, cv2.CAP_FFMPEG)
    t=time.time()
    print('cap时间为：',t-t0)

    fps=min(cap.get(cv2.CAP_PROP_FPS),25)
    imgh,imgw=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    savedir=r'./result'
    if not os.path.exists(savedir):
        os.makedirs(savedir)
    import datetime
    now=datetime.datetime.now()
    h=now.hour
    m=now.minute
    s=now.second
    savepath=os.path.join(savedir,str(h).zfill(2)+str(m).zfill(2)+str(s).zfill(2)+'_'+str(cameraid)+'.mp4')

    writer = cv2.VideoWriter(savepath,cv2.VideoWriter_fourcc(*'mp4v'), fps,(imgw, imgh),isColor=True)

    while True:
        ret,frame=cap.read()
        # print('ret:',ret)
        while not ret:
            print('1s后重新读取')
            time.sleep(1)
            # cap = cv2.VideoCapture(stream, )
            cap = cv2.VideoCapture(stream, cv2.CAP_FFMPEG)

            import datetime

            fps = min(cap.get(cv2.CAP_PROP_FPS), 25)
            imgh, imgw = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            now = datetime.datetime.now()
            h = now.hour
            m = now.minute
            s = now.second
            savepath = os.path.join(savedir,
                                    str(h).zfill(2) + str(m).zfill(2) + str(s).zfill(2) + '_' + str(cameraid) + '.mp4')

            writer = cv2.VideoWriter(savepath, cv2.VideoWriter_fourcc(*'mp4v'), fps,(imgw, imgh),isColor=True)
            # if time.time()-t>5:
            #     print('超过5s未读取到数据，结束读取')
            #     break

        if ret:
            show_drawimg(stream,frame)
            writer.write(frame)

        if (cv2.waitKey(1) & 0xFF == ord('q')) or (cv2.waitKey(1) & 0xFF == 27) or not ret:  # 按下 'q' 或 'Esc' 键退出
            break


    cv2.destroyAllWindows()
    writer.release()
