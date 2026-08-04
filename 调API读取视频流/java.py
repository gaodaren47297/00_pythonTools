import json
import os

import requests
from camera_ids import cameraids_sz,cameraids_cs

def imgpredict():
    dir=r"C:\Users\EDY\Desktop\doortest"
    for i in os.listdir(dir):
        with open(dir +'\\'+ i, 'rb') as imgread:
            image =imgread.read()
            # print('**java image:', image)
            payload = {'stream': image}
            r = requests.post("http://192.168.1.36:5000/streampredict", files=payload).json()
            print(r)
    # payload = {'image': dir}
    # r = requests.post(" http://192.168.1.199:5000/predict", files=payload)
    # printta



def streampredict(cameraid,rout=" http://192.168.1.199:38881/liftdoor"):
    stream=fr'http://qiniuiot.elevatorsafety.cn:1360/3nm4x1a7zjgwq/{cameraid}.flv'
    # stream=fr'http://qiniuiot.elevatorsafety.cn:1360/3nm4x1a7zjgwq/31011500991320005807.flv'
    payload={'path':stream}
    # r = requests.post(" http://127.0.0.1:5000/streampredict", files=payload).json()
    # response = requests.get(" http://127.0.0.1:38881/liftdoor", params=payload)
    # response = requests.get(" http://192.168.1.46:38881/liftdoor", params=payload)
    response = requests.get(rout, params=payload)
    return response.text




def request_stream_address(device_id,namespace_id='3nm4x1a7zjgwq', ):
    url = f"https://qvs.qiniuapi.com/v1/namespaces/{namespace_id}/devices/{device_id}/start"
    headers = {
        "content-type": "application/json",
        "authorization": "Qiniu j853F3bLkWl59I5BOkWm6q1Z1mZClpr9Z9CLfDE0:u372aQV0359mzwTVGxn22sRgFYc="}

    response = requests.post(url, headers=headers)

    if response.status_code == 200:
        data = response.json()
        stream_address = data["stream_address"]
        return stream_address
    else:
        print(f"Error: {response.status_code} - {response.text}")
        return None


if __name__=='__main__':
    #31011500991320005954 枢纽东站玻璃    长沙：31011500991320005801

    cameraids_ls={'零散采取': [31011500991320005702,],}     #,,31011500991320006114,31011500991320006413(未打开),31011500991320006063(未打开)

    log=[]
    path = './resultlog.txt'
    num = 1
    unopen=0
    camera_ids=cameraids_ls
    # rout = " http://192.168.1.111:38881/liftdoor"
    rout = " http://127.0.0.1:38881/person"

    #确定日志名
    while os.path.exists(path):
        path = f'./resultlog{str(num).zfill(2)}.txt'
        num += 1

    for i,ids in camera_ids.items():
        print("*"*20,i,"*"*20)
        log.append("*"*20+str(i)+"*"*20+'\n')

        for id in ids:
            r=streampredict(id,rout=rout)
            # print(r)

            if r=='unknown':
                unopen+=1

            if id==ids[-1]:
                log.append(str(id)+ "："+ r+'\n\n\n')
                print(id, "：", r,'\n')
            else:
                log.append(str(id) + "：" + r + '\n')
                print(id, "：", r)

        with open(path,'a',encoding='utf8') as a:   #每检测完一个地方的camera，写入记录，并吧log清零
            a.writelines(log)
            a.write(i+'unopen：'+str(unopen)+"\n\n\n")
            log=[]
            unopen=0







