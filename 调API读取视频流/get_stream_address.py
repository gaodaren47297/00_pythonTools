import os
import requests
# 以[获取流地址](https://developer.qiniu.com/qvs/6800/static-model)为例

# -*- coding:utf-8 -*-

import hmac
import base64
import hashlib

def get_authorization():
    '''
    #  拼接规则    http://192.168.1.37:38881
    data=方法+" "+接口路径+
          "\nHost: "+ "qvs.qiniuapi.com" +
           "\nContent-Type: "+"application/json\n\n"+
           "json body"


           host  qvs.qiniuapi.com
    '''
    namespaces='3nm4x1a7zjgwq'
    data = "POST"+ " " + f"/v1/{namespaces}/2xenzw32d1rf9/streams/31011500991180001471_34020000001320000001/domain" + \
    "\nHost: " + "qvs.qiniuapi.com" + \
    "\nContent-Type: " + "application/json" + "\n\n" + \
    '{"domain":"qvs-live-hls.cpgroup.cn","domainType":"liveHls"}'

    accessKey = 'KuG-lkwax63-Ndc05f1VZUb9xt1tSzoLXzTBBEnW'
    secretKey = 'Yh3GVAYnJLwI6P66pSxmQogzU3Tc8C9CtQIIRc1X'
    byte_secretKey=secretKey.encode(encoding='utf-8')  #转字节流

    sign = hmac.new(byte_secretKey, data.encode(encoding='utf-8'), hashlib.sha1).digest()   # 对data生成十进制摘要，签名为'key'
    encodedSign = base64.urlsafe_b64encode(sign)
    authorization = 'Qiniu ' + accessKey + ':' +encodedSign.decode(encoding='utf-8')
    return authorization


def request_stream_address(device_id,authorization ,namespace_id='3nm4x1a7zjgwq'):
    url = f"https://qvs.qiniuapi.com/v1/namespaces/{namespace_id}/streams/{str(device_id)}/domain"
    headers = {
        "content-type": "application/json",
        "authorization": f"{authorization}"}

    response = requests.post(url, headers=headers)

    if response.status_code == 200:
        data = response.json()
        stream_address = data["stream_address"]
        return stream_address
    else:
        print(f"Error: {response.status_code} - {response.text}")
        return None

def request_stream_address0(device_id,authorization ,namespace_id='3nm4x1a7zjgwq'):
    url = f"https://qvs.qiniuapi.com/v1/namespaces/{namespace_id}/devices/{str(device_id)}/start"
    headers = {
        "content-type": "application/json",
        "authorization": f"{authorization}"}

    response = requests.post(url, headers=headers)

    if response.status_code == 200:
        data = response.json()
        stream_address = data["stream_address"]
        return stream_address
    else:
        print(f"Error: {response.status_code} - {response.text}")
        return None


def stop_stream(device_id,authorization,namespace_id='3nm4x1a7zjgwq', ):

    url = 'http://qvs.qiniuapi.com/v1/namespaces/{namespace_id}/devices/{device_id}/stop'
    namespace_id = 'your_namespace_id'
    device_id = 'your_device_id'
    headers = {
        'authorization': f'{authorization}',
        'content-type': 'application/json'
    }

    response = requests.post(url.format(namespaceId=namespace_id, deviceId=device_id), headers=headers)

    print(response.status_code)
    print(response.json())



if __name__=='__main__':
    device_id=31011500991320005913
    authorization=get_authorization()
    print('授权码：',authorization)

    address=request_stream_address(device_id,authorization)
    print(address)