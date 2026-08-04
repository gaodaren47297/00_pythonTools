from selenium import webdriver
from selenium.webdriver.common.by import By
import requests
import re
import random
import time
import base64


# 实现将data:image数据转成图片的二级制数据
def decode_to_image(data_image):
    # 1、信息提取
    result = re.search("data:image/(?P<ext>.*?);base64,(?P<data>.*)", data_image, re.DOTALL)
    if result:
        ext = result.groupdict().get("ext")
        data = result.groupdict().get("data")
    else:
        raise Exception("Do not parse!")  # raise 抛出异常
    # 2、base64解码
    image = base64.urlsafe_b64decode(data)
    return image


# 向下滑函数，实现页面滑动
def page_click(times: int, xpath,scroll: int = 10000):
    for x in range(times):
        wd.execute_script(f"document.documentElement.scrollTop={scroll}")
        time.sleep(1)
    # 如果有，点击查看更多就click一下。没有就不处理
    try:
        wd.find_element(By.XPATH, xpath).click()
        time.sleep(2)
    except:
        print('没有更多可以点击')


# 传入element,解析src将图片写入到本地指定路径，并返回写入的图片数量情况
def parse_elements_write_(elements, save_path):
    # 统计不同src的数量，依次是data：img，http
    count = [0, 0]
    for index, element in enumerate(elements):
        src_data = element.get_attribute('src')
        if 'data:image' in src_data:
            count[0] += 1
            # 把data:image转成图片
            image_data = decode_to_image(src_data)
            with open(f'{save_path}/data{random.randint(1, 10000)}_{index}.png', 'wb') as wstream:
                wstream.write(image_data)

        elif 'http' in src_data:
            count[1] += 1
            try:
                # 下载图片，并返回二进制的图片
                rsp = requests.get(src_data, verify=False)
                image_data = rsp.content
            except Exception:
                print(Exception)
            # 写入图片
            with open(f'{save_path}/http{random.randint(1, 10000)}_{index}.png', 'wb') as wstream:
                wstream.write(image_data)
    return {'from_data:image_num': count[0], 'from_http_num': count[1]}


# 程序开始执行
if __name__ == '__main__':
    print("-" * 20, '程序开始', "-" * 20)

    # 利用插件打开Chrome浏览器
    path = r"D:\chromedriver_win32\chromedriver.exe"
    wd = webdriver.Chrome(executable_path=path)
    url = 'https://image.baidu.com/search/index?tn=baiduimage&ipn=r&ct=201326592&cl=2&lm=-1&st=-1&fm=result&fr=&sf=1&fmq=1684739162099_R&pv=&ic=&nc=1&z=&hd=&latest=&copyright=&se=1&showtab=0&fb=0&width=&height=&face=0&istype=2&dyTabStr=MCw1LDYsMSw0LDMsMiw3LDgsOQ%3D%3D&ie=utf-8&sid=&word=%E9%A3%8E%E6%99%AF%E5%9B%BE%E7%89%87'
    # 发送获取数据请求
    wd.get(url=url)
    # 模拟人等待
    time.sleep(1)

    # 连接多页
    for y in range(2):
        # 向下滑3次
        xpath='//*[@id="wrapper"]'
        page_click(xpath=xpath,times=4)
        # 获取elemts
        position='//img[@class="main_img img-hover"]'
        elements = wd.find_elements(By.XPATH, value=position)
        # 解析elemens中的图片数据，并写入到本地，返回获得的图片数量情况
        reuslt=parse_elements_write_(elements, 'D:\百度图片')
        for k,v in reuslt.items():
            print(k,v)
    # 退出浏览器
    wd.quit()

# ___________________________________________________________
'''
for index, one in enumerate(elements):
    src = one.get_attribute("src") # 获取标签的属性值
    if 'data:image/' in src:
        continue
    elif 'http' in src:
        # 去下载
        rsp = requests.get(src)
        # 图片只能用二进制去获取
        content = rsp.content # 返回内容是二进制形式
        # 保证文件名不重复
        with open(f'./img/{random.randint(1,10000)}_{index}.png','wb') as f:
            f.write(content)
    print(src)
'''

"""
<html>
   <body>
        <div>
            <username name="wa1">张3</username>
            <username name="wa1">李4</username>
            <pwd name="pwd">1</pwd>
        </div>
   </body>
<html>
1. 绝对路径 /
    /html/body/div/username
2. 相对路径 //
    //username
    相对路径可以结合绝对路径
    ml//username
3. 可以根据标签的名称和属性值来进行查找
    ml//username[@name="wa1"]
4. 指定某个[1...]
    ml//username[@name="wa1"][2]

"""
