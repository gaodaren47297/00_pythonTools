'''
注释：
    @author is leilei
    百度图片爬虫，采用selenium模拟鼠标点击形式
    1. 将要搜索的文本表示成list
    2. 打开百度图片官网，输入文本，搜索
    3. 逐条下载对应的图片
注：
    本代码支持断点续爬！
'''

import os
import glob
import uuid
import time
import random
import shutil
import tempfile
import urllib.request
from urllib.parse import quote
from selenium import webdriver
from selenium.webdriver.common.by import By


def resolve_chrome_binary():
    """优先正式 Chrome，其次 Playwright 自带 Chromium；避开 snap 版。"""
    candidates = [
        shutil.which('google-chrome'),
        shutil.which('google-chrome-stable'),
        '/usr/bin/google-chrome',
        '/usr/bin/google-chrome-stable',
        '/opt/google/chrome/chrome',
    ]
    # Playwright 缓存的 Chrome for Testing（本机已验证可用）
    home = os.path.expanduser('~')
    candidates.extend(
        sorted(
            glob.glob(os.path.join(home, '.cache/ms-playwright/chromium-*/chrome-linux64/chrome')),
            reverse=True,
        )
    )
    for path in candidates:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            # snap 包装脚本容易触发 DevToolsActivePort，跳过
            if '/snap/' in path:
                continue
            return path
    return None


def create_browser(is_open_chrome=False):
    options = webdriver.ChromeOptions()
    chrome_bin = resolve_chrome_binary()
    if chrome_bin:
        options.binary_location = chrome_bin
        print(f'使用浏览器: {chrome_bin}')
    else:
        print('警告: 未找到可用 Chrome/Chromium，将依赖 Selenium Manager 下载')

    # 修复 Linux 上常见的 DevToolsActivePort 启动失败
    profile_dir = tempfile.mkdtemp(prefix='chrome-crawl-')
    options.add_argument('--no-sandbox')
    options.add_argument('--disable-dev-shm-usage')
    options.add_argument('--disable-gpu')
    options.add_argument('--disable-software-rasterizer')
    options.add_argument('--remote-debugging-port=0')
    options.add_argument(f'--user-data-dir={profile_dir}')
    options.add_argument('--window-size=1920,1080')
    options.add_argument('--lang=zh-CN')

    if not is_open_chrome:
        options.add_argument('--headless=new')
    else:
        prefs = {"profile.managed_default_content_settings.images": 2}
        options.add_experimental_option("prefs", prefs)

    browser = webdriver.Chrome(options=options)
    browser._crawl_profile_dir = profile_dir  # 退出时清理
    return browser


def send_param_to_baidu(name, browser):
    '''
    直接打开百度图片搜索结果页（新版页面已无 #kw 输入框）。
    '''
    url = f'https://image.baidu.com/search/index?tn=baiduimage&word={quote(name)}'
    browser.get(url)
    time.sleep(2)
    return


def _is_result_image(src: str) -> bool:
    if not src or not src.startswith('http'):
        return False
    # 过滤 logo / 装饰图，保留百度图床结果
    skip_tokens = ('logo', 'flexible', 'static', 'baidu.com/img/', 'gips0.baidu.com/it/u=2197106429')
    if any(t in src for t in skip_tokens):
        return False
    return any(k in src for k in ('img0.baidu.com', 'img1.baidu.com', 'img2.baidu.com',
                                   'img3.baidu.com', 'img4.baidu.com', 'img5.baidu.com',
                                   'gips', 'timgsa', 'bdstatic'))


def _collect_image_srcs(browser):
    srcs = []
    seen = set()
    for img in browser.find_elements(By.TAG_NAME, 'img'):
        src = img.get_attribute('src') or ''
        # 优先原图/大图属性
        for attr in ('data-imgurl', 'data-src', 'src'):
            val = img.get_attribute(attr) or ''
            if _is_result_image(val) and val not in seen:
                seen.add(val)
                srcs.append(val)
                break
        if src and _is_result_image(src) and src not in seen:
            seen.add(src)
            srcs.append(src)
    return srcs


def download_baidu_images(save_path, img_num, browser):
    '''从搜索结果页滚动收集缩略图/结果图并下载。'''
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    collected = []
    seen = set()
    stagnant_rounds = 0
    max_scroll = max(30, img_num // 5 + 5)

    for _ in range(max_scroll):
        for src in _collect_image_srcs(browser):
            if src not in seen:
                seen.add(src)
                collected.append(src)
        if len(collected) >= img_num:
            break
        before = len(collected)
        browser.execute_script('window.scrollBy(0, document.body.scrollHeight);')
        time.sleep(1.2 + random.random())
        if len(collected) == before:
            stagnant_rounds += 1
            if stagnant_rounds >= 4:
                break
        else:
            stagnant_rounds = 0

    if not collected:
        raise RuntimeError('未采集到任何百度图片链接，页面可能被拦截或结构再次变更')

    targets = collected[:img_num]
    print(f'采集到 {len(collected)} 张，开始下载 {len(targets)} 张 -> {save_path}')

    ok = 0
    for src_link in targets:
        print(src_link)
        img_name = uuid.uuid4()
        out_path = os.path.join(save_path, str(img_name) + '.jpg')
        try:
            req = urllib.request.Request(
                src_link,
                headers={
                    'User-Agent': (
                        'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 '
                        '(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
                    ),
                    'Referer': 'https://image.baidu.com/',
                },
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read()
            if len(data) < 1024:
                print(f'跳过过小文件: {len(data)} bytes')
                continue
            with open(out_path, 'wb') as f:
                f.write(data)
            ok += 1
        except Exception as e:
            print(f'下载失败: {e}')
        time.sleep(0.2 + random.random() * 0.3)

    print(f'完成下载 {ok}/{len(targets)}')
    return

def main(names, save_root, img_num=[1000,], continue_num=0, is_open_chrome=False):
    '''
    :param names: list str
    :param save_root: str
    :param img_num: int list or int
    :param continue_num: int 断点续爬开始索引
    :param is_open_chrome: 爬虫是否打开浏览器爬取图像 bool default=False
    :return:
    '''
    browser = create_browser(is_open_chrome=is_open_chrome)
    profile_dir = getattr(browser, '_crawl_profile_dir', None)
    try:
        try:
            browser.maximize_window()
        except Exception:
            pass
        browser.get(r'https://image.baidu.com/')
        time.sleep(random.random())

        assert type(names) == list, "names参数必须是字符串列表"
        assert continue_num <= len(names), "中断续爬点需要小于爬虫任务数量"

        if type(img_num) == int:
            img_num = [img_num] * len(names)
            print(img_num)
        elif type(img_num) == list:
            print(img_num)
        else:
            print("None, img_num 必须是int list or int")
            return

        for i in range(continue_num, len(names)):
            name = names[i]
            save_path = os.path.join(save_root, str(names.index(name)))  # 以索引作为文件夹名称
            print(f'[{i+1}/{len(names)}] 搜索: {name} -> {save_path}')
            send_param_to_baidu(name, browser)
            download_baidu_images(save_path=save_path, img_num=img_num[i], browser=browser)
    finally:
        try:
            browser.quit()
        except Exception:
            pass
        if profile_dir and os.path.isdir(profile_dir):
            shutil.rmtree(profile_dir, ignore_errors=True)
    return



if __name__=="__main__":

    # main(names=['施工人员穿反光衣', '反光衣',],\
    #      save_root=r'F:\Reflective_vests',\
    #      img_num=500)

    main(names = [
        # 灯笼 / 悬挂圆物
        '红灯笼 街道悬挂',
        '彩色灯笼 古镇',
        '纸灯笼 室内装饰',
        # 泡泡 / 圆球装饰
        '肥皂泡 户外阳光',
        '圣诞彩球 挂树上',
        '玻璃装饰球',
        # 球类
        '彩色沙滩球',
        '儿童皮球 草地',
        '瑜伽球 室内',
        # 漂浮物
        '孔明灯 夜空',
        '风筝 蓝天',
        # 灯光假阳性
        '夜景路灯光斑',
        '圆形霓虹灯招牌',
        # 场景负样本（无气球）
        '儿童生日派对 蛋糕',
        '商场中庭 节日布置',
        '公园游玩 家庭',
        '婚礼宴会厅 桌花',
            ],\
         save_root=r'/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/negative_samples/',\
         img_num=1000,\
         continue_num=0)