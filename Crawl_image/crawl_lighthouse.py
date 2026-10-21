#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
百度图片爬虫：海边灯塔等关键字图片爬取
功能包括：
1. 根据关键字搜索图片
2. 获取相似图片区域的图片
"""

import os
import uuid
import time
import random
import requests
from urllib.parse import quote, unquote
from bs4 import BeautifulSoup
import re

############################################################
# 可自行调整的参数
keyword = ' 海岸边 Lighthouse  港口 '  # 搜索关键词
page_total = 1500  # 想爬的页数（每页 30 张左右）
save_dir = './beach_lighthouse_imagesV3'  # 保存目录
sleep = (1, 3)  # 每抓一张图随机休眠区间(秒)
max_similar_per_image = 5  # 每张主图最多爬取的相似图片数量
############################################################

# 创建本地保存目录
os.makedirs(save_dir, exist_ok=True)
os.makedirs(os.path.join(save_dir, 'similar'), exist_ok=True)

# 百度图片搜索接口
search_url = 'https://image.baidu.com/search/acjson'

# 相似图片搜索接口
similar_image_url = 'https://image.baidu.com/search/similar'
similar_image_url = 'https://cn.bing.com/images/'

headers = {
    'User-Agent': ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                   'AppleWebKit/537.36 (KHTML, like Gecko) '
                   'Chrome/120.0.0.0 Safari/537.36'),
    'Referer': 'https://image.baidu.com/',
    'Accept': 'application/json, text/plain, */*',
    'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
    'Connection': 'keep-alive',
}


def get_search_params(word: str, pn: int):
    """构造搜索参数"""
    params = {
        'tn': 'resultjson_com',
        'ipn': 'rj',
        'ct': 201326592,
        'is': '',
        'fp': 'result',
        'queryWord': word,
        'cl': 2,
        'lm': -1,
        'ie': 'utf-8',
        'oe': 'utf-8',
        'adpicid': '',
        'st': -1,
        'z': '',
        'ic': '',
        'hd': '',
        'latest': '',
        'copyright': '',
        'word': word,
        's': '',
        'se': '',
        'tab': '',
        'width': '',
        'height': '',
        'face': 0,
        'istype': 2,
        'qc': '',
        'nc': 1,
        'fr': '',
        'expermode': '',
        'nojc': '',
        'pn': pn,
        'rn': 30,
        'gsm': '1e',
        '_': int(time.time() * 1000)
    }
    return params


def fetch_images_by_keyword(word: str, pn: int):
    """通过关键词获取图片列表"""
    params = get_search_params(word, pn)

    try:
        response = requests.get(search_url, headers=headers, params=params, timeout=15)
        response.raise_for_status()
        data = response.json()
    except Exception as e:
        print(f'[WARN] 获取关键词 "{word}" 第 {pn // 30 + 1} 页失败：{e}')
        return []

    if 'data' not in data or not data['data']:
        print(f'[INFO] 关键词 "{word}" 第 {pn // 30 + 1} 页返回空数据')
        return []

    # 提取图片URL
    image_urls = []
    for item in data['data']:
        if isinstance(item, dict):
            img_url = (item.get('thumbURL') or
                       item.get('middleURL') or
                       item.get('objURL') or
                       item.get('replaceUrl'))
            if img_url:
                # 确保URL是有效的
                if img_url.startswith('http'):
                    image_urls.append({
                        'url': img_url,
                        'id': item.get('id', ''),
                        'fromPageTitleEnc': item.get('fromPageTitleEnc', ''),
                        'bdSrcType': item.get('bdSrcType', '')
                    })

    return image_urls


def get_similar_images(thumb_url, max_count=5):
    """获取相似图片"""
    # 构建相似图片搜索的URL
    params = {
        'tn': 'resultjson_com',
        'ipn': 'rj',
        'ct': 201326592,
        'is': '',
        'fp': 'result',
        'queryWord': '相似图片',
        'cl': 2,
        'lm': -1,
        'ie': 'utf-8',
        'oe': 'utf-8',
        'adpicid': '',
        'st': -1,
        'z': '',
        'ic': '',
        'hd': '',
        'latest': '',
        'copyright': '',
        'word': '相似图片',
        's': '',
        'se': '',
        'tab': '',
        'width': '',
        'height': '',
        'face': 0,
        'istype': 2,
        'qc': '',
        'nc': 1,
        'fr': '',
        'expermode': '',
        'nojc': '',
        'pn': 0,
        'rn': max_count,
        'simid': thumb_url,  # 使用图片URL作为相似搜索的标识
        '_': int(time.time() * 1000)
    }

    try:
        response = requests.get(search_url, headers=headers, params=params, timeout=15)
        response.raise_for_status()
        data = response.json()
    except Exception as e:
        print(f'[WARN] 获取相似图片失败：{e}')
        return []

    if 'data' not in data or not data['data']:
        return []

    # 提取相似图片URL
    similar_urls = []
    for item in data['data']:
        if isinstance(item, dict):
            img_url = (item.get('thumbURL') or
                       item.get('middleURL') or
                       item.get('objURL'))
            if img_url and img_url.startswith('http'):
                similar_urls.append(img_url)

    return similar_urls[:max_count]


def download_image(img_url: str, save_path: str):
    """下载单张图片"""
    try:
        # 添加额外的请求头以避免反爬
        img_headers = headers.copy()
        img_headers['Referer'] = 'https://image.baidu.com/'

        r = requests.get(img_url, headers=img_headers, timeout=20)
        r.raise_for_status()

        # 检查响应内容是否为图片
        content_type = r.headers.get('Content-Type', '')
        if 'image' not in content_type.lower():
            print(f'[WARN] URL 不是图片类型: {content_type}')
            return False

        with open(save_path, 'wb') as f:
            f.write(r.content)
        return True
    except Exception as e:
        print(f'[WARN] 图片下载失败 {img_url[:60]}...：{e}')
        return False


def get_file_extension(img_url: str):
    """从URL获取文件扩展名，如果无法获取则默认返回jpg"""
    # 尝试从URL获取扩展名
    parts = img_url.split('.')
    if len(parts) > 1:
        ext = parts[-1].split('?')[0].lower()  # 去掉查询参数
        if ext in ['jpg', 'jpeg', 'png', 'gif', 'webp', 'bmp']:
            return ext
    return 'jpg'


def main():
    print(f"[INFO] 开始搜索关键词: {keyword}")
    print(f"[INFO] 总共计划爬取 {page_total} 页图片")

    # 对关键词进行编码
    word_encoded = quote(keyword.encode('utf-8'))
    count = 0
    similar_count = 0

    for page in range(page_total):
        pn = page * 30
        print(f"[INFO] 正在获取第 {page + 1} 页图片...")

        image_data_list = fetch_images_by_keyword(keyword, pn)

        if not image_data_list:
            print(f'[INFO] 第 {page + 1} 页未拿到数据，可能已到达最后一页')
            continue

        print(f"[INFO] 第 {page + 1} 页获取到 {len(image_data_list)} 张图片链接")

        for img_data in image_data_list:
            img_url = img_data['url']
            if not img_url:
                continue

            # 下载主图片
            ext = get_file_extension(img_url)
            main_file_name = f'main_{count + 1:04d}_{uuid.uuid4().hex[:8]}.{ext}'
            main_file_path = os.path.join(save_dir, main_file_name)

            if download_image(img_url, main_file_path):
                count += 1
                print(f'[INFO] 已保存主图第 {count} 张：{main_file_name}')

                # # # 获取并下载相似图片
                # print(f"[INFO] 正在获取与 '{main_file_name}' 相似的图片...")
                # similar_urls = get_similar_images(img_url, max_similar_per_image)
                #
                # if similar_urls:
                #     print(f"[INFO] 找到 {len(similar_urls)} 张相似图片")
                #
                #     for sim_idx, sim_url in enumerate(similar_urls):
                #         sim_ext = get_file_extension(sim_url)
                #         sim_file_name = f'similar_{count:04d}_{sim_idx + 1}_{uuid.uuid4().hex[:8]}.{sim_ext}'
                #         sim_file_path = os.path.join(save_dir, 'similar', sim_file_name)
                #
                #         if download_image(sim_url, sim_file_path):
                #             similar_count += 1
                #             print(f'[INFO] 已保存相似图第 {similar_count} 张：{sim_file_name}')
                #         else:
                #             print(f'[WARN] 相似图片下载失败：{sim_url}')
                #
                #         # 随机休眠，避免请求过于频繁
                #         time.sleep(random.uniform(*sleep))
                # else:
                #     print(f"[INFO] 未找到与 '{main_file_name}' 相似的图片")
            else:
                print(f"[WARN] 主图下载失败：{img_url}")

            # 随机休眠，避免请求过于频繁
            time.sleep(random.uniform(*sleep))

    print(f'[DONE] 共成功保存 {count} 张主图和 {similar_count} 张相似图 → {os.path.abspath(save_dir)}')


if __name__ == '__main__':
    main()
