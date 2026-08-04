#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
百度图片爬虫：海边灯塔等关键字图片爬取
功能包括：
1. 根据关键字搜索图片
2. 获取每张图片详情页中的相似图片
"""

import os
import uuid
import time
import random
import requests
from urllib.parse import quote, unquote, urlparse
from bs4 import BeautifulSoup
import re

############################################################
# 可自行调整的参数
keyword = '海边 灯塔'  # 搜索关键词
page_total = 3  # 想爬的页数（每页 30 张左右）
save_dir = './beach_lighthouse_images'  # 保存目录
sleep = (1, 3)  # 每抓一张图随机休眠区间(秒)
max_similar_per_image = 10  # 每张主图最多爬取的相似图片数量
############################################################

# 创建本地保存目录
os.makedirs(save_dir, exist_ok=True)
os.makedirs(os.path.join(save_dir, 'similar'), exist_ok=True)

# 百度图片搜索接口
search_url = 'https://image.baidu.com/search/acjson'

headers = {
    'User-Agent': ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                   'AppleWebKit/537.36 (KHTML, like Gecko) '
                   'Chrome/120.0.0.0 Safari/537.36'),
    'Referer': 'https://www.baidu.com/',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
    'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
    'Accept-Encoding': 'gzip, deflate, br',
    'Connection': 'keep-alive',
    'Upgrade-Insecure-Requests': '1',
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

    # 提取图片URL和相关信息
    image_data = []
    for item in data['data']:
        if isinstance(item, dict):
            img_url = (item.get('thumbURL') or
                       item.get('middleURL') or
                       item.get('objURL') or
                       item.get('replaceUrl'))
            if img_url and img_url.startswith('http'):
                # 提取用于详情页的参数
                obj_url = item.get('objURL', '') or img_url
                image_data.append({
                    'url': img_url,
                    'obj_url': obj_url,
                    'id': item.get('id', ''),
                    'fromPageTitleEnc': item.get('fromPageTitleEnc', ''),
                    'bdSrcType': item.get('bdSrcType', ''),
                    'di': item.get('di', ''),  # 用于构建详情页
                    'middleURL': item.get('middleURL', ''),
                    'hoverURL': item.get('hoverURL', '')
                })

    return image_data


def extract_similar_images_from_detail_page(image_url, title_enc=''):
    """从图片详情页提取相似图片"""
    # 构建详情页URL
    detail_params = {
        'z': 0,
        'fr': 'bds',
        'oup': 'baidu_image_result',
        'fm': 'result',
        'qr': 'icon',
        'referer_url': '',
        'url': image_url,
        'pd': 'image_doc',
        's': '150_150'
    }

    if title_enc:
        detail_params['title'] = title_enc

    detail_url = 'https://image.baidu.com/pcdiss?' + '&'.join([f"{k}={v}" for k, v in detail_params.items()])

    try:
        response = requests.get(detail_url, headers=headers, timeout=15)
        response.raise_for_status()
        html_content = response.text

        # 使用正则表达式查找相似图片URL
        # 匹配相似图片区域的图片链接
        similar_pattern = r'"objURL":"([^"]+)"'
        similar_urls = re.findall(similar_pattern, html_content)

        # 清理URL（处理转义字符）
        cleaned_urls = []
        for url in similar_urls:
            clean_url = url.replace('\\', '')
            if clean_url.startswith('http') and 'baidu.com' not in clean_url:
                cleaned_urls.append(clean_url)

        return list(set(cleaned_urls))[:max_similar_per_image]  # 去重并限制数量

    except Exception as e:
        print(f'[WARN] 从详情页获取相似图片失败: {e}')
        return []


def extract_similar_images_by_ajax(di_id, query_word):
    """使用Ajax接口获取相似图片"""
    if not di_id:
        return []

    # 相似图片API接口
    similar_api_url = 'https://image.baidu.com/search/asimilar'
    params = {
        'ipn': 'rj',
        'fp': 'result',
        'tn': 'resultjson_com',
        'word': query_word,
        'ie': 'utf-8',
        'oe': 'utf-8',
        'pn': 0,
        'rn': max_similar_per_image,
        'simid': di_id,  # 图片ID
        'callback': 'jQuery110209664817880348354_{}'.format(int(time.time() * 1000)),
        '_': int(time.time() * 1000)
    }

    try:
        response = requests.get(similar_api_url, headers=headers, params=params, timeout=15)
        response.raise_for_status()
        content = response.text

        # 解析返回的JSONP数据
        # 去掉回调函数包装，提取JSON部分
        start_idx = content.find('(')
        end_idx = content.rfind(')')
        if start_idx != -1 and end_idx != -1:
            json_str = content[start_idx + 1:end_idx]
            import json
            data = json.loads(json_str)

            if 'data' in data:
                similar_urls = []
                for item in data['data']:
                    if isinstance(item, dict):
                        url = item.get('objURL') or item.get('replaceUrl')
                        if url and url.startswith('http'):
                            similar_urls.append(url)
                return similar_urls[:max_similar_per_image]
    except Exception as e:
        print(f'[WARN] Ajax获取相似图片失败: {e}')
        # 如果Ajax方式失败，尝试另一种方式

    # 备选方案：直接访问详情页获取相似图片
    try:
        # 尝试构建一个可能的详情页URL
        detail_url = f'https://image.baidu.com/search/detail?z=0&pn=0&word={quote(query_word.encode("utf-8"))}&tn=baiduimage&ie=utf-8&simid={di_id}'

        response = requests.get(detail_url, headers=headers, timeout=15)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')

        # 查找相似图片区域
        similar_urls = []
        # 尝试多种可能的选择器
        selectors = [
            'img[data-imgurl]',
            'img[src*="http"]',
            '[data-url*="http"]',
            'a[href*="image_detail"] img'
        ]

        for selector in selectors:
            elements = soup.select(selector)
            for elem in elements:
                url = elem.get('data-imgurl') or elem.get('src') or elem.get('data-url')
                if url and url.startswith('http') and 'baidu.com' not in url:
                    similar_urls.append(url)

        return list(set(similar_urls))[:max_similar_per_image]
    except Exception as e:
        print(f'[WARN] 从详情页获取相似图片也失败: {e}')
        return []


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
        ext = parts[-1].split('?')[0].split('&')[0].lower()  # 去掉查询参数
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

                # 获取并下载相似图片
                print(f"[INFO] 正在获取与 '{main_file_name}' 相似的图片...")

                # 尝试通过图片ID获取相似图片
                di_id = img_data.get('di', '')
                similar_urls = extract_similar_images_by_ajax(di_id, keyword)

                if similar_urls:
                    print(f"[INFO] 找到 {len(similar_urls)} 张相似图片")

                    for sim_idx, sim_url in enumerate(similar_urls):
                        sim_ext = get_file_extension(sim_url)
                        sim_file_name = f'similar_{count:04d}_{sim_idx + 1}_{uuid.uuid4().hex[:8]}.{sim_ext}'
                        sim_file_path = os.path.join(save_dir, 'similar', sim_file_name)

                        if download_image(sim_url, sim_file_path):
                            similar_count += 1
                            print(f'[INFO] 已保存相似图第 {similar_count} 张：{sim_file_name}')
                        else:
                            print(f'[WARN] 相似图片下载失败：{sim_url}')

                        # 随机休眠，避免请求过于频繁
                        time.sleep(random.uniform(*sleep))
                else:
                    print(f"[INFO] 未找到与 '{main_file_name}' 相似的图片")
            else:
                print(f"[WARN] 主图下载失败：{img_url}")

            # 随机休眠，避免请求过于频繁
            time.sleep(random.uniform(*sleep))

    print(f'[DONE] 共成功保存 {count} 张主图和 {similar_count} 张相似图 → {os.path.abspath(save_dir)}')


if __name__ == '__main__':
    main()
