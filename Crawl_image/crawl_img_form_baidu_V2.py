#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
百度图片爬虫：关键字搜索 + 详情页相关/相似图片
机制：requests Session + acjson 接口（先访问搜索页拿 Cookie，规避 Forbid spider）
"""

import io
import json
import os
import re
import uuid
import time
import random
import requests
from urllib.parse import quote, urlencode
from PIL import Image, UnidentifiedImageError

############################################################
# 可自行调整的参数
keyword = '水面的气球'  # 搜索关键词
page_total = 40  # 想爬的页数（每页 30 张左右）
save_dir = '/home/gaoping/下载/'  # 保存目录
sleep = (1, 3)  # 每抓一张图随机休眠区间(秒)
max_similar_per_image = 50  # 每张主图最多爬取的相似图片数量
# 分辨率过滤：宽和高都必须严格大于该阈值才保存（例如 800x600）
min_width = 800
min_height = 600
# 统一转成 JPEG 保存，避免 WebP/AVIF 扩展名写错导致查看器打不开
save_as_jpeg = True
jpeg_quality = 95
############################################################

os.makedirs(save_dir, exist_ok=True)
os.makedirs(os.path.join(save_dir, 'similar'), exist_ok=True)

search_url = 'https://image.baidu.com/search/acjson'

UA = ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
      'AppleWebKit/537.36 (KHTML, like Gecko) '
      'Chrome/131.0.0.0 Safari/537.36')

# 全局 Session：复用 Cookie，避免每次裸请求被 antiFlag 拦截
session = requests.Session()
session.headers.update({
    'User-Agent': UA,
    'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
    'Connection': 'keep-alive',
})


def search_page_url(word: str) -> str:
    return (f'https://image.baidu.com/search/index?'
            f'tn=baiduimage&ie=utf-8&word={quote(word)}')


def xhr_headers(word: str) -> dict:
    return {
        'Referer': search_page_url(word),
        'Accept': 'application/json, text/javascript, */*; q=0.01',
        'X-Requested-With': 'XMLHttpRequest',
        # 不主动声明 br，避免部分环境下解压异常
        'Accept-Encoding': 'gzip, deflate',
    }


def init_session(word: str) -> bool:
    """访问首页 + 搜索页，拿到 BAIDUID 等 Cookie。"""
    try:
        session.get('https://image.baidu.com/', timeout=20)
        r = session.get(
            search_page_url(word),
            headers={
                'Referer': 'https://image.baidu.com/',
                'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            },
            timeout=20,
        )
        r.raise_for_status()
        cookies = session.cookies.get_dict()
        print(f'[INFO] Session 初始化完成，Cookie: {list(cookies.keys())}')
        return bool(cookies.get('BAIDUID') or cookies.get('BAIDUID_BFESS'))
    except Exception as e:
        print(f'[WARN] Session 初始化失败：{e}')
        return False


def get_search_params(word: str, pn: int) -> dict:
    return {
        'tn': 'resultjson_com',
        'logid': '',
        'ipn': 'rj',
        'ct': 201326592,
        'is': '',
        'fp': 'result',
        'fr': '',
        'queryWord': word,
        'cl': 2,
        'lm': -1,
        'ie': 'utf-8',
        'oe': 'utf-8',
        'adpicid': '',
        'st': -1,
        'z': '',
        'ic': 0,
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
        'expermode': '',
        'force': '',
        'pn': pn,
        'rn': 30,
        'gsm': format(pn, 'x'),
        '_': int(time.time() * 1000),
    }


def decode_obj_url(encrypted_url: str) -> str:
    """解密百度历史加密 objURL（与常见 acjson 客户端一致）。"""
    if not encrypted_url or encrypted_url.startswith('http'):
        return encrypted_url or ''
    url = encrypted_url
    for ciphertext, plaintext in (('_z2C$q', ':'), ('_z&e3B', '.'), ('AzdH3F', '/')):
        url = url.replace(ciphertext, plaintext)
    map2 = {
        'w': 'a', 'k': 'b', 'v': 'c', '1': 'd', 'j': 'e', 'u': 'f', '2': 'g',
        'i': 'h', 't': 'i', '3': 'j', 'h': 'k', 's': 'l', '4': 'm', 'g': 'n',
        '5': 'o', 'r': 'p', 'q': 'q', '6': 'r', 'f': 's', 'p': 't', '7': 'u',
        'e': 'v', 'o': 'w', '8': '1', 'd': '2', 'n': '3', '9': '4', 'c': '5',
        'm': '6', '0': '7', 'b': '8', 'l': '9', 'a': '0',
    }
    return ''.join(map2.get(ch, ch) for ch in url)


def pick_http_url(*candidates) -> str:
    """从多种字段中挑出可用的 http(s) 图片地址。"""
    url_keys = (
        'ObjURL', 'ObjUrl', 'objURL', 'objurl',
        'thumbURL', 'thumburl', 'middleURL', 'hoverURL',
        'replaceUrl', 'url', 'src',
    )
    for cand in candidates:
        if not cand:
            continue
        if isinstance(cand, str) and cand.startswith('http'):
            return cand
        if isinstance(cand, list):
            for item in cand:
                if isinstance(item, str) and item.startswith('http'):
                    return item
                if isinstance(item, dict):
                    for key in url_keys:
                        val = item.get(key)
                        if isinstance(val, str) and val.startswith('http'):
                            return val
        if isinstance(cand, dict):
            for key in url_keys:
                val = cand.get(key)
                if isinstance(val, str) and val.startswith('http'):
                    return val
    return ''


def normalize_item_urls(item: dict):
    """把 acjson / detail 里的一条记录整理成可下载结构。"""
    if not isinstance(item, dict) or not item:
        return None

    # acjson 用 thumbURL；详情页内嵌 JSON 用 thumburl / objurl
    thumb = pick_http_url(
        item.get('thumbURL'),
        item.get('thumburl'),
        item.get('middleURL'),
        item.get('hoverURL'),
        item.get('largeTnImageUrl'),
    )
    replace = pick_http_url(item.get('replaceUrl'), item.get('objurl'))
    obj_raw = item.get('objURL') or item.get('objurl') or ''
    obj_decoded = decode_obj_url(obj_raw) if obj_raw else ''
    if obj_decoded and not obj_decoded.startswith('http'):
        obj_decoded = ''

    # 优先原图/替换图，避免只下到 500px 缩略图后被分辨率过滤掉
    img_url = pick_http_url(replace, obj_decoded, item.get('hoverURL'),
                            item.get('middleURL'), thumb)
    if not img_url:
        return None

    width = item.get('width')
    height = item.get('height')
    wh = item.get('widthHeight')
    if isinstance(wh, dict):
        width = width or wh.get('width')
        height = height or wh.get('height')
    try:
        width = int(width) if width not in (None, '') else 0
        height = int(height) if height not in (None, '') else 0
    except (TypeError, ValueError):
        width, height = 0, 0

    return {
        'url': img_url,
        'obj_url': replace or obj_decoded or img_url,
        'thumb_url': thumb,
        'id': item.get('id', ''),
        'fromPageTitleEnc': item.get('fromPageTitleEnc', ''),
        'bdSrcType': item.get('bdSrcType', ''),
        'di': item.get('di', ''),
        'simid': item.get('simid', ''),
        'middleURL': item.get('middleURL', ''),
        'hoverURL': item.get('hoverURL', ''),
        'width': width,
        'height': height,
    }


def api_size_may_pass(width: int, height: int) -> bool:
    """接口声明的尺寸若已知且任一维度不达标，可提前跳过下载。"""
    if width > 0 and height > 0:
        return width > min_width and height > min_height
    return True  # 未知则下载后再用真实像素判断


def fetch_images_by_keyword(word: str, pn: int):
    """通过关键词获取图片列表（acjson）。"""
    params = get_search_params(word, pn)
    try:
        response = session.get(
            search_url, headers=xhr_headers(word), params=params, timeout=20
        )
        response.raise_for_status()
        data = response.json()
    except Exception as e:
        print(f'[WARN] 获取关键词 "{word}" 第 {pn // 30 + 1} 页失败：{e}')
        return []

    if data.get('antiFlag'):
        print(f'[WARN] 被反爬拦截：{data.get("message")}，尝试重新初始化 Session...')
        if init_session(word):
            try:
                response = session.get(
                    search_url, headers=xhr_headers(word), params=params, timeout=20
                )
                response.raise_for_status()
                data = response.json()
            except Exception as e:
                print(f'[WARN] 重试仍失败：{e}')
                return []
        if data.get('antiFlag'):
            print(f'[WARN] 仍被拦截：{data.get("message")}')
            return []

    raw_list = data.get('data') or []
    if not raw_list:
        print(f'[INFO] 关键词 "{word}" 第 {pn // 30 + 1} 页返回空数据')
        return []

    image_data = []
    for item in raw_list:
        normalized = normalize_item_urls(item)
        if normalized:
            image_data.append(normalized)
    return image_data


def extract_similar_images_by_ajax(img_data: dict, query_word: str):
    """
    旧 asimilar 接口已失效。
    改走详情页内嵌 JSON（#image-detail-data）中的 images 列表，仍属 requests 机制。
    """
    simid = img_data.get('simid') or ''
    obj_url = img_data.get('obj_url') or img_data.get('url') or ''
    di = img_data.get('di', '')
    if not (simid or obj_url):
        return []

    detail_params = {
        'ct': 201326592,
        'word': query_word,
        'tn': 'baiduimagedetail',
        'ie': 'utf-8',
        'pn': 0,
        'rn': 1,
        'di': di,
        'simid': simid,
        'objurl': obj_url,
        'lm': -1,
        'cl': 2,
        'st': -1,
        'ic': 0,
        'nc': 1,
        'face': 0,
        'istype': 2,
    }
    detail_url = 'https://image.baidu.com/search/detail?' + urlencode(detail_params)

    try:
        response = session.get(
            detail_url,
            headers={
                'Referer': search_page_url(query_word),
                'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            },
            timeout=20,
        )
        response.raise_for_status()
        match = re.search(
            r'<script[^>]*id="image-detail-data"[^>]*>(.*?)</script>',
            response.text,
            re.S,
        )
        if not match:
            print('[WARN] 详情页未找到 image-detail-data')
            return []

        payload = json.loads(match.group(1))
        images = (payload.get('data') or {}).get('images') or []
        similar_list = []
        seen = {img_data.get('url', ''), img_data.get('obj_url', '')}
        for item in images:
            normalized = normalize_item_urls(item)
            if not normalized:
                continue
            url = normalized['url']
            if url in seen:
                continue
            if not api_size_may_pass(normalized.get('width', 0), normalized.get('height', 0)):
                continue
            seen.add(url)
            similar_list.append(normalized)
            if len(similar_list) >= max_similar_per_image:
                break
        return similar_list
    except Exception as e:
        print(f'[WARN] 从详情页获取相似图片失败: {e}')
        return []


def detect_ext_by_magic(content: bytes) -> str:
    if content.startswith(b'\xff\xd8\xff'):
        return 'jpg'
    if content.startswith(b'\x89PNG\r\n\x1a\n'):
        return 'png'
    if content.startswith(b'GIF8'):
        return 'gif'
    if content.startswith(b'RIFF') and content[8:12] == b'WEBP':
        return 'webp'
    if content.startswith(b'BM'):
        return 'bmp'
    return ''


def open_image_from_bytes(content: bytes) -> Image.Image:
    return Image.open(io.BytesIO(content))


def download_and_save_image(img_url: str, save_path_no_ext: str, fallback_urls=None):
    """
    下载并校验图片。
    返回 (成功与否, 最终文件名或失败原因)。
    - 用 Pillow 识别真实格式，避免 WebP 却写成 .jpg
    - 按 min_width/min_height 过滤
    - save_as_jpeg=True 时统一存 JPEG，保证常见查看器可打开
    """
    candidates = [img_url] + [u for u in (fallback_urls or []) if u and u != img_url]
    last_err = 'unknown'

    for url in candidates:
        try:
            r = session.get(
                url,
                headers={
                    'Referer': 'https://image.baidu.com/',
                    # 优先要 jpeg/png，减少拿到仅 WebP 的概率；仍可能返回 webp
                    'Accept': 'image/jpeg,image/png,image/*,*/*;q=0.8',
                },
                timeout=25,
            )
            r.raise_for_status()
            content = r.content
            if len(content) < 100:
                last_err = 'content too small'
                continue

            try:
                img = open_image_from_bytes(content)
                img.load()
            except UnidentifiedImageError:
                last_err = f'not a valid image (ctype={r.headers.get("Content-Type")})'
                continue
            except Exception as e:
                last_err = f'decode failed: {e}'
                continue

            width, height = img.size
            if width <= min_width or height <= min_height:
                last_err = f'resolution {width}x{height} <= {min_width}x{min_height}'
                print(f'[INFO] 跳过低分辨率图 {width}x{height}：{url[:70]}')
                return False, last_err

            if save_as_jpeg:
                ext = 'jpg'
                save_path = f'{save_path_no_ext}.{ext}'
                if img.mode in ('RGBA', 'LA', 'P'):
                    rgba = img.convert('RGBA')
                    background = Image.new('RGB', rgba.size, (255, 255, 255))
                    background.paste(rgba, mask=rgba.split()[-1])
                    out = background
                else:
                    out = img.convert('RGB')
                out.save(save_path, format='JPEG', quality=jpeg_quality, optimize=True)
            else:
                ext = detect_ext_by_magic(content) or (img.format or 'jpg').lower()
                if ext == 'jpeg':
                    ext = 'jpg'
                save_path = f'{save_path_no_ext}.{ext}'
                with open(save_path, 'wb') as f:
                    f.write(content)

            return True, os.path.basename(save_path)
        except Exception as e:
            last_err = str(e)
            continue

    print(f'[WARN] 图片下载/保存失败 {img_url[:60]}...：{last_err}')
    return False, last_err


def main():
    print(f'[INFO] 开始搜索关键词: {keyword}')
    print(f'[INFO] 总共计划爬取 {page_total} 页图片')
    print(f'[INFO] 分辨率过滤: 宽>{min_width} 且 高>{min_height}；保存格式: '
          f'{"JPEG" if save_as_jpeg else "原始格式"}')

    if not init_session(keyword):
        print('[WARN] Cookie 可能不完整，仍继续尝试请求')

    count = 0
    similar_count = 0
    skipped_res = 0

    for page in range(page_total):
        pn = page * 30
        print(f'[INFO] 正在获取第 {page + 1} 页图片...')

        image_data_list = fetch_images_by_keyword(keyword, pn)
        if not image_data_list:
            print(f'[INFO] 第 {page + 1} 页未拿到数据，可能已到达最后一页或被拦截')
            continue

        print(f'[INFO] 第 {page + 1} 页获取到 {len(image_data_list)} 张图片链接')

        for img_data in image_data_list:
            img_url = img_data.get('url')
            if not img_url:
                continue

            if not api_size_may_pass(img_data.get('width', 0), img_data.get('height', 0)):
                skipped_res += 1
                print(
                    f'[INFO] 接口尺寸 {img_data.get("width")}x{img_data.get("height")} '
                    f'不满足，跳过下载'
                )
                continue

            main_stem = f'main_{count + 1:04d}_{uuid.uuid4().hex[:8]}'
            main_path_no_ext = os.path.join(save_dir, main_stem)
            ok, result = download_and_save_image(
                img_url,
                main_path_no_ext,
                fallback_urls=[img_data.get('obj_url'), img_data.get('thumb_url')],
            )
            if not ok:
                if 'resolution' in str(result):
                    skipped_res += 1
                continue

            count += 1
            print(f'[INFO] 已保存主图第 {count} 张：{result}')

            print(f"[INFO] 正在获取与 '{result}' 相似的图片...")
            similar_list = extract_similar_images_by_ajax(img_data, keyword)

            if similar_list:
                print(f'[INFO] 找到 {len(similar_list)} 张候选相似图片')
                for sim_idx, sim_data in enumerate(similar_list):
                    sim_stem = (
                        f'similar_{count:04d}_{sim_idx + 1}_{uuid.uuid4().hex[:8]}'
                    )
                    sim_path_no_ext = os.path.join(save_dir, 'similar', sim_stem)
                    sim_ok, sim_result = download_and_save_image(
                        sim_data['url'],
                        sim_path_no_ext,
                        fallback_urls=[sim_data.get('obj_url'), sim_data.get('thumb_url')],
                    )
                    if sim_ok:
                        similar_count += 1
                        print(f'[INFO] 已保存相似图第 {similar_count} 张：{sim_result}')
                    elif 'resolution' in str(sim_result):
                        skipped_res += 1
                    time.sleep(random.uniform(*sleep))
            else:
                print(f"[INFO] 未找到与 '{result}' 相似的图片")

            time.sleep(random.uniform(*sleep))

    print(
        f'[DONE] 共成功保存 {count} 张主图和 {similar_count} 张相似图，'
        f'因分辨率跳过 {skipped_res} 张 → {os.path.abspath(save_dir)}'
    )


if __name__ == '__main__':
    main()
