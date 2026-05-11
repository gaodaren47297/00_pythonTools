import os
import requests
import time
import random
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from urllib.parse import unquote, urlparse
from PIL import Image
import hashlib


class BaiduImageCrawler:
    def __init__(self, download_dir='baidu_images', max_pages=100):
        self.download_dir = download_dir
        self.max_pages = max_pages
        
        # 创建下载目录
        if not os.path.exists(download_dir):
            os.makedirs(download_dir)
        
        # 设置Chrome选项
        chrome_options = Options()
        chrome_options.add_argument('--headless')  # 可选：无头模式
        chrome_options.add_argument('--no-sandbox')
        chrome_options.add_argument('--disable-dev-shm-usage')
        chrome_options.add_argument('--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36')
        
        try:
            self.driver = webdriver.Chrome(options=chrome_options)
        except Exception as e:
            print(f"无法初始化Chrome驱动，请确保已安装chromedriver: {e}")
            # 尝试使用Firefox
            try:
                from selenium.webdriver.firefox.options import Options as FirefoxOptions
                firefox_options = FirefoxOptions()
                firefox_options.add_argument('--headless')
                self.driver = webdriver.Firefox(options=firefox_options)
            except:
                raise Exception("请安装ChromeDriver或Firefox浏览器")
    
    def download_image(self, url, save_path):
        """下载单张图片"""
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Referer': 'https://image.baidu.com/',
            'Accept': 'image/webp,image/apng,image/*,*/*;q=0.8',
            'Accept-Encoding': 'gzip, deflate, br',
            'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8'
        }
        
        try:
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            
            # 验证是否为有效图片
            try:
                img = Image.open(requests.get(url, stream=True).raw)
                img.verify()
            except:
                print(f"无效图片: {url}")
                return False
            
            with open(save_path, 'wb') as f:
                f.write(response.content)
            
            print(f"下载成功: {save_path}")
            return True
            
        except Exception as e:
            print(f"下载失败 {url}: {e}")
            return False
    
    def get_similar_images(self):
        """获取当前页面右侧的相似图片链接"""
        similar_images = []
        try:
            # 等待相似图片加载
            WebDriverWait(self.driver, 10).until(
                EC.presence_of_all_elements_located((By.CSS_SELECTOR, "div.imgSamePage-item img"))
            )
            
            # 查找右侧相似图片
            img_elements = self.driver.find_elements(By.CSS_SELECTOR, "div.imgSamePage-item img")
            
            for img in img_elements:
                try:
                    src = img.get_attribute('src') or img.get_attribute('data-src')
                    if src and src.startswith(('http://', 'https://')):
                        # 解码URL中的特殊字符
                        decoded_src = unquote(src)
                        similar_images.append(decoded_src)
                except:
                    continue
            
            # 去重
            similar_images = list(set(similar_images))
            
        except Exception as e:
            print(f"获取相似图片失败: {e}")
        
        return similar_images
    
    def crawl_detail_page(self, detail_url):
        """爬取详情页面及相似图片"""
        print(f"访问详情页面: {detail_url}")
        
        try:
            self.driver.get(detail_url)
            
            # 等待页面加载
            WebDriverWait(self.driver, 10).until(
                EC.presence_of_element_located((By.CLASS_NAME, "imgdetail"))
            )
            
            # 获取当前图片URL
            current_img_url = None
            try:
                current_img = self.driver.find_element(By.CSS_SELECTOR, ".imgdetail img")
                current_img_url = current_img.get_attribute('src') or current_img.get_attribute('data-src')
                if current_img_url:
                    current_img_url = unquote(current_img_url)
            except:
                print("未找到当前详情图片")
            
            # 下载当前图片
            if current_img_url:
                # 生成保存路径
                parsed_url = urlparse(current_img_url)
                file_ext = os.path.splitext(parsed_url.path)[1]
                if not file_ext:
                    file_ext = '.jpg'  # 默认扩展名
                
                # 使用URL的hash作为文件名，避免重复
                url_hash = hashlib.md5(current_img_url.encode()).hexdigest()[:8]
                filename = f"current_{url_hash}{file_ext}"
                save_path = os.path.join(self.download_dir, filename)
                
                if not os.path.exists(save_path):
                    self.download_image(current_img_url, save_path)
            
            # 获取并下载相似图片
            similar_images = self.get_similar_images()
            print(f"找到 {len(similar_images)} 张相似图片")
            
            for idx, img_url in enumerate(similar_images):
                # 生成保存路径
                parsed_url = urlparse(img_url)
                file_ext = os.path.splitext(parsed_url.path)[1]
                if not file_ext:
                    file_ext = '.jpg'  # 默认扩展名
                
                # 使用URL的hash作为文件名，避免重复
                url_hash = hashlib.md5(img_url.encode()).hexdigest()[:8]
                filename = f"similar_{idx+1}_{url_hash}{file_ext}"
                save_path = os.path.join(self.download_dir, filename)
                
                if not os.path.exists(save_path):
                    self.download_image(img_url, save_path)
                    time.sleep(random.uniform(0.5, 1.5))  # 随机延时避免请求过快
            
        except Exception as e:
            print(f"处理详情页面失败: {e}")
    
    def get_next_image_link(self):
        """获取下一张图片的链接"""
        try:
            # 查找下一张按钮或链接
            next_button = self.driver.find_element(By.CSS_SELECTOR, "a[title='下一张']")
            if next_button:
                return next_button.get_attribute('href')
        except:
            pass
        
        try:
            # 尝试另一种方式查找下一张图片
            current_img = self.driver.find_element(By.CSS_SELECTOR, ".imgdetail img")
            parent_div = current_img.find_element(By.XPATH, "./..")
            next_img = parent_div.find_element(By.XPATH, "./following-sibling::div//img")
            if next_img:
                next_link = next_img.find_element(By.XPATH, "./..")
                return next_link.get_attribute('href')
        except:
            pass
        
        # 如果找不到下一张按钮，尝试通过JavaScript查找
        try:
            next_url = self.driver.execute_script("""
                var nextLink = document.querySelector('.img-turn-prevnext a:nth-child(2)');
                return nextLink ? nextLink.href : null;
            """)
            if next_url:
                return next_url
        except:
            pass
        
        return None
    
    def crawl_lighthouse_images(self, start_url):
        """爬取灯塔图片及相似图片"""
        print("开始爬取灯塔图片...")
        
        visited_urls = set()
        current_url = start_url
        page_count = 0
        
        while current_url and page_count < self.max_pages:
            if current_url in visited_urls:
                print("检测到循环，停止爬取")
                break
            
            visited_urls.add(current_url)
            
            # 爬取当前详情页
            self.crawl_detail_page(current_url)
            page_count += 1
            
            print(f"已处理 {page_count} 个页面")
            
            # 添加随机延时
            time.sleep(random.uniform(2, 4))
            
            # 尝试获取下一张图片链接
            try:
                # 重新定位到页面，因为页面可能已经变化
                self.driver.get(current_url)
                
                # 等待页面完全加载
                WebDriverWait(self.driver, 10).until(
                    EC.presence_of_element_located((By.TAG_NAME, "body"))
                )
                
                # 尝试找到下一张图片的链接
                next_found = False
                
                # 方法1: 查找下一张按钮
                try:
                    next_buttons = self.driver.find_elements(By.CSS_SELECTOR, "a[title='下一张'], .img-turn-prevnext a:last-child")
                    if next_buttons:
                        next_url = next_buttons[-1].get_attribute('href')
                        if next_url and next_url != current_url:
                            current_url = next_url
                            next_found = True
                except:
                    pass
                
                # 方法2: 如果没找到下一张按钮，尝试查找其他导航元素
                if not next_found:
                    try:
                        # 查找可能的下一张图片链接
                        next_links = self.driver.find_elements(By.CSS_SELECTOR, "a[href*='adpicid'][href*='pn=']")
                        for link in next_links:
                            href = link.get_attribute('href')
                            if href and 'pn=' in href and href != current_url:
                                current_url = href
                                next_found = True
                                break
                    except:
                        pass
                
                if not next_found:
                    print("未找到下一张图片链接，停止爬取")
                    break
                    
            except Exception as e:
                print(f"获取下一张图片链接失败: {e}")
                break
        
        print(f"爬取完成！总共处理了 {page_count} 个详情页面")
        self.driver.quit()


def main():
    # 百度图片搜索灯塔的URL
    start_url = "https://image.baidu.com/search/detail?adpicid=0&b_applid=7735858866521981953&bdtype=0&commodity=&copyright=&cs=3377708785%2C2002637199&di=7581146417410867201&fr=click-pic&fromurl=http%253A%252F%252Fmap.baidu.com%252Fplace%252F03f5361ffa3ee8d0a1a934d5&gsm=0&hd=&height=0&hot=&ic=&ie=utf-8&imgformat=&imgratio=&imgspn=0&is=0%2C0&isImgSet=&latest=&lid=&lm=&objurl=https%253A%252F%252Flbsugc.cdn.bcebos.com%252Fimages%252FB624a7148196021788b.jpeg&os=2519802909%2C4192614088&pd=image_content&pi=0&pn=19&rn=1&simid=3377708785%2C2002637199&tn=baiduimagedetail&width=0&word=%E6%B8%AF%E5%8F%A3%E7%A0%81%E5%A4%B4%2B%2B%2B%E7%81%AF%E5%A1%94&z=&extParams=%7B%22fromPn%22%3A216%2C%22fromCs%22%3A%221222290667%2C986539946%22%7D"
    
    download_dir = './baidu_images'
    max_pages_input = 3000
    
    try:
        max_pages = int(max_pages_input) if max_pages_input else 100
    except ValueError:
        max_pages = 100
    
    # 创建爬虫实例并开始爬取
    crawler = BaiduImageCrawler(download_dir=download_dir, max_pages=max_pages)
    crawler.crawl_lighthouse_images(start_url)


if __name__ == "__main__":
    main()
