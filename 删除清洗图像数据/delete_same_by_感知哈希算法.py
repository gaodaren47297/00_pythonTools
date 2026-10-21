import os
import hashlib
from pathlib import Path
from PIL import Image
import imagehash

def calculate_perceptual_hash(image_path):
    """计算图片的感知哈希值，用于比较内容相似的图片"""
    try:
        with Image.open(image_path) as img:
            # 计算感知哈希（对尺寸变化不敏感）
            phash = imagehash.phash(img)
            return phash
    except Exception as e:
        print(f"无法处理图片 {image_path}: {e}")
        return None

def get_all_images_hashes(folder_path):
    """获取文件夹中所有图片的感知哈希值集合"""
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp', '.gif'}
    folder_path = Path(folder_path)
    
    hashes = []
    for ext in image_extensions:
        for img_file in folder_path.rglob(f'*{ext}'):
            hash_value = calculate_perceptual_hash(img_file)
            if hash_value is not None:
                hashes.append((hash_value, img_file))
    
    return hashes

def is_similar_image(hash1, hash2, threshold=5):
    """判断两张图片是否相似，基于汉明距离"""
    distance = hash1 - hash2
    return distance <= threshold

def remove_duplicate_images_from_A(A_path, B_path, similarity_threshold=5):
    """根据文件夹2中的图片，删除文件夹1中内容相似的图片"""
    print("正在扫描第二个文件夹以获取图片感知哈希值...")
    B_pathes=B_path if isinstance(B_path,(list,tuple)) else [B_path]
    B_hashes_all=[]
    for B_path in B_pathes:
        B_hashes = get_all_images_hashes(B_path)
        B_hashes_all.extend(B_hashes)
    print(f"第二个文件夹找到 {len(B_hashes)} 个图片的感知哈希值")
    
    if not B_hashes:
        print("第二个文件夹中没有找到任何图片")
        return
    
    print("正在扫描第一个文件夹并查找相似图片...")
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp', '.gif'}
    A_path = Path(A_path)
    
    duplicates_to_remove = []
    
    # 获取文件夹1中的所有图片
    A_images = []
    for ext in image_extensions:
        for img_file in A_path.rglob(f'*{ext}'):
            hash_value = calculate_perceptual_hash(img_file)
            if hash_value is not None:
                A_images.append((hash_value, img_file))
    
    print(f"第一个文件夹找到 {len(A_images)} 个图片")
    
    # 检查文件夹1中的每个图片是否与文件夹2中的图片相似
    for f1_hash, f1_img_path in A_images:
        for f2_hash, f2_img_path in B_hashes:
            if is_similar_image(f1_hash, f2_hash, similarity_threshold):
                duplicates_to_remove.append(f1_img_path)
                print(f"找到相似图片: {f1_img_path} 与 {f2_img_path}")
                break  # 找到相似图片后跳出内层循环
    
    print(f"在第一个文件夹中发现 {len(duplicates_to_remove)} 个相似图片")
    
    if not duplicates_to_remove:
        print("没有发现需要删除的相似图片")
        return
    
    # 显示将要删除的图片
    print("\n将要删除的相似图片:")
    for img_path in duplicates_to_remove:
        print(f"  - {img_path}")
    
    # 删除相似图片
    removed_count = 0
    for img_path in duplicates_to_remove:
        try:
            img_path.unlink()  # 删除文件
            print(f"已删除: {img_path}")
            removed_count += 1
        except Exception as e:
            print(f"删除失败 {img_path}: {e}")
    
    print(f"\n操作完成！共删除了 {removed_count} 个相似图片")

def main():
    '''
    相似度阈值说明：
    0-2：非常严格，只有几乎完全相同的图片才会被识别
    3-7：适中，可以识别内容相同但略有差异的图片
    8-15：宽松，可能会将主题相似但内容不同的图片误判为相同
    15+：非常宽松，可能将完全不同但主题相近的图片误判为相同

    '''
    #相似阈值
    threshold_input = 0

    # 获取用户输入  根据B中的图像，删除A文件夹下的相似图片。
    A =fr"D:\DataSets\1"      #删除该文件夹中重复相似的图片

    # 不改变B 该文件夹内容：多个路径列表 或者单个路径
    B = [fr"D:\00Workspace\fire\待标注\91844fire\images",
              fr'D:\00Workspace\fire\fire【标注中】\fire-smoke\images',
              fr'D:\00Workspace\fire\fire【标注中】\open_fire\images',
              fr'D:\00Workspace\fire\fire【标注中】\VOCdevkit【只标注了火】\images',
              fr'D:\00Workspace\fire\fire【标注中】\只标注了烟\images',
              fr'D:\00Workspace\fire\OK\FASDD_CV\train\images',
              ]

    # 获取相似度阈值
    try:

        if threshold_input:
            similarity_threshold = int(threshold_input)
        else:
            similarity_threshold = 0
    except ValueError:
        similarity_threshold = 0
        print("使用默认相似度阈值: 0")

    if not os.path.isdir(A):
        print(f"错误: 第一个路径 '{A}' 不是一个有效的文件夹")
        return

    if isinstance(B,str) and not os.path.isdir(B):
        print(f"错误: 第二个路径 '{B}' 不是一个有效的文件夹")
        return
    elif isinstance(B,(list,tuple)):
        for bb in B:
            if not os.path.isdir(bb):
                print(f"错误: 第二个路径 '{bb}' 不是一个有效的文件夹")
                return


    print(f"\n将从 '{A}' 文件夹中删除存在于 '{B}' 的相似图片")
    print(f"相似度阈值: {similarity_threshold} (数值越小越严格)")
    print(f"注意: '{B}' 文件夹中的图片不会被删除")
    confirm = input("确认继续吗? (y/N): ").strip().lower()

    if confirm == 'y' or confirm == 'yes':
        remove_duplicate_images_from_A(A, B, similarity_threshold)
    else:
        print("操作已取消")

if __name__ == "__main__":
    main()
