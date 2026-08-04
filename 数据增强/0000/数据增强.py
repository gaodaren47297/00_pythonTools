from PIL import Image, ImageOps, ImageEnhance, ImageFilter
import numpy as np
import os
import random


def flip_image(image):
    return ImageOps.mirror(image)

def rotate_image(image, angle):
    return image.rotate(angle)

def crop_image(image, box):
    return image.crop(box)

def deform_image(image, deformation_factor):
    w, h = image.size
    c = deformation_factor / 100
    return image.transform((w, h), Image.AFFINE, (1, c, 0, c, 1, 0))

def resize_image(image, size):
    return image.resize(size)

def add_noise(image, noise_factor):
    arr = np.array(image)
    noise = np.random.normal(scale=noise_factor, size=arr.shape)
    return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))

def apply_blur(image, blur_factor):
    return image.filter(ImageFilter.GaussianBlur(blur_factor))

def change_color(image, color_factor):
    enhancer = ImageEnhance.Color(image)
    return enhancer.enhance(color_factor)

def erase_image(image, box):
    arr = np.array(image)
    arr[box[1]:box[3], box[0]:box[2]] = np.random.randint(0, 256, size=(box[3]-box[1], box[2]-box[0], 3))
    return Image.fromarray(arr)

def fill_image(image, box, color):
    arr = np.array(image)
    arr[box[1]:box[3], box[0]:box[2]] = color
    return Image.fromarray(arr)

# 解析标签文件
def parse_label(label_str):
    parts = label_str.strip().split()
    category = parts[0]
    x, y, w, h = map(float, parts[1:])
    return category, x, y, w, h

# 标签位置变换函数
def transform_label(label, augmentation_type, params):
    category, x, y, w, h = label
    if augmentation_type == "flip":
        x = 1.0 - x - w
    elif augmentation_type == "rotate":
        angle = params["angle"]
        cx, cy = x + w / 2, y + h / 2
        new_x = cx + (x - cx) * np.cos(np.radians(angle)) - (y - cy) * np.sin(np.radians(angle))
        new_y = cy + (x - cx) * np.sin(np.radians(angle)) + (y - cy) * np.cos(np.radians(angle))
        x, y = new_x - w / 2, new_y - h / 2
    elif augmentation_type == "crop":
        left, upper, right, lower = params["box"]
        x, y = (x - left) / (right - left), (y - upper) / (lower - upper)
        w, h = w / (right - left), h / (lower - upper)
    elif augmentation_type == "deform":
        c = params["deformation_factor"] / 100
        x, y = x * (1 + c), y * (1 + c)
        w, h = w * (1 + c), h * (1 + c)
    elif augmentation_type == "resize":
        w_ratio, h_ratio = params["size"][0] / params["original_size"][0], params["size"][1] / params["original_size"][1]
        x, y = x * w_ratio, y * h_ratio
        w, h = w * w_ratio, h * h_ratio

    return category, x, y, w, h
# 数据增强函数
def augment_data(srcimgDir, srclabelDir, save_path, augment_method:list=None, augment_spur=False, augmentation_factor=5):
    image_files = os.listdir(srcimgDir)

    for image_file in image_files:
        image = Image.open(os.path.join(srcimgDir, image_file))

        # 对应的标签文件名
        corresponding_label_file = image_file.replace(".jpg", ".txt")
        label_file_path = os.path.join(srclabelDir, corresponding_label_file)

        with open(label_file_path, 'r') as f:
            labels = [parse_label(line) for line in f.readlines()]

        if augment_spur or all(label[0] != "spur" for label in labels):
            # 处理所有类别或者只处理spur类别的情况
            num_augmentations = augmentation_factor
        else:
            # 仅对spur类别增强50%
            num_augmentations = augmentation_factor // 2

        for i in range(num_augmentations):
            # 随机选择一种增强方式
            augmentation_type = random.choice(augment_method if augment_method else ["flip", "rotate", "crop", "deform", "resize",
                                               "noise", "blur", "color", "erase", "fill"])

            # 生成增强后的图像
            if augmentation_type == "flip":
                augmented_image = flip_image(image)
                params = {"width": image.width}
            elif augmentation_type == "rotate":
                angle = random.randint(1, 359)
                augmented_image = rotate_image(image, angle)
                params = {"angle": angle}
            elif augmentation_type == "crop":
                w, h = image.size
                left = random.randint(0, w - 100)
                upper = random.randint(0, h - 100)
                right = random.randint(left + 100, w)
                lower = random.randint(upper + 100, h)
                augmented_image = crop_image(image, (left, upper, right, lower))
                params = {"box": (left, upper, right, lower)}
            elif augmentation_type == "deform":
                deformation_factor = random.randint(-20, 20)
                augmented_image = deform_image(image, deformation_factor)
                params = {"deformation_factor": deformation_factor}
            elif augmentation_type == "resize":
                size = (random.randint(100, 200), random.randint(100, 200))
                augmented_image = resize_image(image, size)
                params = {"size": size, "original_size": image.size}
            elif augmentation_type == "noise":
                noise_factor = random.uniform(0.01, 0.1)
                augmented_image = add_noise(image, noise_factor)
                params = {"noise_factor": noise_factor}
            elif augmentation_type == "blur":
                blur_factor = random.uniform(0.1, 2.0)
                augmented_image = apply_blur(image, blur_factor)
                params = {"blur_factor": blur_factor}
            elif augmentation_type == "color":
                color_factor = random.uniform(0.5, 1.5)
                augmented_image = change_color(image, color_factor)
                params = {"color_factor": color_factor}
            elif augmentation_type == "erase":
                box = (random.randint(0, 100), random.randint(0, 100),
                       random.randint(200, 300), random.randint(200, 300))
                augmented_image = erase_image(image, box)
                params = {"box": box}
            elif augmentation_type == "fill":
                box = (random.randint(0, 100), random.randint(0, 100),
                       random.randint(200, 300), random.randint(200, 300))
                color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
                augmented_image = fill_image(image, box, color)
                params = {"box": box}

            # 生成增强后的标签
            augmented_labels = []
            for label in labels:
                transformed_label = transform_label(label, augmentation_type, params)
                augmented_labels.append(f"{transformed_label[0]} {' '.join(str(x) for x in transformed_label[1:])}")

            # 保存增强后的图像和对应的标签
            if "train" in srcimgDir:
                save_image_dir = os.path.join(save_path, "augmented_train", "images_augmented")
                save_label_dir = os.path.join(save_path, "augmented_train", "labels_augmented")
            else:
                save_image_dir = os.path.join(save_path, "augmented_val", "images_augmented")
                save_label_dir = os.path.join(save_path, "augmented_val", "labels_augmented")

            if not os.path.exists(save_image_dir):
                os.makedirs(save_image_dir)
            if not os.path.exists(save_label_dir):
                os.makedirs(save_label_dir)

            save_filename = f"{image_file.split('.')[0]}_{i}.jpg"
            augmented_image.save(os.path.join(save_image_dir, save_filename))

            corresponding_label_file = image_file.replace(".jpg", f"_{i}.txt")
            label_file_path = os.path.join(save_label_dir, corresponding_label_file)
            with open(label_file_path, 'w') as f:
                f.write('\n'.join(augmented_labels))


# 剩下的部分是之前定义的数据增强函数和标签变换函数，不再重复定义
if __name__=="__main__":
    # 调用数据增强函数

    srcimgDir = r'C:\Users\EDY\Desktop\argutest\img'
    srclabelDir = r'C:\Users\EDY\Desktop\argutest\xml'

    tarimgDir = r'C:\Users\EDY\Desktop\argutest'  # rm到新文件img路径
    angle_list = [10, 20, 30]



    # 增大spur类别的数据增强量
    augmentation_factor = 5
    augmentation_factor_spur = int(augmentation_factor * 1.5)

    # 对训练集进行数据增强，同时对spur类别进行增强
    augment_data(srcimgDir, srclabelDir, tarimgDir, augment_spur=True, augmentation_factor=augmentation_factor_spur)


