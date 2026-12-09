import cv2
import os
import random
import shutil
import numpy as np
from tqdm import tqdm
import math

# ==========================================
# 1️ CẤU HÌNH
# ==========================================
DATASET_DIR = r"C:\Users\ADMIN\OneDrive\Desktop\New folder\gop_2_dataset_(CanBangDataBangTrongSo)"
OUTPUT_DIR = r"C:\Users\ADMIN\OneDrive\Desktop\New folder\data_sau_pre"

SUBSETS = ["train", "valid", "test"]
TARGET_SIZE = (640, 640)

RARE_CLASSES = [2, 3, 4]
AUG_PER_IMAGE = 5

# Tạo thư mục output
for subset in SUBSETS:
    os.makedirs(os.path.join(OUTPUT_DIR, subset, "images"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, subset, "labels"), exist_ok=True)

# ==========================================
# 2️ HÀM XỬ LÝ ẢNH
# ==========================================

def adjust_brightness(image):
    """Tăng/giảm độ sáng ngẫu nhiên"""
    alpha = random.uniform(0.6, 1.4)  # độ tương phản
    beta = random.randint(-40, 40)    # độ sáng
    bright = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
    return bright

def flip_image_and_boxes(image, boxes):
    """Lật ngang ảnh và cập nhật lại nhãn"""
    flipped_img = cv2.flip(image, 1)  # 1 = lật ngang
    flipped_boxes = []
    for b in boxes:
        cls, x, y, w, h = b
        x = 1 - x  # cập nhật x-center cho YOLO
        flipped_boxes.append([cls, x, y, w, h])
    return flipped_img, flipped_boxes

def rotate_image_and_boxes(image, boxes, angle):
    """Xoay ảnh và cập nhật lại nhãn tương ứng"""
    h, w = image.shape[:2]
    cx, cy = w // 2, h // 2

    # ma trận xoay
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    cos_a, sin_a = abs(M[0, 0]), abs(M[0, 1])

    # kích thước mới
    nW = int((h * sin_a) + (w * cos_a))
    nH = int((h * cos_a) + (w * sin_a))

    # điều chỉnh tâm xoay
    M[0, 2] += (nW / 2) - cx
    M[1, 2] += (nH / 2) - cy

    rotated_img = cv2.warpAffine(image, M, (nW, nH), borderMode=cv2.BORDER_REFLECT)

    # cập nhật bbox YOLO
    new_boxes = []
    for b in boxes:
        cls, x, y, bw, bh = b
        # Chuyển về toạ độ pixel
        x1 = (x - bw / 2) * w
        y1 = (y - bh / 2) * h
        x2 = (x + bw / 2) * w
        y2 = (y + bh / 2) * h

        # 4 góc của box
        corners = np.array([
            [x1, y1],
            [x2, y1],
            [x2, y2],
            [x1, y2]
        ])
        # thêm cột 1 để nhân ma trận
        corners = np.hstack([corners, np.ones((4, 1))])
        new_corners = M.dot(corners.T).T

        # lấy min/max để tính bbox mới
        x_min, y_min = np.min(new_corners[:, 0]), np.min(new_corners[:, 1])
        x_max, y_max = np.max(new_corners[:, 0]), np.max(new_corners[:, 1])

        # quy đổi về toạ độ YOLO
        new_x = (x_min + x_max) / 2 / nW
        new_y = (y_min + y_max) / 2 / nH
        new_w = (x_max - x_min) / nW
        new_h = (y_max - y_min) / nH

        new_boxes.append([cls, new_x, new_y, new_w, new_h])

    return rotated_img, new_boxes

def denoise_image(image):
    """Giảm nhiễu bằng Non-Local Means Denoising"""
    return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)

def smooth_image(image):
    """Làm mịn ảnh bằng Gaussian Blur"""
    return cv2.GaussianBlur(image, (5, 5), 0)

def resize_image_and_boxes(image, boxes, TARGET_SIZE):
    """Resize ảnh và giữ nguyên tỉ lệ bbox YOLO (vì toạ độ đã chuẩn hoá [0,1])"""
    resized_img = cv2.resize(image, TARGET_SIZE)
    # Không cần chỉnh lại toạ độ YOLO vì chúng đã là tỉ lệ tương đối (0–1)
    return resized_img, boxes

# ==========================================
# 3️ CHẠY XỬ LÝ TRÊN DATASET
# ==========================================

def read_yolo_labels(label_path):
    """Đọc nhãn YOLO"""
    boxes = []
    if os.path.exists(label_path):
        with open(label_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    boxes.append([int(parts[0])] + list(map(float, parts[1:])))
    return boxes

def save_yolo_labels(label_path, boxes):
    """Lưu nhãn YOLO"""
    with open(label_path, "w") as f:
        for b in boxes:
            f.write(f"{int(b[0])} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}\n")

total_images = 0
augmented_images = 0

for subset in SUBSETS:
    src_img_dir = os.path.join(DATASET_DIR, subset, "images")
    src_label_dir = os.path.join(DATASET_DIR, subset, "labels")
    dest_img_dir = os.path.join(OUTPUT_DIR, subset, "images")
    dest_label_dir = os.path.join(OUTPUT_DIR, subset, "labels")

    if not os.path.exists(src_img_dir):
        print(f"Bỏ qua {subset} (không có ảnh)")
        continue

    image_files = [f for f in os.listdir(src_img_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

    print(f"\n Đang xử lý {len(image_files)} ảnh trong tập {subset}...")

    for img_name in tqdm(image_files, desc=f"Processing {subset}"):
        img_path = os.path.join(src_img_dir, img_name)
        label_path = os.path.join(src_label_dir, os.path.splitext(img_name)[0] + ".txt")

        # Đọc ảnh
        image = cv2.imread(img_path)
        if image is None:
            print(f"Không đọc được ảnh: {img_path}")
            continue

        # Đọc nhãn YOLO
        boxes = read_yolo_labels(label_path)

        # --- Tiền xử lý chính ---
        image = denoise_image(image)
        image = smooth_image(image)
        image = adjust_brightness(image)
        if random.random() >= 0.5:
            angle = random.uniform(-20, 20)
            image, boxes = rotate_image_and_boxes(image, boxes, angle)
        if random.random() < 0.5:
            image, boxes = flip_image_and_boxes(image, boxes)
        image, boxes = resize_image_and_boxes(image, boxes, TARGET_SIZE)

        if subset == "train":
            rare = any(b[0] in RARE_CLASSES for b in boxes)
            if rare:
                for i in range(AUG_PER_IMAGE):
                    aug_img, aug_boxes = image.copy(), boxes.copy()

                    # Random augment nhẹ
                    if random.random() < 0.5:
                        aug_img, aug_boxes = flip_image_and_boxes(aug_img, aug_boxes)
                    if random.random() < 0.7:
                        angle = random.uniform(-15, 15)
                        aug_img, aug_boxes = rotate_image_and_boxes(aug_img, aug_boxes, angle)
                    aug_img = adjust_brightness(aug_img)
                    aug_img, aug_boxes = resize_image_and_boxes(aug_img, aug_boxes, TARGET_SIZE)

                    aug_name = f"{os.path.splitext(img_name)[0]}_aug{i}.jpg"
                    cv2.imwrite(os.path.join(dest_img_dir, aug_name), aug_img)
                    save_yolo_labels(os.path.join(dest_label_dir, f"{os.path.splitext(img_name)[0]}_aug{i}.txt"), aug_boxes)
                    augmented_images += 1

        # Lưu ảnh và nhãn
        save_img_path = os.path.join(dest_img_dir, img_name)
        save_label_path = os.path.join(dest_label_dir, os.path.splitext(img_name)[0] + ".txt")

        cv2.imwrite(save_img_path, image)
        save_yolo_labels(save_label_path, boxes)

        total_images += 1

print(f"\n Đã xử lý xong {total_images} ảnh! Lưu tại: {OUTPUT_DIR}")
