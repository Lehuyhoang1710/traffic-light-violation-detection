"""
CÔNG CỤ TIỀN XỬ LÝ VIDEO CHO MÔ HÌNH HỌC MÁY 
Mục đích:
Tiền xử lý trên một video đầu vào
để chuẩn hóa và cải thiện chất lượng khung hình trước khi đưa vào một mô hình
"""

import cv2
import numpy as np
from tqdm import tqdm # Thư viện tạo thanh tiến trình 

# =================================================================
# 1️ CẤU HÌNH (CONFIGURATION)
# Nơi định nghĩa các tham số đầu vào và đầu ra.
# =================================================================

# Đường dẫn đến video gốc cần xử lý.
input_video_path = r'D:\\Project\\video_new\\nhieu_xe.mp4'
# Đường dẫn để lưu video sau khi đã xử lý.
output_video_path = r'D:\\Project\\video_new\\nhieu_xe_preprocessing.mp4'
# Kích thước khung hình mục tiêu. Đây thường là kích thước đầu vào của mô hình AI.
TARGET_SIZE = (640, 640)

# =================================================================
# 2️ CÁC HÀM TIỀN XỬ LÝ ẢNH (IMAGE PREPROCESSING FUNCTIONS)
# Nơi chứa các hàm nhỏ, mỗi hàm thực hiện một tác vụ xử lý ảnh cụ thể.
# =================================================================

def resize_with_padding(image, target_size=(640, 640)):
    """
    Thay đổi kích thước ảnh về `target_size` mà không làm méo hình.

    Cách hoạt động:
    1. Tính tỉ lệ co giãn (scale) phù hợp nhất để ảnh vừa khít trong `target_size`.
    2. Co giãn ảnh theo tỉ lệ đó.
    3. Tạo một "khung tranh" (canvas) màu xám có kích thước `target_size`.
    4. Dán ảnh đã co giãn vào chính giữa "khung tranh" đó.

    Args:
        image (numpy.ndarray): Ảnh đầu vào (một khung hình của video).
        target_size (tuple): Kích thước mục tiêu (width, height).

    Returns:
        numpy.ndarray: Ảnh đã được resize và thêm padding.
    """
    # Lấy kích thước (cao, rộng) của ảnh gốc.
    h, w, _ = image.shape
    # Lấy kích thước mục tiêu.
    th, tw = target_size

    # Tìm tỉ lệ co giãn nhỏ nhất theo chiều cao hoặc chiều rộng.
    # Điều này đảm bảo ảnh sau khi resize sẽ nằm gọn bên trong kích thước mục tiêu.
    scale = min(th / h, tw / w)
    
    # Tính toán kích thước mới dựa trên tỉ lệ đã tìm.
    new_h, new_w = int(h * scale), int(w * scale)

    # Thực hiện resize ảnh với kích thước mới, giữ nguyên tỉ lệ khung hình.
    # cv2.INTER_AREA là thuật toán tốt khi thu nhỏ ảnh.
    resized_image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Tạo một ảnh nền (canvas) mới có kích thước mục tiêu.
    # np.full tạo ra một mảng đầy với một giá trị cho trước.
    # (114, 114, 114) là màu xám, màu padding tiêu chuẩn của các mô hình YOLO.
    padded_image = np.full((th, tw, 3), 114, dtype=np.uint8)

    # Tính toán tọa độ (x, y) ở góc trên bên trái để dán ảnh đã resize vào giữa canvas.
    start_x = (tw - new_w) // 2
    start_y = (th - new_h) // 2

    # Dùng kỹ thuật slicing của NumPy để "dán" `resized_image` vào `padded_image`.
    padded_image[start_y:start_y + new_h, start_x:start_x + new_w] = resized_image

    return padded_image

def denoise_image(image):
    """
    Loại bỏ nhiễu khỏi ảnh.
    Hữu ích để làm sạch video bị nhiễu hạt (grainy), thường do quay trong điều kiện thiếu sáng.
    """
    # Sử dụng thuật toán Non-Local Means Denoising của OpenCV.
    # Các tham số (10, 10, 7, 21) kiểm soát "độ mạnh" của việc khử nhiễu.
    return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)

def smooth_image(image):
    """
    Làm mịn ảnh bằng bộ lọc Gaussian Blur.
    Mục đích là làm mờ các chi tiết nhỏ, không quan trọng và các cạnh sắc,
    giúp mô hình AI tập trung hơn vào các vật thể chính.
    """
    # (5, 5) là kích thước của kernel (ma trận làm mờ). Kích thước càng lớn, ảnh càng mờ.
    return cv2.GaussianBlur(image, (5, 5), 0)

# =================================================================
# 3️ HÀM XỬ LÝ VIDEO CHÍNH (MAIN VIDEO PROCESSING FUNCTION)
# Hàm này điều phối toàn bộ quy trình.
# =================================================================

def process_video_for_testing(input_path, output_path, target_dimensions):
    """
    Đọc video từ `input_path`, áp dụng chuỗi xử lý cho từng khung hình,
    và ghi kết quả ra `output_path`.

    Args:
        input_path (str): Đường dẫn video gốc.
        output_path (str): Đường dẫn video kết quả.
        target_dimensions (tuple): Kích thước (width, height) của video kết quả.
    """
    # Mở video đầu vào để đọc.
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Lỗi: Không thể mở file video tại '{input_path}'")
        return

    # Lấy các thông tin metadata từ video gốc để video mới có cùng thông số.
    fps = cap.get(cv2.CAP_PROP_FPS) # Số khung hình trên giây.
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) # Tổng số khung hình.

    # Định nghĩa codec để ghi video.
    # 'mp4v' là một FOURCC code, quy định chuẩn nén cho file .mp4.
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    
    # Tạo đối tượng VideoWriter để ghi các frame đã xử lý vào file mới.
    writer = cv2.VideoWriter(output_path, fourcc, fps, target_dimensions)

    print(f"Bắt đầu xử lý video... Kích thước mục tiêu: {target_dimensions}")

    # Sử dụng tqdm để tạo một thanh tiến trình (progress bar) trong terminal.
    # Vòng lặp sẽ chạy qua toàn bộ các khung hình của video.
    for _ in tqdm(range(total_frames), desc="Đang xử lý video"):
        # Đọc một khung hình từ video. 'ret' là True nếu đọc thành công.
        ret, frame = cap.read()
        if not ret:
            break # Kết thúc vòng lặp nếu đã hết video.

        # =========================================================
        # ÁP DỤNG CHUỖI TIỀN XỬ LÝ (PROCESSING PIPELINE)
        # Các bước được thực hiện tuần tự.
        # =========================================================
        
        # BƯỚC 1: Giảm nhiễu (Denoise)
        denoised_frame = denoise_image(frame)
        
        # BƯỚC 2: Làm mịn (Smooth) - áp dụng lên frame đã giảm nhiễu.
        smoothed_frame = smooth_image(denoised_frame)
        
        # BƯỚC 3: Thay đổi kích thước & Thêm đệm - áp dụng lên frame đã làm mịn.
        final_frame = resize_with_padding(smoothed_frame, target_dimensions)

        # Ghi khung hình cuối cùng (đã qua tất cả các bước xử lý) vào file video mới.
        writer.write(final_frame)

    print(f"\nHoàn tất! Video đã được xử lý và lưu tại:\n{output_path}")

    # "Dọn dẹp": Đóng file video đang đọc và file video đang ghi.
    # Đây là bước quan trọng để đảm bảo file video được lưu đúng cách và giải phóng tài nguyên.
    cap.release()
    writer.release()

# =================================================================
# 4️ ĐIỂM BẮT ĐẦU THỰC THI (SCRIPT EXECUTION)
# =================================================================
if __name__ == "__main__":
    # Khối mã này chỉ được chạy khi file python này được thực thi trực tiếp.
    # Nó sẽ không chạy nếu file này được import bởi một file python khác.
    
    # Gọi hàm chính để bắt đầu toàn bộ quy trình.
    process_video_for_testing(input_video_path, output_video_path, TARGET_SIZE)