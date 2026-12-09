import cv2
from ultralytics import YOLO
import numpy as np
import json
import time
import os
import sys

# =========================================================================
# 1. Cấu hình (Đã cập nhật để đọc từ file)
# =========================================================================

# --- ĐƯỜNG DẪN CẤU HÌNH ---
MODEL_WEIGHTS = 'D:\\Project\\best_n.pt'
VIDEO_PATH = 'D:\\Project\\results\\du_phong_preprocessing.mp4'
CONFIG_FILE = 'roi_config_polygon_2pts.json' 
VIOLATION_OUTPUT_DIR = 'D:\\Project\\results\\4k.jpg'

# --- THAM SỐ ĐỘ TIN CẬY RIÊNG BIỆT ---
LIGHT_CONF_THRESHOLD = 0.5 # Ngưỡng độ tin cậy cho Đèn (ví dụ: 0.3)
VEHICLE_CONF_THRESHOLD = 0.6 # Ngưỡng độ tin cậy cho Xe cộ (ví dụ: 0.6)
# Dùng ngưỡng thấp hơn khi gọi model.track để không bỏ sót các box đèn tiềm năng
CONFIDENCE_THRESHOLD = min(LIGHT_CONF_THRESHOLD, VEHICLE_CONF_THRESHOLD) 

# --- THÔNG SỐ LOGIC ---
CAR_CLASS_ID = 0
MOTORBIKE_CLASS_ID = 1
GREEN_LIGHT_CLASS_ID = 2 
RED_LIGHT_CLASS_ID = 3
VEHICLE_CLASS_IDS = [CAR_CLASS_ID, MOTORBIKE_CLASS_ID]
CLASSES_TO_TRACK = [CAR_CLASS_ID, MOTORBIKE_CLASS_ID, RED_LIGHT_CLASS_ID, GREEN_LIGHT_CLASS_ID] 
ALL_CLASS_NAMES = ['car', 'motorbike', 'green', 'red', 'yellow']
VIOLATION_THRESHOLD = 20 

# Cấu hình làm mượt trạng thái đèn
RED_LIGHT_DETECTION_HISTORY_SIZE = 5 
RED_LIGHT_MIN_DETECTIONS = 3
GREEN_LIGHT_MIN_DETECTIONS = 3 
red_light_history = []
green_light_history = [] 

# --- ĐỌC CẤU HÌNH TỪ FILE (GIỮ NGUYÊN) ---
try:
    with open(CONFIG_FILE, 'r') as f:
        config_data = json.load(f)
    
    VEHICLE_DETECT_ROI_POLYGON = np.array(config_data.get("VEHICLE_DETECT_ROI_POLYGON", []), np.int32)
    RED_LIGHT_DETECT_ROI_POLYGON = np.array(config_data.get("RED_LIGHT_DETECT_ROI_POLYGON", []), np.int32)
    STOP_LINE_COORDS = config_data.get("STOP_LINE_COORDS") 
    Y_STOP_LINE = int((STOP_LINE_COORDS[1] + STOP_LINE_COORDS[3]) / 2) 
    
except FileNotFoundError:
    # Bắt lỗi khi không tìm thấy file
    print(f" LỖI NGHIÊM TRỌNG: Không tìm thấy file cấu hình {CONFIG_FILE}. Vui lòng kiểm tra đường dẫn.")
    sys.exit(1)
    
DETECT_ROI_COLOR = (255, 0, 255) 
RED_LIGHT_ROI_COLOR = (255, 255, 0) 

# =========================================================================
# 2. Hàm tiện ích & Khởi tạo Logic
# =========================================================================
# 🌟 TẠO THƯ MỤC LƯU TRỮ VÀ BIẾN THEO DÕI VI PHẠM 🌟
if not os.path.exists(VIOLATION_OUTPUT_DIR):
    os.makedirs(VIOLATION_OUTPUT_DIR)

try:
    model = YOLO(MODEL_WEIGHTS)
except Exception as e:
    print(f"Lỗi khi tải mô hình: {e}")
    exit()

# Biến logic chính
RED_LIGHT_ACTIVE = False
CURRENT_LIGHT_STATE = None
VIOLATING_VEHICLES = set()
# 🌟 Biến theo dõi các ID đã chụp ảnh 🌟
CAPTURED_VIOLATIONS = set()


def check_violation(vehicle_center_y, stop_line_y, red_light_active, threshold):
    """Kiểm tra vi phạm: CHỈ VƯỢT QUA VẠCH DỪNG khi đèn đỏ."""
    if not red_light_active:
        return False
        
    if vehicle_center_y < stop_line_y - threshold:
        return True
    
    return False

def is_point_in_polygon(point, polygon_pts_np):
    if polygon_pts_np.size == 0:
        return True 
    return cv2.pointPolygonTest(polygon_pts_np.reshape((-1, 1, 2)), point, False) >= 0

# 🌟 HÀM MỚI: CHỤP VÀ LƯU ẢNH VI PHẠM 🌟
def capture_violation_image(frame, track_id, x1, y1, x2, y2, output_dir):
    """Lưu ảnh cắt (crop) của xe vi phạm và ảnh toàn bộ khung hình."""
    
    # 1. Tạo tên file duy nhất dựa trên ID và thời gian
    timestamp = time.strftime("%Y%m%d")
    filename_base = f"id{track_id}_{timestamp}"
    
    # 2. Crop ảnh xe (thêm padding)
    padding = 50 
    x1_crop = max(0, x1 - padding)
    y1_crop = max(0, y1 - padding)
    x2_crop = min(frame.shape[1], x2 + padding)
    y2_crop = min(frame.shape[0], y2 + padding)
    
    cropped_img = frame[y1_crop:y2_crop, x1_crop:x2_crop]
    
    # 3. Lưu ảnh crop
    crop_path = os.path.join(output_dir, f"{filename_base}_crop.jpg")
    cv2.imwrite(crop_path, cropped_img)
    
    # 4. Lưu ảnh toàn bộ khung hình (đã vẽ box vi phạm)
    # Ảnh này được lưu sau khi box màu đỏ đã được vẽ ở bước 3.5
    full_path = os.path.join(output_dir, f"{filename_base}_full.jpg")
    cv2.imwrite(full_path, frame)
    
    print(f"Captured VIOLATION for ID {track_id} to {output_dir}")

# =========================================================================
# 3. Xử lý Video và Phát hiện
# =========================================================================
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print(f"Không thể mở nguồn video: {VIDEO_PATH}")
    exit()

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # 🌟 3.1. Chạy Inference  🌟
    results = model.track(frame, persist=True, classes=CLASSES_TO_TRACK, conf=CONFIDENCE_THRESHOLD, verbose=False)
    boxes = results[0].boxes
    
    # --- 3.1. VẼ Vùng ROI ---
    if VEHICLE_DETECT_ROI_POLYGON.size > 0:
        pts_v = VEHICLE_DETECT_ROI_POLYGON.reshape((-1, 1, 2))
        cv2.polylines(frame, [pts_v], True, DETECT_ROI_COLOR, 2)
        
    if RED_LIGHT_DETECT_ROI_POLYGON.size > 0:
        pts_r = RED_LIGHT_DETECT_ROI_POLYGON.reshape((-1, 1, 2))
        cv2.polylines(frame, [pts_r], True, RED_LIGHT_ROI_COLOR, 2)
    
    # --- 3.2. Lọc & Kiểm tra Đèn & Cập nhật Lịch sử ---
    filtered_boxes = []
    current_frame_red_detected = False 
    current_frame_green_detected = False 
    
    for box in boxes:
        cls_id = int(box.cls[0])
        conf = box.conf[0].item() # Lấy độ tin cậy
        
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        center_point = ((x1 + x2) // 2, (y1 + y2) // 2)
        
        if cls_id in VEHICLE_CLASS_IDS:
            # 🌟 LỌC XE BẰNG NGƯỠNG RIÊNG BIỆT 🌟
            if conf >= VEHICLE_CONF_THRESHOLD and is_point_in_polygon(center_point, VEHICLE_DETECT_ROI_POLYGON):
                filtered_boxes.append(box)
                
        elif cls_id == RED_LIGHT_CLASS_ID:
            # 🌟 LỌC ĐÈN ĐỎ BẰNG NGƯỠNG RIÊNG BIỆT 🌟
            if conf >= LIGHT_CONF_THRESHOLD and is_point_in_polygon(center_point, RED_LIGHT_DETECT_ROI_POLYGON):
                current_frame_red_detected = True
                
        elif cls_id == GREEN_LIGHT_CLASS_ID:
            # 🌟 LỌC ĐÈN XANH BẰNG NGƯỠNG RIÊNG BIỆT 🌟
            if conf >= LIGHT_CONF_THRESHOLD and is_point_in_polygon(center_point, RED_LIGHT_DETECT_ROI_POLYGON):
                current_frame_green_detected = True
                


    # --- 3.3. CẬP NHẬT TRẠNG THÁI ĐÈN ỔN ĐỊNH ---
    red_light_history.append(current_frame_red_detected)
    green_light_history.append(current_frame_green_detected)
    
    if len(red_light_history) > RED_LIGHT_DETECTION_HISTORY_SIZE:
        red_light_history.pop(0)
        green_light_history.pop(0)

    is_red_stable = sum(red_light_history) >= RED_LIGHT_MIN_DETECTIONS
    is_green_stable = sum(green_light_history) >= GREEN_LIGHT_MIN_DETECTIONS
    # Logic ưu tiên: Đỏ > Xanh > Khác
    if is_red_stable and not is_green_stable:
        RED_LIGHT_ACTIVE = True
        CURRENT_LIGHT_STATE = 'RED'
    elif is_green_stable and not is_red_stable:
        RED_LIGHT_ACTIVE = False
        CURRENT_LIGHT_STATE = 'GREEN'
    else:
        RED_LIGHT_ACTIVE = True
        CURRENT_LIGHT_STATE = 'RED' 
    # --- 3.4. Vẽ Vạch Dừng ---
    stop_line_x1, stop_line_y1, stop_line_x2, stop_line_y2 = STOP_LINE_COORDS
    cv2.line(frame, (stop_line_x1, stop_line_y1), (stop_line_x2, stop_line_y2), (255, 255, 0), 3)
    cv2.putText(frame, "Vach Dung", (stop_line_x2 - 150, stop_line_y2 - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
    # --- 3.5. Kiểm tra Vi phạm ---
    for box in filtered_boxes: 
        cls_id = int(box.cls[0])
        track_id = int(box.id[0]) if box.id is not None else -1
        conf = box.conf[0].item()

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        vehicle_center_y = (y1 + y2) // 2
        
        is_violating = check_violation(vehicle_center_y, Y_STOP_LINE, RED_LIGHT_ACTIVE, VIOLATION_THRESHOLD)
        
        color = (0, 255, 0) 
        vehicle_type = ALL_CLASS_NAMES[cls_id]
        status_text = f"ID:{track_id} - {vehicle_type}"

        if is_violating and track_id != -1:
            VIOLATING_VEHICLES.add(track_id)
            # 🌟 LOGIC CHỤP ẢNH MỚI 🌟
            if track_id not in CAPTURED_VIOLATIONS:
                # Chụp ảnh và đánh dấu ID đã được chụp để tránh chụp lặp lại
                capture_violation_image(frame, track_id, x1, y1, x2, y2, VIOLATION_OUTPUT_DIR)
                CAPTURED_VIOLATIONS.add(track_id)

        if track_id in VIOLATING_VEHICLES:
            color = (0, 0, 255) 
            status_text += " - VI PHAM"
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, status_text, (x1, y1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # 3.6. Hiển thị Trạng thái chung
    if 'RED' in CURRENT_LIGHT_STATE:
        status_color = (0, 0, 255)
    elif CURRENT_LIGHT_STATE == 'GREEN':
        status_color = (0, 255, 0)

    cv2.putText(frame, f"TRANG THAI DEN: {CURRENT_LIGHT_STATE}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
    
    cv2.imshow("Phat Hien Vi Pham Vot Den Do YOLOv11", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"Tổng số phương tiện vi phạm được ghi nhận: {len(VIOLATING_VEHICLES)}")
print(f"Tổng số vi phạm đã chụp ảnh: {len(CAPTURED_VIOLATIONS)}. Ảnh được lưu tại thư mục '{VIOLATION_OUTPUT_DIR}'")