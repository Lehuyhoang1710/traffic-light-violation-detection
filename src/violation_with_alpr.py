# =========================================================================
# 0. IMPORT CÁC THƯ VIỆN CẦN THIẾT
# =========================================================================
import cv2
from ultralytics import YOLO
import numpy as np
import json
import re ### CODE MỚI: Thư viện xử lý chuỗi để làm sạch biển số ###
import easyocr ### CODE MỚI: Thư viện đọc ký tự trên ảnh (OCR) ###

# =========================================================================
# 1. Cấu hình (Phần này giữ nguyên code cũ của bạn)
# =========================================================================

# --- ĐƯỜNG DẪN CẤU HÌNH ---
MODEL_WEIGHTS = 'D:\Project/best_n.pt' 
VIDEO_PATH = 'D:\Project/video/test16_resized_1280.mp4'
CONFIG_FILE = 'roi_config.json' 

### CODE MỚI: Đường dẫn đến model phát hiện BIỂN SỐ XE ###
# Tải file model này về và đặt vào thư mục dự án
# Ví dụ: từ https://github.com/isartum/yolov8-license-plate-detection
PLATE_MODEL_WEIGHTS = 'license_plate_detector.pt' 

# --- ĐỌC CẤU HÌNH TỪ FILE (Code cũ) ---
try:
    with open(CONFIG_FILE, 'r') as f:
        config_data = json.load(f)
    VEHICLE_DETECT_ROI = tuple(config_data.get("VEHICLE_DETECT_ROI", (0, 0, 0, 0))) 
    RED_LIGHT_DETECT_ROI = tuple(config_data.get("RED_LIGHT_DETECT_ROI", (0, 0, 0, 0)))
    Y_STOP_LINE = config_data.get("Y_STOP_LINE", 440) 
    print(f"Đã đọc cấu hình từ {CONFIG_FILE}:")
    print(f"  VEHICLE_DETECT_ROI={VEHICLE_DETECT_ROI}")
    print(f"  RED_LIGHT_DETECT_ROI={RED_LIGHT_DETECT_ROI}")
    print(f"  Y_STOP_LINE={Y_STOP_LINE}")
except FileNotFoundError:
    print(f"Lỗi: Không tìm thấy file cấu hình '{CONFIG_FILE}'. Sử dụng cấu hình mặc định.")
    VEHICLE_DETECT_ROI = (0, 200, 900, 520) 
    RED_LIGHT_DETECT_ROI = (0, 0, 1920, 1080) 
    Y_STOP_LINE = 440
except json.JSONDecodeError:
    print(f"Lỗi: Không thể đọc file JSON '{CONFIG_FILE}'. Kiểm tra định dạng.")
    VEHICLE_DETECT_ROI = (0, 200, 900, 520) 
    RED_LIGHT_DETECT_ROI = (0, 0, 1920, 1080)
    Y_STOP_LINE = 440
    
# Các cấu hình khác giữ nguyên (Code cũ)
CAR_CLASS_ID = 0
MOTORBIKE_CLASS_ID = 1
RED_LIGHT_CLASS_ID = 3

VEHICLE_CLASS_IDS = [CAR_CLASS_ID, MOTORBIKE_CLASS_ID]
CLASSES_TO_TRACK = [CAR_CLASS_ID, MOTORBIKE_CLASS_ID, RED_LIGHT_CLASS_ID, 2, 4] 
ALL_CLASS_NAMES = ['car', 'motorbike', 'green', 'red', 'yellow']
CONFIDENCE_THRESHOLD = 0.6
DETECT_ROI_COLOR = (255, 0, 255) 
RED_LIGHT_ROI_COLOR = (255, 255, 0)
VIOLATION_THRESHOLD = 20 

# =========================================================================
# 2. Khởi tạo Mô hình và Biến Logic
# =========================================================================

# --- 2.1. KHỞI TẠO MODEL PHÁT HIỆN XE VÀ ĐÈN (Code cũ) ---
try:
    model = YOLO(MODEL_WEIGHTS)
except Exception as e:
    print(f"Lỗi khi tải mô hình phát hiện xe: {e}")
    exit()

# --- 2.2. ### CODE MỚI: KHỞI TẠO CÁC CÔNG CỤ NHẬN DẠNG BIỂN SỐ ###
# Khởi tạo model phát hiện biển số (chỉ chạy 1 lần)
try:
    plate_detector = YOLO(PLATE_MODEL_WEIGHTS)
except Exception as e:
    print(f"Lỗi khi tải mô hình phát hiện biển số: {e}")
    print(f"Vui lòng kiểm tra đường dẫn '{PLATE_MODEL_WEIGHTS}' và đảm bảo file tồn tại.")
    exit()
    
# Khởi tạo EasyOCR reader (chỉ chạy 1 lần)
# Ngôn ngữ 'en' thường hoạt động tốt cho biển số xe Việt Nam (chữ cái và số)
reader = easyocr.Reader(['en'], gpu=True) # Đặt gpu=False nếu bạn không có GPU hoặc gặp lỗi

# --- 2.3. KHỞI TẠO CÁC BIẾN LOGIC (Bổ sung biến mới) ---
RED_LIGHT_ACTIVE = False
VIOLATING_VEHICLES = set()

### CODE MỚI: Các biến để lưu trữ thông tin biển số ###
# Lưu biển số đã đọc được theo track_id: {track_id_1: "51F-12345", track_id_2: "60A-88888"}
VIOLATOR_PLATES = {} 
# Lưu các track_id đã xử lý để tránh nhận dạng lại nhiều lần cho cùng 1 xe
PROCESSED_VIOLATORS = set()

# Các biến logic cũ
red_light_history = [] 
RED_LIGHT_DETECTION_HISTORY_SIZE = 5
RED_LIGHT_MIN_DETECTIONS = 3        

# =========================================================================
# 3. ### CODE MỚI: HÀM CHỨC NĂNG NHẬN DẠNG BIỂN SỐ ###
# =========================================================================
def recognize_and_read_plate(full_frame, car_bbox):
    """
    Hàm này nhận vào ảnh gốc và bounding box của xe, sau đó thực hiện:
    1. Cắt ảnh xe.
    2. Dùng model plate_detector để tìm biển số trong ảnh xe.
    3. Cắt ảnh biển số.
    4. Dùng EasyOCR để đọc ký tự trên biển số.
    5. Trả về chuỗi ký tự biển số đã được làm sạch.
    """
    # Lấy tọa độ của xe
    x1_car, y1_car, x2_car, y2_car = map(int, car_bbox)
    
    # Cắt ảnh của chiếc xe từ frame gốc
    car_image = full_frame[y1_car:y2_car, x1_car:x2_car]
    
    if car_image.size == 0:
        return None

    # Dùng model phát hiện biển số trên ảnh xe
    plate_results = plate_detector(car_image, verbose=False)
    
    # Nếu tìm thấy biển số
    if len(plate_results) > 0 and len(plate_results[0].boxes) > 0:
        # Lấy bounding box của biển số đầu tiên tìm thấy
        plate_box = plate_results[0].boxes[0].xyxy[0]
        x1_plate, y1_plate, x2_plate, y2_plate = map(int, plate_box)
        
        # Cắt ảnh biển số từ ảnh xe
        plate_image = car_image[y1_plate:y2_plate, x1_plate:x2_plate]
        
        if plate_image.size == 0:
            return None
            
        # Chuyển ảnh biển số sang ảnh xám để tăng độ chính xác OCR
        gray_plate = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
        
        # Đọc text từ ảnh biển số
        ocr_result = reader.readtext(gray_plate)
        
        # Nếu đọc được kết quả
        if ocr_result:
            # Nối các phần text lại và làm sạch
            plate_text = "".join([res[1] for res in ocr_result])
            # Xóa các ký tự không mong muốn, chỉ giữ lại chữ và số
            plate_text_cleaned = re.sub(r'[^A-Z0-9]', '', plate_text).upper()
            return plate_text_cleaned
            
    return None # Trả về None nếu không tìm thấy hoặc không đọc được biển số

# =========================================================================
# 4. HÀM LOGIC CŨ VÀ VÒNG LẶP CHÍNH
# =========================================================================

# --- 4.1. HÀM KIỂM TRA VI PHẠM (Code cũ) ---
def check_violation(vehicle_center_y, stop_line_y, red_light_active, threshold):
    if not red_light_active:
        return False
    if vehicle_center_y < stop_line_y - threshold:
        return True
    return False

# --- 4.2. VÒNG LẶP XỬ LÝ VIDEO (Code cũ, có bổ sung) ---
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"Không thể mở nguồn video: {VIDEO_PATH}")
    exit()

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
if RED_LIGHT_DETECT_ROI == (0,0,0,0):
    RED_LIGHT_DETECT_ROI = (0, 0, frame_width, frame_height)

print(f"Độ phân giải video: {frame_width}x{frame_height}. Y_STOP_LINE: {Y_STOP_LINE}. Ngưỡng tin cậy: {CONFIDENCE_THRESHOLD}")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # Chạy Inference (Code cũ)
    results = model.track(frame, persist=True, classes=CLASSES_TO_TRACK, conf=CONFIDENCE_THRESHOLD, verbose=False)
    boxes = results[0].boxes
    
    # Vẽ các Vùng ROI và Lọc (Code cũ)
    detect_roi_x_min, detect_roi_y_min, detect_roi_x_max, detect_roi_y_max = VEHICLE_DETECT_ROI
    cv2.rectangle(frame, (detect_roi_x_min, detect_roi_y_min), (detect_roi_x_max, detect_roi_y_max), DETECT_ROI_COLOR, 2)
    cv2.putText(frame, "VEHICLE DETECT ROI", (detect_roi_x_min + 10, detect_roi_y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, DETECT_ROI_COLOR, 2)

    red_light_roi_x_min, red_light_roi_y_min, red_light_roi_x_max, red_light_roi_y_max = RED_LIGHT_DETECT_ROI
    cv2.rectangle(frame, (red_light_roi_x_min, red_light_roi_y_min), (red_light_roi_x_max, red_light_roi_y_max), RED_LIGHT_ROI_COLOR, 2)
    cv2.putText(frame, "RED LIGHT DETECT ROI", (red_light_roi_x_min + 10, red_light_roi_y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, RED_LIGHT_ROI_COLOR, 2)
    
    filtered_boxes = []
    current_frame_red_detected = False
    
    for box in boxes:
        cls_id = int(box.cls[0])
        if cls_id in VEHICLE_CLASS_IDS:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
            if detect_roi_x_min <= center_x <= detect_roi_x_max and detect_roi_y_min <= center_y <= detect_roi_y_max:
                filtered_boxes.append(box)
        elif cls_id == RED_LIGHT_CLASS_ID:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
            if red_light_roi_x_min <= center_x <= red_light_roi_x_max and red_light_roi_y_min <= center_y <= red_light_roi_y_max:
                current_frame_red_detected = True
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)

    # Cập nhật trạng thái đèn đỏ (Code cũ)
    red_light_history.append(current_frame_red_detected)
    if len(red_light_history) > RED_LIGHT_DETECTION_HISTORY_SIZE:
        red_light_history.pop(0)

    RED_LIGHT_ACTIVE = sum(red_light_history) >= RED_LIGHT_MIN_DETECTIONS

    # Vẽ Vạch Dừng Cố Định (Code cũ)
    cv2.line(frame, (0, Y_STOP_LINE), (frame_width, Y_STOP_LINE), (255, 255, 0), 3)
    cv2.putText(frame, "Vach Dung", (frame_width - 200, Y_STOP_LINE - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                
    # Kiểm tra Vi phạm với Hộp Đã Lọc (Code cũ, có bổ sung)
    for box in filtered_boxes:
        cls_id = int(box.cls[0])
        track_id = int(box.id[0]) if box.id is not None else -1

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        vehicle_center_y = (y1 + y2) // 2
        
        is_violating = check_violation(vehicle_center_y, Y_STOP_LINE, RED_LIGHT_ACTIVE, VIOLATION_THRESHOLD)
        
        color = (0, 255, 0)
        vehicle_type = ALL_CLASS_NAMES[cls_id]
        status_text = f"ID:{track_id} - {vehicle_type}"

        if is_violating and track_id != -1:
            VIOLATING_VEHICLES.add(track_id)
            
        if track_id in VIOLATING_VEHICLES:
            color = (0, 0, 255)
            status_text += " - VI PHAM"

            # =========================================================================
            # ### CODE MỚI: GỌI HÀM NHẬN DẠNG BIỂN SỐ TẠI ĐÂY ###
            # =========================================================================
            # Chỉ xử lý nhận dạng nếu xe này chưa được xử lý trước đó
            if track_id not in PROCESSED_VIOLATORS:
                print(f"Phat hien xe ID {track_id} vi pham. Bat dau nhan dang bien so...")
                
                # Gọi hàm nhận dạng
                car_bounding_box = (x1, y1, x2, y2)
                plate_text = recognize_and_read_plate(frame, car_bounding_box)
                
                if plate_text:
                    # Lưu biển số vào dictionary
                    VIOLATOR_PLATES[track_id] = plate_text
                    print(f"----> Da nhan dang duoc bien so xe ID {track_id}: {plate_text}")
                else:
                    # Nếu không nhận dạng được, cũng lưu lại để không thử lại
                    VIOLATOR_PLATES[track_id] = "N/A" # N/A = Not Available
                    print(f"----> Khong nhan dang duoc bien so xe ID {track_id}.")
                
                # Đánh dấu xe này đã được xử lý
                PROCESSED_VIOLATORS.add(track_id)

            # ### CODE MỚI: HIỂN THỊ BIỂN SỐ LÊN MÀN HÌNH ###
            # Nếu biển số của xe này đã được lưu, hiển thị nó
            if track_id in VIOLATOR_PLATES:
                plate_to_show = VIOLATOR_PLATES[track_id]
                status_text += f" - BSX: {plate_to_show}"
            
        # Vẽ Bounding Box và ID/Status (Code cũ)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, status_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Hiển thị Trạng thái chung (Code cũ)
    status_color = (0, 0, 255) if RED_LIGHT_ACTIVE else (0, 255, 0)
    cv2.putText(frame, f"Trang Thai Den: {'DO' if RED_LIGHT_ACTIVE else 'KHAC'}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
    
    cv2.imshow("Phat Hien Vi Pham Vot Den Do YOLOv11 - Da Tich Hop Nhan Dang Bien So", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =========================================================================
# 5. KẾT THÚC VÀ IN KẾT QUẢ
# =========================================================================
cap.release()
cv2.destroyAllWindows()

# ### CODE MỚI: In ra danh sách các xe vi phạm và biển số của chúng ###
print("\n=============================================")
print("          KET QUA TONG HOP")
print("=============================================")
print(f"Tong so phuong tien vi pham duoc ghi nhan: {len(VIOLATING_VEHICLES)}")
if VIOLATOR_PLATES:
    print("Chi tiet bien so xe vi pham:")
    for track_id, plate in VIOLATOR_PLATES.items():
        print(f"  - Xe ID {track_id}: {plate}")
else:
    print("Khong co bien so nao duoc ghi nhan.")