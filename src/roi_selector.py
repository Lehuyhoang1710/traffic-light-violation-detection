import cv2
import json
import numpy as np

# ==================================================================
# BIẾN TOÀN CỤC (GLOBAL VARIABLES)
# Các biến này cần được truy cập và thay đổi bởi nhiều hàm khác nhau.
# ==================================================================

# Lưu danh sách các điểm (x, y) của đa giác ROI đang được vẽ.
roi_polygon_points = []
# Lưu 2 điểm (x, y) của vạch dừng.
stop_line_coords = []
# Cờ hiệu (flag) dạng chuỗi để xác định loại ROI đang được chọn (ví dụ: "STOP_LINE").
# Hàm callback chuột sẽ dựa vào biến này để quyết định hành động.
current_roi_type = None

# ==================================================================
# HÀM GỌI LẠI CHUỘT (MOUSE CALLBACK FUNCTION)
# ==================================================================
def mouse_callback(event, x, y, flags, param):
    """
    Hàm xử lý tất cả các sự kiện từ chuột.
    Args:
        flags: Các cờ trạng thái đặc biệt (ví dụ: phím Ctrl có đang được giữ).
        param: Một dictionary chứa dữ liệu tùy chọn do người dùng truyền vào.
               Trong trường hợp này, nó chứa:
               - 'frame_copy': Khung hình "bảng vẽ" để hàm này vẽ lên.
               - 'window_name': Tên của cửa sổ để cập nhật hiển thị.
    """
    # Khai báo để hàm có thể thay đổi giá trị của các biến toàn cục.
    global stop_line_coords, roi_polygon_points, current_roi_type

    # Lấy tham chiếu đến khung hình "bảng vẽ" và tên cửa sổ từ tham số param.
    # Mọi thay đổi trên 'frame_to_draw_on' sẽ ảnh hưởng trực tiếp đến ảnh đang hiển thị.
    frame_to_draw_on = param['frame_copy']
    window_name = param['window_name']

    # Chỉ xử lý sự kiện khi người dùng click chuột trái.
    if event == cv2.EVENT_LBUTTONDOWN:

        # --- Trường hợp 1: Đang trong chế độ chọn VẠCH DỪNG ---
        if current_roi_type == "STOP_LINE":
            # Chỉ cho phép chọn tối đa 2 điểm.
            if len(stop_line_coords) < 2:
                # Thêm tọa độ điểm mới vào danh sách.
                stop_line_coords.append((x, y))
                print(f"Điểm Stop Line thứ {len(stop_line_coords)} đã chọn: ({x}, {y})")

                # 1. Vẽ một vòng tròn nhỏ tại điểm vừa click để người dùng thấy phản hồi.
                cv2.circle(frame_to_draw_on, (x, y), 5, (0, 0, 255), -1)

                # 2. Nếu đã chọn đủ 2 điểm, vẽ đường thẳng nối chúng.
                if len(stop_line_coords) == 2:
                    cv2.line(frame_to_draw_on, stop_line_coords[0], stop_line_coords[1], (0, 255, 255), 2) # vang
                    cv2.putText(frame_to_draw_on, "STOP LINE SELECTED", (50, stop_line_coords[0][1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                # 3. Gửi yêu cầu cập nhật lại cửa sổ để hiển thị các thay đổi vừa vẽ.
                cv2.imshow(window_name, frame_to_draw_on)

        # --- Trường hợp 2: Đang trong chế độ chọn ROI ĐA GIÁC ---
        elif current_roi_type in ["VEHICLE_ROI", "RED_LIGHT_ROI"]:
            # Thêm tọa độ điểm mới vào danh sách các đỉnh của đa giác.
            roi_polygon_points.append((x, y))
            print(f"Điểm {len(roi_polygon_points)} đã thêm: ({x}, {y})")

            # Vẽ một vòng tròn nhỏ tại điểm vừa click.
            cv2.circle(frame_to_draw_on, (x, y), 5, (0, 0, 255), -1)

            # Nếu có nhiều hơn 1 điểm, vẽ một đường thẳng nối điểm mới với điểm ngay trước đó.
            # Điều này tạo ra hiệu ứng vẽ đa giác liên tục.
            if len(roi_polygon_points) > 1:
                cv2.line(frame_to_draw_on, roi_polygon_points[-2], roi_polygon_points[-1], (0, 255, 0), 2)

            # Yêu cầu cập nhật lại cửa sổ.
            cv2.imshow(window_name, frame_to_draw_on)

# ==================================================================
# HÀM CHỌN ROI ĐA GIÁC
# ==================================================================
def select_polygon_roi(window_name, frame, roi_type):
    """
    Quản lý toàn bộ quy trình để người dùng chọn một ROI hình đa giác.
    Hàm này sẽ tạo một cửa sổ, chờ người dùng click chuột để tạo các đỉnh,
    và kết thúc khi người dùng nhấn 'q'.
    """
    # Khai báo để hàm có thể thay đổi giá trị của các biến toàn cục.
    global roi_polygon_points, current_roi_type

    # Reset/Khởi tạo trạng thái cho một phiên chọn ROI mới.
    roi_polygon_points = []          # Xóa sạch các điểm từ lần chọn trước.
    current_roi_type = roi_type      # Đặt "chế độ" hiện tại cho hàm mouse_callback.

    print(f"\n--- BẮT ĐẦU CHỌN {roi_type} ---")
    print("Click chuột trái để thêm điểm. Nhấn 'q' để kết thúc đa giác.")

    # Tạo MỘT bản sao duy nhất của khung hình để làm "bảng vẽ".
    # Điều này đảm bảo khung hình gốc 'frame' không bị thay đổi.
    temp_frame = frame.copy()

    # Hiển thị cửa sổ và "bảng vẽ".
    cv2.imshow(window_name, temp_frame)
    # Gán hàm 'mouse_callback' cho cửa sổ này. Từ giờ, mọi sự kiện chuột trên cửa sổ sẽ được xử lý bởi hàm 'mouse_callback'.
    cv2.setMouseCallback(window_name, mouse_callback, {'frame_copy': temp_frame, 'window_name': window_name})

    # Bắt đầu một vòng lặp vô tận để giữ cho cửa sổ hiển thị.
    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    # Sau khi vòng lặp kết thúc, đóng cửa sổ chọn ROI lại.
    cv2.destroyWindow(window_name)

    # Kiểm tra xem người dùng có chọn đủ số điểm tối thiểu cho một đa giác không.
    if len(roi_polygon_points) >= 3:
        # Hiển thị nhanh ROI cuối cùng (đã được nối kín) để người dùng xác nhận.
        final_frame = frame.copy()
        pts = np.array(roi_polygon_points, np.int32).reshape((-1, 1, 2))
        cv2.polylines(final_frame, [pts], True, (0, 255, 0), 2)
        cv2.imshow("Final ROI", final_frame)
        cv2.waitKey(500) # Chờ 0.5 giây
        cv2.destroyWindow("Final ROI")

        print(f" {roi_type} đa giác đã chọn với {len(roi_polygon_points)} đỉnh.")
        return roi_polygon_points
    else:
        print(f" {roi_type} không hợp lệ (cần ít nhất 3 điểm).")
        return None

# ==================================================================
# HÀM CHÍNH - ĐIỀU PHỐI TOÀN BỘ QUY TRÌNH
# ==================================================================
def select_roi_and_save(video_path, output_json_path='roi_config_polygon_2pts.json'):
    """
    Hàm chính điều phối toàn bộ quy trình: đọc video, gọi các hàm con
    để chọn từng loại ROI, và cuối cùng là lưu kết quả vào file JSON.
    """
    global stop_line_coords, current_roi_type

    # --- Đọc khung hình đầu tiên từ video ---
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Lỗi: Không thể mở video tại {video_path}")
        return
    ret, frame = cap.read() # Chỉ đọc một khung hình duy nhất.
    cap.release() # Giải phóng tài nguyên video ngay sau khi đọc xong.
    if not ret:
        print("Lỗi: Không thể đọc khung hình đầu tiên của video.")
        return

    # Dictionary để lưu trữ tất cả các dữ liệu cấu hình.
    config_data = {}

    # --- Bước 1: Chọn VEHICLE DETECT ROI (Đa giác) ---
    vehicle_roi_points = select_polygon_roi("Select VEHICLE DETECT ROI", frame, "VEHICLE_ROI")
    if vehicle_roi_points is None: # Nếu người dùng hủy
        print("Thao tác chọn VEHICLE ROI bị hủy. Đang thoát chương trình.")
        return
    config_data["VEHICLE_DETECT_ROI_POLYGON"] = vehicle_roi_points

    # --- Bước 2: Chọn RED LIGHT DETECT ROI (Đa giác) ---
    red_light_roi_points = select_polygon_roi("Select RED LIGHT DETECT ROI", frame, "RED_LIGHT_ROI")
    if red_light_roi_points is None: # Nếu người dùng hủy
        # Cung cấp một giá trị mặc định: một hình chữ nhật bao quanh VEHICLE ROI.
        print("Không có RED LIGHT ROI nào được chọn. Sử dụng mặc định là BB bao quanh VEHICLE ROI.")
        x_coords = [p[0] for p in vehicle_roi_points]
        y_coords = [p[1] for p in vehicle_roi_points]
        # Tạo 4 đỉnh của hình chữ nhật bao quanh.
        config_data["RED_LIGHT_DETECT_ROI_POLYGON"] = [
            (min(x_coords), min(y_coords)), (max(x_coords), min(y_coords)),
            (max(x_coords), max(y_coords)), (min(x_coords), max(y_coords))
        ]
    else:
        config_data["RED_LIGHT_DETECT_ROI_POLYGON"] = red_light_roi_points

    # --- Bước 3: Chọn STOP LINE (2 điểm) ---
    print("\nBước 3: Click chuột trái 2 LẦN vào 2 điểm đầu và cuối VẠCH DỪNG. Nhấn 'q' để bỏ qua.")
    # Reset/Khởi tạo trạng thái cho việc chọn vạch dừng.
    stop_line_coords = []
    current_roi_type = "STOP_LINE"

    # Tạo một "bảng vẽ" riêng cho bước này.
    temp_frame_for_stop_line = frame.copy()

    # Vẽ các ROI đã chọn ở các bước trước lên "bảng vẽ" để người dùng có bối cảnh.
    pts_v = np.array(config_data["VEHICLE_DETECT_ROI_POLYGON"], np.int32).reshape((-1, 1, 2))   #np.array là chuyển từ list python sang numpy array 2D
    cv2.polylines(temp_frame_for_stop_line, [pts_v], True, (255, 0, 255), 2) # Màu tím           # Hàm cv2.polylines của OpenCV (được viết bằng C++) yêu cầu dữ liệu đầu vào phải 
    pts_r = np.array(config_data["RED_LIGHT_DETECT_ROI_POLYGON"], np.int32).reshape((-1, 1, 2))   # có hình dạng 3 chiều đặc thù là: (Số_lượng_điểm, 1, 2).
    cv2.polylines(temp_frame_for_stop_line, [pts_r], True, (255, 255, 0), 2) # Màu xanh lam

    # Hiển thị cửa sổ và gán callback chuột.
    cv2.imshow("Select STOP LINE (2 Points)", temp_frame_for_stop_line)
    cv2.setMouseCallback("Select STOP LINE (2 Points)", mouse_callback, {'frame_copy': temp_frame_for_stop_line, 'window_name': "Select STOP LINE (2 Points)"})

    # Vòng lặp này sẽ chờ cho đến khi người dùng chọn đủ 2 điểm hoặc nhấn 'q'.
    while len(stop_line_coords) < 2:
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
    cv2.destroyWindow("Select STOP LINE (2 Points)")

    # Xử lý kết quả sau khi chọn vạch dừng.
    if len(stop_line_coords) < 2: # Nếu người dùng hủy hoặc không chọn đủ
        print("Không đủ 2 điểm STOP LINE được chọn. Sử dụng giá trị mặc định.")
        config_data["STOP_LINE_COORDS"] = [200, 440, 800, 440]
    else:
        # Định dạng lại tọa độ từ [(x1, y1), (x2, y2)] thành [x1, y1, x2, y2].
        x1, y1 = stop_line_coords[0]
        x2, y2 = stop_line_coords[1]
        config_data["STOP_LINE_COORDS"] = [x1, y1, x2, y2]

    # --- Bước 4: Lưu cấu hình vào file JSON ---
    with open(output_json_path, 'w') as f:
        # json.dump lưu dictionary vào file.
        # indent=4 giúp file JSON có định dạng đẹp, dễ đọc.
        json.dump(config_data, f, indent=4)

    print(f"\nCấu hình đã được lưu vào {output_json_path}")
    print("Hoàn tất thiết lập.")

# ==================================================================
# ĐIỂM BẮT ĐẦU THỰC THI CHƯƠNG TRÌNH
# ==================================================================
if __name__ == "__main__":
    # Khối mã này chỉ chạy khi file python được thực thi trực tiếp.
    # Nó sẽ không chạy nếu file này được import bởi một file python khác.

    # !!! THAY ĐỔI ĐƯỜNG DẪN VIDEO Ở ĐÂY CHO PHÙ HỢP VỚI MÁY CỦA BẠN !!!
    VIDEO_TO_SELECT_ROI = 'D:\\Project\\results\\du_phong_preprocessing.mp4'

    # Gọi hàm chính để bắt đầu toàn bộ quy trình.
    select_roi_and_save(VIDEO_TO_SELECT_ROI, 'roi_config_polygon_2pts.json')