# Base gốc trắng để viết tool mới

Template này giúp bạn viết tool theo đúng chuỗi bước từ **đầu vào** tới **đầu ra**.

## Cấu trúc bước

1. `parse_input(...)`: nhận và chuẩn hóa dữ liệu vào.
2. `validate_input(...)`: kiểm tra tính hợp lệ.
3. `run_step_1(...)`: bước xử lý số 1 (tùy biến).
4. `run_step_2(...)`: bước xử lý số 2 (tùy biến).
5. `build_output(...)`: đóng gói kết quả theo format thống nhất.
6. `run_tool(...)`: pipeline tổng.

## Chạy thử

```bash
python base_tool_trang/main.py --input "Xin chao Tool"
```

## Cách dùng lại cho tool mới

- Copy thư mục `base_tool_trang` thành tên tool mới.
- Sửa logic trong `run_step_1` và `run_step_2`.
- Nếu cần nhiều bước hơn, thêm `run_step_3`, `run_step_4`... rồi nối vào `run_tool`.
- Giữ `ToolInput` và `ToolOutput` để thống nhất chuẩn interface.
