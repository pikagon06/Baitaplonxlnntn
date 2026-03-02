# Base gốc trắng (template viết tool mới)

Mục tiêu: giữ một khung tối giản để sau này bạn chỉ cần thay **từng bước từ input**.

## Cấu trúc

- `main.py`: nơi khai báo các bước xử lý và gắn vào pipeline.
- `pipeline.py`: lớp `Pipeline` tối giản để chạy tuần tự các step.

## Cách chạy

```bash
python base_goc_trang/main.py "du lieu dau vao"
```

## Cách dùng lại cho tool mới

1. Sửa `step_parse_input` để chuẩn hóa input theo định dạng bạn cần.
2. Sửa `step_process` để thay logic nghiệp vụ tool mới.
3. Sửa `step_output` nếu muốn trả JSON, ghi file, gọi API...
4. Nếu cần thêm bước, thêm hàm mới rồi `pipeline.add_step(...)` trong `build_pipeline()`.

## Gợi ý mở rộng

- Tách cấu hình sang file `.env` hoặc `config.py`.
- Thêm logging.
- Viết unit test cho từng step.
