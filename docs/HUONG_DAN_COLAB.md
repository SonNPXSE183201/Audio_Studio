# Hướng dẫn chạy trên Google Colab

Colab dùng **đơn vị điện toán** có sẵn trong gói Google AI (xem số dư ở https://colab.research.google.com/signup).
Đơn vị hết hạn sau 90 ngày. Mỗi phiên Colab chạy tối đa ~24 giờ, đóng trình duyệt vẫn chạy (chế độ nền của gói AI).

## Notebook có sẵn

| Notebook | Việc | Mở |
|---|---|---|
| `colab/voicestudio_benchmark.ipynb` | Đọc thử 1 chương bằng VoiceStudio (OmniVoice, VoxCPM2), clone giọng từ file mẫu; đo tốc độ, VRAM, tỷ lệ sai chữ; lưu mp3 + báo cáo lên Drive `Dự án truyện/<bộ>/test_colab/` | https://colab.research.google.com/github/SonNPXSE183201/Audio_Studio/blob/voicestudio/colab/voicestudio_benchmark.ipynb |

## BẬT (chạy)

1. Mở link notebook ở trên (đăng nhập đúng tài khoản Google có gói AI).
2. `Runtime → Change runtime type` → chọn GPU: **L4** (khuyên dùng) → nếu báo hết máy thì **T4** → **A100** (tốn đơn vị nhiều nhất) → `Save`.
3. Sửa ô **1. Tham số** nếu cần (bộ truyện, số chương, engine). Mặc định: `Bí Thư Trùng Sinh`, chương 337.
4. `Runtime → Run all` (hoặc `Ctrl+F9`) → bảng "not authored by Google" → `Run anyway`.
5. Lần đầu: cửa sổ Google hỏi quyền Drive → chọn tài khoản → `Cho phép`.
6. Chờ: cài đặt ~5-8 phút, mỗi engine đọc 1 chương ~10-40 phút. Kết quả in ở ô **7. Báo cáo** và nằm trên Drive.

## TẮT (dừng, ngừng tốn đơn vị)

- `Runtime → Disconnect and delete runtime`. **Luôn làm bước này khi xong**: chỉ đóng tab thì máy vẫn chạy và vẫn trừ đơn vị cho đến khi Colab tự ngắt.
- Kiểm tra không còn máy nào chạy: `Runtime → Manage sessions` → phải thấy "No active sessions".

## Lỗi hay gặp

| Lỗi | Cách xử lý |
|---|---|
| `Failed to assign a backend — No backend with GPU available` | Colab tạm hết GPU loại đó. Đổi loại GPU (bước 2) hoặc thử lại sau 30-60 phút. **Đừng** bấm `Connect` (máy không GPU, rất chậm). |
| Ô 2 báo không thấy thư mục bộ truyện | Kiểm tra tên `PROJECT` trùng tên thư mục trên Drive, và thư mục có `chuong/Chuong_XXXX.txt`. |
| `model_licence_required` | Ô 1 đặt `ACCEPT_LICENCES = True` (chỉ khi đã đồng ý điều khoản giấy phép model). OmniVoice: CC-BY-NC, không dùng thương mại. |
| Chạy lại trong cùng phiên ra kết quả quá nhanh | VoiceStudio dùng lại audio đã đọc (cache). Muốn đo lại: `Runtime → Disconnect and delete runtime` rồi chạy lại từ đầu. |

## Claude tự bật giúp

Nhờ Claude: "chạy notebook Colab voicestudio_benchmark" (Chrome phải đang mở và đăng nhập tài khoản Google).
Claude làm đúng các bước BẬT ở trên qua Chrome, chờ xong, đọc báo cáo rồi làm bước TẮT.
