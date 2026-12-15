# Voice IoT Edge (`voice-iot-edge`)

Mã nguồn Edge IoT Gateway trên **Raspberry Pi 4B** cho đồ án NT532: đọc cảm biến (`DHT22`/`BME280`, `BH1750`), điều khiển thiết bị qua `GPIO` (`MOSFET`/`relay`), chạy luật tự động hóa theo ngưỡng, truyền `MQTT`, và xử lý giọng nói đa ngôn ngữ (**Edge vs. Server inference**).

## Tính năng chính

- **2 chế độ phần cứng (`HARDWARE_MODE`)**:
  - `mock`: chạy giả lập hoàn toàn trên Windows/Laptop để phát triển và kiểm thử tự động.
  - `real`: đọc `DHT22` / `BME280` + `BH1750` và xuất tín hiệu `GPIO` (`gpiozero`) điều khiển `quạt DC 5V` & `LED`.
- **Automation Engine**: tự động bật/tắt quạt theo nhiệt độ và đèn theo ánh sáng với vùng trễ **hysteresis** (chống đóng/cắt liên tục), hỗ trợ bật/tắt `auto_mode`.
- **Voice AI Router (`INFERENCE_MODE=edge | server`)**:
  - `edge`: chạy `1D CNN` (tùy chọn) + `Faster-Whisper` (`tiny`/`int8`) + `Intent Parser` (`vi`, `en`, `ja`) ngay trên Raspberry Pi.
  - `server`: gửi file `.wav` qua HTTP lên `voice-iot-backend` (`/api/voice/command`) rồi thực thi lệnh trả về.
- `edge`: xử lý trên Pi rồi gửi kết quả đã xử lý tới `/api/voice/results`; backend lưu và phát realtime cho mobile, không thực hiện lại lệnh. Nếu backend không truy cập được, kết quả vẫn trả về trên Pi nhưng không tự gửi lại sau đó.
  - Tự động đo `inference_latency_ms`, `e2e_latency_ms`, `cpu_percent`, `memory_mb`, `network_bytes`.
- **Local Pi Control Web UI** (`http://<pi-ip>:5000`): giao diện gọn nhẹ để test thu âm mic, gửi file `.wav`, bật/tắt quạt/đèn và chuyển đổi nhanh giữa `edge` / `server`.

## Cài đặt & Chạy thử trên PC (Mock Mode)

```powershell
Copy-Item .env.example .env
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest
python main.py
```

Mở `http://localhost:5000` để xem giao diện điều khiển cục bộ.

## Triển khai trên Raspberry Pi 4B

Nếu Pi không có microphone và chỉ demo Voice, xem [DEMO-VOICE-PI.md](DEMO-VOICE-PI.md) để cài runtime gọn và gửi file WAV từ laptop.

```bash
cp .env.example .env
# Chỉnh HARDWARE_MODE=real, MQTT_BROKER_HOST=<IP_SERVER>, BACKEND_URL=http://<IP_SERVER>:8000
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-pi.txt
python scripts/test_hardware.py
python main.py
```

## Huấn luyện 1D CNN & Đo so sánh Edge vs. Server

Đo tải HTTP đồng thời bằng k6 đối với Pi hoặc backend/ALB: xem [benchmarks/k6/README.md](benchmarks/k6/README.md). API upload Edge hỗ trợ `execute=false` để nhận dạng mà không điều khiển thiết bị; các bản Edge cũ phải được cập nhật trước khi chạy test.

1. Chuẩn bị thư mục dataset 16kHz mono `.wav` gồm `en/`, `ja/`, `vi/` (từ Common Voice):
   ```bash
   python scripts/train_cnn_lang_id.py --data-dir ./dataset_wav --out ./models/language_cnn_model.pt
   ```
2. Chạy benchmark so sánh **Edge vs. Server** trên cùng tập file `.wav`:
   ```bash
   python scripts/benchmark_compare.py --audio-dir ./test_audio --out-csv ./benchmarks/edge_vs_server.csv
   ```

**LỊCH TRỰC TUẦN 15 (từ 14/12 - 19/12)**

| Nhiệm vụ | 2 | 3 | 4 | 5 | 6 | 7 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Quét lớp** | <span style="color:#1E88E5"><b>Tuấn</b></span><br><span style="color:#43A047"><b>Khang</b></span> | <span style="color:#43A047"><b>Khang</b></span><br><span style="color:#FB8C00"><b>Vinh</b></span> | <span style="color:#FB8C00"><b>Vinh</b></span><br><span style="color:#1E88E5"><b>Tuấn</b></span> | <span style="color:#1E88E5"><b>Tuấn</b></span><br><span style="color:#43A047"><b>Khang</b></span> | <span style="color:#43A047"><b>Khang</b></span><br><span style="color:#FB8C00"><b>Vinh</b></span> | <span style="color:#FB8C00"><b>Vinh</b></span><br><span style="color:#1E88E5"><b>Tuấn</b></span> |
| **Lau bảng** | <span style="color:#E53935"><b>Ngân</b></span> | <span style="color:#E53935"><b>Ngân</b></span> | <span style="color:#E53935"><b>Ngân</b></span> | <span style="color:#E53935"><b>Ngân</b></span> | <span style="color:#E53935"><b>Ngân</b></span> | <span style="color:#E53935"><b>Ngân</b></span> |
| **Hành lang & đổ rác** | <span style="color:#FB8C00"><b>Vinh</b></span> | <span style="color:#1E88E5"><b>Tuấn</b></span> | <span style="color:#43A047"><b>Khang</b></span> | <span style="color:#FB8C00"><b>Vinh</b></span> | <span style="color:#1E88E5"><b>Tuấn</b></span> | <span style="color:#43A047"><b>Khang</b></span> |