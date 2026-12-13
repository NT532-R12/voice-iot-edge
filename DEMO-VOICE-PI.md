# Chuẩn bị demo Voice trên Pi không có microphone

Luồng demo: laptop gửi WAV → API Edge trên Pi → CNN + Faster-Whisper trên Pi → kết quả đồng bộ về backend → app nhận WebSocket. Pi cần kết nối mạng đến backend; không cần microphone. Đây là hướng dẫn chuẩn bị, chưa chứng minh Pi hoặc cluster của bạn đã được cấu hình.

## 1. Đưa mã và model lên Pi

Trên Pi dùng Raspberry Pi OS 64-bit, có Python, `venv`, đủ dung lượng và truy cập mạng. Chuyển `edge/`, `main.py`, `requirements-voice.txt`, `.env.example` và `models/language_cnn_model.pt` lên cùng thư mục `~/voice-iot-edge`. Model nằm trong thư mục bị Git bỏ qua: kiểm tra file thực sự có trên Pi. Chuyển file bằng SCP hoặc phương thức bạn đang dùng; không chép toàn bộ dataset huấn luyện nếu chỉ demo.

Trên Pi:

```bash
cd ~/voice-iot-edge
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-voice.txt
test -f .env || cp .env.example .env
test -f models/language_cnn_model.pt && echo 'CNN checkpoint found'
```

Nếu pip không tìm được wheel tương thích cho Torch/Faster-Whisper, kiểm tra kiến trúc (`uname -m`), phiên bản Python và bộ nhớ/dung lượng Pi; không tự giả định môi trường ARM đã được kiểm chứng. `requirements-voice.txt` dùng cho Voice với phần cứng mock; không cài driver GPIO/cảm biến và không cần thư viện huấn luyện. Pi vẫn chạy AI thật khi `HARDWARE_MODE=mock`; chỉ phần cảm biến/chấp hành là giả lập.

## 2. Cấu hình và chạy

Mở `.env` và sửa các giá trị sau theo hệ thống thực tế:

```dotenv
DEVICE_ID=room-01
HARDWARE_MODE=mock
AUTO_MODE_DEFAULT=false
INFERENCE_MODE=edge
STT_BACKEND=faster_whisper
WHISPER_MODEL_SIZE=tiny
WHISPER_COMPUTE_TYPE=int8
CNN_MODEL_PATH=./models/language_cnn_model.pt
BACKEND_URL=http://<IP_HOAC_DNS_BACKEND>:30090
MQTT_ENABLED=true
MQTT_BROKER_HOST=<IP_NODE_K0S>
MQTT_BROKER_PORT=31883
WEB_UI_HOST=0.0.0.0
WEB_UI_PORT=5000
```

Nếu backend qua HTTPS ALB, đặt `BACKEND_URL=https://<ALB_DNS>` và bỏ `:30090`; MQTT cần địa chỉ/cổng TCP broker riêng, không dùng HTTP ALB như broker MQTT. Nếu chưa có broker, có thể đặt `MQTT_ENABLED=false` để thử Voice qua HTTP; các chức năng MQTT không hoạt động trong trường hợp đó. Chỉ bật `HARDWARE_MODE=real` sau khi đấu dây, cài driver và kiểm thử riêng.

```bash
python main.py
```

Xem log xác nhận đã tải CNN. Whisper `tiny` được nạp lười khi nhận audio đầu tiên, có thể cần tải từ Internet nếu Pi chưa có cache. Chạy warm-up và chuẩn bị model trước khi tới nơi demo. Khi backend không truy cập được, Pi vẫn có thể trả kết quả Edge cục bộ nhưng đồng bộ kết quả lên backend sẽ thất bại, không tự gửi lại.

## 3. Gửi WAV từ laptop

Đảm bảo laptop và Pi thông mạng. Từ thư mục `project` trên Windows PowerShell:

```powershell
curl.exe http://<IP_PI>:5000/api/edge/voice/capabilities
curl.exe -X POST http://<IP_PI>:5000/api/edge/voice/upload -F "file=@voice-iot-edge/test_audio/en_05_query_temp.wav" -F "mode=edge" -F "execute=false"
```

Đầu ra cần có `executed: false`, `transcript` và thời gian suy luận. WAV Edge cần PCM 16-bit, mono, 16 kHz. Mở app ở `room-01`; nếu backend và WebSocket kết nối, kết quả mới xuất hiện trên app. Kiểm tra `GET /api/voice/logs?device_id=room-01` trên backend để xác minh lưu trữ. `execute=false` chỉ chặn thực thi intent từ request đó; automation/MQTT độc lập không bị vô hiệu nếu bạn bật chúng.

Tiếp theo làm theo [hướng dẫn k6](benchmarks/k6/README.md), bắt đầu một VU. Đo CPU/RAM và nhiệt độ trên Pi trong khi chạy; không dùng số liệu mock trên laptop làm số đo Raspberry Pi. Kết quả thử sẽ được lưu trên backend.
