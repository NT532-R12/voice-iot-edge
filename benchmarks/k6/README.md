# Đo tải Voice Edge và Server bằng k6

Bộ test gửi 18 file WAV trong `test_audio/` từ laptop đến Pi hoặc backend/ALB. Hai chế độ dùng cùng dữ liệu và không gửi ngôn ngữ gợi ý, để kiểm tra cả nhận diện ngôn ngữ. Endpoint Edge cần được cập nhật và khởi động lại với API `GET /api/edge/voice/capabilities` phiên bản 1; script kiểm tra endpoint này trước khi gửi WAV và dừng nếu chưa hỗ trợ `execute=false`. Server luôn nhận `execute=false`. Không hướng script tới hệ thống không thuộc phạm vi được phép kiểm thử.

**Lưu ý:** Mỗi request vẫn có thể ghi lịch sử/benchmark và phát WebSocket/Firebase. Server dùng `DEVICE_ID=k6-benchmark` mặc định; Edge dùng `device_id` cấu hình trên Pi. Các record thử nghiệm sẽ được lưu, không tự xóa. Không chạy benchmark khi dữ liệu thật cần được giữ tách biệt; nên chạy môi trường demo hoặc sao lưu dữ liệu trước. API và cờ an toàn không phải là xác thực; chỉ chạy trên hệ thống và mạng tin cậy.

## Chuẩn bị

1. Cài k6 trên máy phát tải, hoặc dùng image `grafana/k6` như ví dụ Docker dưới đây. Máy này phải có thể truy cập IP Pi hoặc DNS ALB.
2. Trên Pi cập nhật source Edge, cài phụ thuộc/model và khởi động lại gateway. Kiểm tra `http://<IP_PI>:5000/api/edge/voice/capabilities` trả `recognition_only: true`, `execute_field: "execute"` và `api_version: 1`. Cờ này chỉ ngăn request Voice thực thi lệnh; tự động hóa hoặc lệnh MQTT độc lập vẫn có thể điều khiển thiết bị.
3. Khởi động lại backend để dùng mã mới; nếu backend chạy container, build lại image và triển khai image mới trước khi đo. Với ALB, bảo đảm listener/routing chuyển `/api/voice/command` tới backend và HTTPS/chứng chỉ hoạt động. Nếu đo Edge qua ALB, cả `/api/edge/voice/capabilities` lẫn `/api/edge/voice/upload` phải định tuyến tới Edge đã cập nhật.
4. Cho model tải xong và chạy warm-up trước khi so sánh; `WARMUP=1` gửi một request trước giai đoạn chính. Kết quả warm-up vẫn ghi lịch sử. Lần tải model đầu có thể cần mạng; chuẩn bị cache trước buổi demo.

## Chạy trên Windows PowerShell

Từ thư mục `voice-iot-edge`:

Trên máy phát triển hiện tại đã tải k6 vào `benchmarks/k6/.tooling/` để kiểm thử, không thêm vào PATH. Nếu dùng bản đó, thay `k6` trong lệnh bằng `& .\benchmarks\k6\.tooling\k6-v2.4.0-windows-amd64\k6.exe`; thư mục `.tooling` không được đưa vào Git.

```powershell
New-Item -ItemType Directory -Force benchmarks/k6/results | Out-Null
$env:MODE = 'edge'
$env:TARGET_URL = 'http://192.168.1.20:5000' # đổi thành IP Pi
$env:VUS = '1'
$env:DURATION = '2m'
$env:WARMUP = '1'
k6 run --summary-export benchmarks/k6/results/edge-1vu.json benchmarks/k6/voice_load_test.js
```

Sau đó đo server với cùng tham số và dữ liệu:

```powershell
$env:MODE = 'server'
$env:TARGET_URL = 'https://your-alb-dns.example.com' # hoặc http://IP-server:8000
k6 run --summary-export benchmarks/k6/results/server-1vu.json benchmarks/k6/voice_load_test.js
```

`TARGET_URL` chấp nhận URL HTTP/HTTPS hoặc hostname/IP kèm cổng; hostname trần mặc định là HTTP. Có thể thêm tiền tố đường dẫn nếu reverse proxy yêu cầu. Không nhập query, fragment hay khóa API trong URL. `MODE` và `TARGET_URL` là bắt buộc. Các giá trị có thể đặt thêm: `SLEEP_SECONDS` (mặc định 1), `TIMEOUT` (mặc định `180s`), `GRACEFUL_STOP` (mặc định `210s`), `SETUP_TIMEOUT` (mặc định `240s`), `DEVICE_ID` cho server. ALB hoặc proxy có thể timeout trước k6, nên kiểm tra timeout chuỗi kết nối. Khi đo qua HTTPS hãy dùng chứng chỉ hợp lệ.

Ví dụ dùng Docker thay cho k6 cài local (từ `voice-iot-edge`, sau khi tạo thư mục results):

```powershell
docker run --rm -v "${PWD}:/work" -w /work -e MODE=edge -e TARGET_URL=http://192.168.1.20:5000 -e VUS=1 -e DURATION=2m -e WARMUP=1 grafana/k6 run --summary-export benchmarks/k6/results/edge-1vu.json benchmarks/k6/voice_load_test.js
```

Khi chạy k6 trong Docker Desktop, `localhost` là container k6; backend chạy trên máy host thường cần `http://host.docker.internal:8000`, và host phải cho phép kết nối từ container. IP Pi hoặc DNS ALB phải truy cập được từ container. Kết quả JSON nằm trong `benchmarks/k6/results/`, thư mục này được Git bỏ qua.

## Kịch bản và cách đọc

- Đo lần lượt `1`, `2`, `4` VU, chẳng hạn mỗi mức 2 phút, rồi dừng nếu Pi quá tải. `VUS` là số vòng lặp đồng thời (closed-loop), không đảm bảo số request/giây cố định; thời gian xử lý dài làm tốc độ gửi giảm. Mỗi VU xoay vòng danh sách file theo thứ tự; thời lượng ngắn hoặc các VU chạy không đều có thể dẫn tới phân bố mẫu không cân bằng.
- `http_req_duration`: thời gian HTTP do k6 quan sát, bao gồm gửi/đợi/nhận nhưng không phải tổng thời gian từ lúc ghi âm hay hiển thị trên app. Chỉ số có tag `mode=edge/server` dành cho upload; request kiểm tra capabilities cũng xuất hiện trong HTTP metrics tổng, còn warm-up nếu bật cũng là một request upload.
- `voice_request_elapsed_ms`: thời gian quanh lời gọi HTTP cho các request trong giai đoạn đo, bao gồm thời gian thiết lập kết nối và chờ phía client khi có; không bao gồm tạo multipart trước lời gọi, thời gian ghi âm, hay cập nhật app. Các request thất bại cũng được tính.
- `voice_inference_ms`: trường `inference_latency_ms` được endpoint trả về; `voice_request_failed`: HTTP lỗi, sai cấu trúc, transcript rỗng hoặc `executed` không phải false. `voice_language_correct` và `voice_intent_correct` chỉ tính response hợp lệ, so với nhãn 18 file trong script; chúng không phải WER/CER hay độ chính xác trên dân số thực.
- Dùng thêm `--out json=benchmarks/k6/results/edge-raw.json` nếu cần từng mẫu đo. Thu CPU, RSS và nhiệt độ SoC **trên từng máy** bằng công cụ riêng; k6 không đo trực tiếp các số này. Ghi cấu hình phần cứng, phiên bản/model, mạng, số mẫu, VU, thời điểm và warm/cold start.
- Edge và server đang dùng các model/kích thước và chuỗi xử lý khác nhau; kết quả là so sánh hai cấu hình, không chứng minh thuần túy chênh lệch phần cứng. Upload tới Pi có thêm việc công bố kết quả/benchmark; đo server qua ALB cũng có thêm proxy/mạng. Không gọi giá trị Edge `network_bytes=0` là toàn bộ lưu lượng mạng.

Không có k6 thử tải thực trên Pi/ALB trong bước chuẩn bị script này; cần chạy và lưu kết quả từ thiết bị thật để báo cáo.
