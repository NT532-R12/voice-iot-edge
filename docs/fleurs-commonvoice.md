# FLEURS train/dev/test và Common Voice test ngoài

Pipeline này huấn luyện STT ký tự Anh–Việt, không phải mô hình nhận diện ý định. FLEURS có transcript tổng quát, không đảm bảo bao phủ lệnh IoT. Không có checkpoint được huấn luyện đầy đủ hoặc kết quả đánh giá người thật sẵn trong repo. Giữ Faster-Whisper làm baseline.

## Dữ liệu và chống rò rỉ

- Tải giới hạn FLEURS en_us và vi_vn với metadata chính thức, giữ split gốc train/dev/test và loại câu trùng giữa split sau chuẩn hóa. WAV được chuyển 16 kHz mono PCM16; file dài hơn giới hạn và transcript có số được lọc. Không dùng các WAV cũ đặt tên `en_00000.wav` vì chưa chứng minh được transcript tương ứng.
- Chỉ số lượng mẫu được giới hạn; file tar.gz phải stream tuần tự và có thể tải gần như toàn bộ archive nếu nhiều mẫu bị lọc. Theo thư mục nguồn, en_us khoảng 1,84 GB, vi_vn khoảng 2,37 GB; cần thêm dung lượng cho file WAV đã chuyển. Chỉ chạy khi có Internet và đủ dung lượng.
- Common Voice được cung cấp thủ công theo từng locale, dùng `test.tsv` làm bộ đánh giá ngoài, không đưa vào train. Converter loại câu trùng với FLEURS và lưu speaker ID nếu có. Điều đó không chứng minh người nói độc lập giữa các nguồn. Common Voice scripted là câu đọc, không đại diện mọi tình huống thực tế.
- Tài liệu nguồn: https://huggingface.co/datasets/google/fleurs và https://commonvoice.mozilla.org/vi/datasets . Tuân thủ giấy phép và điều kiện phiên bản tải về.
- Chuẩn hóa NFC, lowercase, bỏ ký tự ngoài tiếng Anh/Việt và dấu câu; không giữ dấu câu hay số. WER/CER phải công bố quy tắc chuẩn hóa này.

## PowerShell Windows

```powershell
conda activate nt532-project
cd C:\Users\phat4\workspaces\NT532\project\voice-iot-edge
python -m pip install -r requirements-stt-train.txt
ffmpeg -version
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

python scripts/prepare_fleurs_stt.py --train-per-lang 1500 --val-per-lang 100 --test-per-lang 100 --max-seconds 12 --output data/stt-fleurs
```

Kiểm tra số mẫu thực tế trong output; bộ lọc có thể làm số lượng nhỏ hơn giới hạn. Sau khi có manifests:

```powershell
python scripts/train_custom_stt.py --smoke-overfit --disable-cudnn --vocab en_vi --manifests data/stt-fleurs/manifests --output artifacts/stt-envi-smoke
```

Chỉ tiếp tục khi smoke khớp các câu và tiến trình thoát với mã 0. Smoke dùng tối đa 16 câu mỗi ngôn ngữ, có thể mất nhiều phút hoặc không hội tụ. Không dùng checkpoint smoke cho demo. CUDA vẫn được sử dụng khi `--disable-cudnn` bật; tùy máy điều này có thể chậm. Cài đặt đã quan sát thấy lỗi thoát Windows khi dùng cuDNN, nên cần flag này trên workstation hiện tại.

```powershell
python scripts/train_custom_stt.py --disable-cudnn --vocab en_vi --manifests data/stt-fleurs/manifests --output artifacts/stt-envi
python scripts/export_custom_stt.py --checkpoint artifacts/stt-envi/best_model.pt --output artifacts/stt-envi

# FLEURS test nội bộ; chạy từng model riêng để RSS không cộng dồn
python scripts/benchmark_stt_models.py --models onnx-fp32 --skip-regression --manifest data/stt-fleurs/manifests/test.jsonl --artifacts artifacts/stt-envi --output reports/stt-envi/fleurs-fp32
python scripts/benchmark_stt_models.py --models onnx-int8 --skip-regression --manifest data/stt-fleurs/manifests/test.jsonl --artifacts artifacts/stt-envi --output reports/stt-envi/fleurs-int8
python scripts/benchmark_stt_models.py --models whisper --skip-regression --manifest data/stt-fleurs/manifests/test.jsonl --artifacts artifacts/stt-envi --output reports/stt-envi/fleurs-whisper
```

Whisper baseline mặc định là tiny int8; nếu chưa cache, Faster-Whisper có thể tải model lần đầu. Mỗi báo cáo tách `heldout_en`, `heldout_vi`, kèm n, WER/CER. Không so sánh độ trễ Windows với Pi như thể cùng phần cứng. `intent_accuracy` là unknown nếu manifest không có nhãn intent; FLEURS không được tự gán nhãn IoT.

## Common Voice — test ngoài

Tải thủ công Common Voice scripted `en` và `vi` từ nguồn Mozilla chính thức sau khi xem giấy phép/điều kiện truy cập và dung lượng phiên bản. Có thể cần đăng nhập hoặc chấp nhận điều khoản. Giải nén thành hai thư mục riêng, mỗi thư mục có `test.tsv` và `clips/`. Ví dụ:

```text
C:\datasets\common-voice\en\test.tsv
C:\datasets\common-voice\en\clips\...
C:\datasets\common-voice\vi\test.tsv
C:\datasets\common-voice\vi\clips\...
```

Không dùng tập này để chọn checkpoint hoặc điều chỉnh tham số nếu định xem nó là đánh giá ngoài cuối cùng. Sau khi có file:

```powershell
python scripts/prepare_common_voice_eval.py --en C:/datasets/common-voice/en --vi C:/datasets/common-voice/vi --fleurs-manifests data/stt-fleurs/manifests --output data/stt-common-voice --per-language 200
python scripts/benchmark_stt_models.py --models onnx-fp32 --skip-regression --manifest data/stt-common-voice/test.jsonl --artifacts artifacts/stt-envi --output reports/stt-envi/commonvoice-fp32
python scripts/benchmark_stt_models.py --models whisper --skip-regression --manifest data/stt-common-voice/test.jsonl --artifacts artifacts/stt-envi --output reports/stt-envi/commonvoice-whisper
```

Đổi đường dẫn `--en` / `--vi` theo nơi giải nén. Converter dùng FFmpeg để chuyển MP3, giữ tối đa 200 mẫu mỗi ngôn ngữ mặc định và có thể trả ít hơn sau lọc.

## Đưa lên Pi

Xem `docs/custom-stt.md` để tạo container thử nghiệm riêng trên cổng 5001 và truyền artifact. Với checkpoint song ngữ, đổi các đường dẫn artifact từ `artifacts/stt` sang `artifacts/stt-envi`, đặt `CUSTOM_STT_LANGUAGES=en,vi` khi chạy container, và giữ `STT_BACKEND=hybrid_onnx`. Chỉ bật tiếng Việt sau khi đã kiểm tra checkpoint/vocab, kết quả FLEURS, test ngoài và fallback trên Pi. Ngôn ngữ được chọn bởi hint hoặc CNN; CTC không tự chứng minh ngôn ngữ của transcript. Tiếng Nhật và các trường hợp không chắc chắn vẫn dùng Whisper. Runtime chưa được benchmark trên Pi với model Anh–Việt.
