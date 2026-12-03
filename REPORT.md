# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (YOLO26n, pretrained COCO). Cùng một weight được dùng cho cả ba vòng train, không đổi weight giữa các vòng.
- **Số ảnh test và số box theo từng lớp**: bộ test khóa 30 ảnh, tổng 93 box — `car` 71, `truck` 14, `pedestrian` 8.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: dùng seed 42 để chọn ngẫu nhiên có tái lập, rải đều trên 7 đoạn ghi (R01, R02, R03, R07, R08, R09, R10), mỗi đoạn 2–3 ảnh, các ảnh cách nhau ít nhất 3 giây. Tôi ưu tiên các khung cảnh có cả xe và người, góc nhìn gần/xa khác nhau để vòng 0 bao phủ nhiều tình huống thay vì dồn vào một đoạn.
- **Quy ước tôi tự thêm khi gán nhãn**: không gán xe đạp, xe máy, người đang đi xe, người ngồi trong xe, người trên biển quảng cáo hay tượng; box kéo sát vật thể, bỏ vật cao dưới 16 pixel; xe buýt không thuộc ba lớp nên không gán; không vẽ box cho vật phản chiếu trong kính/gương.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.999 | 0.949 | 1.000 | 0.974 | 0.996 | 1.000 | 1.000 |
| round0 | 20 | 0.827 | 0.840 | 0.849 | 0.845 | 0.959 | 0.591 | 0.932 |
| round1 | 35 | 0.778 | 0.830 | 0.839 | 0.834 | 0.922 | 0.474 | 0.938 |
| round2 | 50 | 0.769 | 0.769 | 0.860 | 0.812 | 0.912 | 0.484 | 0.911 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | giữ 66 / chỉnh 0 / đổi lớp 0 / thêm 6 / xóa 3 | `d19_085.jpg`, `d19_119.jpg`, `d19_192.jpg`, `d19_086.jpg`: nhiều xe nhỏ hoặc bị che một phần, model phân vân giữa `car` và `truck`, một số vật thể lạ chưa có box gợi ý nên tôi phải thêm. |
| round2 | 15 / 15 | giữ 49 / chỉnh 0 / đổi lớp 0 / thêm 1 / xóa 0 | `d19_008.jpg`, `d19_061.jpg`, `d19_133.jpg`, `d19_172.jpg`: tập trung vào đoạn R01/R03/R07/R08 nơi model còn sai; đa số box gợi ý khớp, chỉ còn một vật bị bỏ sót cần thêm. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có): baseline COCO đạt mAP50 0.999 vì đã pretrained trên dữ liệu lớn, nhận diện tốt xe và người ở góc nhìn phổ biến; sau khi fine-tune, round2 đạt mAP50 0.769. Theo lớp: `car` 0.996 → 0.912, `truck` 1.000 → 0.484, `pedestrian` 1.000 → 0.911. Điểm baseline cao chưa phản ánh hiệu năng thực tế trên cảnh của mình, vì model chưa được chỉnh cho đặc điểm xe và góc nhìn trong bộ dữ liệu này.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? **Kém nhất là `truck`** (AP50 0.484, 9 box bỏ sót): xe tải ít xuất hiện trong nhãn train và đặc điểm ở góc nhìn xa rất giống xe con, nên model dễ nhầm lớp hoặc bỏ sót. `pedestrian` khá ổn định (AP50 0.911, chỉ còn 1 bỏ sót), `car` có nhiều dự đoán đúng nhưng cũng có 22 box nhận nhầm.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi):
  - *Bỏ sót*: `d19_037.jpg`, box nhãn `truck` tại (155.8, 124.9)–(405.3, 211.5). Model không phát hiện xe tải này; giả thuyết: vật ở khoảng cách xa, bị các xe khác che một phần và đặc điểm thân xe mờ ở độ phân giải 480×300.
  - *Nhận nhầm*: `d19_049.jpg`, nhãn thật là `truck` tại (151.0, 145.2)–(189.0, 181.1), model dự đoán `car` với confidence 0.89 ở gần trùng box. Đây là lỗi nhầm `truck` thành `car`, đúng với xu hướng yếu lớp xe tải ở các vòng trước.
  - *Bỏ sót người nhỏ*: `d19_266.jpg`, `pedestrian` tại (310.6, 138.0)–(323.5, 167.3); người có kích thước nhỏ nên model chưa tách được khỏi nền.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 tôi chọn rải đều trên cả 7 đoạn ghi để khảo sát tổng quát. Hai vòng active learning sau đó model tập trung chọn lại vào R01, R03, R07, R08 — đúng những đoạn còn nhiều xe tải, vật nhỏ và vật che khuất, thay vì chọn ngẫu nhiên đều như vòng 0.

## 5. Giới hạn

- Bộ test 30 ảnh lấy từ ba đoạn ghi với góc nhìn và điều kiện ánh sáng giới hạn, nên kết quả chỉ mô tả được bộ dữ liệu này, chưa tổng quát hóa cho toàn cảnh giao thông đô thị Việt Nam; mẫu test nhỏ khiến AP50 có thể dao động khi đổi bộ đo.
- Tôi dừng ở vòng 2 (50 ảnh train) theo yêu cầu của lab. Nếu có thêm hai giờ, tôi sẽ gán thêm ảnh tập trung vào lớp `truck`, cân bằng số box giữa các lớp, rà lại các preview để sửa box lỏng/nhầm lớp, và thử thêm tăng cường dữ liệu cho vật nhỏ và vật bị che.
