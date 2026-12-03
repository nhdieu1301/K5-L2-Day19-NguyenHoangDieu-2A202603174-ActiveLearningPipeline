# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (cấu hình cố định cho mọi vòng so sánh: `epochs=50`, `imgsz=640`, `batch=8`, `freeze=23`, `AdamW`, `lr0=0.001`).
- **Số ảnh test và số box theo từng lớp:** 30 ảnh cố định (chốt trước khi train với SHA-256 `a0977f8ac192324a6c8e0a504d2a40976ec1181fe15ae2c1c21a7df50a214f7a`), tổng cộng **89 box**, gồm:
  - `car`: **74** box
  - `truck`: **7** box
  - `pedestrian`: **8** box
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Dùng lệnh `tools/al.py init` để lấy ngẫu nhiên có phân tầng 20 ảnh trong `data/pool/images/` sao cho ảnh rải đều trên nhiều đoạn ghi và hai ảnh cùng đoạn ghi cách nhau ít nhất 3 giây, tránh trùng khung hình liên tiếp và giúp tập khởi tạo đa dạng tình huống giao thông. Tập vòng 0 sau gán có **38 box** (`30 car`, `6 truck`, `2 pedestrian`).
- **Quy ước tôi tự thêm khi gán nhãn:** Tuân thủ nhất quán [docs/GUIDELINE.md](docs/GUIDELINE.md) cho cả bộ test và các vòng train; không đặt thêm quy ước ngoài bảng. Với các trường hợp rơ-moóc che xe kéo (`d19_060.jpg`), xe bị che phần lớn hoặc vật xa nhỏ hơn ngưỡng 16 px, đều áp dụng đúng quy tắc bỏ qua để tránh làm nhiễu nhãn.

## 2. Kết quả từng phase

Bảng tổng hợp từ `results/summary.md` (chạy `tools/al.py summary`):

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.703 | 0.765 | 0.843 | 0.802 | 0.881 | 0.364 | 0.865 |
| round0 | 20 | 0.713 | 0.820 | 0.820 | 0.820 | 0.926 | 0.641 | 0.573 |
| round1 | 35 | 0.833 | 0.857 | 0.876 | 0.867 | 0.945 | 0.714 | 0.838 |
| round2 | 50 | 0.840 | 0.828 | 0.921 | 0.872 | 0.940 | 0.689 | 0.891 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 58 / 5 / 1 / 11 / 5 | `d19_060.jpg` (uncertainty `0.9494`): chính giữa ảnh là rơ-moóc khung lưới tối màu che khuất xe kéo (không được gán), bên trái có xe bán tải, xe con và xe tải thùng xếp chồng nhau trong vùng bóng râm nên model khó phân biệt rơ-moóc với xe và dễ lệch box. |
| round2 | 15 / 15 | 38 / 0 / 1 / 5 / 3 | `d19_012.jpg` (uncertainty `0.7234`): cảnh ngược sáng mạnh kết hợp bóng cây loang lổ trên mặt đường; bên trái có dãy xe đỗ chồng nhau dưới tán cây và ở giữa đường có nhiều xe rất xa gần ngưỡng 16 px khiến độ tin cậy dự đoán dao động quanh 0,5. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:**
  - `mAP50` tăng liên tục qua các vòng: từ `0.703` (baseline) → `0.713` (`round0`) → `0.833` (`round1`) → `0.840` (`round2`, tăng **+0.137** so với baseline).
  - `Recall` tăng từ `0.843` lên `0.921` (+0.078), `Precision` tăng từ `0.765` lên `0.828` (+0.063) và `F1` tăng từ `0.802` lên `0.872` (+0.070).
  - Theo từng lớp ở `round2` so với baseline: `car` tăng `0.881` → `0.940` (+0.059), `truck` tăng `0.364` → `0.689` (+0.325), `pedestrian` tăng `0.865` → `0.891` (+0.026).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất so với baseline:** `truck` (+0.325, từ `0.364` lên `0.689`). Lý do là định nghĩa `truck` trong bộ dữ liệu (xe tải, đầu kéo, van giao hàng thân kín, bán tải lắp thùng chuyên dụng) khác với phân bố COCO gốc (nơi baseline dễ nhầm xe tải/van/pickup với `car` hoặc `bus`); sau khi fine-tune theo đúng guideline, model học rõ ranh giới này hơn.
  - **Kém nhất ở vòng cuối:** vẫn là `truck` (`AP50 = 0.689`, `Precision = 0.625`, `Recall = 0.714`) do số mẫu train còn ít (tổng cộng chỉ có `15` box `truck` trên 50 ảnh train: `6 + 5 + 4`), hình dáng đa dạng và dễ nhầm sang `car` khi bị che khuất một phần.
  - **Biến động đáng chú ý ở `pedestrian`:** giảm mạnh ở `round0` (`0.865` → `0.573`) vì 20 ảnh vòng 0 chỉ có đúng **2 box `pedestrian`** (quá ít để fine-tune lại đầu phát hiện). Khi active learning bổ sung thêm mẫu ở `round1` (+2 box) và đặc biệt `round2` (+6 box), AP50 `pedestrian` phục hồi lên `0.838` rồi vượt baseline đạt `0.891`.
- **Lỗi theo ID ảnh (model `round2`, xem trong `results/round2/test_predictions.csv` và `preview.jpg`):**
  - **Ví dụ bỏ sót (FN):** `d19_042.jpg` — model bỏ sót 1 `pedestrian` đứng sát biển STOP dưới tán cây tối bên phải và 1 `truck` trắng ở xa ngay khúc cua. *Giả thuyết:* người đi bộ nằm trong vùng bóng râm rất tối, độ tương phản với nền cây thấp; còn xe tải ở xa có kích thước nhỏ, bị cụm xe và thân cây che một phần.
  - **Ví dụ nhận nhầm (FP):** `d19_168.jpg` — model dự đoán 1 box `car` với độ tin cậy `0.83` tại vị trí thực tế là `truck` (xe đầu kéo tối màu ở làn ngược chiều, đồng thời gây ra 1 FN `truck`). Ngoài ra ở `d19_272.jpg` có 4 FP `car` quanh dãy xe đỗ chồng nhau và xe RV/bán tải thùng cao. *Giả thuyết:* ở `d19_168.jpg`, chiếc SUV trắng chạy ngay phía trước đã che mất phần thân/thùng của xe đầu kéo khiến model chỉ thấy phần đầu tối màu và nhầm sang `car` (lớp chiếm áp đảo trong tập train với 132/157 box).
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - 20 ảnh chọn ở vòng 0 có mật độ vật thể thấp hơn (38 box, trung bình `1.9` box/ảnh) và nhiều khung hình thoáng. Ngược lại, 15 ảnh model chọn ở `round1` có tới **75 box** (trung bình `5.0` box/ảnh) và `round2` có **44 box** (trung bình `2.9` box/ảnh), tập trung vào các cảnh đông xe, ngược sáng, bóng râm, vật thể chồng lấn hoặc chứa lớp thiểu số (`round2` chọn được 6 box `pedestrian`, gấp 3 lần vòng 0).
  - Độ bất định cực đại giảm từ `0.9494` (`round1`) xuống `0.7234` (`round2`), đồng thời số thao tác phải sửa trên pre-label giảm rõ rệt (từ `5 chỉnh, 11 thêm, 5 xóa` ở `round1` xuống còn `0 chỉnh, 5 thêm, 3 xóa` ở `round2`), cho thấy model tự tin và khớp guideline hơn sau mỗi vòng.

## 5. Giới hạn

- **Giới hạn của bộ test 30 ảnh từ ba đoạn ghi:**
  - Cỡ mẫu nhỏ và lệch lớp: `truck` chỉ có **7 box** và `pedestrian` chỉ có **8 box** trong toàn bộ tập test, nên chỉ cần thay đổi đúng/sai **1–2 box** là AP50 của hai lớp này đã dao động trên 10 điểm phần trăm (ví dụ AP50 `truck` giảm nhẹ từ `0.714` ở `round1` xuống `0.689` ở `round2` dù tổng mAP50 vẫn tăng).
  - 30 ảnh chỉ đến từ 3 đoạn ghi trong điều kiện ánh sáng ban ngày tương đối tương đồng, nên điểm mAP50 cao chưa chứng minh khả năng tổng quát sang điều kiện ban đêm, trời mưa, góc camera khác hoặc khu vực đô thị đông người đi bộ.
- **Dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Tôi dừng ở **`round2`** (tổng 50 ảnh train) vì đã hoàn thành đủ quy trình 2 vòng active learning theo yêu cầu, đồng thời mức tăng `mAP50` bắt đầu chậm lại (`+0.120` ở `round1` so với `+0.007` ở `round2`, từ `0.833` lên `0.840`).
  - Nếu có thêm hai giờ, tôi sẽ: (1) gán và train thêm `round3` từ `selections/round3.txt` để kiểm chứng xem AP50 `truck` có tiếp tục cải thiện không; (2) chủ động lọc thêm các khung hình chứa `truck` và `pedestrian` trong vùng bóng râm/bị che khuất để giảm mất cân bằng lớp; và (3) mở rộng bộ test thêm nhiều đoạn ghi ở bối cảnh ánh sáng khác nhau để đo độ tổng quát đáng tin cậy hơn.
