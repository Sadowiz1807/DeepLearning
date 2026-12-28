# LAB 2 — PRE-TRAINED NEURAL NETWORK ARCHITECTURES

## 1. Mục tiêu

Thực hành sử dụng các kiến trúc mạng nơ-ron đã được huấn luyện trước (pre-trained model) trong PyTorch, điều chỉnh mô hình cho bài toán phân loại ảnh và theo dõi quá trình huấn luyện.

- Hiểu cấu trúc và các lớp của mô hình pre-trained.
- Thực hiện transfer learning hoặc fine-tuning cho một tập dữ liệu mới.
- Thử nghiệm nhiều kiến trúc và thay đổi hyperparameter.
- Sử dụng TensorBoard để theo dõi quá trình training.
- Đánh giá mô hình trên tập test.

## 2. Yêu cầu bài lab (theo slide)

### 2.1. Chuẩn bị môi trường

- Sử dụng Python, PyTorch và torchvision.
- Cài đặt TensorBoard để ghi và trực quan hóa quá trình huấn luyện.
- Sử dụng GPU nếu có; hỗ trợ CPU khi không có GPU.

### 2.2. Load và khảo sát pre-trained model

- Sử dụng các kiến trúc từ `torchvision.models`, chẳng hạn ResNet, VGG hoặc DenseNet.
- Load trọng số đã được huấn luyện trước trên ImageNet.
- In cấu trúc mô hình và xác định các layer, tham số và classification layer.
- Thử nghiệm các kiến trúc pre-trained khác nhau.

### 2.3. Điều chỉnh mô hình cho bài toán mới

- Thay thế classification layer để số đầu ra phù hợp số lớp của dataset.
- Có thể freeze các layer trước classification layer để thực hiện transfer learning.
- Hoặc unfreeze một phần các layer cuối để fine-tune mô hình.
- Xác định rõ những tham số được phép cập nhật khi training.

### 2.4. Chuẩn bị dữ liệu

- Load dataset dành cho bài toán phân loại ảnh.
- Tiền xử lý dữ liệu bằng `torchvision.transforms`.
- Tạo các batch bằng `torch.utils.data.DataLoader`.
- Sử dụng dữ liệu training để huấn luyện và dữ liệu test để đánh giá.

### 2.5. Huấn luyện và thử nghiệm

- Khai báo loss function và optimizer.
- Xây dựng training loop: forward, tính loss, backward và cập nhật tham số.
- Thay đổi hyperparameter, ví dụ learning rate và batch size.
- Dùng TensorBoard để ghi nhận và theo dõi quá trình training.

### 2.6. Đánh giá

- Đánh giá hiệu suất của mô hình trên tập test.
- So sánh kết quả giữa các kiến trúc và cấu hình hyperparameter đã thử nghiệm.

## 3. Ví dụ trong tài liệu: CIFAR-10

Slide sử dụng ResNet-18 pre-trained và CIFAR-10 làm ví dụ minh họa.

| Thành phần | Cấu hình ví dụ trong slide |
|---|---|
| Dataset | CIFAR-10 |
| Model | ResNet-18, pre-trained ImageNet |
| Classification layer | Linear layer với 10 đầu ra |
| Preprocessing | ToTensor và Normalize(mean=0.5, std=0.5 cho mỗi kênh RGB) |
| Loss | CrossEntropyLoss |
| Optimizer | SGD, cập nhật tham số của lớp fc |
| Learning rate | 0.001 |
| Momentum | 0.9 |
| Batch size | 4 |
| Epochs | 2 |
| Training DataLoader | shuffle=True, num_workers=2 |

Đây là cấu hình minh họa, không phải giới hạn bắt buộc. Ví dụ chỉ đưa tham số lớp fc vào optimizer; khi thực hiện feature extraction nên freeze rõ ràng backbone để tránh tính gradient không cần thiết.

## 4. Hướng triển khai đề xuất

### 4.1. Dataset và mô hình

- Sử dụng CIFAR-10 như ví dụ của giảng viên (10 lớp).
- Dùng ResNet-18 làm baseline; thử thêm VGG hoặc DenseNet. Nếu tài nguyên cho phép, thử cả hai kiến trúc.
- Ưu tiên sử dụng API `weights` hiện hành của torchvision khi load pre-trained weights.
- Kiểm tra input size, số kênh và normalization tương thích với từng bộ trọng số pre-trained.

### 4.2. Pipeline

1. Cấu hình seed, device và hyperparameter.
2. Load CIFAR-10; chia một phần train làm validation, giữ nguyên test để đánh giá cuối cùng.
3. Xây dựng preprocessing và DataLoader.
4. Load, khảo sát và thay classification layer cho từng model.
5. Freeze backbone và huấn luyện classification head; nếu thực hiện fine-tuning, unfreeze một số layer cuối và dùng learning rate phù hợp.
6. Log train loss, validation loss, accuracy và learning rate bằng TensorBoard.
7. Thử nghiệm các learning rate, batch size khác nhau trên cùng split dữ liệu.
8. Chọn cấu hình dựa trên validation; đánh giá và so sánh kết quả trên test.

### 4.3. Tiêu chí so sánh đề xuất

- Train/validation loss và accuracy theo epoch.
- Test accuracy; có thể bổ sung macro-F1.
- Thời gian huấn luyện và số tham số trainable (nếu cần).
- Nhận xét về ảnh hưởng của kiến trúc và hyperparameter. Giữ cố định các yếu tố còn lại khi muốn xác định ảnh hưởng của một hyperparameter.

## 5. Kết quả cần thể hiện (đề xuất)

- Notebook hoặc source code có thể chạy lại: load model, chuẩn bị dữ liệu, train và evaluate.
- Cấu hình và mô tả từng lần thử nghiệm.
- Log TensorBoard và biểu đồ quá trình huấn luyện.
- Bảng kết quả đánh giá thực tế của các model/cấu hình.
- Nhận xét và kết luận dựa trên kết quả đã chạy.

Slide không quy định cụ thể số model tối thiểu, ngưỡng accuracy, cấu hình cuối cùng hoặc định dạng file nộp. Các mục ở phần 4–5 là hướng triển khai đề xuất, có thể điều chỉnh theo yêu cầu của giảng viên và tài nguyên tính toán.

## 6. Nguồn

- Chapter 3 — Training Deep Neural Networks, slide 23: Practice 2 — Hands-on practice with pre-trained neural network architectures.
- Slide 24: Example (using the CIFAR-10 dataset).
