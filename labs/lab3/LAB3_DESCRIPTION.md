# LAB 3 — GET STARTED WITH HUGGING FACE

## 1. Mục tiêu

Làm quen với hệ sinh thái Hugging Face và cách sử dụng mô hình ngôn ngữ pre-trained cho bài toán phân loại văn bản.

Lab gồm hai bài thực hành độc lập:

- Exercise 1: Sentiment Analysis with Hugging Face — sử dụng mô hình đã huấn luyện để phân tích cảm xúc.
- Exercise 2: Fine-tuning a Pretrained Model for Binary Text Classification — huấn luyện tinh chỉnh mô hình cho bài toán phân loại văn bản nhị phân.

## 2. Exercise 1 — Sentiment Analysis with Hugging Face

### 2.1. Yêu cầu bài lab (theo slide)

1. Cài đặt thư viện Hugging Face Transformers.
2. Sử dụng một pre-trained sentiment analysis model từ Hugging Face Hub.
3. Tokenize một câu văn bản mẫu.
4. Thực hiện phân tích cảm xúc trên câu văn bản đó.

### 2.2. Hướng triển khai đề xuất

- Chọn mô hình sentiment analysis đã fine-tune, ví dụ `distilbert/distilbert-base-uncased-finetuned-sst-2-english` (dùng cho văn bản tiếng Anh).
- Load tokenizer và model bằng `AutoTokenizer` và `AutoModelForSequenceClassification`.
- Chuẩn bị một hoặc nhiều câu mẫu có cảm xúc tích cực, tiêu cực.
- Tokenize câu đầu vào, hiển thị token hoặc token IDs để minh họa quá trình chuyển văn bản thành đầu vào model.
- Thực hiện inference với `model.eval()` và chế độ không tính gradient.
- Chuyển logits thành xác suất bằng softmax và xác định nhãn dự đoán.
- Có thể sử dụng thêm Hugging Face `pipeline("sentiment-analysis")` để minh họa cách inference đơn giản.

### 2.3. Kết quả cần thể hiện

- Câu văn bản đầu vào.
- Kết quả tokenization.
- Nhãn cảm xúc dự đoán (ví dụ POSITIVE hoặc NEGATIVE).
- Confidence score của dự đoán.
- Nhận xét ngắn về kết quả.

Lưu ý: Exercise 1 chỉ thực hiện inference trên model có sẵn, không yêu cầu training lại model.

## 3. Exercise 2 — Fine-tuning a Pretrained Model for Binary Text Classification

### 3.1. Yêu cầu bài lab (theo slide)

1. Cài đặt các thư viện Hugging Face: `transformers`, `datasets`, `evaluate`.
2. Load một dataset đơn giản cho bài toán phân loại văn bản nhị phân.
3. Load một pre-trained model và tokenizer tương ứng.
4. Preprocess dataset để phù hợp đầu vào của model.
5. Khai báo training arguments.
6. Tạo đối tượng `Trainer` và fine-tune model.
7. Đánh giá mô hình đã fine-tune.

### 3.2. Dataset và model đề xuất

| Thành phần | Đề xuất |
|---|---|
| Dataset | GLUE/SST-2 (phân loại cảm xúc tiếng Anh thành 2 lớp) |
| Model base | distilbert/distilbert-base-uncased |
| Tokenizer | AutoTokenizer tương ứng với model |
| Model class | AutoModelForSequenceClassification, num_labels=2 |
| Training framework | Hugging Face Trainer |
| Thư viện | PyTorch, transformers, datasets, evaluate, accelerate |
| Metric chính | Accuracy |
| Metric bổ sung | F1-score nếu cần |

Dataset/model trong bảng là lựa chọn triển khai, không phải yêu cầu bắt buộc của slide. Với SST-2, sử dụng split train và validation có nhãn để huấn luyện và đánh giá; nếu cần kết quả test có nhãn riêng, tách từ train trước khi tuning hoặc chọn dataset khác có test công khai nhãn. Không dùng split test không có nhãn để tính metric.

### 3.3. Pipeline

1. Load dataset, kiểm tra số lượng mẫu, các cột dữ liệu và phân bố nhãn.
2. Xác định văn bản đầu vào và nhãn nhị phân; bảo đảm nhãn dạng số nguyên 0/1.
3. Load pre-trained model với classification head phù hợp 2 lớp và tokenizer tương ứng.
4. Tokenize dữ liệu bằng tokenizer; sử dụng truncation và padding phù hợp (có thể dùng DataCollatorWithPadding).
5. Định nghĩa hàm compute_metrics để chuyển logits thành nhãn dự đoán và tính accuracy.
6. Khai báo TrainingArguments và khởi tạo Trainer với train dataset, eval dataset, model, data collator và compute_metrics.
7. Fine-tune mô hình bằng `trainer.train()`.
8. Đánh giá bằng `trainer.evaluate()` trên tập đánh giá có nhãn, báo cáo loss và metric.
9. Có thể chạy inference trên các câu mẫu chưa dùng để train và lưu model/tokenizer đã fine-tune.

### 3.4. Training arguments tham khảo

| Hyperparameter | Giá trị khởi đầu đề xuất |
|---|---|
| Learning rate | 2e-5 |
| Batch size | 8 hoặc 16 |
| Epochs | 2–3 |
| Max length | 128 tokens |
| Weight decay | 0.01 |
| Evaluation | Mỗi epoch |
| Seed | 42 |

Điều chỉnh cấu hình theo bộ nhớ GPU, thời gian chạy và kết quả validation. Không có giá trị hyperparameter hoặc ngưỡng accuracy bắt buộc trong slide.

## 4. Kết quả cần thể hiện (đề xuất)

### Exercise 1

- Code load model và tokenizer.
- Ví dụ tokenization và sentiment prediction.

### Exercise 2

- Code load và preprocess dataset.
- Cấu hình TrainingArguments và Trainer.
- Training log, eval loss và accuracy (có thể bổ sung F1-score).
- Kết quả inference mẫu từ model đã fine-tune.
- Nhận xét sự khác biệt giữa sử dụng một model pre-trained cho inference và fine-tuning một model cho dữ liệu mới.

Notebook hoặc source code nên có thể chạy lại và lưu kết quả thực thi. Slide không nêu định dạng file nộp, dataset/model bắt buộc, số epoch hay ngưỡng điểm đánh giá cụ thể.

## 5. Nguồn và tài liệu tham khảo trong slide

- Chapter 4 — Fine-tune Models and Training Algorithms, slide 25: Practice 3 — Get started with Hugging Face.
- https://huggingface.co/docs/transformers/en/training#fine-tune-a-pretrained-model
- https://huggingface.co/blog/sentiment-analysis-python
- https://www.kaggle.com/code/gauravduttakiit/sentiment-analysis-using-hugging-face
- https://www.kaggle.com/code/neerajmohan/fine-tuning-bert-for-text-classification
