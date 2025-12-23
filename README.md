# 🔎 GFM-RAG: Hệ thống Truy xuất Tăng cường với Nền tảng Đồ thị

**GFM-RAG** là một hệ thống kết hợp giữa mô hình ngôn ngữ lớn (LLM) và mạng nơ-ron đồ thị (Graph Neural Network - GNN), cho phép truy xuất và suy luận tri thức hiệu quả trên đồ thị tri thức. Mục tiêu là cải thiện độ chính xác, khả năng tổng quát và diễn giải trong các tác vụ hỏi - đáp.

---

## 🌟 Tính năng nổi bật

- **Graph Foundation Model (GFM)**: Truy xuất thông tin bằng GNN, hỗ trợ suy luận nhiều bước.
- **Chỉ mục đồ thị tri thức**: Tự động xây dựng từ tập văn bản, lưu dưới dạng bộ ba tri thức.
- **Hiệu suất cao**: Suy luận đa bước chỉ với một lần truy xuất.
- **Tổng quát tốt**: Sử dụng ngay trên tập dữ liệu chưa từng thấy.
- **Tinh chỉnh dễ dàng**: Hỗ trợ fine-tuning theo miền cụ thể.
- **Tương thích agent**: Dễ tích hợp với hệ thống multi-agent.
- **Diễn giải rõ ràng**: Hiển thị đường dẫn suy luận (reasoning path).

---

## ⚙️ Yêu cầu hệ thống

- Python >= 3.12
- CUDA >= 12.0

---

## 🚀 Cài đặt nhanh

```bash
conda create -n gfmrag python=3.12
conda activate gfmrag
conda install cuda-toolkit -c nvidia/label/cuda-12.4.1
pip install gfmrag


📁 Chuẩn bị dữ liệu & Tạo chỉ mục
Tạo thư mục dữ liệu như sau:

data_name/
├── raw/
│   ├── dataset_corpus.json         # Tập văn bản chính (bắt buộc)
│   ├── train.json                  # Dữ liệu huấn luyện (tùy chọn)
│   └── test.json                   # Dữ liệu kiểm thử (tùy chọn)
└── processed/
    └── stage1/
        ├── kg.txt                  # Tập bộ ba tri thức
        ├── document2entities.json # Ánh xạ tài liệu → thực thể
        ├── train.json              # Dữ liệu huấn luyện đã gán entity
        └── test.json               # Dữ liệu kiểm thử đã gán entity

dataset_corpus.json là một dictionary ánh xạ từ tiêu đề (hoặc ID) đến văn bản:

{
  "Fred Gehrke": "Fred Gehrke là cầu thủ bóng bầu dục...",
  "Manny Machado": "Machado là vận động viên bóng chày..."
}


train.json và test.json (nếu có) gồm danh sách mẫu như:

[
  {
    "id": "abc123",
    "question": "Ai vẽ logo đầu tiên trên mũ NFL?",
    "answer": "Fred Gehrke",
    "supporting_facts": ["Fred Gehrke", "NFL"]
  }
]


👉 Sau khi chuẩn bị xong, chạy lệnh dưới để xử lý dữ liệu và tạo chỉ mục:
python -m gfmrag.workflow.stage1_index_dataset
Lệnh này sẽ:

Tạo KG (kg.txt)

Trích xuất entities (document2entities.json)

Gắn thực thể vào train.json và test.json nếu có

🔍 Truy xuất với GFM-RAG
Bạn có thể sử dụng mô hình đã được huấn luyện sẵn từ Hugging Face:

graph_retriever:
    model_path: anhquan113469/GFM-RAG

💻 Chạy giao diện demo
GFM-RAG hỗ trợ giao diện đơn giản để kiểm thử:
python -m gfmrag.workflow.sos

Hệ thống sẽ khởi chạy một giao diện hỏi - đáp trên web, nơi bạn có thể đặt câu hỏi và quan sát kết quả truy xuất cùng reasoning path.
