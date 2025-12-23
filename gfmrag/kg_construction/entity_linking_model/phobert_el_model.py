import os
import torch
import hashlib
import shutil
from transformers import AutoModel, AutoTokenizer
from sentence_transformers import util
import torch.nn.functional as F
from .base_model import BaseELModel
from torch.utils.data import DataLoader

class PhoBertELModel(BaseELModel):
    """Mô hình Liên kết Thực thể (Entity Linking) dựa trên PhoBERT với hỗ trợ GPU."""

    def __init__(self, model_name="vinai/phobert-base", root="tmp", force=False, device=None):
        """
        Khởi tạo mô hình liên kết thực thể sử dụng PhoBERT.

        Tham số:
            model_name (str): Tên hoặc đường dẫn của mô hình PhoBERT.
            root (str): Thư mục gốc dùng để lưu trữ chỉ mục.
            force (bool): Nếu True, sẽ tạo lại chỉ mục ngay cả khi đã tồn tại.
            device (str hoặc torch.device): Thiết bị sử dụng để chạy mô hình (ví dụ: 'cuda', 'cpu').
        """
        self.model_name = model_name
        self.root = root
        self.force = force
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name).to(self.device)
        self.model.eval()

    def encode(self, texts, batch_size=100):
        """
        Sinh embedding cho các đoạn văn bản đầu vào theo lô (batch), sử dụng PhoBERT.

        Tham số:
            texts (List[str]): Danh sách văn bản cần mã hóa.
            batch_size (int): Kích thước mỗi lô xử lý.

        Trả về:
            torch.Tensor: Tensor chứa embedding của toàn bộ văn bản.
        """
        all_embeddings = []
        self.model.eval()

        dataloader = DataLoader(texts, batch_size=batch_size)
        for batch in dataloader:
            inputs = self.tokenizer(batch, padding=True, truncation=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.model(**inputs)
                embeddings = outputs.last_hidden_state[:, 0, :]  # sử dụng token [CLS]
                all_embeddings.append(embeddings.cpu())

        return torch.cat(all_embeddings, dim=0)

    def index(self, entity_list):
        """
        Tạo chỉ mục cho danh sách thực thể bằng cách sinh embedding từ PhoBERT.

        Tham số:
            entity_list (List[str]): Danh sách các thực thể cần chỉ mục hóa.
        """
        self.entity_list = entity_list
        fingerprint = hashlib.md5("".join(entity_list).encode()).hexdigest()
        index_path = f"{self.root}/phobert/{fingerprint}"

        if os.path.exists(index_path) and self.force:
            shutil.rmtree(index_path)
        os.makedirs(index_path, exist_ok=True)

        self.entity_embeddings = self.encode(entity_list).to(self.device)
        torch.save(self.entity_embeddings.cpu(), f"{index_path}/embeddings.pt")

    def __call__(self, ner_entity_list, topk=1, batch_size=32):
        """
        Liên kết các thực thể đã nhận diện (NER) với các thực thể trong chỉ mục thông qua truy tìm tương đồng.

        Tham số:
            ner_entity_list (List[str]): Danh sách thực thể được nhận diện từ văn bản.
            topk (int): Số lượng thực thể liên kết hàng đầu cần trả về.
            batch_size (int): Kích thước batch xử lý để tối ưu bộ nhớ.

        Trả về:
            dict: Ánh xạ giữa từng thực thể đầu vào với danh sách các thực thể liên kết hàng đầu và điểm số tương ứng.
        """
        query_embeddings = self.encode(ner_entity_list).to(self.device)
        linked_entity_dict = {}

        for start in range(0, len(query_embeddings), batch_size):
            end = min(start + batch_size, len(query_embeddings))
            batch_queries = query_embeddings[start:end]
            batch_phrases = ner_entity_list[start:end]

            scores = util.pytorch_cos_sim(batch_queries, self.entity_embeddings)

            for i, query in enumerate(batch_phrases):
                top_results = torch.topk(scores[i], k=topk)
                norm_scores = F.softmax(top_results.values, dim=0)

                linked_entity_dict[query] = [
                    {
                        "entity": self.entity_list[idx],
                        "score": score.item(),
                        "norm_score": norm_score.item()
                    }
                    for idx, score, norm_score in zip(
                        top_results.indices, top_results.values, norm_scores
                    )
                ]

        return linked_entity_dict
