from abc import ABC, abstractmethod
import torch


class BaseDocRanker(ABC):
    """
    Lớp trừu tượng cho bộ xếp hạng tài liệu.

    Tham số:
        ent2doc (torch.Tensor): Ma trận ánh xạ từ entity đến tài liệu (dạng sparse matrix).
    """

    def __init__(self, ent2doc: torch.Tensor) -> None:
        self.ent2doc = ent2doc

    @abstractmethod
    def __call__(self, ent_pred: torch.Tensor) -> torch.Tensor:
        # Hàm gọi cần được cài đặt ở các lớp con
        pass


class SimpleRanker(BaseDocRanker):
    def __call__(self, ent_pred: torch.Tensor) -> torch.Tensor:
        """
        Xếp hạng tài liệu dựa trên dự đoán entity (không trọng số).

        Tham số:
            ent_pred (torch.Tensor): Kết quả dự đoán entity, shape (batch_size, n_entities)

        Trả về:
            torch.Tensor: Kết quả xếp hạng tài liệu, shape (batch_size, n_docs)
        """
        doc_pred = torch.sparse.mm(ent_pred, self.ent2doc)
        return doc_pred


class IDFWeightedRanker(BaseDocRanker):
    """
    Xếp hạng tài liệu có sử dụng trọng số IDF để điều chỉnh theo tần suất entity.
    """

    def __init__(self, ent2doc: torch.Tensor) -> None:
        super().__init__(ent2doc)
        frequency = torch.sparse.sum(ent2doc, dim=-1).to_dense()
        self.idf_weight = 1 / frequency
        self.idf_weight[frequency == 0] = 0  # Tránh chia cho 0

    def __call__(self, ent_pred: torch.Tensor) -> torch.Tensor:
        """
        Xếp hạng tài liệu theo dự đoán entity có trọng số IDF.

        Tham số:
            ent_pred (torch.Tensor): Dự đoán entity, shape (batch_size, n_entities)

        Trả về:
            torch.Tensor: Xếp hạng tài liệu, shape (batch_size, n_docs)
        """
        doc_pred = torch.sparse.mm(
            ent_pred * self.idf_weight.unsqueeze(0), self.ent2doc
        )
        return doc_pred


class TopKRanker(BaseDocRanker):
    """
    Xếp hạng tài liệu chỉ dựa vào top-k entity có xác suất cao nhất.
    """

    def __init__(self, ent2doc: torch.Tensor, top_k: int) -> None:
        super().__init__(ent2doc)
        self.top_k = top_k

    def __call__(self, ent_pred: torch.Tensor) -> torch.Tensor:
        """
        Xếp hạng tài liệu dựa trên top-k entity có điểm dự đoán cao nhất.

        Tham số:
            ent_pred (torch.Tensor): Dự đoán entity, shape (batch_size, n_entities)

        Trả về:
            torch.Tensor: Xếp hạng tài liệu, shape (batch_size, n_docs)
        """
        top_k_ent_pred = torch.topk(ent_pred, self.top_k, dim=-1)
        masked_ent_pred = torch.zeros_like(ent_pred, device=ent_pred.device)
        masked_ent_pred.scatter_(1, top_k_ent_pred.indices, 1)
        doc_pred = torch.sparse.mm(masked_ent_pred, self.ent2doc)
        return doc_pred


class IDFWeightedTopKRanker(BaseDocRanker):
    """
    Kết hợp xếp hạng top-k với trọng số IDF để tăng độ phân biệt trong truy vấn.
    """

    def __init__(self, ent2doc: torch.Tensor, top_k: int) -> None:
        super().__init__(ent2doc)
        self.top_k = top_k
        frequency = torch.sparse.sum(ent2doc, dim=-1).to_dense()
        self.idf_weight = 1 / frequency
        self.idf_weight[frequency == 0] = 0

    def __call__(self, ent_pred: torch.Tensor) -> torch.Tensor:
        """
        Xếp hạng tài liệu dựa trên top-k entity và áp dụng trọng số IDF.

        Tham số:
            ent_pred (torch.Tensor): Dự đoán entity, shape (batch_size, n_entities)

        Trả về:
            torch.Tensor: Xếp hạng tài liệu, shape (batch_size, n_docs)
        """
        top_k_ent_pred = torch.topk(ent_pred, self.top_k, dim=-1)
        idf_weight = torch.gather(
            self.idf_weight.expand(ent_pred.shape[0], -1), 1, top_k_ent_pred.indices
        )
        masked_ent_pred = torch.zeros_like(ent_pred, device=ent_pred.device)
        masked_ent_pred.scatter_(1, top_k_ent_pred.indices, idf_weight)
        doc_pred = torch.sparse.mm(masked_ent_pred, self.ent2doc)
        return doc_pred
