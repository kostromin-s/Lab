from abc import ABC, abstractmethod
from typing import Any


class BaseOPENIEModel(ABC):
    @abstractmethod
    def __init__(self, **kwargs: Any) -> None:
        pass

    @abstractmethod
    def __call__(self, text: str) -> dict:
        """
        Thực hiện trích xuất thông tin mở (OpenIE) trên văn bản đầu vào.

        Tham số:
            text (str): Chuỗi văn bản đầu vào.

        Trả về:
            dict: Một từ điển chứa các thành phần sau:
                - passage (str): Văn bản đầu vào.
                - extracted_entities (list): Danh sách các thực thể được trích xuất.
                - extracted_triples (list): Danh sách các bộ ba quan hệ được trích xuất,
                                             mỗi bộ ba có dạng [chủ ngữ, quan hệ, tân ngữ].

        Ví dụ:
            >>> openie_model = OPENIEModel()
            >>> result = openie_model("Emmanuel Macron is the president of France")
            >>> print(result)
            {
                'passage': 'Emmanuel Macron is the president of France',
                'extracted_entities': ['Emmanuel Macron', 'France'],
                'extracted_triples': [['Emmanuel Macron', 'president of', 'France']]
            }
        """
        pass
