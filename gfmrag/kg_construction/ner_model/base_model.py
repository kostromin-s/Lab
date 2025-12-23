from abc import ABC, abstractmethod
from typing import Any


class BaseNERModel(ABC):
    @abstractmethod
    def __init__(self, **kwargs: Any) -> None:
        pass

    @abstractmethod
    def __call__(self, text: str) -> list:
        """
        Phương thức này triển khai khả năng gọi trực tiếp của lớp để thực hiện nhận dạng thực thể có tên (NER)
        trên văn bản đầu vào. Khi một thể hiện của lớp được gọi như một hàm, phương thức này sẽ được thực thi.

        Tham số:
            text (str): Chuỗi văn bản đầu vào để phân tích nhận dạng thực thể.

        Trả về:
            list: Danh sách các thực thể có tên được tìm thấy trong văn bản. Mỗi thực thể được biểu diễn
                  theo định dạng đầu ra của mô hình con.

        Ví dụ:
            >>> ner = NERModel()
            >>> entities = ner("Đây là một đoạn văn bản mẫu")
            >>> print(entities)
            [{'text': 'mẫu', 'label': 'EXAMPLE'}]

        Lưu ý:
            Đây là phương thức trừu tượng, cần được triển khai bởi các lớp con.
        """
        pass
