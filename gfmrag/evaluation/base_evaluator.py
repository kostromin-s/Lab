import json
from abc import ABC, abstractmethod

class BaseEvaluator(ABC):
    """Lớp cơ sở cho các tác vụ đánh giá.

    Đây là lớp trừu tượng cung cấp nền tảng để xây dựng các bộ đánh giá
    nhằm kiểm tra kết quả dự đoán của mô hình. Lớp này xử lý việc tải dữ liệu
    dự đoán từ tệp JSON lines, trong đó mỗi dòng là một đối tượng JSON riêng biệt.

    Tham số:
        prediction_file (str): Đường dẫn đến tệp JSON lines chứa dữ liệu dự đoán.
            Mỗi dòng cần là một đối tượng JSON hợp lệ.

    Thuộc tính:
        data (List[dict]): Danh sách các đối tượng dữ liệu dự đoán được tải từ tệp.

    Ví dụ:
        >>> evaluator = MyEvaluator("predictions.jsonl")
        >>> results = evaluator.evaluate()

    Lưu ý:
        Các lớp con cần triển khai phương thức `evaluate()` để định nghĩa logic đánh giá.
    """

    def __init__(self, prediction_file: str) -> None:
        super().__init__()
        with open(prediction_file) as f:
            self.data = [json.loads(line) for line in f]

    @abstractmethod
    def evaluate(self) -> dict:
        pass
