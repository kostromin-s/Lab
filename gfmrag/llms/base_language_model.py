from abc import ABC, abstractmethod


class BaseLanguageModel(ABC):
    """
    Lớp nền cho mô hình ngôn ngữ. Xác định giao diện chuẩn để sinh câu bằng mô hình ngôn ngữ (Language Model).
    """

    @abstractmethod
    def __init__(self, model_name_or_path: str):
        # Hàm khởi tạo bắt buộc, truyền vào tên hoặc đường dẫn mô hình
        pass

    @abstractmethod
    def token_len(self, text: str) -> int:
        """
        Trả về độ dài của văn bản sau khi được tokenize.

        Tham số:
            text (str): Chuỗi văn bản đầu vào
        """
        pass

    @abstractmethod
    def generate_sentence(
        self, llm_input: str | list, system_input: str = ""
    ) -> str | Exception:
        """
        Sinh câu trả lời từ mô hình ngôn ngữ.

        Tham số:
            llm_input (str hoặc list): Chuỗi đầu vào hoặc danh sách tin nhắn (có 'role' và 'content')
            system_input (str, tùy chọn): Prompt hệ thống (dành cho chế độ chuỗi). Mặc định là rỗng.

        Trả về:
            (str hoặc Exception): Văn bản sinh ra nếu thành công, hoặc ngoại lệ nếu xảy ra lỗi.
        """
        pass
