from typing import Any

import torch

from .base_model import BaseTextEmbModel


class NVEmbedV2(BaseTextEmbModel):
    """
    Lớp mô hình sinh embedding văn bản mở rộng từ BaseTextEmbModel dành riêng cho các mô hình của Nvidia.

    Lớp này tùy chỉnh mô hình embedding cơ sở bằng cách:
    1. Thiết lập độ dài chuỗi tối đa là 32768 token
    2. Đặt hướng padding về bên phải
    3. Thêm token kết thúc chuỗi (EOS) vào mỗi văn bản đầu vào

    Tham số khởi tạo:
        text_emb_model_name (str): Tên hoặc đường dẫn mô hình embedding văn bản
        normalize (bool): Có chuẩn hóa vector embedding đầu ra không
        batch_size (int): Kích thước batch dùng trong quá trình xử lý
        query_instruct (str, tùy chọn): Prompt thêm vào trước truy vấn. Mặc định: ""
        passage_instruct (str, tùy chọn): Prompt thêm vào trước đoạn văn. Mặc định: ""
        model_kwargs (dict | None, tùy chọn): Tham số phụ truyền vào khi khởi tạo mô hình. Mặc định: None

    Phương thức:
        add_eos: Thêm token EOS vào mỗi văn bản đầu vào
        encode: Mã hóa văn bản sau khi thêm token EOS, sử dụng encode của lớp cha

    Thuộc tính:
        text_emb_model: Mô hình embedding đã được tùy chỉnh độ dài tối đa và padding
    """

    def __init__(
        self,
        text_emb_model_name: str,
        normalize: bool,
        batch_size: int,
        query_instruct: str = "",
        passage_instruct: str = "",
        model_kwargs: dict | None = None,
    ) -> None:
        super().__init__(
            text_emb_model_name,
            normalize,
            batch_size,
            query_instruct,
            passage_instruct,
            model_kwargs,
        )
        # Thiết lập độ dài tối đa chuỗi vào mô hình
        self.text_emb_model.max_seq_length = 32768
        # Padding về phía bên phải
        self.text_emb_model.tokenizer.padding_side = "right"

    def add_eos(self, input_examples: list[str]) -> list[str]:
        # Thêm token kết thúc chuỗi vào mỗi văn bản
        input_examples = [
            input_example + self.text_emb_model.tokenizer.eos_token
            for input_example in input_examples
        ]
        return input_examples

    def encode(self, text: list[str], *args: Any, **kwargs: Any) -> torch.Tensor:
        """
        Mã hóa danh sách văn bản sau khi thêm token kết thúc chuỗi (EOS).

        Phương thức này sẽ chèn token EOS vào cuối mỗi chuỗi văn bản, rồi mã hóa chúng
        bằng phương thức `encode` kế thừa từ lớp cha.

        Tham số:
            text (list[str]): Danh sách chuỗi văn bản cần mã hóa
            *args (Any): Tham số vị trí truyền thêm cho phương thức `encode` của lớp cha
            **kwargs (Any): Tham số từ khóa truyền thêm cho phương thức `encode` của lớp cha

        Trả về:
            torch.Tensor: Tensor embedding chứa kết quả mã hóa văn bản

        Ví dụ:
            >>> encoder = NVEmbedV2("nvidia/some-model", normalize=True, batch_size=16)
            >>> texts = ["Xin chào", "Đây là đoạn thứ hai"]
            >>> embeddings = encoder.encode(texts)
        """
        return super().encode(self.add_eos(text), *args, **kwargs)
