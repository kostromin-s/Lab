import torch
from sentence_transformers import SentenceTransformer


class BaseTextEmbModel:
    """
    Lớp cơ sở cho các mô hình sinh embedding văn bản sử dụng SentenceTransformer.

    Lớp này cung cấp chức năng mã hóa văn bản thành vector embedding, sử dụng các
    mô hình từ thư viện SentenceTransformer với khả năng tùy chỉnh tham số.

    Tham số khởi tạo:
        text_emb_model_name (str): Tên hoặc đường dẫn đến mô hình SentenceTransformer.
        normalize (bool, tùy chọn): Có chuẩn hóa vector đầu ra theo chuẩn L2 không. Mặc định: False.
        batch_size (int, tùy chọn): Kích thước batch khi mã hóa. Mặc định: 32.
        query_instruct (str | None, tùy chọn): Lời nhắc/prompt được thêm vào trước câu truy vấn. Mặc định: None.
        passage_instruct (str | None, tùy chọn): Lời nhắc/prompt được thêm vào trước đoạn văn bản. Mặc định: None.
        model_kwargs (dict | None, tùy chọn): Tham số phụ truyền vào mô hình. Mặc định: None.

    Thuộc tính:
        text_emb_model (SentenceTransformer): Mô hình SentenceTransformer được sử dụng.
        text_emb_model_name (str): Tên mô hình.
        normalize (bool): Có chuẩn hóa embedding không.
        batch_size (int): Kích thước batch dùng khi mã hóa.
        query_instruct (str | None): Lời nhắc cho truy vấn.
        passage_instruct (str | None): Lời nhắc cho đoạn văn.
        model_kwargs (dict | None): Các tham số cấu hình bổ sung.

    Phương thức:
        encode(text: list[str], is_query: bool = False, show_progress_bar: bool = True) -> torch.Tensor:
            Mã hóa danh sách văn bản thành các vector embedding.
    """

    def __init__(
        self,
        text_emb_model_name: str,
        normalize: bool = False,
        batch_size: int = 32,
        query_instruct: str | None = None,
        passage_instruct: str | None = None,
        model_kwargs: dict | None = None,
    ) -> None:
        """
        Khởi tạo đối tượng BaseTextEmbModel.

        Tham số:
            text_emb_model_name (str): Tên hoặc đường dẫn đến mô hình SentenceTransformer.
            normalize (bool, tùy chọn): Có chuẩn hóa vector không. Mặc định: False.
            batch_size (int, tùy chọn): Kích thước batch khi mã hóa. Mặc định: 32.
            query_instruct (str | None, tùy chọn): Prompt cho truy vấn. Mặc định: None.
            passage_instruct (str | None, tùy chọn): Prompt cho đoạn văn. Mặc định: None.
            model_kwargs (dict | None, tùy chọn): Tham số phụ thêm cho mô hình. Mặc định: None.
        """
        self.text_emb_model_name = text_emb_model_name
        self.normalize = normalize
        self.batch_size = batch_size
        self.query_instruct = query_instruct
        self.passage_instruct = passage_instruct
        self.model_kwargs = model_kwargs

        self.text_emb_model = SentenceTransformer(
            self.text_emb_model_name,
            trust_remote_code=True,
            model_kwargs=self.model_kwargs,
        )

    def encode(
        self, text: list[str], is_query: bool = False, show_progress_bar: bool = True
    ) -> torch.Tensor:
        """
        Mã hóa danh sách chuỗi văn bản thành vector embedding bằng mô hình đã cấu hình.

        Tham số:
            text (list[str]): Danh sách các chuỗi văn bản cần mã hóa.
            is_query (bool, tùy chọn): Nếu là truy vấn thì dùng prompt tương ứng. Mặc định: False.
            show_progress_bar (bool, tùy chọn): Có hiển thị thanh tiến trình khi mã hóa không. Mặc định: True.

        Trả về:
            torch.Tensor: Tensor chứa các vector embedding đã mã hóa.

        Ví dụ:
            >>> model = BaseTextEmbModel("sentence-transformers/all-mpnet-base-v2")
            >>> texts = ["Xin chào", "Đây là ví dụ"]
            >>> embeddings = model.encode(texts)
        """
        return self.text_emb_model.encode(
            text,
            device="cuda" if torch.cuda.is_available() else "cpu",
            normalize_embeddings=self.normalize,
            batch_size=self.batch_size,
            prompt=self.query_instruct if is_query else self.passage_instruct,
            show_progress_bar=show_progress_bar,
            convert_to_tensor=True,
        )
