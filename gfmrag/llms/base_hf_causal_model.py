import logging
import os

import dotenv
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from .base_language_model import BaseLanguageModel

# Tạo logger để ghi nhật ký chạy chương trình
logger = logging.getLogger(__name__)

# Tải biến môi trường từ file .env nếu có
dotenv.load_dotenv()

# Lấy token từ HuggingFace
HF_TOKEN = os.getenv("HF_TOKEN")


class HfCausalModel(BaseLanguageModel):

    # Các kiểu dữ liệu hỗ trợ
    DTYPE = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    # Các chế độ lượng tử hóa mô hình
    QUANT = [None, "4bit", "8bit"]
    # Các phương thức triển khai attention
    ATTEN_IMPLEMENTATION = ["eager", "sdpa", "flash_attention_2"]

    def __init__(
        self,
        model_name_or_path: str,
        maximun_token: int = 4096,
        max_new_tokens: int = 1024,
        dtype: str = "bf16",
        quant: None | str = None,
        attn_implementation: str = "flash_attention_2",
    ):
        # Kiểm tra tham số truyền vào có hợp lệ không
        assert quant in self.QUANT, f"quant phải thuộc {self.QUANT}"
        assert attn_implementation in self.ATTEN_IMPLEMENTATION, (
            f"attn_implementation phải thuộc {self.ATTEN_IMPLEMENTATION}"
        )
        assert dtype in self.DTYPE, f"dtype phải thuộc {self.DTYPE}"
        self.maximun_token = maximun_token
        self.max_new_tokens = max_new_tokens

        # Tải tokenizer từ HuggingFace
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, token=HF_TOKEN, trust_remote_code=True
        )

        # Tải mô hình sinh văn bản
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            device_map="auto",  # Tự động gán thiết bị phù hợp (GPU/CPU)
            token=HF_TOKEN,
            torch_dtype=self.DTYPE.get(dtype, None),
            load_in_8bit=quant == "8bit",
            load_in_4bit=quant == "4bit",
            trust_remote_code=True,
            attn_implementation=attn_implementation,
        )

        # Lấy độ dài tối đa chuỗi đầu vào từ tokenizer
        self.maximun_token = self.tokenizer.model_max_length

        # Khởi tạo pipeline sinh văn bản
        self.generator = pipeline(
            "text-generation", model=model, tokenizer=self.tokenizer
        )

    def token_len(self, text: str) -> int:
        # Trả về số lượng token của đoạn văn bản
        return len(self.tokenizer.tokenize(text))

    @torch.inference_mode()
    def generate_sentence(
        self, llm_input: str | list, system_input: str = ""
    ) -> str | Exception:
        """
        Sinh câu trả lời bằng mô hình ngôn ngữ.

        Phương thức này xử lý đầu vào (chuỗi văn bản hoặc danh sách tin nhắn) và sinh văn bản dựa trên mô hình đã cấu hình.
        Nếu có system prompt đi kèm chuỗi, nó sẽ được chèn vào làm phần mở đầu.

        Tham số:
            llm_input (str hoặc list): Đầu vào cho mô hình. Có thể là chuỗi prompt hoặc danh sách dict {'role', 'content'}.
            system_input (str, tùy chọn): Prompt hệ thống, chỉ dùng khi llm_input là chuỗi. Mặc định là rỗng.

        Trả về:
            (str hoặc Exception): Kết quả sinh văn bản nếu thành công, hoặc đối tượng lỗi nếu thất bại.

        Ví dụ:
            >>> model.generate_sentence("Kể tôi một câu chuyện", system_input="Hãy hài hước")
            >>> model.generate_sentence([
                    {"role": "system", "content": "Hãy trợ giúp"},
                    {"role": "user", "content": "Kể tôi một câu chuyện"}
                ])
        """
        # Nếu đầu vào là danh sách, giả định đó là danh sách các tin nhắn
        if isinstance(llm_input, list):
            message = llm_input
        else:
            message = []
            if system_input:
                message.append({"role": "system", "content": system_input})
            message.append({"role": "user", "content": llm_input})

        try:
            outputs = self.generator(
                message,
                return_full_text=False,
                max_new_tokens=self.max_new_tokens,
                handle_long_generation="hole",  # Cấu hình xử lý khi prompt dài
            )
            return outputs[0]["generated_text"].strip()  # type: ignore
        except Exception as e:
            return e  # Trả về lỗi nếu xảy ra
