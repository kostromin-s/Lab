import logging
import os
import time

import dotenv
import tiktoken
from openai import OpenAI

from .base_language_model import BaseLanguageModel

logger = logging.getLogger(__name__)
# Disable OpenAI and httpx logging
# Configure logging level for specific loggers by name
logging.getLogger("openai").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.ERROR)

dotenv.load_dotenv()

os.environ["TIKTOKEN_CACHE_DIR"] = "./tmp"

OPENAI_MODEL = ["gpt-4", "gpt-3.5-turbo"]


def get_token_limit(model: str = "gpt-4") -> int:
    """Returns the token limitation of provided model"""
    if model in ["gpt-4", "gpt-4-0613"]:
        num_tokens_limit = 8192
    elif model in ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo"]:
        num_tokens_limit = 128000
    elif model in ["gpt-3.5-turbo-16k", "gpt-3.5-turbo-16k-0613"]:
        num_tokens_limit = 16384
    elif model in [
        "gpt-3.5-turbo",
        "gpt-3.5-turbo-0613",
        "text-davinci-003",
        "text-davinci-002",
    ]:
        num_tokens_limit = 4096
    else:
        raise NotImplementedError(
            f"""get_token_limit() is not implemented for model {model}."""
        )
    return num_tokens_limit


class ChatGPT(BaseLanguageModel):

    def __init__(self, model_name_or_path: str, retry: int = 5):
        self.retry = retry
        self.model_name = model_name_or_path
        self.maximun_token = get_token_limit(self.model_name)

        client = OpenAI(
            api_key=os.environ[
                "OPENAI_API_KEY"
            ],  # this is also the default, it can be omitted
        )
        self.client = client

    def token_len(self, text: str) -> int:
        """Returns the number of tokens used by a list of messages."""
        try:
            encoding = tiktoken.encoding_for_model(self.model_name)
            num_tokens = len(encoding.encode(text))
        except KeyError as e:
            raise KeyError(f"Warning: model {self.model_name} not found.") from e
        return num_tokens

    def generate_sentence(
        self, llm_input: str | list, system_input: str = ""
    ) -> str | Exception:
        """
        Sinh câu trả lời từ mô hình ChatGPT, luôn bằng tiếng Việt.

        Args:
            llm_input (str | list): Câu hỏi đầu vào (chuỗi hoặc danh sách message dạng Chat).
            system_input (str): Tin nhắn hệ thống bổ sung (nếu có). Mặc định rỗng.

        Returns:
            str | Exception: Câu trả lời tiếng Việt từ mô hình, hoặc lỗi nếu thất bại.
        """
        import time

        # Luôn ép trả lời bằng tiếng Việt
        vietnamese_instruction = "Bạn luôn trả lời bằng tiếng Việt. Không dùng tiếng Anh trong bất kỳ trường hợp nào."

        # Nếu là dạng messages sẵn thì thêm system message thủ công
        if isinstance(llm_input, list):
            message = [{"role": "system", "content": vietnamese_instruction}] + llm_input
        else:
            message = [{"role": "system", "content": vietnamese_instruction}]
            if system_input:
                message.append({"role": "system", "content": system_input})
            message.append({"role": "user", "content": llm_input})

        cur_retry = 0
        num_retry = self.retry

        # Kiểm tra token length
        message_string = "\n".join([m["content"] for m in message])
        input_length = self.token_len(message_string)
        if input_length > self.maximun_token:
            print(
                f"Độ dài đầu vào ({input_length}) vượt quá giới hạn ({self.maximun_token} tokens). "
                f"Sẽ cắt ngắn xuống còn {self.maximun_token} tokens."
            )
            llm_input = llm_input[: self.maximun_token]

        error = Exception("Không thể sinh phản hồi từ mô hình.")

        while cur_retry <= num_retry:
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=message,
                    timeout=60,
                    temperature=0.0,
                )
                result = response.choices[0].message.content.strip()
                return result
            except Exception as e:
                logger.error("Lỗi khi gọi API với input:")
                logger.error(llm_input)
                logger.error(f"Số token: {self.token_len(message_string)}")
                logger.error(e)
                time.sleep(30)
                cur_retry += 1
                error = e
                continue

        return error

