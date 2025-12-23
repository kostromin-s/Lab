# Dựa theo mã nguồn: https://github.com/OSU-NLP-Group/HippoRAG/blob/main/src/named_entity_extraction_parallel.py
import logging
from typing import Literal

from langchain_community.chat_models import ChatLlamaCpp, ChatOllama
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from gfmrag.kg_construction.langchain_util import init_langchain_model
from gfmrag.kg_construction.utils import extract_json_dict, processing_phrases

from .base_model import BaseNERModel

logger = logging.getLogger(__name__)
# Tắt log từ OpenAI và httpx để tránh in quá nhiều thông tin không cần thiết
logging.getLogger("openai").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.ERROR)

# Prompt ví dụ để cung cấp ngữ cảnh one-shot cho mô hình
query_prompt_one_shot_input = """Please extract all named entities that are important for solving the questions below.
Place the named entities in json format.

Question: Which magazine was started first Arthur's Magazine or First for Women?

"""
query_prompt_one_shot_output = """
{"named_entities": ["First for Women", "Arthur's Magazine"]}
"""

# Prompt mẫu cho câu hỏi thực tế
query_prompt_template = """
Question: {}

"""


class LLMNERModel(BaseNERModel):
    """Mô hình nhận dạng thực thể có tên (NER) sử dụng các mô hình ngôn ngữ lớn (LLM).

    Lớp này triển khai quá trình trích xuất thực thể dựa trên các mô hình ngôn ngữ (OpenAI, Together, Ollama, llama.cpp)
    thông qua giao diện Langchain. Nhận văn bản đầu vào và trả về danh sách các thực thể đã trích xuất.

    Tham số:
        llm_api (Literal["openai", "nvidia", "together", "ollama", "llama.cpp"]): Backend mô hình LLM cần sử dụng. Mặc định là "openai".
        model_name (str): Tên mô hình cụ thể cần dùng. Mặc định là "gpt-4o-mini".
        max_tokens (int): Số lượng token tối đa trong phản hồi. Mặc định là 1024.

    Phương thức:
        __call__: Trích xuất thực thể từ văn bản đầu vào.

    Ngoại lệ:
        Exception: Nếu có lỗi xảy ra trong quá trình trích xuất hoặc xử lý thực thể.
    """

    def __init__(
        self,
        llm_api: Literal[
            "openai", "nvidia", "together", "ollama", "llama.cpp"
        ] = "openai",
        model_name: str = "gpt-4o-mini",
        max_tokens: int = 1024,
    ):
        """
        Khởi tạo mô hình NER dựa trên LLM.

        Tham số:
            llm_api (Literal): Nhà cung cấp mô hình LLM. Mặc định: "openai".
            model_name (str): Tên mô hình ngôn ngữ cụ thể. Mặc định: "gpt-4o-mini".
            max_tokens (int): Số token tối đa trong đầu ra của mô hình. Mặc định: 1024.
        """
        self.llm_api = llm_api
        self.model_name = model_name
        self.max_tokens = max_tokens

        self.client = init_langchain_model(llm_api, model_name)

    def __call__(self, text: str) -> list:
        """
        Xử lý văn bản đầu vào để trích xuất các thực thể có tên (named entities) bằng các mô hình ngôn ngữ.

        Phương thức này thực hiện trích xuất thực thể bằng các mô hình hội thoại như OpenAI, Ollama hoặc LlamaCpp,
        có hỗ trợ định dạng phản hồi JSON khi cần.

        Tham số:
            text (str): Văn bản đầu vào cần trích xuất thực thể.

        Trả về:
            list: Danh sách các thực thể có tên sau khi xử lý. Trả về danh sách rỗng nếu có lỗi xảy ra.

        Ví dụ:
            >>> ner_model = NERModel()
            >>> entities = ner_model("Văn bản chứa các thực thể cần trích xuất")
            >>> print(entities)
            ['Thực thể 1', 'Thực thể 2']
        """
        query_ner_prompts = ChatPromptTemplate.from_messages(
            [
                SystemMessage("Bạn là một hệ thống trích xuất thực thể hiệu quả."),
                HumanMessage(query_prompt_one_shot_input),
                AIMessage(query_prompt_one_shot_output),
                HumanMessage(query_prompt_template.format(text)),
            ]
        )
        query_ner_messages = query_ner_prompts.format_prompt()

        json_mode = False
        if isinstance(self.client, ChatOpenAI):  # Nếu dùng OpenAI, có thể dùng JSON mode
            chat_completion = self.client.invoke(
                query_ner_messages.to_messages(),
                temperature=0,
                max_tokens=self.max_tokens,
                stop=["\n\n"],
                response_format={"type": "json_object"},
            )
            response_content = chat_completion.content
            chat_completion.response_metadata["token_usage"]["total_tokens"]
            json_mode = True
        elif isinstance(self.client, ChatOllama) or isinstance(
            self.client, ChatLlamaCpp
        ):
            response_content = self.client.invoke(query_ner_messages.to_messages())
            response_content = extract_json_dict(response_content)
            len(response_content.split())
        else:  # Các mô hình khác không hỗ trợ JSON mode
            chat_completion = self.client.invoke(
                query_ner_messages.to_messages(),
                temperature=0,
                max_tokens=self.max_tokens,
                stop=["\n\n"],
            )
            response_content = chat_completion.content
            response_content = extract_json_dict(response_content)
            chat_completion.response_metadata["token_usage"]["total_tokens"]

        if not json_mode:
            try:
                assert "named_entities" in response_content
                response_content = str(response_content)
            except Exception as e:
                print("Lỗi khi kiểm tra định dạng JSON phản hồi:", e)
                response_content = {"named_entities": []}

        try:
            ner_list = eval(response_content)["named_entities"]
            query_ner_list = [processing_phrases(ner) for ner in ner_list]
            return query_ner_list
        except Exception as e:
            logger.error(f"Lỗi khi trích xuất thực thể có tên: {e}")
            return []
