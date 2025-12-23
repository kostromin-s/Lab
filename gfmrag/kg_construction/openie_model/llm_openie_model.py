# Adapted from: https://github.com/OSU-NLP-Group/HippoRAG/blob/main/src/openie_with_retrieval_option_parallel.py
import json
import logging
from itertools import chain
from typing import Literal

import numpy as np
from langchain_community.chat_models import ChatLlamaCpp, ChatOllama
from langchain_openai import ChatOpenAI

from gfmrag.kg_construction.langchain_util import init_langchain_model
from gfmrag.kg_construction.openie_extraction_instructions import (
    ner_prompts,
    openie_post_ner_prompts,
)
from gfmrag.kg_construction.utils import extract_json_dict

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

logger = logging.getLogger(__name__)
logging.getLogger("openai").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.ERROR)

class LLMOPENIEModel(BaseOPENIEModel):
    """
    Lớp thực hiện Trích xuất Thông tin Mở (OpenIE) bằng cách sử dụng các Mô hình Ngôn ngữ Lớn (LLM).

    Lớp này triển khai chức năng OpenIE bằng cách thực hiện nhận dạng thực thể có tên (NER)
    và trích xuất quan hệ (triples) thông qua các backend LLM như OpenAI, Together, Ollama hoặc llama.cpp.

    Tham số:
        llm_api (Literal["openai", "together", "ollama", "llama.cpp"]): Backend của LLM cần sử dụng.
            Mặc định là "openai".
        model_name (str): Tên mô hình cụ thể cần sử dụng. Mặc định là "gpt-4o-mini".
        max_ner_tokens (int): Số lượng token tối đa cho đầu ra NER. Mặc định là 1024.
        max_triples_tokens (int): Số lượng token tối đa cho đầu ra trích xuất quan hệ. Mặc định là 4096.

    Thuộc tính:
        llm_api: Tên backend LLM đang sử dụng.
        model_name: Tên mô hình ngôn ngữ.
        max_ner_tokens: Giới hạn token cho NER.
        max_triples_tokens: Giới hạn token cho trích xuất triples.
        client: Phiên bản client của mô hình đã khởi tạo.

    Phương thức:
        ner: Thực hiện nhận dạng thực thể có tên trên văn bản đầu vào.
        openie_post_ner_extract: Trích xuất bộ ba quan hệ từ văn bản, sử dụng thông tin thực thể đã nhận dạng.
        __call__: Thực hiện toàn bộ pipeline OpenIE.

    Ví dụ:
        >>> openie_model = LLMOPENIEModel()
        >>> result = openie_model("Emmanuel Macron is the president of France")
        >>> print(result)
        {
            'passage': 'Emmanuel Macron is the president of France',
            'extracted_entities': ['Emmanuel Macron', 'France'],
            'extracted_triples': [['Emmanuel Macron', 'president of', 'France']]
        }
    """

    def __init__(
        self,
        llm_api: Literal[
            "openai", "nvidia", "together", "ollama", "llama.cpp"
        ] = "openai",
        model_name: str = "gpt-4o-mini",
        max_ner_tokens: int = 1024,
        max_triples_tokens: int = 4096,
    ):
        self.llm_api = llm_api
        self.model_name = model_name
        self.max_ner_tokens = max_ner_tokens
        self.max_triples_tokens = max_triples_tokens

        self.client = init_langchain_model(llm_api, model_name)

    def ner(self, text: str) -> list:
        """
        Thực hiện nhận dạng thực thể có tên (NER) trên văn bản đầu vào bằng các mô hình LLM khác nhau.

        Tham số:
            text (str): Văn bản đầu vào để trích xuất thực thể.

        Trả về:
            list: Danh sách các thực thể đã được trích xuất. Trả về danh sách rỗng nếu xảy ra lỗi.
        """
        ner_messages = ner_prompts.format_prompt(user_input=text)

        try:
            if isinstance(self.client, ChatOpenAI):
                chat_completion = self.client.invoke(
                    ner_messages.to_messages(),
                    temperature=0,
                    max_tokens=self.max_ner_tokens,
                    stop=["\n\n"],
                    response_format={"type": "json_object"},
                )
                response_content = chat_completion.content
                response_content = eval(response_content)
            elif isinstance(self.client, (ChatOllama, ChatLlamaCpp)):
                response_content = self.client.invoke(ner_messages.to_messages()).content
                response_content = extract_json_dict(response_content)
            else:
                chat_completion = self.client.invoke(ner_messages.to_messages(), temperature=0)
                response_content = chat_completion.content
                response_content = extract_json_dict(response_content)

            if "named_entities" not in response_content:
                response_content = []
            else:
                response_content = response_content["named_entities"]

        except Exception as e:
            logger.error(f"Lỗi khi trích xuất thực thể: {e}")
            response_content = []

        return response_content

    def openie_post_ner_extract(self, text: str, entities: list) -> str:
        """
        Trích xuất bộ ba quan hệ (triples) từ văn bản sử dụng LLM, dựa trên danh sách thực thể đã nhận dạng.

        Tham số:
            text (str): Văn bản đầu vào.
            entities (list): Danh sách các thực thể đã nhận dạng trước đó.

        Trả về:
            str: Chuỗi JSON chứa danh sách bộ ba quan hệ. Trả về "{}" nếu xảy ra lỗi.
        """
        named_entity_json = {"named_entities": entities}
        openie_messages = openie_post_ner_prompts.format_prompt(
            passage=text, named_entity_json=json.dumps(named_entity_json)
        )
        try:
            if isinstance(self.client, ChatOpenAI):
                chat_completion = self.client.invoke(
                    openie_messages.to_messages(),
                    temperature=0,
                    max_tokens=self.max_triples_tokens,
                    response_format={"type": "json_object"},
                )
                response_content = chat_completion.content
            elif isinstance(self.client, (ChatOllama, ChatLlamaCpp)):
                response_content = self.client.invoke(openie_messages.to_messages()).content
                response_content = extract_json_dict(response_content)
                response_content = str(response_content)
            else:
                chat_completion = self.client.invoke(
                    openie_messages.to_messages(),
                    temperature=0,
                    max_tokens=self.max_triples_tokens,
                )
                response_content = chat_completion.content
                response_content = extract_json_dict(response_content)
                response_content = str(response_content)
        except Exception as e:
            logger.error(f"Lỗi khi trích xuất OpenIE: {e}")
            response_content = "{}"

        return response_content

    def __call__(self, text: str) -> dict:
        """
        Thực hiện trích xuất thông tin mở (OpenIE) trên văn bản đầu vào.

        Tham số:
            text (str): Văn bản cần xử lý.

        Trả về:
            dict: Một dictionary gồm các trường:
                - passage (str): Văn bản gốc.
                - extracted_entities (list): Danh sách thực thể được trích xuất.
                - extracted_triples (list): Danh sách các bộ ba quan hệ được trích xuất.
        """
        res = {"passage": text, "extracted_entities": [], "extracted_triples": []}

        doc_entities = self.ner(text)
        try:
            doc_entities = list(np.unique(doc_entities))
        except Exception as e:
            logger.error(f"Kết quả trả về chứa danh sách lồng nhau: {e}")
            doc_entities = list(np.unique(list(chain.from_iterable(doc_entities))))

        if not doc_entities:
            logger.warning("Không trích xuất được thực thể nào. Mô hình có thể không làm theo hướng dẫn.")

        triples = self.openie_post_ner_extract(text, doc_entities)
        res["extracted_entities"] = doc_entities
        try:
            res["extracted_triples"] = eval(triples)["triples"]
        except Exception:
            logger.error(f"Lỗi khi phân tích cú pháp triples: {triples}")

        return res