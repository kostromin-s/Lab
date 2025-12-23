import os
from typing import Any

from langchain_community.chat_models import ChatLlamaCpp, ChatOllama
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_openai import ChatOpenAI
from langchain_together import ChatTogether


def init_langchain_model(
    llm: str,
    model_name: str,
    temperature: float = 0.0,
    max_retries: int = 5,
    timeout: int = 60,
    **kwargs: Any,
) -> ChatOpenAI | ChatTogether | ChatOllama | ChatLlamaCpp:
    """
    Khởi tạo một mô hình ngôn ngữ từ thư viện langchain.
    :param llm: Tên mô hình cần sử dụng, ví dụ: 'openai', 'together'
    :param model_name: Tên cụ thể của mô hình, ví dụ: 'gpt-3.5-turbo'
    """
    if llm == "openai":
        # https://python.langchain.com/v0.1/docs/integrations/chat/openai/
        assert model_name.startswith("gpt-")
        return ChatOpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            model=model_name,
            temperature=temperature,
            max_retries=max_retries,
            timeout=timeout,
            **kwargs,
        )
    elif llm == "together":
        return ChatTogether(
            model=model_name,
            temperature=temperature,
            max_retries=max_retries,
            timeout=timeout,
            **kwargs,
        )
    elif llm == "ollama":
        return ChatOllama(
            model=model_name,
            temperature=temperature,
            **kwargs,
        )
    elif llm == "llama.cpp":
        return ChatLlamaCpp(
            model_path=model_name,
            temperature=temperature,
            **kwargs,
        )
    else:
        raise ValueError(f"Không hỗ trợ loại mô hình: {llm}")
