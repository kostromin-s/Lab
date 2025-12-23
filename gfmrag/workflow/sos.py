import logging
import hydra
from omegaconf import DictConfig, OmegaConf
from hydra.utils import instantiate
from gfmrag import GFMRetriever
from gfmrag.prompt_builder import QAPromptBuilder

import gradio as gr

logger = logging.getLogger(__name__)

@hydra.main(
    config_path="config", config_name="stage3_qa_ircot_inference", version_base=None
)
def main(cfg: DictConfig):
    logger.info(f"Loaded config:\n{OmegaConf.to_yaml(cfg)}")

    # Khởi tạo các thành phần từ config
    retriever = GFMRetriever.from_config(cfg)
    llm = instantiate(cfg.llm)
    qa_prompt_builder = QAPromptBuilder(cfg.qa_prompt)

    # Hàm xử lý chatbot
    def chatbot_core(message, history):
        try:
            docs = retriever.retrieve(message, top_k=5)
            prompt = qa_prompt_builder.build_input_prompt(message, docs)
            answer = llm.generate_sentence(prompt)
            return answer
        except Exception as e:
            return f"⚠️ Lỗi: {str(e)}"

    # Giao diện Gradio
    with gr.Blocks() as demo:
        gr.Markdown("## 🤖 Chatbot RAG từ tài liệu")
        chatbot = gr.Chatbot()
        msg = gr.Textbox(label="Nhập câu hỏi", placeholder="Ví dụ: Ai là tổng thống Pháp?")

        def respond(message, history):
            response = chatbot_core(message, history)
            history = history + [[message, response]]
            return history, ""

        msg.submit(respond, [msg, chatbot], [chatbot, msg])

    demo.launch(share=True)

if __name__ == "__main__":
    main()
