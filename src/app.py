import datetime

import gradio as gr


class LegalApp:
    def __init__(self, retrieval_system, qa_system):
        self.retrieval_system = retrieval_system
        self.qa_system = qa_system
        self.chat_history = []

    def retrieve_function(self, query):
        return self.retrieval_system.hybrid_retrieve(query, top_k=5)

    def chat_interface(self, message, history):
        start_time = datetime.datetime.now()

        response, source_docs = self.qa_system.answer_question(
            message, self.retrieve_function
        )

        end_time = datetime.datetime.now()
        processing_time = (end_time - start_time).total_seconds()

        formatted_response = f"{response}\n\n"
        if source_docs:
            formatted_response += "参考来源：\n"
            for i, doc in enumerate(source_docs, 1):
                source = doc.metadata.get("source", "未知")
                formatted_response += f"{i}. {source}\n"

        formatted_response += f"\n处理时间：{processing_time:.2f}秒"

        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": formatted_response})

        return history

    def launch_app(self):
        with gr.Blocks(title="法律智能问答系统", theme=gr.themes.Soft()) as demo:
            gr.Markdown("# 法律智能问答系统")
            gr.Markdown("基于RAG技术的中国法律条文问答助手")

            with gr.Row():
                with gr.Column(scale=4):
                    chatbot = gr.Chatbot(
                        label="法律咨询对话",
                        height=450,
                        show_copy_button=True,
                        type="messages"
                    )
                    with gr.Row():
                        msg = gr.Textbox(
                            label="输入您的法律问题",
                            placeholder="例如：劳动合同解除需要支付经济补偿金吗？",
                            scale=4
                        )
                        submit_btn = gr.Button("发送", variant="primary", scale=1)

                with gr.Column(scale=1):
                    gr.Markdown("### 系统信息")
                    gr.Markdown("**使用提示**：问题描述越具体详细，获得的回答越准确有用")
                    gr.Markdown("**支持范围**：涵盖民法典、劳动法、合同法、婚姻法、刑法、消费者权益保护法等绝大多数法律领域")
                    gr.Markdown("**回答格式**：提供法律依据、条文解释、实际应用和风险提示的完整分析")
                    gr.Markdown("**重要声明**：本系统回答仅供参考，不构成正式法律意见，具体案件请咨询专业律师")

                    gr.Examples(
                        examples=[
                            "公司拖欠工资应该怎么维权？",
                            "买到假货怎么索赔？",
                            "邻居违章搭建影响采光怎么办？",
                            "个人信息被泄露怎么维权？",
                            "房东突然要卖房，要我马上搬走，我该怎么办？"
                        ],
                        inputs=msg
                    )

            submit_btn.click(
                self.chat_interface,
                inputs=[msg, chatbot],
                outputs=[chatbot]
            ).then(
                lambda: "",
                None,
                msg
            )

            msg.submit(
                self.chat_interface,
                inputs=[msg, chatbot],
                outputs=[chatbot]
            ).then(
                lambda: "",
                None,
                msg
            )

        return demo
