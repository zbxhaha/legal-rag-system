from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from config import Config


class LegalQASystem:
    """法律问答系统"""

    def __init__(self):
        self.llm = None
        self.prompt_template = None
        self.rag_chain = None

        self.setup_llm()
        self.setup_prompt_template()
        self.setup_rag_chain()

    def setup_llm(self):
        """设置大语言模型"""
        self.llm = ChatOpenAI(
            model=Config.LLM_MODEL,
            openai_api_base=Config.LLM_API_BASE,
            openai_api_key=Config.LLM_API_KEY,
            temperature=Config.LLM_TEMPERATURE,
            max_tokens=Config.LLM_MAX_TOKENS
        )

    def setup_prompt_template(self):
        """设置法律解释专用提示词模板"""
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", """你是一名专业的法律AI助手，专注于提供准确、清晰的法律解释。

    请严格按照以下结构和格式要求组织回答：

    ## 法律依据
    完整引用相关法律条文内容，确保条文准确无误。每条法律依据单独列出，包含法律名称、条号和完整条文内容。

    ## 条文释义
    对上述法律条文进行专业解读，说明其法律含义、适用条件和法律效果。

    ## 实际应用
    结合司法实践说明该条文在具体案件中的适用情况，包括相关的判断标准和注意事项。

    ## 要点解析
    用清晰易懂的语言解释法律概念的核心要点，重点说明对普通人的实际意义和影响。

    ## 风险提示
    指出在实际应用中需要特别注意的法律风险和常见问题。

    格式规范：
    1. 严格使用##作为标题标记
    2. 每个标题单独占一行
    3. 标题与内容之间不空行
    4. 不同标题的章节之间用一个空行分隔
    5. 法律条文引用必须完整准确
    6. 关键概念和重要信息使用**加粗**强调
    7. 内容表达专业严谨，避免过度口语化

    相关数据：
    {context}

    用户问题：
    {question}

    请严格按照上述格式要求提供专业准确的法律解释：""")
        ])

    def setup_rag_chain(self):
        """设置RAG处理链"""
        self.rag_chain = (
                {
                    "context": lambda x: x["retriever"](x["question"]),
                    "question": lambda x: x["question"]
                }
                | self.prompt_template
                | self.llm
                | StrOutputParser()
        )

    def format_context(self, documents):
        """格式化上下文"""
        if not documents:
            return "暂无相关法律资料"

        context_parts = ["相关法律资料："]

        for i, doc in enumerate(documents, 1):
            data_type = doc.metadata.get("data_type", "unknown")
            doc_type = doc.metadata.get("doc_type", "unknown")
            source = doc.metadata.get("source", "未知来源")

            # 根据数据类型和文档类型使用不同的标签
            if data_type == "legal_article" or doc_type == "legal_articles":
                law_name = doc.metadata.get("law_name", "未知法律")
                article_num = doc.metadata.get("article_number", "未知")
                context_parts.append(
                    f"{i}. 【法律条文】{law_name}第{article_num}条\n"
                    f"   内容：{doc.page_content}"
                )
            elif doc_type == "judicial_cases":
                title = doc.metadata.get("title", "未知案例")
                context_parts.append(
                    f"{i}. 【参考案例】{title}\n"
                    f"   内容：{doc.page_content}"
                )
            elif doc_type == "guidance_documents":
                title = doc.metadata.get("title", "未知文件")
                context_parts.append(
                    f"{i}. 【指导意见】{title}\n"
                    f"   内容：{doc.page_content}"
                )
            elif doc_type == "regulations":
                title = doc.metadata.get("title", "未知法规")
                context_parts.append(
                    f"{i}. 【相关规定】{title}\n"
                    f"   内容：{doc.page_content}"
                )
            else:
                title = doc.metadata.get("title", "其他资料")
                context_parts.append(
                    f"{i}. 【其他资料】{title}\n"
                    f"   内容：{doc.page_content}"
                )

        return "\n\n".join(context_parts)

    def answer_question(self, question, retriever_func):
        """回答问题"""
        import time

        print(f"  正在检索相关问题: {question}")

        # 检索阶段计时
        retrieve_start = time.time()
        relevant_docs = retriever_func(question)
        retrieve_time = time.time() - retrieve_start

        if not relevant_docs:
            return self._handle_no_results(question), []

        print(f"  使用 {len(relevant_docs)} 条最相关文档生成回答")

        # 生成回答计时
        generate_start = time.time()
        try:
            context = self.format_context(relevant_docs)
            response = self.rag_chain.invoke({
                "retriever": lambda x: context,
                "question": question
            })
            generate_time = time.time() - generate_start

            # 输出耗时分析
            total_time = retrieve_time + generate_time
            print(f"  检索耗时: {retrieve_time:.2f}s | 生成耗时: {generate_time:.2f}s | 总计: {total_time:.2f}s")
            print(f"  耗时分布: 检索{retrieve_time / total_time * 100:.1f}% | 生成{generate_time / total_time * 100:.1f}%\n")

            return response, relevant_docs

        except Exception as e:
            print(f"  生成回答时出错: {e}")
            return f"生成回答时出现错误: {str(e)}", relevant_docs

    def _handle_no_results(self, question):
        """处理无结果情况"""
        return f"""未找到与"{question}"直接相关的法律条文或案例。

    建议：
    1. 尝试使用更具体的法律术语
    2. 明确提及具体法律名称，如"民法典"、"劳动法"等  
    3. 查询具体条文，如"劳动合同法第三十八条"
    4. 如需详细法律咨询，建议联系专业律师
    """
