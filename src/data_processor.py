import glob
import json
import os
import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import Config


class DataProcessor:
    """数据处理器"""

    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", "。", "；"]
        )

    def load_legal_documents(self, legal_data_path):
        """加载法条TXT文件"""
        documents = []

        for filename in os.listdir(legal_data_path):
            if filename.endswith('.txt'):
                file_path = os.path.join(legal_data_path, filename)
                law_name = filename.replace('.txt', '')

                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()

                lines = content.strip().split('\n')
                for line_num, line in enumerate(lines):
                    if line.strip() and self.is_valid_article(line):
                        article_details = self.parse_article_details(line, law_name)

                        doc = Document(
                            page_content=line.strip(),
                            metadata={
                                "source": filename,
                                "data_type": "legal_article",
                                "doc_type": "legal_articles",
                                "law_name": law_name,
                                "article_number": article_details["article_number"],
                                "full_law_name": article_details["full_law_name"],
                                "line_number": line_num + 1,
                                "has_explanation": False
                            }
                        )
                        documents.append(doc)

        return documents

    def load_corpus_documents(self, corpus_data_path):
        """加载语料库JSON文件"""
        documents = []

        # 查找所有JSON文件
        json_files = glob.glob(os.path.join(corpus_data_path, "*.json"))

        for json_file in json_files:
            print(f"  正在处理文件: {os.path.basename(json_file)}")

            with open(json_file, 'r', encoding='utf-8') as f:
                try:
                    data = json.load(f)
                except json.JSONDecodeError:
                    print(f"  警告: 无法解析JSON文件 {json_file}")
                    continue

            # 处理JSON数组
            if isinstance(data, list):
                for item in data:
                    docs = self.process_json_item(item, os.path.basename(json_file))
                    if docs:
                        documents.extend(docs)
            else:
                # 处理单个JSON对象
                docs = self.process_json_item(data, os.path.basename(json_file))
                if docs:
                    documents.extend(docs)

        return documents

    def process_json_item(self, item, source_file):
        """处理单个JSON项目"""
        title = item.get('title', '')
        sub_title = item.get('subTitle', '')
        content_text = item.get('contentText', '') or item.get('content', '')
        publish_source = item.get('publishSource', '')
        data_time = item.get('dataTime', '')

        if not content_text:
            return []

        # 构建文档内容
        doc_content = self.build_corpus_content(title, sub_title, content_text, publish_source, data_time)

        # 分割内容
        chunks = self.text_splitter.split_text(doc_content)

        # 为每个块创建文档
        docs = []
        for i, chunk in enumerate(chunks):
            doc_type = self.classify_document_type(title, content_text)

            doc = Document(
                page_content=chunk,
                metadata={
                    "source": source_file,
                    "data_type": "corpus",
                    "doc_type": doc_type,
                    "title": title,
                    "sub_title": sub_title,
                    "publish_source": publish_source,
                    "data_time": data_time,
                    "chunk_id": i,
                    "has_explanation": doc_type in ["judicial_cases", "guidance_documents"]
                }
            )
            docs.append(doc)

        return docs

    def build_corpus_content(self, title, sub_title, content_text, publish_source, data_time):
        """构建语料库文档内容"""
        content_parts = []

        if title:
            content_parts.append(f"标题：{title}")
        if sub_title:
            content_parts.append(f"副标题：{sub_title}")
        if publish_source:
            content_parts.append(f"发布来源：{publish_source}")
        if data_time:
            content_parts.append(f"发布时间：{data_time}")

        content_parts.append("")
        content_parts.append(content_text)

        return "\n".join(content_parts)

    def classify_document_type(self, title, content_text):
        """分类文档类型"""
        if not content_text:
            return "unknown"

        text = (title + content_text).lower()

        # 法条特征
        if re.search(r'《[^》]+》第[^条]+条', text):
            return "legal_articles"

        # 案例特征
        if any(keyword in text for keyword in ['案例', '判例', '判决', '裁判', '法院', '被告人', '原告', '被告']):
            return "judicial_cases"

        # 法规特征
        if any(keyword in text for keyword in ['规定', '办法', '条例', '管理', '规则', '实施细则']):
            return "regulations"

        # 指导意见特征
        if any(keyword in text for keyword in ['意见', '指导', '解释', '批复', '答复', '通知']):
            return "guidance_documents"

        # 通知公告特征
        if any(keyword in text for keyword in ['通知', '公告', '通报', '公示']):
            return "notices"

        return "other_documents"

    def is_valid_article(self, text):
        """验证是否为有效的法律条文格式"""
        pattern = r'《[^》]+》第[^条]+条'
        return re.search(pattern, text) is not None

    def parse_article_details(self, text, file_law_name):
        """解析条文信息"""
        pattern = r'《([^》]+)》第([^条]+)条[，、]?\s*(.*)'
        match = re.search(pattern, text)

        if match:
            full_law_name = match.group(1)
            article_number = match.group(2)
            content = match.group(3) if match.group(3) else text
        else:
            full_law_name = file_law_name
            article_number = self.extract_article_number_fallback(text)
            content = text

        return {
            "full_law_name": full_law_name,
            "article_number": article_number,
            "content": content
        }

    def extract_article_number_fallback(self, text):
        """备用条文编号提取"""
        match = re.search(r'第([^条]+)条', text)
        return match.group(1) if match else "未知"

    def process_all_data(self):
        """处理所有数据"""
        print("  开始处理法律数据...")

        # 处理法条数据
        legal_docs = self.load_legal_documents(Config.LEGAL_DATA_PATH)
        print(f"  加载法条数据: {len(legal_docs)} 个文档")

        # 处理语料库数据
        corpus_docs = self.load_corpus_documents(Config.CORPUS_DATA_PATH)
        print(f"  加载语料库数据: {len(corpus_docs)} 个文档")

        all_documents = legal_docs + corpus_docs

        # 统计信息
        self.print_statistics(all_documents)

        return all_documents

    def print_statistics(self, documents):
        """打印统计信息"""
        data_type_count = {}
        doc_type_count = {}

        for doc in documents:
            if hasattr(doc, 'metadata'):
                data_type = doc.metadata.get("data_type", "unknown")
                doc_type = doc.metadata.get("doc_type", "unknown")

                data_type_count[data_type] = data_type_count.get(data_type, 0) + 1
                doc_type_count[doc_type] = doc_type_count.get(doc_type, 0) + 1

        print("  数据统计:")
        print("    数据类型分布:")
        for data_type, count in data_type_count.items():
            print(f"    {data_type}: {count} 个文档")

        print("    文档类型分布:")
        for doc_type, count in doc_type_count.items():
            print(f"    {doc_type}: {count} 个文档")
