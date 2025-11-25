import os
import re
from typing import List, Tuple

import jieba
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi
from tqdm import tqdm

from config import Config


class LegalRetrievalSystem:
    """法律检索系统"""

    def __init__(self, documents):
        self.documents = documents
        self.vector_store = None
        self.embeddings = None
        self.vector_retriever = None
        self.corpus = None
        self.tokenized_corpus = None
        self.bm25 = None
        self.law_name_index = None
        self.article_index = None
        self.doc_type_index = None

        self.setup_embeddings()
        self.setup_vector_store()
        self.setup_bm25()
        self.setup_legal_index()
        self.setup_doc_type_index()

    def setup_embeddings(self):
        """设置嵌入模型"""
        os.makedirs(Config.MODEL_CACHE_DIR, exist_ok=True)

        self.embeddings = HuggingFaceEmbeddings(
            model_name=Config.EMBEDDING_MODEL,
            model_kwargs={
                'device': Config.DEVICE,
                'trust_remote_code': True,
                'local_files_only': True
            },
            cache_folder=Config.MODEL_CACHE_DIR
        )

    def setup_vector_store(self):
        """设置向量数据库"""
        # 检查是否已存在向量数据库
        if os.path.exists(Config.VECTOR_DB_PATH) and os.listdir(Config.VECTOR_DB_PATH):
            self.vector_store = Chroma(
                persist_directory=Config.VECTOR_DB_PATH,
                embedding_function=self.embeddings
            )
            print("  从现有向量数据库加载")
        else:
            print("  开始构建向量数据库...")
            with tqdm(total=len(self.documents), desc="  处理文档") as pbar:
                batch_size = 100
                for i in range(0, len(self.documents), batch_size):
                    batch_docs = self.documents[i:i + batch_size]
                    if i == 0:
                        self.vector_store = Chroma.from_documents(
                            documents=batch_docs,
                            embedding=self.embeddings,
                            persist_directory=Config.VECTOR_DB_PATH
                        )
                    else:
                        self.vector_store.add_documents(batch_docs)
                    pbar.update(len(batch_docs))

            print("  向量数据库构建完成")

        self.vector_retriever = self.vector_store.as_retriever(
            search_kwargs={"k": Config.TOP_K}
        )

    def setup_bm25(self):
        """设置BM25检索器"""
        self.corpus = [doc.page_content for doc in self.documents]
        self.tokenized_corpus = [list(jieba.cut(doc)) for doc in self.corpus]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def setup_legal_index(self):
        """建立法律索引"""
        self.law_name_index = {}
        self.article_index = {}

        for doc in self.documents:
            # 只处理法条数据
            if doc.metadata.get("data_type") == "legal_article":
                law_name = doc.metadata.get("law_name", "")
                article_id = doc.metadata.get("article_id", "")

                if law_name and law_name not in self.law_name_index:
                    self.law_name_index[law_name] = []
                if law_name:
                    self.law_name_index[law_name].append(doc)

                if article_id:
                    self.article_index[article_id] = doc

    def setup_doc_type_index(self):
        """建立文档类型索引"""
        self.doc_type_index = {}

        for doc in self.documents:
            doc_type = doc.metadata.get("doc_type", "other_documents")
            if doc_type not in self.doc_type_index:
                self.doc_type_index[doc_type] = []
            self.doc_type_index[doc_type].append(doc)

    def bm25_retrieve(self, query: str, k: int = 5) -> List[Tuple[Document, float]]:
        """BM25关键词检索"""
        tokenized_query = list(jieba.cut(query))
        scores = self.bm25.get_scores(tokenized_query)

        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((self.documents[idx], scores[idx]))

        return results

    def exact_law_retrieve(self, query: str) -> List[Document]:
        """精确法律名称检索"""
        results = []
        for law_name in self.law_name_index.keys():
            if law_name in query:
                results.extend(self.law_name_index[law_name])
        return results

    def exact_article_retrieve(self, query: str) -> List[Document]:
        """精确条文检索"""
        results = []
        article_matches = re.findall(r'第([^条]+)条', query)

        for article_num in article_matches:
            for article_id, doc in self.article_index.items():
                if article_num in article_id:
                    results.append(doc)

        return results

    def retrieve_by_doc_type(self, query: str, doc_type: str) -> List[Document]:
        """按文档类型检索"""
        if doc_type not in self.doc_type_index:
            return []

        type_docs = self.doc_type_index[doc_type]
        if not type_docs:
            return []

        # 在特定类型文档中使用BM25检索
        corpus = [doc.page_content for doc in type_docs]
        tokenized_corpus = [list(jieba.cut(doc)) for doc in corpus]
        bm25 = BM25Okapi(tokenized_corpus)

        tokenized_query = list(jieba.cut(query))
        scores = bm25.get_scores(tokenized_query)

        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:3]

        return [type_docs[i] for i in top_indices if scores[i] > 0]

    def hybrid_retrieve(self, query: str, top_k: int = None) -> List[Document]:
        """混合检索 - 支持法条和语料库"""
        if top_k is None:
            top_k = Config.TOP_K

        all_results = []

        # 精确法条检索
        exact_articles = self.exact_article_retrieve(query)
        all_results.extend(exact_articles)

        # 精确法律名称检索
        exact_laws = self.exact_law_retrieve(query)
        all_results.extend(exact_laws)

        # 案例检索
        if any(keyword in query for keyword in ['案例', '判例', '实际', '怎么判', '如何判', '法院']):
            case_results = self.retrieve_by_doc_type(query, "judicial_cases")
            all_results.extend(case_results)

        # 指导意见检索
        if any(keyword in query for keyword in ['解释', '理解', '说明', '含义', '意见', '指导']):
            guidance_results = self.retrieve_by_doc_type(query, "guidance_documents")
            all_results.extend(guidance_results)

        # 法规检索
        if any(keyword in query for keyword in ['规定', '条例', '办法']):
            regulation_results = self.retrieve_by_doc_type(query, "regulations")
            all_results.extend(regulation_results)

        # 向量检索
        if len(all_results) < top_k:
            vector_results = self.vector_retriever.invoke(query)
            all_results.extend(vector_results)

        # 关键词检索
        if len(all_results) < top_k:
            bm25_results = self.bm25_retrieve(query, k=top_k)
            bm25_docs = [doc for doc, score in bm25_results]
            all_results.extend(bm25_docs)

        return self.explanation_aware_rerank(all_results, query, top_k)

    def explanation_aware_rerank(self, documents: List[Document], query: str, top_k: int):
        """解释感知的重排序"""
        scored_docs = []

        for doc in documents:
            score = self.calculate_relevance_score(doc, query)

            # 对有解释的内容大幅加分
            if doc.metadata.get("has_explanation", False):
                score += 3.0

            # 对案例和指导意见额外加分
            doc_type = doc.metadata.get("doc_type", "")
            if doc_type in ["judicial_cases", "guidance_documents"]:
                score += 2.0

            # 对语料库数据适当加分
            data_type = doc.metadata.get("data_type", "")
            if data_type == "corpus":
                score += 1.0

            scored_docs.append((doc, score))

        # 按分数排序
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, score in scored_docs[:top_k]]

    def deduplicate_and_rank(self, documents: List[Document], top_k: int) -> List[Document]:
        """结果去重排序"""
        seen_content = set()
        unique_docs = []

        for doc in documents:
            content_hash = hash(doc.page_content)
            if content_hash not in seen_content:
                seen_content.add(content_hash)
                unique_docs.append(doc)

        unique_docs.sort(key=lambda x: self.calculate_relevance_score(x, ""))
        return unique_docs[:top_k]

    def calculate_relevance_score(self, doc: Document, query: str) -> float:
        """计算相关性分数"""
        score = 0.0

        # 法条数据的相关性计算
        if doc.metadata.get("data_type") == "legal_article":
            law_name = doc.metadata.get("law_name", "")
            if law_name and law_name in query:
                score += 2.0

            article_num = doc.metadata.get("article_number", "")
            if article_num and f"第{article_num}条" in query:
                score += 3.0

        # 内容长度惩罚
        content_length = len(doc.page_content)
        length_penalty = min(1.0, 200 / content_length)
        score *= length_penalty

        return score
