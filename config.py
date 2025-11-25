import os

import torch
from dotenv import load_dotenv

load_dotenv()


class Config:
    # 向量数据库配置
    VECTOR_DB_PATH = "./legal_rag_db"
    EMBEDDING_MODEL = "BAAI/bge-large-zh-v1.5"
    MODEL_CACHE_DIR = "./models"

    # 设备配置
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # LLM配置
    LLM_MODEL = "qwen3-30b-a3b-instruct-2507"
    LLM_API_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    LLM_API_KEY = os.getenv("DASHSCOPE_API_KEY")
    LLM_TEMPERATURE = 0.1
    LLM_MAX_TOKENS = 1500

    # 检索配置
    CHUNK_SIZE = 800
    CHUNK_OVERLAP = 100
    TOP_K = 8

    # 数据路径
    LEGAL_DATA_PATH = "./datasets/legal_data"
    CORPUS_DATA_PATH = "./datasets/processed_corpus"

    # 应用配置
    SERVER_HOST = "0.0.0.0"
    SERVER_PORT = 7860
