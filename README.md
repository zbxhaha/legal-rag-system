# 基于RAG的法律智能问答系统

本仓库实现了一个基于检索增强生成（RAG）技术的法律智能问答系统，支持法律条文查询、案例分析和法律咨询等功能。项目包含完整的数据处理、检索系统、问答引擎和Web界面。

## 项目结构

```bash
legal-rag-system/
├── src/                       # 核心模块
│   ├── __init__.py
│   ├── data_processor.py      # 数据处理器
│   ├── retrieval.py           # 检索系统
│   ├── qa_system.py           # 问答系统
│   └── app.py                 # Web应用
├── datasets/                  # 数据目录
│   ├── legal_data/            # 法律条文数据
│   ├── corpus_data/           # 法律语料库
│   └── processed_corpus/      # 处理后的语料库
├── scripts/                   # 脚本文件
│   ├── run.sh                 # 启动脚本
│   └── preprocess_corpus.py   # 语料库预处理器
├── config.py                  # 配置类
├── main.py                    # 主入口文件
└── requirements.txt           # 依赖包
```

## 依赖安装

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 申请API密钥

系统使用通义千问大模型，需要申请API密钥：
1. 前往[阿里云百炼](https://bailian.console.aliyun.com/)申请API Key
2. 将获取的API Key设置为环境变量：

```bash
export DASHSCOPE_API_KEY="你的API密钥"
```

### 2. 数据预处理

```bash
# 预处理语料库数据
python scripts/preprocess_corpus.py

# 处理所有法律数据（自动调用）
python main.py
```

### 3. 启动系统

```bash
# 方式一：使用启动脚本
bash scripts/run.sh

# 方式二：直接运行
python main.py
```

### 4. 访问Web界面

系统启动后，在浏览器中访问：**`http://localhost:7860`**

## 文件说明

### 核心文件

- **`main.py`**: 系统主入口，负责初始化所有组件并启动Web服务
- **`config.py`**: 系统配置类，包含模型参数、路径配置、API设置等

### 核心模块（**`src/`**）

- **`data_processor.py`**: 数据处理器，负责法律条文和语料库的加载、分类和分块
- **`retrieval.py`**: 检索系统，实现混合检索策略和智能重排序
- **`qa_system.py`**: 问答引擎，基于RAG的法律专业问答生成
- **`app.py`**: Web应用界面，基于Gradio的交互式对话系统

### 数据目录（**`datasets/`**）

- **`legal_data/`**: 存储原始法律条文TXT文件
- **`corpus_data/`**: 存储原始语料库JSON文件
- **`processed_corpus/`**: 存储处理后的语料库JSON文件

### 脚本文件（**`scripts/`**）

- **`run.sh`**: 系统启动脚本
- **`preprocess_corpus.py`**: 语料库预处理器，负责JSON数据的清洗和标准化

## 配置说明

### 模型配置

- **嵌入模型**: **`BAAI/bge-large-zh-v1.5`** - 中文语义理解模型
- **LLM模型**: **`qwen3-30b-a3b-instruct`** - 千问大语言模型
- **设备选择**: 自动检测CUDA，支持GPU加速

### 数据路径

- **法律数据**: **`./datasets/legal_data/`** - 存储法律条文TXT文件
- **原始语料**: **`./datasets/corpus_data/`** - 存储原始JSON语料
- **处理语料**: **`./datasets/processed_corpus/`** - 存储处理后的JSON语料

## 支持的法律领域

- 民法典、劳动法、合同法
- 婚姻法、刑法、消费者权益保护法
- 司法案例、行政法规、指导意见
- 绝大多数中国法律领域

## 重要声明

本系统提供的法律回答仅供参考，不构成正式法律意见。具体案件请咨询专业律师。
