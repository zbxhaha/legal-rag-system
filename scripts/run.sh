#!/bin/bash

cd ..

# 安装依赖
pip install -r requirements.txt

# 预处理语料库数据
python scripts/preprocess_corpus.py

# 启动系统
python main.py
