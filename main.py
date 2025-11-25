from config import Config
from src.app import LegalApp
from src.data_processor import DataProcessor
from src.qa_system import LegalQASystem
from src.retrieval import LegalRetrievalSystem


def main():
    print("开始初始化法律问答系统...")

    print("正在处理法律文档...")
    processor = DataProcessor()
    documents = processor.process_all_data()

    print("正在构建检索系统...")
    retrieval_system = LegalRetrievalSystem(documents)

    print("正在初始化问答系统...")
    qa_system = LegalQASystem()

    print("正在启动Web界面...")
    app = LegalApp(retrieval_system, qa_system)
    demo = app.launch_app()

    demo.launch(
        server_name=Config.SERVER_HOST,
        server_port=Config.SERVER_PORT,
        share=False
    )


if __name__ == "__main__":
    main()
