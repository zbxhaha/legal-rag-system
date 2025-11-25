import glob
import json
import os
import re


class CorpusPreprocessor:
    """语料库预处理器"""

    def __init__(self, input_dir, output_dir):
        self.input_dir = input_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def preprocess_all_files(self):
        """预处理所有文件"""
        json_files = glob.glob(os.path.join(self.input_dir, "*.json"))
        print(f"找到 {len(json_files)} 个JSON文件")

        total_objects = 0
        for json_file in json_files:
            count = self.preprocess_single_file(json_file)
            total_objects += count
            print(f"处理完成: {os.path.basename(json_file)} -> {count} 个对象")

        print(f"\n总计处理: {total_objects} 个JSON对象")
        return total_objects

    def preprocess_single_file(self, input_file):
        """预处理单个文件"""
        filename = os.path.basename(input_file)
        output_file = os.path.join(self.output_dir, f"processed_{filename}")

        print(f"\n处理文件: {filename}")

        # 读取原始文件
        with open(input_file, 'r', encoding='utf-8') as f:
            content = f.read()

        # 解析非标准JSON
        json_objects = self.parse_non_standard_json(content, filename)

        # 验证和清洗数据
        cleaned_objects = self.clean_json_objects(json_objects)

        # 保存为标准JSON数组
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(cleaned_objects, f, ensure_ascii=False, indent=2)

        return len(cleaned_objects)

    def parse_non_standard_json(self, content, filename):
        """解析非标准JSON格式"""
        json_objects = []

        # 按行分割（最常见的格式）
        lines = content.strip().split('\n')
        valid_lines = 0

        for line_num, line in enumerate(lines, 1):
            line = line.strip()
            if not line:
                continue

            try:
                json_obj = json.loads(line)
                json_objects.append(json_obj)
                valid_lines += 1
            except json.JSONDecodeError as e:
                # 尝试修复常见问题
                fixed_line = self.fix_json_line(line)
                try:
                    json_obj = json.loads(fixed_line)
                    json_objects.append(json_obj)
                    valid_lines += 1
                    print(f"  行 {line_num}: 修复后解析成功")
                except:
                    print(f"  行 {line_num}: 解析失败 - {line[:50]}...")
                    continue

        print(f"  成功解析 {valid_lines}/{len(lines)} 行")

        # 如果按行解析失败，尝试其他方法
        if not json_objects:
            json_objects = self.alternative_parse_methods(content)

        return json_objects

    def fix_json_line(self, line):
        """修复JSON行格式"""
        # 修复缺少引号的键
        fixed = re.sub(r'(\w+):', r'"\1":', line)

        # 修复单引号
        fixed = fixed.replace("'", '"')

        # 修复多余的逗号
        fixed = re.sub(r',\s*}', '}', fixed)
        fixed = re.sub(r',\s*]', ']', fixed)

        # 修复布尔值
        fixed = fixed.replace(': True', ': true').replace(': False', ': false')

        return fixed

    def alternative_parse_methods(self, content):
        """备选解析方法"""
        json_objects = []

        # 方法: 查找所有 {...} 模式
        brace_count = 0
        start_index = -1

        for i, char in enumerate(content):
            if char == '{':
                if brace_count == 0:
                    start_index = i
                brace_count += 1
            elif char == '}':
                brace_count -= 1
                if brace_count == 0 and start_index != -1:
                    json_str = content[start_index:i + 1]
                    try:
                        json_obj = json.loads(json_str)
                        json_objects.append(json_obj)
                    except:
                        pass
                    start_index = -1

        return json_objects

    def clean_json_objects(self, json_objects):
        """清洗JSON对象"""
        cleaned = []

        required_fields = ['title', 'contentText']

        for obj in json_objects:
            # 检查必需字段
            if not all(field in obj for field in required_fields):
                continue

            # 清理字段值
            cleaned_obj = {}
            for key, value in obj.items():
                if isinstance(value, str):
                    # 去除多余空白字符
                    cleaned_value = re.sub(r'\s+', ' ', value).strip()
                    cleaned_obj[key] = cleaned_value
                else:
                    cleaned_obj[key] = value

            # 添加缺失的字段默认值
            if 'subTitle' not in cleaned_obj:
                cleaned_obj['subTitle'] = ""
            if 'dataTime' not in cleaned_obj:
                cleaned_obj['dataTime'] = ""
            if 'publishSource' not in cleaned_obj:
                cleaned_obj['publishSource'] = "未知来源"
            if 'introTitle' not in cleaned_obj:
                cleaned_obj['introTitle'] = ""

            cleaned.append(cleaned_obj)

        print(f"  清洗后保留 {len(cleaned)}/{len(json_objects)} 个对象")
        return cleaned


def main():
    """主函数"""
    input_dir = "../datasets/corpus_data"  # 原始数据目录
    output_dir = "../datasets/processed_corpus"  # 处理后的数据目录

    print("开始预处理语料库数据...")

    preprocessor = CorpusPreprocessor(input_dir, output_dir)
    total_objects = preprocessor.preprocess_all_files()

    print(f"\n预处理完成！")
    print(f"输出目录: {output_dir}")
    print(f"总计对象: {total_objects}")

    # 显示处理后的文件列表
    processed_files = glob.glob(os.path.join(output_dir, "*.json"))
    print(f"\n生成文件:")
    for file in processed_files:
        file_size = os.path.getsize(file) / 1024  # KB
        print(f"  {os.path.basename(file)} ({file_size:.1f} KB)")


if __name__ == "__main__":
    main()
