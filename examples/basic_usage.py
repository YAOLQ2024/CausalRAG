"""
CausalRAG 基础使用示例

本示例展示如何：
1. 初始化 CausalRAG 管道
2. 索引文档集合（索引一组包含因果关系的文档）
3. 查询系统
4. 保存和加载索引
"""

import os
import sys
from pathlib import Path
import logging

# 将项目根目录添加到 Python 路径
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# 设置日志以查看详细信息
logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(name)s - %(message)s')

from causalrag import CausalRAGPipeline

# 包含因果关系的示例文档
documents = [
    "Climate change causes rising sea levels, which leads to coastal flooding.",
     # 气候变化导致海平面上升，进而导致沿海洪水
    "Deforestation reduces carbon capture, increasing atmospheric CO2.",
    # 森林砍伐减少碳捕获，增加大气中的二氧化碳
    "Higher CO2 levels accelerate global warming, exacerbating climate change.",
    # 更高的二氧化碳水平加速全球变暖，加剧气候变化
    "Coastal flooding damages infrastructure and causes population displacement.",
    # 沿海洪水破坏基础设施并导致人口流离失所
    "Climate policies aim to reduce emissions, thereby mitigating climate change effects."
    # 气候政策旨在减少排放，从而缓解气候变化的影响
]

def main():
    # 初始化管道
    # 注意：默认 use_llm_extraction=False，只使用规则提取（更快、更省钱）
    # 如果需要更全面的因果关系提取，可以设置 use_llm_extraction=True（会增加 API 调用和延迟）
    pipeline = CausalRAGPipeline(
        model_name="deepseek-ai/DeepSeek-V3.2-Exp",
        aggressive_normalization=True,
        extended_stopwords=True,
        use_llm_extraction=False  # 设置为 True 可启用 LLM 辅助提取
    )
    print("管道初始化完成")

    # 索引文档
    print("正在索引文档...")
    result = pipeline.index(documents)
    print(f"已索引 {len(documents)} 个包含因果关系的文档")

    # 保存索引（可选）
    save_dir = "causalrag_index"
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"\n正在保存索引到 {save_dir}...")
    pipeline.save(save_dir)
    
    # 检查保存的文件
    import glob
    saved_files = glob.glob(os.path.join(save_dir, "*"))
    print(f"\n✓ 索引已保存到 {save_dir}")
    print(f"保存的文件 ({len(saved_files)} 个):")
    for f in saved_files:
        size = os.path.getsize(f) / 1024  # KB
        print(f"  - {os.path.basename(f)} ({size:.2f} KB)")

    # 查询示例
    queries = [
        "What are the effects of climate change?",  # 气候变化的影响是什么？
        "How does deforestation affect the environment?",  # 森林砍伐如何影响环境？
        "What can mitigate coastal flooding?"  # 什么可以缓解沿海洪水？
    ]

    for query in queries:
        print("\n" + "="*80)
        print(f"查询: {query}")
        print("="*80)
        
        result = pipeline.run(query)
        
        print(f"\n答案: {result['answer']}")
        
        print("\n支持上下文:")
        for i, ctx in enumerate(result["context"]):
            print(f"[{i+1}] {ctx[:200]}...")
        
        if "causal_paths" in result and result["causal_paths"]:
            print("\n相关因果路径:")
            for path in result["causal_paths"]:
                print(f"- {' → '.join(path)}")

    print("\n演示完成！")

if __name__ == "__main__":
    main() 