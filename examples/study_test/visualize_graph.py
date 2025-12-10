"""
因果图可视化示例

本示例展示如何可视化 CausalRAG 构建的因果图
"""

import os
import sys
from pathlib import Path

# 将项目根目录添加到 Python 路径
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from causalrag import CausalRAGPipeline

# 包含因果关系的示例文档
documents = [
    "Climate change causes rising sea levels, which leads to coastal flooding.",
    "Deforestation reduces carbon capture, increasing atmospheric CO2.",
    "Higher CO2 levels accelerate global warming, exacerbating climate change.",
    "Coastal flooding damages infrastructure and causes population displacement.",
    "Climate policies aim to reduce emissions, thereby mitigating climate change effects.",
    "Rising temperatures cause ice sheets to melt, contributing to sea level rise.",
    "Increased flooding disrupts agriculture, leading to food shortages.",
]

def main():
    # 初始化管道
    pipeline = CausalRAGPipeline(
        model_name="deepseek-ai/DeepSeek-V3.2-Exp",
        aggressive_normalization=True,
        extended_stopwords=True,
        use_llm_extraction=False
    )
    print("管道初始化完成")

    # 索引文档
    print("正在索引文档...")
    pipeline.index(documents)
    print(f"已索引 {len(documents)} 个文档")

    # 获取图构建器
    graph_builder = pipeline.graph_builder

    # 检查图是否为空
    num_nodes = graph_builder.graph.number_of_nodes()
    num_edges = graph_builder.graph.number_of_edges()
    print(f"\n因果图统计:")
    print(f"  节点数: {num_nodes}")
    print(f"  边数: {num_edges}")

    if num_nodes == 0:
        print("错误: 图为空，无法可视化")
        return

    # 创建输出目录
    output_dir = Path("visualizations")
    output_dir.mkdir(exist_ok=True)
    print(f"\n输出目录: {output_dir.absolute()}")

    # ==================== 示例 1: 生成 HTML 交互式可视化（推荐）====================
    print("\n" + "="*80)
    print("示例 1: 生成 HTML 交互式可视化（推荐）")
    print("="*80)
    
    try:
        html_path = output_dir / "causal_graph.html"
        result_path = graph_builder.visualize_graph(
            output_path=str(html_path),
            format="html",
            title="因果知识图谱 - 完整图",
            max_nodes=100,  # 如果节点超过100个，只显示最重要的100个
            min_edge_weight=0.0  # 显示所有权重 >= 0.0 的边
        )
        
        if result_path:
            print(f"✓ HTML 可视化已保存到: {result_path}")
            print(f"  在浏览器中打开查看交互式图")
        else:
            print("✗ HTML 可视化生成失败")
    except Exception as e:
        print(f"✗ 生成 HTML 可视化时出错: {e}")
        print("  提示: 确保已安装 pyvis: pip install pyvis")

    # ==================== 示例 2: 生成 PNG 静态图像 ====================
    print("\n" + "="*80)
    print("示例 2: 生成 PNG 静态图像")
    print("="*80)
    
    try:
        png_path = output_dir / "causal_graph.png"
        result_path = graph_builder.visualize_graph(
            output_path=str(png_path),
            format="png",
            title="因果知识图谱",
            max_nodes=50,  # PNG 格式建议节点数少一些
            min_edge_weight=0.5  # 只显示高置信度的边
        )
        
        if result_path:
            print(f"✓ PNG 图像已保存到: {result_path}")
        else:
            print("✗ PNG 图像生成失败")
            print("  提示: PNG 生成需要 playwright 或 selenium")
            print("  可以尝试: pip install playwright && playwright install chromium")
    except Exception as e:
        print(f"✗ 生成 PNG 图像时出错: {e}")

    # ==================== 示例 3: 生成 JSON 格式 ====================
    print("\n" + "="*80)
    print("示例 3: 生成 JSON 格式（用于程序处理）")
    print("="*80)
    
    try:
        json_path = output_dir / "causal_graph.json"
        result_path = graph_builder.visualize_graph(
            output_path=str(json_path),
            format="json",
            title="因果知识图谱"
        )
        
        if result_path:
            print(f"✓ JSON 数据已保存到: {result_path}")
            # 读取并显示部分信息
            import json
            with open(result_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                print(f"  JSON 包含 {len(data['nodes'])} 个节点和 {len(data['edges'])} 条边")
    except Exception as e:
        print(f"✗ 生成 JSON 时出错: {e}")

    # ==================== 示例 4: 高亮特定节点 ====================
    print("\n" + "="*80)
    print("示例 4: 高亮特定节点")
    print("="*80)
    
    try:
        # 获取一些节点ID用于高亮（例如：度最高的节点）
        import networkx as nx
        degrees = dict(graph_builder.graph.degree())
        top_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:3]
        highlight_node_ids = [node_id for node_id, _ in top_nodes]
        
        print(f"高亮节点（度最高的3个）: {[graph_builder.node_text.get(nid, nid) for nid in highlight_node_ids]}")
        
        html_path_highlighted = output_dir / "causal_graph_highlighted.html"
        result_path = graph_builder.visualize_graph(
            output_path=str(html_path_highlighted),
            format="html",
            title="因果知识图谱 - 高亮重要节点",
            highlight_nodes=highlight_node_ids,
            max_nodes=50
        )
        
        if result_path:
            print(f"✓ 高亮可视化已保存到: {result_path}")
    except Exception as e:
        print(f"✗ 生成高亮可视化时出错: {e}")

    # ==================== 示例 5: 过滤低权重边 ====================
    print("\n" + "="*80)
    print("示例 5: 只显示高置信度的因果关系（过滤低权重边）")
    print("="*80)
    
    try:
        html_path_filtered = output_dir / "causal_graph_filtered.html"
        result_path = graph_builder.visualize_graph(
            output_path=str(html_path_filtered),
            format="html",
            title="因果知识图谱 - 仅高置信度关系",
            min_edge_weight=0.7,  # 只显示置信度 >= 0.7 的边
            max_nodes=100
        )
        
        if result_path:
            print(f"✓ 过滤后的可视化已保存到: {result_path}")
            print(f"  只显示了置信度 >= 0.7 的因果关系")
    except Exception as e:
        print(f"✗ 生成过滤可视化时出错: {e}")

    # ==================== 示例 6: 获取 NetworkX 图对象 ====================
    print("\n" + "="*80)
    print("示例 6: 获取 NetworkX 图对象（用于自定义可视化）")
    print("="*80)
    
    try:
        graph = graph_builder.visualize_graph(
            format="networkx",
            max_nodes=50,
            min_edge_weight=0.5
        )
        
        if graph:
            print(f"✓ 获取到 NetworkX 图对象")
            print(f"  节点数: {graph.number_of_nodes()}")
            print(f"  边数: {graph.number_of_edges()}")
            print("  可以用于进一步的自定义分析和可视化")
        else:
            print("✗ 获取 NetworkX 图对象失败")
    except Exception as e:
        print(f"✗ 获取 NetworkX 图对象时出错: {e}")

    print("\n" + "="*80)
    print("可视化示例完成！")
    print("="*80)
    print(f"\n所有输出文件保存在: {output_dir.absolute()}")
    print("\n提示:")
    print("  - HTML 格式推荐使用，支持交互式查看")
    print("  - PNG 格式适合嵌入文档，但需要额外的浏览器驱动")
    print("  - JSON 格式适合程序化处理")
    print("  - 使用 max_nodes 和 min_edge_weight 可以控制可视化复杂度")

if __name__ == "__main__":
    main()

