"""
诊断脚本：检查为什么向量索引文件没有被保存
"""

import os
import sys
from pathlib import Path
import logging

# 将项目根目录添加到 Python 路径
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from causalrag import CausalRAGPipeline

# 设置详细日志
logging.basicConfig(
    level=logging.DEBUG,
    format='%(levelname)s - %(name)s - %(message)s'
)

# 示例文档
documents = [
    "Climate change causes rising sea levels, which leads to coastal flooding.",
    "Deforestation reduces carbon capture, increasing atmospheric CO2.",
    "Higher CO2 levels accelerate global warming, exacerbating climate change.",
]

print("="*80)
print("步骤 1: 初始化管道")
print("="*80)
pipeline = CausalRAGPipeline(
    model_name="deepseek-ai/DeepSeek-V3.2-Exp",
    aggressive_normalization=True,
    extended_stopwords=True,
    use_llm_extraction=False
)

print(f"\n✓ 管道初始化完成")
print(f"  - Vector backend: {pipeline.vector_retriever.backend}")
print(f"  - Encoder: {pipeline.vector_retriever.encoder is not None}")
print(f"  - Has encoder: {pipeline.vector_retriever.encoder is not None}")

print("\n" + "="*80)
print("步骤 2: 索引文档")
print("="*80)
pipeline.index(documents)
print(f"✓ 已索引 {len(documents)} 个文档")

print("\n" + "="*80)
print("步骤 3: 检查索引状态")
print("="*80)
vr = pipeline.vector_retriever

print(f"Backend 类型: {vr.backend}")
print(f"Has passages: {hasattr(vr, 'passages')}")
if hasattr(vr, 'passages'):
    print(f"  - Passages 数量: {len(vr.passages)}")
    print(f"  - Passages 内容（前2个）: {vr.passages[:2] if len(vr.passages) >= 2 else vr.passages}")

print(f"\nHas metadata: {hasattr(vr, 'metadata')}")
if hasattr(vr, 'metadata'):
    print(f"  - Metadata 数量: {len(vr.metadata)}")

print(f"\nHas index: {hasattr(vr, 'index')}")
if hasattr(vr, 'index'):
    if hasattr(vr.index, 'ntotal'):
        print(f"  - FAISS 索引向量数: {vr.index.ntotal}")
    else:
        print(f"  - Index 对象类型: {type(vr.index)}")

print(f"\nHas vectors: {hasattr(vr, 'vectors')}")
if hasattr(vr, 'vectors'):
    print(f"  - Vectors 数量: {len(vr.vectors) if isinstance(vr.vectors, list) else 'N/A'}")

print("\n" + "="*80)
print("步骤 4: 检查 save_index 方法")
print("="*80)
print(f"Has save_index method: {hasattr(vr, 'save_index')}")
if hasattr(vr, 'save_index'):
    print(f"  - save_index 类型: {type(vr.save_index)}")
    
    # 尝试调用并捕获结果
    save_dir = "diagnose_test_index"
    if os.path.exists(save_dir):
        import shutil
        shutil.rmtree(save_dir)
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"\n尝试保存到: {save_dir}")
    try:
        result = vr.save_index(save_dir)
        print(f"  - save_index 返回值: {result}")
    except Exception as e:
        print(f"  - ❌ save_index 抛出异常: {e}")
        import traceback
        traceback.print_exc()
        result = False
else:
    print("  - ❌ 没有 save_index 方法！")
    result = False

print("\n" + "="*80)
print("步骤 5: 检查保存的文件")
print("="*80)
if os.path.exists(save_dir):
    files = list(Path(save_dir).glob("*"))
    print(f"保存目录中的文件 ({len(files)} 个):")
    for f in files:
        size = f.stat().st_size
        print(f"  - {f.name} ({size:,} bytes)")
else:
    print(f"❌ 保存目录不存在: {save_dir}")

print("\n" + "="*80)
print("步骤 6: 测试 pipeline.save()")
print("="*80)
save_dir2 = "diagnose_test_pipeline"
if os.path.exists(save_dir2):
    import shutil
    shutil.rmtree(save_dir2)
os.makedirs(save_dir2, exist_ok=True)

print(f"调用 pipeline.save({save_dir2})...")
try:
    pipeline.save(save_dir2)
    print("✓ pipeline.save() 调用完成")
except Exception as e:
    print(f"❌ pipeline.save() 抛出异常: {e}")
    import traceback
    traceback.print_exc()

print(f"\n检查 {save_dir2} 目录中的文件:")
if os.path.exists(save_dir2):
    files = list(Path(save_dir2).glob("*"))
    for f in files:
        size = f.stat().st_size
        print(f"  - {f.name} ({size:,} bytes)")
else:
    print(f"❌ 目录不存在: {save_dir2}")

print("\n" + "="*80)
print("诊断完成")
print("="*80)

