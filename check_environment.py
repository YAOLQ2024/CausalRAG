#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
环境检查脚本 - 验证 CausalRAG 项目运行所需的环境和依赖
"""

import sys
import os
from pathlib import Path

def check_python_version():
    """检查 Python 版本"""
    print("=" * 60)
    print("1. 检查 Python 版本")
    print("=" * 60)
    version = sys.version_info
    print(f"当前 Python 版本: {version.major}.{version.minor}.{version.micro}")
    if version.major >= 3 and version.minor >= 8:
        print("✓ Python 版本符合要求 (>= 3.8)")
        return True
    else:
        print("✗ Python 版本不符合要求，需要 Python 3.8+")
        return False

def check_dependencies():
    """检查关键依赖包"""
    print("\n" + "=" * 60)
    print("2. 检查依赖包")
    print("=" * 60)
    
    required_packages = {
        'numpy': 'numpy',
        'networkx': 'networkx',
        'sentence_transformers': 'sentence-transformers',
        'torch': 'torch',
        'faiss': 'faiss-cpu',
        'openai': 'openai',
        'pydantic': 'pydantic',
        'fastapi': 'fastapi',
        'uvicorn': 'uvicorn',
        'dotenv': 'python-dotenv',
    }
    
    missing_packages = []
    installed_packages = []
    
    for module_name, package_name in required_packages.items():
        try:
            __import__(module_name)
            print(f"✓ {package_name} 已安装")
            installed_packages.append(package_name)
        except ImportError:
            print(f"✗ {package_name} 未安装")
            missing_packages.append(package_name)
    
    if missing_packages:
        print(f"\n缺少以下包: {', '.join(missing_packages)}")
        print("请运行: pip install -r requirements.txt")
        return False
    else:
        print("\n✓ 所有必需的依赖包已安装")
        return True

def check_project_structure():
    """检查项目结构"""
    print("\n" + "=" * 60)
    print("3. 检查项目结构")
    print("=" * 60)
    
    project_root = Path(__file__).parent
    required_files = [
        'causalrag/__init__.py',
        'causalrag/pipeline.py',
        'causalrag/causal_graph/builder.py',
        'requirements.txt',
        'setup.py',
    ]
    
    all_exist = True
    for file_path in required_files:
        full_path = project_root / file_path
        if full_path.exists():
            print(f"✓ {file_path}")
        else:
            print(f"✗ {file_path} 不存在")
            all_exist = False
    
    return all_exist

def check_installation():
    """检查项目是否已安装"""
    print("\n" + "=" * 60)
    print("4. 检查项目安装")
    print("=" * 60)
    
    try:
        import causalrag
        print(f"✓ causalrag 模块可以导入")
        print(f"  版本: {getattr(causalrag, '__version__', '未知')}")
        return True
    except ImportError as e:
        print(f"✗ causalrag 模块无法导入: {e}")
        print("  请运行: pip install -e .")
        return False

def check_env_variables():
    """检查环境变量配置"""
    print("\n" + "=" * 60)
    print("5. 检查环境变量")
    print("=" * 60)
    
    env_file = Path(__file__).parent / '.env'
    if env_file.exists():
        print("✓ .env 文件存在")
        # 尝试加载 .env 文件
        try:
            from dotenv import load_dotenv
            load_dotenv(env_file)
        except:
            pass
    else:
        print("⚠ .env 文件不存在（可选，但建议创建）")
    
    api_key = os.getenv('OPENAI_API_KEY')
    if api_key:
        masked_key = api_key[:8] + '...' + api_key[-4:] if len(api_key) > 12 else '***'
        print(f"✓ OPENAI_API_KEY 已设置: {masked_key}")
    else:
        print("⚠ OPENAI_API_KEY 未设置（将使用基于规则的提取方法）")
    
    base_url = os.getenv('OPENAI_BASE_URL')
    if base_url:
        print(f"✓ OPENAI_BASE_URL: {base_url}")
    
    return True  # 环境变量是可选的

def check_gpu():
    """检查 GPU 支持"""
    print("\n" + "=" * 60)
    print("6. 检查 GPU 支持（可选）")
    print("=" * 60)
    
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✓ CUDA 可用")
            print(f"  GPU 设备数量: {torch.cuda.device_count()}")
            print(f"  当前 GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("⚠ CUDA 不可用，将使用 CPU")
    except:
        print("⚠ 无法检查 GPU 状态")
    
    return True  # GPU 是可选的

def run_basic_test():
    """运行基本功能测试"""
    print("\n" + "=" * 60)
    print("7. 运行基本功能测试")
    print("=" * 60)
    
    try:
        from causalrag import CausalRAGPipeline
        print("✓ 可以导入 CausalRAGPipeline")
        
        # 尝试初始化（不实际运行，因为可能需要 API 密钥）
        try:
            pipeline = CausalRAGPipeline()
            print("✓ 可以初始化 CausalRAGPipeline")
        except Exception as e:
            print(f"⚠ 初始化时出现警告: {e}")
            print("  （这可能是正常的，取决于配置）")
        
        return True
    except Exception as e:
        print(f"✗ 测试失败: {e}")
        return False

def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("CausalRAG 环境检查")
    print("=" * 60 + "\n")
    
    results = []
    
    results.append(("Python 版本", check_python_version()))
    results.append(("依赖包", check_dependencies()))
    results.append(("项目结构", check_project_structure()))
    results.append(("项目安装", check_installation()))
    results.append(("环境变量", check_env_variables()))
    results.append(("GPU 支持", check_gpu()))
    results.append(("基本功能", run_basic_test()))
    
    # 总结
    print("\n" + "=" * 60)
    print("检查总结")
    print("=" * 60)
    
    critical_checks = ['Python 版本', '依赖包', '项目结构', '项目安装']
    all_critical_passed = all(result for name, result in results if name in critical_checks)
    
    for name, result in results:
        status = "✓ 通过" if result else "✗ 失败"
        print(f"{name}: {status}")
    
    if all_critical_passed:
        print("\n✓ 所有关键检查通过！项目应该可以正常运行。")
        print("\n下一步:")
        print("  1. 如果还没有设置 API 密钥，请创建 .env 文件")
        print("  2. 运行示例: cd examples && python basic_usage.py")
        return 0
    else:
        print("\n✗ 部分关键检查未通过，请根据上述提示修复问题。")
        return 1

if __name__ == "__main__":
    sys.exit(main())

