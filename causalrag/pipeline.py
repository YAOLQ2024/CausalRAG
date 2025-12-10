# pipeline.py
# CausalRAG 管道的顶层编排

from typing import Dict, Any
import os
from pathlib import Path
from dotenv import load_dotenv

# 从 .env 文件加载环境变量
# 在项目根目录（CausalRAG 目录，causalrag 包的父目录）中查找 .env 文件
project_root = Path(__file__).parent.parent  # causalrag -> CausalRAG
env_path = project_root / '.env'
if env_path.exists():
    load_dotenv(env_path)
else:
    # 也尝试当前目录
    load_dotenv()

from .causal_graph.builder import CausalGraphBuilder
from .causal_graph.retriever import CausalPathRetriever
from .reranker.causal_path import CausalPathReranker
from .retriever.vector_store import VectorStoreRetriever
from .retriever.hybrid import HybridRetriever
from .generator.prompt_builder import build_prompt
from .generator.llm_interface import LLMInterface

class CausalRAGPipeline:
    def __init__(self, 
                model_name="gpt-4o", 
                embedding_model="all-MiniLM-L6-v2",
                graph_path=None, 
                index_path=None,
                config_path=None,
                aggressive_normalization: bool = False,
                extended_stopwords: bool = False,
                use_llm_extraction: bool = False):
        """
        使用可配置组件初始化CausalRAG管道
        
        Args:
            model_name: 要使用的LLM模型的名称
            embedding_model: 用于向量存储的嵌入模型的名称
            graph_path: 可选路径，指向预构建的因果图
            index_path：预构建向量索引的可选路径
            config_path: 管道配置文件的可选路径
            aggressive_normalization: 如果为True，应用激进的文本规范化
                (移除末尾的"aim"、复杂的"to"处理、"and causes"模式)。
                可能在特定文本上提高准确性，但可能降低泛化能力。
                默认: False (保守的规范化)
            extended_stopwords: 如果为True，在过滤中包含额外的停用词，如"thereby"、
                "therefore"、"thus"、"hence"。默认: False
            use_llm_extraction: 如果为True，在因果提取时使用LLM辅助提取（混合模式）。
                这会增加API调用和延迟，但可能提取到更多复杂的因果关系。
                如果为False，仅使用基于规则的提取（更快、更省钱）。
                默认: False (仅使用规则提取)
        """
        # 先创建 LLM 接口（用于答案生成，以及可选的因果提取）
        self.llm = LLMInterface(model=model_name)
        
        # 核心组件
        # 根据 use_llm_extraction 参数决定是否将 LLM 接口传递给 CausalGraphBuilder
        # 如果 use_llm_extraction=False，则 llm_interface=None，只会使用规则提取
        self.graph_builder = CausalGraphBuilder(
            model_name=embedding_model,
            aggressive_normalization=aggressive_normalization,
            extended_stopwords=extended_stopwords,
            llm_interface=self.llm if use_llm_extraction else None  # 根据参数决定是否启用 LLM 提取
        )
        # 如果提供了图路径，从文件加载图
        if graph_path:
            self.graph_builder.load(graph_path)
        
        self.vector_retriever = VectorStoreRetriever(
            model_name=embedding_model,
            index_path=index_path
        )
        self.graph_retriever = CausalPathRetriever(self.graph_builder)
        self.hybrid_retriever = HybridRetriever(self.vector_retriever, self.graph_retriever)
        self.reranker = CausalPathReranker(self.graph_retriever)
        
        # 如果提供了配置文件，加载配置
        if config_path:
            self._load_config(config_path)

    def _load_config(self, config_path):
        """从文件加载配置"""
        # 加载配置的实现
        pass

    def index(self, documents):
        """从文档构建图 + 向量索引"""
        self.graph_builder.index_documents(documents)
        self.vector_retriever.index_corpus(documents)

    def save(self, save_dir: str):
        """
        将管道状态（图和向量索引）保存到目录
        
        Args:
            save_dir: 保存索引的目录路径
        """
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        # 保存因果图
        graph_path = os.path.join(save_dir, "causal_graph.json")
        self.graph_builder.save(graph_path)
        
        # 如果检索器支持，保存向量索引
        if hasattr(self.vector_retriever, 'save_index'):
            self.vector_retriever.save_index(save_dir)

    def run(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        """
        查询 → 检索 → 重排序 → 提示词构建 → 生成
        
        Args:
            query: 用户查询字符串
            top_k: 返回的 top 结果数量
            
        Returns:
            包含以下内容的字典：
                {
                "answer": str,                  # 生成的回答
                "context": List[str],           # 用到的支持段落
                "causal_paths": List[List[str]] # 因果路径（每条路径是节点文本列表）
            }
        """
        # 步骤 1：混合检索（语义 + 因果），并拿到详细打分信息
        hybrid_results = self.hybrid_retriever.retrieve(
            query,
            top_k=top_k * 2,          # 先多取一些，后面再精排
            include_details=True      # 返回 dict: {"passage", "score", "details": {...}}
        )

        # 从混合检索结果中抽取候选段落和语义分（给 reranker 用）
        candidates = []
        metadata = []

        if hybrid_results and isinstance(hybrid_results[0], dict):
            # 正常情况：HybridRetriever 返回详细字典
            for res in hybrid_results:
                passage = res.get("passage", "")
                candidates.append(passage)

                details = res.get("details", {}) or {}
                # 使用原始语义相似度作为 semantic_score（也可以改成 res["score"] 用混合分）
                semantic_score = details.get("semantic_score", 0.0)
                metadata.append({"score": semantic_score})
        else:
            # 兜底：如果以后有人把 Hybrid 改成返回纯字符串或 (passage, score)
            for item in hybrid_results:
                if isinstance(item, tuple):
                    passage, score = item
                    candidates.append(passage)
                    metadata.append({"score": score})
                else:
                    candidates.append(item)
                    metadata.append({"score": 0.0})

        # 步骤 2：使用因果路径 + 语义分做二次重排
        # 这里 semantic_score 会真正参与到 reranker 的 final_score 计算里
        reranked = self.reranker.rerank(query, candidates, metadata=metadata)

        # 取前 top_k 个段落
        reranked_passages = [p for p, _ in reranked[:top_k]]

        # 步骤 3: 获取查询对应的因果路径（已经是文本形式的路径列表）
        # retrieve_paths 已经在内部将节点ID转换为文本，直接使用即可
        causal_paths_text = self.graph_retriever.retrieve_paths(query, max_paths=5)

        # 步骤 4: 使用因果路径构建 Prompt
        # llm_interface 参数是可选的：
        # - 如果提供：会使用 LLM 将因果路径转换为自然语言摘要，使 prompt 更易读（但会增加延迟和 API 调用）
        # - 如果不提供：直接使用路径文本构建 prompt（更快，但 prompt 可能更技术性）
        prompt = build_prompt(
            query,
            reranked_passages,
            causal_paths=causal_paths_text,
            # llm_interface=self.llm  # 可选：如果需要更高质量的自然语言摘要，可以传递；否则可以设为 None
        )

        # 步骤 5: 生成答案
        answer = self.llm.generate(prompt)
        
        # 返回结构化结果
        return {
            "answer": answer,
            "context": reranked_passages,
            "causal_paths": causal_paths_text
        }
