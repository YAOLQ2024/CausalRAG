# causal_graph/retriever.py
# 负责从因果图中查找与查询相关的节点或子图

import networkx as nx
from typing import List, Tuple, Dict, Set, Optional, Any, Union, TYPE_CHECKING
import torch
from sentence_transformers import util
import logging
import heapq

if TYPE_CHECKING:
    from .builder import CausalGraphBuilder

logger = logging.getLogger(__name__)

class CausalPathRetriever:
    """从因果图中检索相关的因果路径"""
    
    def __init__(self, builder: 'CausalGraphBuilder'):
        """
        初始化因果路径检索器
        
        Args:
            builder: 包含图和嵌入向量的 CausalGraphBuilder
        """
        self.graph = builder.get_graph()
        self.node_embeddings = builder.node_embeddings
        self.node_text = builder.node_text
        self.encoder = builder.encoder
        self.builder = builder
    
    def retrieve_nodes(self, 
                      query: str, 
                      top_k: int = 5, 
                      threshold: float = 0.5) -> List[Tuple[str, float]]:
        """
        检索与查询在语义上最相关的节点
        
        Args:
            query: 用户查询文本
            top_k: 要检索的top-k节点数量
            threshold: 最小相似度分数阈值
            
        Returns:
            (node_id, similarity_score) 元组列表
        """
        if not self.encoder or not self.node_embeddings:
            logger.warning("编码器或节点嵌入向量不可用")
            return []
        
        try:
            # 编码查询
            q_emb = self.encoder.encode(query, convert_to_tensor=True)
            
            # 计算与所有节点的相似度
            scores = {}
            for node_id, emb in self.node_embeddings.items():
                try:
                    sim = util.pytorch_cos_sim(q_emb, emb).item()
                    if sim >= threshold:
                        scores[node_id] = sim
                except Exception as e:
                    logger.error(f"计算节点 {node_id} 相似度时出错: {e}")
            
            # 按相似度分数排序
            return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        except Exception as e:
            logger.error(f"检索节点时出错: {e}")
            return []
    
    def retrieve_path_nodes(self, 
                          query: str, 
                          top_k: int = 5, 
                          max_hops: int = 2,
                          include_similar: bool = True) -> List[str]:
        """
        检索通过因果路径与查询相关的一组节点
        
        Args:
            query: 用户查询文本
            top_k: 要考虑的top-k个种子节点数量
            max_hops: 从种子节点开始的最大路径长度
            include_similar: 是否包含语义相似的节点
            
        Returns:
            因果邻域中的节点 ID 列表
        """
        # 通过语义相似度获取顶级节点
        top_nodes = self.retrieve_nodes(query, top_k=top_k)
        
        # 收集从顶级节点开始或结束的路径中的所有节点
        path_nodes = set()
        seed_nodes = [node_id for node_id, _ in top_nodes]
        
        for node_id in seed_nodes:
            # 添加节点本身
            path_nodes.add(node_id)
            
            # 添加在 max_hops 内可达的节点（effects）
            descendants = self._get_descendants(node_id, max_hops)
            path_nodes.update(descendants)
            
            # 添加可以在 max_hops 内到达此节点的节点（cause）
            ancestors = self._get_ancestors(node_id, max_hops)
            path_nodes.update(ancestors)
        
        # 可选地添加不在 top-k 中的语义相似节点
        if include_similar and len(seed_nodes) > 0 and self.encoder:
            try:
                # 获取种子节点的平均嵌入向量
                seed_embs = [self.node_embeddings[n] for n in seed_nodes if n in self.node_embeddings]
                if seed_embs:
                    avg_emb = torch.mean(torch.stack(seed_embs), dim=0)
                    
                    # 查找相似节点
                    for node_id, emb in self.node_embeddings.items():
                        if node_id not in path_nodes:
                            sim = util.pytorch_cos_sim(avg_emb, emb).item()
                            if sim > 0.8:  # 高相似度阈值
                                path_nodes.add(node_id)
            except Exception as e:
                logger.error(f"包含相似节点时出错: {e}")
        
        # 转换为列表并返回
        return list(path_nodes)
    
    def _get_descendants(self, node: str, max_hops: int) -> Set[str]:
        """获取在 max_hops 范围内的所有后代节点"""
        descendants = set()
        current = {node}
        
        for _ in range(max_hops):
            next_nodes = set()
            for n in current:
                try:
                    next_nodes.update(self.graph.successors(n))
                except Exception:
                    pass  # 节点可能不存在
            
            descendants.update(next_nodes)
            current = next_nodes
            
            if not current:
                break
        
        return descendants
    
    def _get_ancestors(self, node: str, max_hops: int) -> Set[str]:
        """获取在 max_hops 范围内的所有祖先节点"""
        ancestors = set()
        current = {node}
        
        for _ in range(max_hops):
            next_nodes = set()
            for n in current:
                try:
                    next_nodes.update(self.graph.predecessors(n))
                except Exception:
                    pass  # 节点可能不存在
            
            ancestors.update(next_nodes)
            current = next_nodes
            
            if not current:
                break
        
        return ancestors
    
    def retrieve_paths(self, 
                      query: str, 
                      max_paths: int = 5,
                      min_path_length: int = 2,
                      max_path_length: int = 4) -> List[List[str]]:
        """
        检索与查询相关的完整因果路径
        
        Args:
            query: 用户查询
            max_paths: 要返回的最大路径数
            min_path_length: 要包含的最小路径长度
            max_path_length: 要考虑的最大路径长度
            
        Returns:
            路径列表，其中每个路径是节点 ID 的列表
        """
        # 获取相关节点
        relevant_nodes = self.retrieve_path_nodes(query, top_k=5, max_hops=1)
        
        if len(relevant_nodes) < 2:
            return []
        
        # 查找相关节点之间的所有简单路径
        paths = []
        for i, src in enumerate(relevant_nodes):
            for tgt in relevant_nodes[i+1:]:
                if src != tgt:
                    try:
                        # 尝试在两个方向查找路径
                        for direction in [(src, tgt), (tgt, src)]:
                            start, end = direction
                            for path in nx.all_simple_paths(
                                self.graph, start, end, 
                                cutoff=max_path_length
                            ):
                                if len(path) >= min_path_length:
                                    # 将 ID 转换为文本以提高可读性
                                    text_path = [self.node_text.get(n, n) for n in path]
                                    paths.append((path, text_path))
                    except (nx.NetworkXNoPath, nx.NodeNotFound):
                        continue
        
        # 按相关性排序路径（当前按长度，可以改进）
        sorted_paths = sorted(paths, key=lambda p: len(p[0]))
        
        # 返回路径的文本版本
        return [text_path for _, text_path in sorted_paths[:max_paths]]
    
    def get_causal_explanation(self, query: str) -> str:
        """
        生成与查询相关的因果关系的文本解释
        
        Args:
            query: 用户查询
            
        Returns:
            因果关系的可读解释
        """
        paths = self.retrieve_paths(query, max_paths=3)
        
        if not paths:
            return "未找到相关的因果关系。"
        
        explanation = f"与 '{query}' 相关的因果关系：\n\n"
        
        for i, path in enumerate(paths):
            explanation += f"{i+1}. {' → '.join(path)}\n"
        
        return explanation
    
    def highlight_subgraph(self, query: str) -> nx.DiGraph:
        """
        提取与查询相关的子图以进行可视化

        Args:
            query: 用户查询

        返回：
            包含相关子图的NetworkX DiGraph
        """
        nodes = self.retrieve_path_nodes(query)
        return self.graph.subgraph(nodes)