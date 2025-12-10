# retriever/hybrid.py
# 结合基于向量的检索和因果路径约束，实现更准确的检索

from typing import List, Dict, Tuple, Optional, Union, Any, Callable, TYPE_CHECKING
import logging
from collections import Counter
import numpy as np
import heapq

if TYPE_CHECKING:
    from .vector_store import VectorStoreRetriever
    from ..causal_graph.retriever import CausalPathRetriever

logger = logging.getLogger(__name__)

class HybridRetriever:
    """
    混合检索器，结合基于向量的语义搜索和因果路径约束。
    通过优先选择包含相关因果路径概念的段落，实现更聚焦的检索。
    """
    
    def __init__(self, 
                vector_retriever: 'VectorStoreRetriever',
                graph_retriever: 'CausalPathRetriever',
                semantic_weight: float = 0.4,
                causal_weight: float = 0.6,
                reranking_factor: int = 2,
                min_causal_matches: int = 1,
                cache_results: bool = True):
        """
        初始化混合检索器
        
        Args:
            vector_retriever: 基于向量的检索器实例
            graph_retriever: 因果图路径检索器
            semantic_weight: 语义相似度权重 (0-1)
            causal_weight: 因果相关性权重 (0-1)
            reranking_factor: 从向量存储中获取用于重排序的结果数量倍数
            min_causal_matches: 高优先级所需的最小因果节点匹配数
            cache_results: 是否缓存结果以供重复查询使用
        """
        self.vector = vector_retriever
        self.graph = graph_retriever
        self.semantic_weight = semantic_weight
        self.causal_weight = causal_weight
        self.reranking_factor = reranking_factor
        self.min_causal_matches = min_causal_matches
        self.cache_results = cache_results
        
        # 结果缓存
        self.query_cache = {}
        self.last_query = None
        self.last_results = None
        
        # 归一化权重
        total = self.semantic_weight + self.causal_weight
        if total != 1.0:
            self.semantic_weight /= total
            self.causal_weight /= total
    
    def score_passage(self, 
                     passage: str, 
                     path_nodes: List[str], 
                     causal_paths: List[List[str]], 
                     semantic_score: float = 0.0) -> Tuple[float, Dict[str, Any]]:
        """
        基于因果和语义相关性对段落进行评分
        
        Args:
            passage: 要评分的文本段落
            path_nodes: 因果节点文本列表
            causal_paths: 因果路径列表（每个路径是节点列表）
            semantic_score: 语义相似度分数 (0-1)
            
        Returns:
            (combined_score, details_dict) 元组
        """
        # 将段落转换为小写以进行不区分大小写的匹配
        passage_lower = passage.lower()
        
        # 统计匹配的节点
        matched_nodes = []
        for node in path_nodes:
            if node.lower() in passage_lower:
                matched_nodes.append(node)
        
        node_match_score = len(matched_nodes) / max(len(path_nodes), 1)
        
        # 检查因果路径的保留情况
        path_matches = []
        path_scores = []  # 收集每个路径的匹配分数
        path_weights = []  # 收集每个路径的权重（路径长度）
        
        for path in causal_paths:
            if len(path) < 2:
                continue
                
            # 统计在段落中出现的顺序对
            sequential_matches = 0
            for i in range(len(path) - 1):
                cause = path[i].lower()
                effect = path[i+1].lower()
                
                if cause in passage_lower and effect in passage_lower:
                    # 检查它们是否以正确的顺序出现
                    cause_pos = passage_lower.find(cause)
                    effect_pos = passage_lower.find(effect)
                    
                    if cause_pos < effect_pos:
                        sequential_matches += 1
                        path_matches.append((cause, effect))
            
            # 计算该路径的匹配分数（匹配的因果对数量 / 路径总因果对数量）
            path_length = len(path) - 1  # 路径中的因果对数量
            if path_length > 0:
                path_match_score = sequential_matches / path_length
            else:
                path_match_score = 0
        
            # 收集路径分数和权重
            path_scores.append(path_match_score)
            path_weights.append(path_length)
        
        # 合并所有路径的匹配分数（按路径长度加权：长路径权重大，短路径权重小）
        # 使用加权平均：sum(score * weight) / sum(weights)
        if path_scores and sum(path_weights) > 0:
            overall_path_score = sum(score * weight for score, weight in zip(path_scores, path_weights)) / sum(path_weights)
        else:
            overall_path_score = 0
        
        # 合并节点和路径分数得到总体因果分数
        causal_score = 0.7 * node_match_score + 0.3 * overall_path_score
        
        # 最终加权分数
        combined_score = (
            self.semantic_weight * semantic_score + 
            self.causal_weight * causal_score
        )
        
        # 返回分数和详细信息用于解释
        return combined_score, {
            "matched_nodes": matched_nodes,
            "node_score": node_match_score,
            "path_matches": path_matches,
            "path_score": overall_path_score,
            "causal_score": causal_score,
            "semantic_score": semantic_score,
            "combined_score": combined_score
        }
    
    def retrieve(self, 
                query: str, 
                top_k: int = 5, 
                include_scores: bool = False, 
                include_details: bool = False) -> Union[
                    List[str], 
                    List[Tuple[str, float]], 
                    List[Dict[str, Any]]
                ]:
        """
        使用混合语义+因果方法检索段落
        
        Args:
            query: 用户查询
            top_k: 返回的结果数量
            include_scores: 是否在结果中包含分数
            include_details: 是否包含详细的评分信息
            
        Returns:
            段落列表、(passage, score) 元组列表，或详细字典列表
        """
        # 首先检查缓存
        if self.cache_results and query in self.query_cache:
            cached_results = self.query_cache[query]
            
            # 按 top_k 过滤并按请求格式化
            return self._format_results(cached_results[:top_k], include_scores, include_details)
            
        # 获取比需要更多的结果用于重排序
        expanded_k = top_k * self.reranking_factor
        
        # 获取带分数的语义结果
        try:
            semantic_results = self.vector.search(query, top_k=expanded_k, include_scores=True)
        except Exception as e:
            logger.error(f"检索向量结果时出错: {e}")
            semantic_results = []
        
        # 如果没有语义结果，尝试从缓存加载
        if not semantic_results and self.cache_results and self.last_results:
            logger.info("使用上次查询的缓存结果")
            if include_details:
                return self.last_results[:top_k]
            else:
                return self._format_results(self.last_results[:top_k], include_scores, False)
        
        # 获取因果信息
        try:
            path_nodes = self.graph.retrieve_path_nodes(query)
            causal_paths = self.graph.retrieve_paths(query, max_paths=3)
        except Exception as e:
            logger.error(f"检索因果路径时出错: {e}")
            path_nodes = []
            causal_paths = []
        
        # 通过结合语义和因果信号对段落进行评分
        scored_results = []
        
        for passage, semantic_score in semantic_results:
            score, details = self.score_passage(
                passage, path_nodes, causal_paths, semantic_score
            )
            
            # 创建结果对象
            result = {
                "passage": passage,
                "score": score,
                "details": details
            }
            
            scored_results.append(result)
        
        # 按分数排序
        scored_results.sort(key=lambda x: x["score"], reverse=True)
        
        # 缓存结果
        if self.cache_results:
            self.query_cache[query] = scored_results
            self.last_query = query
            self.last_results = scored_results
        
        # 返回格式化结果
        return self._format_results(scored_results[:top_k], include_scores, include_details)
    
    def _format_results(self, 
                       results: List[Dict[str, Any]], 
                       include_scores: bool, 
                       include_details: bool) -> Union[
                           List[str], 
                           List[Tuple[str, float]], 
                           List[Dict[str, Any]]
                       ]:
        """根据请求的输出类型格式化结果"""
        if include_details:
            return results
        elif include_scores:
            return [(r["passage"], r["score"]) for r in results]
        else:
            return [r["passage"] for r in results]
    
    def get_explanation(self, query: str, passage: str) -> str:
        """
        获取为什么检索到某个段落的人类可读解释
        
        Args:
            query: 原始查询
            passage: 检索到的段落
            
        Returns:
            解释文本
        """
        # 检查是否有缓存的详细信息
        if self.last_query == query and self.last_results:
            for result in self.last_results:
                if result["passage"] == passage:
                    details = result["details"]
                    
                    explanation = [f"混合检索解释，查询: {query}"]
                    
                    # 语义组件
                    explanation.append(f"\n语义相关性分数: {details['semantic_score']:.2f} (权重: {self.semantic_weight:.2f})")
                    
                    # 因果组件
                    explanation.append(f"\n因果相关性分数: {details['causal_score']:.2f} (权重: {self.causal_weight:.2f})")
                    
                    # 匹配的节点
                    if details["matched_nodes"]:
                        explanation.append(f"\n匹配的因果概念 ({len(details['matched_nodes'])} 个概念):")
                        for node in details["matched_nodes"]:
                            explanation.append(f"- {node}")
                    
                    # 路径匹配
                    if details["path_matches"]:
                        explanation.append(f"\n保留的因果关系:")
                        for cause, effect in details["path_matches"]:
                            explanation.append(f"- {cause} → {effect}")
                    
                    # 总体分数
                    explanation.append(f"\n总体分数: {details['combined_score']:.2f}")
                    
                    return "\n".join(explanation)
        
        # 如果在缓存中未找到，提供通用解释
        return f"此段落被检索为与查询相关: {query}。没有详细的评分信息可用。"
    
    def clear_cache(self):
        """清除结果缓存"""
        self.query_cache = {}
        self.last_query = None
        self.last_results = None
