# causal_graph/builder.py
# 负责将文档解析为因果三元组并构建因果图

import networkx as nx
import json
import os
from typing import List, Tuple, Dict, Optional, Set, Any, Union
from sentence_transformers import SentenceTransformer, util
import torch
import re
import logging

logger = logging.getLogger(__name__)

class CausalTripleExtractor:
    """使用不同方法从文本中提取因果关系"""
    
    def __init__(self, 
                 method: str = "hybrid", 
                 llm_interface=None,
                 aggressive_normalization: bool = False,
                 extended_stopwords: bool = False):
        """
        初始化因果三元组提取器
        
        Args:
            method: 提取方法 ("rule", "llm", 或 "hybrid")
            llm_interface: 可选的 LLM 接口，用于提取
            aggressive_normalization: 如果为 True，应用激进的文本规范化
                (移除末尾的 "aim"、复杂的 "to" 处理、"and causes" 模式)。
                可能在特定文本上提高准确性，但可能降低泛化能力。
                默认: False (保守的规范化)
            extended_stopwords: 如果为 True，在过滤中包含额外的停用词，如 "thereby"、
                "therefore"、"thus"、"hence"。默认: False
        """
        self.method = method
        self.llm_interface = llm_interface
        self.aggressive_normalization = aggressive_normalization
        self.extended_stopwords = extended_stopwords
        
        # 基于规则的因果提取模式（可以扩展）
        self.causal_patterns = [
            # 直接因果关系模式
            r"([\w\s]+)\s+causes\s+([\w\s]+)",
            r"([\w\s]+)\s+leads to\s+([\w\s]+)",
            r"([\w\s]+)\s+leads\s+to\s+([\w\s]+)",
            r"([\w\s]+)\s+results in\s+([\w\s]+)",
            r"([\w\s]+)\s+triggers\s+([\w\s]+)",
            r"([\w\s]+)\s+induces\s+([\w\s]+)",
            r"([\w\s]+)\s+drives\s+([\w\s]+)",
            
            # 贡献和影响模式
            r"([\w\s]+)\s+contributes to\s+([\w\s]+)",
            r"([\w\s]+)\s+influences\s+([\w\s]+)",
            
            # 增加/减少模式
            r"([\w\s]+)\s+increases?\s+([\w\s]+)",
            r"([\w\s]+)\s+increasing\s+([\w\s]+)",
            r"([\w\s]+)\s+reduces?\s+([\w\s]+)",
            r"([\w\s]+)\s+reducing\s+([\w\s]+)",
            r"([\w\s]+)\s+decreases?\s+([\w\s]+)",
            r"([\w\s]+)\s+decreasing\s+([\w\s]+)",
            
            # 加速和缓解模式
            r"([\w\s]+)\s+accelerates?\s+([\w\s]+)",
            r"([\w\s]+)\s+accelerating\s+([\w\s]+)",
            r"([\w\s]+)\s+mitigates?\s+([\w\s]+)",
            r"([\w\s]+)\s+mitigating\s+([\w\s]+)",
            r"([\w\s]+)\s+exacerbates?\s+([\w\s]+)",
            r"([\w\s]+)\s+exacerbating\s+([\w\s]+)",
            
            # 目的和意图模式
            r"([\w\s]+)\s+aims?\s+to\s+([\w\s]+)",
            r"([\w\s]+)\s+aim\s+to\s+([\w\s]+)",
            r"([\w\s]+)\s+intended?\s+to\s+([\w\s]+)",
            r"([\w\s]+)\s+designed\s+to\s+([\w\s]+)",
            
            # 反向因果关系模式
            r"because of\s+([\w\s]+),\s+([\w\s]+)",
            r"([\w\s]+)\s+is caused by\s+([\w\s]+)",
            r"([\w\s]+)\s+caused by\s+([\w\s]+)",
            
            # 条件模式
            r"if\s+([\w\s]+),\s+then\s+([\w\s]+)",
            r"when\s+([\w\s]+),\s+([\w\s]+)",
            
            # 损害和影响模式
            r"([\w\s]+)\s+damages?\s+([\w\s]+)",
            r"([\w\s]+)\s+damaging\s+([\w\s]+)",
            r"([\w\s]+)\s+impacts?\s+([\w\s]+)",
            r"([\w\s]+)\s+affects?\s+([\w\s]+)",
        ]
    
    def extract(self, text: str) -> List[Tuple[str, str, Optional[float]]]:
        """
        从文本中提取因果三元组
        
        Args:
            text: 输入文本文档
            
        Returns:
            (cause, effect, confidence) 元组列表
        """
        if self.method == "rule":
            return self._rule_based_extraction(text)
        elif self.method == "llm":
            return self._llm_based_extraction(text)
        else:  # hybrid
            # 在混合模式下，总是尝试两种方法并合并
            rule_triples = self._rule_based_extraction(text)
            
            # 如果有可用的 LLM 接口，使用它
            if self.llm_interface:
                llm_triples = self._llm_based_extraction(text)
                
                # 合并并去重三元组
                combined_triples = rule_triples.copy()
                
                # 添加非重复的 LLM 三元组
                existing_pairs = {(c, e) for c, e, _ in rule_triples}
                for cause, effect, conf in llm_triples:
                    if (cause, effect) not in existing_pairs:
                        combined_triples.append((cause, effect, conf))
                    
                return combined_triples
            
            return rule_triples
    
    def _rule_based_extraction(self, text: str) -> List[Tuple[str, str, Optional[float]]]:
        """使用基于规则的模式提取因果三元组"""
        triples = []
        
        # 不应该是节点的常见停用词
        stopwords = {'which', 'that', 'this', 'these', 'those', 'the', 'a', 'an', 
                     'and', 'or', 'but', 'if', 'then', 'when', 'where', 'who', 'what',
                     'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has',
                     'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
                     'so', 'as', 'for', 'to', 'of', 'in', 'on', 'at', 'by', 'with', 
                     'from', 'into', 'onto'}
        
        # 扩展停用词（在某些上下文中可能过滤掉有意义的节点）
        if self.extended_stopwords:
            stopwords.update({'thereby', 'therefore', 'thus', 'hence'})
        
        # 清理和准备文本
        clean_text = text.replace("\n", " ").strip()
        sentences = re.split(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|\!)\s', clean_text)
        
        for sentence in sentences:
            # 对每个句子应用模式
            for pattern in self.causal_patterns:
                matches = re.finditer(pattern, sentence, re.IGNORECASE)
                for match in matches:
                    if len(match.groups()) >= 2:
                        # 第一个模式项是原因，第二个是结果
                        cause = match.group(1).strip()
                        effect = match.group(2).strip()
                        
                        # 规范化文本（清理空白、引号、标点）
                        cause = self._normalize_text(cause)
                        effect = self._normalize_text(effect)
                        
                        # 过滤掉虚假或太短的匹配
                        if len(cause) > 2 and len(effect) > 2:
                            # 过滤停用词
                            cause_words = set(cause.lower().split())
                            effect_words = set(effect.lower().split())
                            
                            # 如果原因或结果主要是停用词，跳过
                            if cause_words.issubset(stopwords) or effect_words.issubset(stopwords):
                                continue
                            
                            # 如果原因或结果是单个停用词，跳过
                            if cause.lower() in stopwords or effect.lower() in stopwords:
                                continue
                            
                            # 基于模式匹配和上下文的置信度
                            conf = 0.8
                            # 对于非常通用的陈述，降低置信度
                            if len(cause) < 5 or len(effect) < 5:
                                conf = 0.6
                            
                            triples.append((cause, effect, conf))
        
        return triples
    
    def _llm_based_extraction(self, text: str) -> List[Tuple[str, str, Optional[float]]]:
        """使用 LLM 提取因果三元组"""
        if not self.llm_interface:
            logger.warning("未提供 LLM 接口，无法执行基于 LLM 的提取")
            return []
        
        # 将长文本分割成块进行处理
        chunks = self._split_text_into_chunks(text, max_length=3000)
        all_triples = []
        
        for chunk in chunks:
            # 创建用于因果提取的 LLM 提示词
            prompt = self._create_causal_extraction_prompt(chunk)
            
            try:
                response = self.llm_interface.generate(
                    prompt, 
                    temperature=0.1, 
                    json_mode=True
                )
                
                # 从响应中解析三元组并添加到结果
                chunk_triples = self._parse_llm_response(response)
                all_triples.extend(chunk_triples)
                
            except Exception as e:
                logger.error(f"LLM 提取块时出错: {e}")
        
        # 去重并返回合并的三元组
        return self._deduplicate_triples(all_triples)
    
    def _create_causal_extraction_prompt(self, text: str) -> str:
        """创建用于因果提取的结构化提示词"""
        return f"""Extract all causal relationships from the text below as a JSON list of objects.
Each object should have 'cause', 'effect', and 'confidence' (0.0-1.0) fields.
Focus only on causal relationships, not merely correlations or temporal sequences.

TYPES OF CAUSAL RELATIONSHIPS TO IDENTIFY:
1. Direct causation: A directly causes B (e.g., "smoking causes lung cancer")
2. Mediated causation: A causes B through C (e.g., "smoking damages lung tissue, which leads to cancer")
3. Enabling causation: A creates conditions for B to occur (e.g., "drought creates conditions for wildfires")
4. Preventive causation: A prevents or reduces B (e.g., "vaccines prevent disease")
5. Contributory causation: A contributes to or increases risk of B (e.g., "pollution contributes to respiratory problems")

CONFIDENCE SCORING CRITERIA (0.0-1.0):
- 0.9-1.0: Explicit, unambiguous causal claim with strong causal language (causes, leads to, results in)
- 0.7-0.8: Clear causal relationship but with less explicit language (contributes to, influences)
- 0.5-0.6: Implied causation requiring some inference (associated with + mechanism described)
- 0.3-0.4: Suggested but uncertain causation (may cause, could lead to, is linked to)
- < 0.3: Primarily correlational or too uncertain to include

EXTRACTION GUIDELINES:
1. Focus on factual causal claims, not hypothetical or counterfactual statements
2. Extract the most specific cause and effect possible, avoiding overly general concepts
3. For complex causal chains (A→B→C→D), extract all individual links (A→B, B→C, C→D)
4. When multiple causes lead to the same effect, extract each relationship separately
5. Normalize forms but preserve key content (e.g., "global warming" vs "climate change")
6. Capture directional relationships correctly (what causes what)
7. When confidence is below 0.5, only include if the relationship is particularly significant

TEXT:
{text}

OUTPUT FORMAT:
[
  {{"cause": "climate change", "effect": "rising sea levels", "confidence": 0.95}},
  {{"cause": "rising sea levels", "effect": "coastal flooding", "confidence": 0.9}},
  {{"cause": "deforestation", "effect": "increased atmospheric CO2", "confidence": 0.85}},
  {{"cause": "regular exercise", "effect": "reduced risk of heart disease", "confidence": 0.8}}
]

Ensure your response contains ONLY the valid JSON array. Do not include any other explanation or text.
CAUSAL RELATIONSHIPS:"""
    
    def _parse_llm_response(self, response: Union[str, List, Dict]) -> List[Tuple[str, str, Optional[float]]]:
        """将 LLM 响应解析为因果三元组列表"""
        triples = []
        
        try:
            # 处理不同的响应类型
            if isinstance(response, str):
                # 从文本响应中提取 JSON
                json_str = response.strip()
                
                # 通过查找第一个 [ 和最后一个 ] 来找到 JSON 数组
                start_idx = json_str.find("[")
                end_idx = json_str.rfind("]") + 1
                
                if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                    json_str = json_str[start_idx:end_idx]
                    
                    # 清理任何尾随或前导的非 JSON 内容
                    json_str = json_str.strip()
                    
                    # 尝试解析 JSON
                    try:
                        triples_data = json.loads(json_str)
                    except json.JSONDecodeError as e:
                        # 尝试修复常见的 JSON 问题
                        fixed_json = self._fix_json_errors(json_str)
                        try:
                            triples_data = json.loads(fixed_json)
                            logger.info(f"成功修复 JSON 解析问题")
                        except json.JSONDecodeError:
                            logger.error(f"修复后仍无法将 LLM 响应解析为 JSON: {e}")
                            logger.debug(f"原始响应: {response[:500]}...")
                            return []
                else:
                    logger.error(f"响应中未找到有效的 JSON 数组")
                    logger.debug(f"原始响应: {response[:500]}...")
                    return []
                
            elif isinstance(response, list):
                triples_data = response
            elif isinstance(response, dict):
                # 处理响应可能被包装的情况
                if "triples" in response:
                    triples_data = response["triples"]
                elif "data" in response: 
                    triples_data = response["data"]
                elif "results" in response:
                    triples_data = response["results"]
                elif "cause" in response and "effect" in response:
                    # 处理单个三元组以字典形式返回的情况
                    triples_data = [response]
                else:
                    logger.error(f"意外的响应结构: {list(response.keys())}")
                    return []
            else:
                logger.error(f"意外的响应类型: {type(response)}")
                return []
            
            # 验证 triples_data 是列表
            if not isinstance(triples_data, list):
                logger.error(f"期望三元组列表，得到 {type(triples_data)}")
                return []
            
            # 转换为我们的三元组格式
            for item in triples_data:
                if not isinstance(item, dict):
                    logger.warning(f"期望字典类型的三元组，得到 {type(item)}")
                    continue
                
                # 使用健壮的错误处理提取原因和结果
                cause = self._safe_extract_field(item, "cause")
                effect = self._safe_extract_field(item, "effect")
                
                # 跳过无效的三元组
                if not cause or not effect:
                    continue
                
                # 提取置信度（带回退）
                confidence = self._safe_extract_confidence(item)
                
                # 验证和清理
                if len(cause) > 2 and len(effect) > 2:
                    # 规范化三元组
                    cause = self._normalize_text(cause)
                    effect = self._normalize_text(effect)
                    
                    # 添加到结果
                    triples.append((cause, effect, confidence))
        
        except Exception as e:
            logger.error(f"解析 LLM 响应时出错: {str(e)}")
            import traceback
            logger.debug(traceback.format_exc())
        
        # 记录提取统计信息
        logger.info(f"提取了 {len(triples)} 个因果关系")
        return triples
    
    def _safe_extract_field(self, item: Dict, field: str) -> str:
        """安全地从三元组字典中提取字段，带多个回退选项"""
        # 尝试标准字段名
        if field in item and item[field]:
            return str(item[field]).strip()
        
        # 尝试替代字段名
        alternatives = {
            "cause": ["source", "from", "antecedent", "reason", "origin"],
            "effect": ["target", "to", "consequent", "result", "destination", "outcome"]
        }
        
        if field in alternatives:
            for alt in alternatives[field]:
                if alt in item and item[alt]:
                    return str(item[alt]).strip()
        
        # 处理大写或小写版本
        for key in item.keys():
            if key.lower() == field.lower():
                return str(item[key]).strip()
        
        return ""
    
    def _safe_extract_confidence(self, item: Dict) -> float:
        """提取置信度值，带回退和验证"""
        # 尝试标准字段名
        for field in ["confidence", "weight", "score", "probability", "certainty"]:
            if field in item:
                try:
                    conf = float(item[field])
                    # 确保在 0-1 范围内
                    return max(0.0, min(1.0, conf))
                except (ValueError, TypeError):
                    pass
        
        # 处理大写或小写版本
        for key in item.keys():
            if key.lower() == "confidence":
                try:
                    conf = float(item[key])
                    return max(0.0, min(1.0, conf))
                except (ValueError, TypeError):
                    pass
        
        # 默认置信度
        return 0.7
    
    def _normalize_text(self, text: str) -> str:
        """
        清理和规范化文本以保持处理一致性
        
        Args:
            text: 要规范化的文本
            
        Returns:
            规范化后的文本
        """
        # 修剪空白和引号
        text = text.strip().strip('"\'')
        
        # 将多个空格替换为单个空格
        text = re.sub(r'\s+', ' ', text)
        
        # 在空格规范化后再次移除前导/尾随空白
        text = text.strip()
        
        # 确保文本不以标点符号结尾
        text = re.sub(r'[.,;:!?]$', '', text)
        
        # 基本规范化：移除常见的不完整短语
        basic_connectors = ['and', 'or', 'but', 'which', 'that', 'this', 'these', 'those']
        text = re.sub(r'\s+(' + '|'.join(basic_connectors) + r')\s*$', '', text, flags=re.IGNORECASE)
        text = re.sub(r'^(' + '|'.join(basic_connectors) + r')\s+', '', text, flags=re.IGNORECASE)
        
        # 激进规范化（可能降低泛化能力）
        if self.aggressive_normalization:
            # 移除扩展连接词，包括 "thereby"、"therefore" 等
            extended_connectors = basic_connectors + ['thereby', 'therefore', 'thus', 'hence', 'to']
            text = re.sub(r'\s+(' + '|'.join(extended_connectors) + r')\s*$', '', text, flags=re.IGNORECASE)
            text = re.sub(r'^(' + '|'.join(extended_connectors) + r')\s+', '', text, flags=re.IGNORECASE)
            
            # 复杂的 "to" 处理（仅在不是 "aim to"、"intend to" 等的一部分时移除）
            text = re.sub(r'(?<!aim\s)(?<!intend\s)(?<!designed\s)\s+to\s*$', '', text, flags=re.IGNORECASE)
            
            # 移除末尾的 "aim"（来自 "aim to" 模式的残留）
            # 警告：这可能移除合法的节点，如 "political aim"
            text = re.sub(r'\s+aim\s*$', '', text, flags=re.IGNORECASE)
            
            # 移除以 "and causes" 或 "and causes X" 结尾的短语（不完整提取）
            # 警告：这可能在某些上下文中移除合法文本
            text = re.sub(r'\s+and\s+causes\s+.*$', '', text, flags=re.IGNORECASE)
        
        return text
    
    def _fix_json_errors(self, json_str: str) -> str:
        """尝试修复常见的 JSON 格式错误"""
        # 将单引号替换为双引号
        json_str = re.sub(r"'([^']*)'", r'"\1"', json_str)
        
        # 修复键周围缺失的引号
        json_str = re.sub(r'(\s*})(\s*,\s*{)', r'\1,\2', json_str)
        
        # 修复数组中的尾随逗号
        json_str = re.sub(r',\s*]', ']', json_str)
        
        # 修复对象之间缺失的逗号
        json_str = re.sub(r'}\s*{', '},{', json_str)
        
        # 修复未加引号的属性名
        json_str = re.sub(r'([{,]\s*)([a-zA-Z_][a-zA-Z0-9_]*)\s*:', r'\1"\2":', json_str)
        
        return json_str
    
    def _split_text_into_chunks(self, text: str, max_length: int = 3000) -> List[str]:
        """将长文本分割成可管理的块，用于 LLM 处理"""
        if len(text) <= max_length:
            return [text]
        
        # 尝试在段落边界处分割
        paragraphs = text.split('\n\n')
        chunks = []
        current_chunk = ""
        
        for para in paragraphs:
            if len(current_chunk) + len(para) + 2 <= max_length:
                if current_chunk:
                    current_chunk += "\n\n"
                current_chunk += para
            else:
                if current_chunk:
                    chunks.append(current_chunk)
                
                # 如果段落本身太长，进一步分割
                if len(para) > max_length:
                    sentences = re.split(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|\!)\s', para)
                    sent_chunk = ""
                    
                    for sent in sentences:
                        if len(sent_chunk) + len(sent) + 1 <= max_length:
                            if sent_chunk:
                                sent_chunk += " "
                            sent_chunk += sent
                        else:
                            if sent_chunk:
                                chunks.append(sent_chunk)
                            sent_chunk = sent
                    
                    if sent_chunk:
                        current_chunk = sent_chunk
                    else:
                        current_chunk = ""
                else:
                    current_chunk = para
        
        if current_chunk:
            chunks.append(current_chunk)
        
        return chunks
    
    def _deduplicate_triples(self, triples: List[Tuple[str, str, Optional[float]]]) -> List[Tuple[str, str, Optional[float]]]:
        """移除重复的三元组，保留置信度更高的那个"""
        if not triples:
            return []
        
        # 使用字典跟踪每个原因-结果对的最佳置信度
        unique_triples = {}
        
        for cause, effect, conf in triples:
            key = (cause.lower(), effect.lower())
            
            if key not in unique_triples or conf > unique_triples[key][2]:
                unique_triples[key] = (cause, effect, conf)
        
        return list(unique_triples.values())

class CausalGraphBuilder:
    """从提取的三元组构建和维护因果图"""
    
    def __init__(self, 
                model_name: str = "all-MiniLM-L6-v2",
                normalize_nodes: bool = True,
                confidence_threshold: float = 0.5,
                extractor_method: str = "hybrid",
                llm_interface = None,
                aggressive_normalization: bool = False,
                extended_stopwords: bool = False):
        """
        初始化因果图构建器
        
        Args:
            model_name: 用于嵌入的句子转换器模型名称
            normalize_nodes: 是否规范化节点名称（合并相似概念）
            confidence_threshold: 包含三元组的最小置信度
            extractor_method: 提取因果关系的方法
            llm_interface: 可选的 LLM 接口，用于提取
            aggressive_normalization: 如果为 True，应用激进的文本规范化
                (移除末尾的 "aim"、复杂的 "to" 处理、"and causes" 模式)。
                可能在特定文本上提高准确性，但可能降低泛化能力。
                默认: False (保守的规范化)
            extended_stopwords: 如果为 True，在过滤中包含额外的停用词，如 "thereby"、
                "therefore"、"thus"、"hence"。默认: False
        """
        self.graph = nx.DiGraph()
        self.node_text = {}  # 从节点 ID 到原始文本的映射
        self.node_variants = {}  # 从节点 ID 到变体文本列表的映射
        self.confidence_threshold = confidence_threshold
        self.normalize_nodes = normalize_nodes
        
        # 加载嵌入模型
        try:
            self.encoder = SentenceTransformer(model_name)
            self.node_embeddings = {}  # 节点 ID 到嵌入的映射
        except Exception as e:
            logger.error(f"加载句子转换器时出错: {e}")
            self.encoder = None
            self.node_embeddings = {}
        
        # 初始化提取器
        self.extractor = CausalTripleExtractor(
            method=extractor_method,
            llm_interface=llm_interface,
            aggressive_normalization=aggressive_normalization,
            extended_stopwords=extended_stopwords
        )
    
    def add_triples(self, triples: List[Tuple[str, str, Optional[float]]]):
        """
        将三元组添加到因果图
        
        Args:
            triples: (cause, effect, confidence) 元组列表
        """
        for triple in triples:
            if len(triple) >= 2:
                cause, effect = triple[0], triple[1]
                
                # 在图构建阶段的额外规范化
                # (以防三元组在提取时未规范化)
                cause = self.extractor._normalize_text(cause)
                effect = self.extractor._normalize_text(effect)
                
                # 如果规范化后原因或结果太短，跳过
                if len(cause) < 3 or len(effect) < 3:
                    continue
                
                # 如果可用则获取置信度，否则默认为 1.0
                confidence = triple[2] if len(triple) > 2 and triple[2] is not None else 1.0
                
                if confidence < self.confidence_threshold:
                    continue
                
                # 如果启用，规范化节点
                if self.normalize_nodes:
                    cause_id = self._get_or_create_node(cause)
                    effect_id = self._get_or_create_node(effect)
                else:
                    cause_id = cause
                    effect_id = effect
                    # 存储原始文本
                    self.node_text[cause_id] = cause
                    self.node_text[effect_id] = effect
                
                # 添加边，置信度作为属性
                self.graph.add_edge(cause_id, effect_id, weight=confidence)
                
                # 如果编码器可用，更新嵌入
                if self.encoder:
                    for node_id in [cause_id, effect_id]:
                        if node_id not in self.node_embeddings:
                            try:
                                text = self.node_text[node_id]
                                self.node_embeddings[node_id] = self.encoder.encode(
                                    text, convert_to_tensor=True
                                )
                            except Exception as e:
                                logger.error(f"编码节点 {node_id} 时出错: {e}")
    
    def _get_or_create_node(self, text: str) -> str:
        """
        获取相似文本的现有节点 ID 或创建新节点
        
        Args:
            text: 要查找或创建的节点文本
            
        Returns:
            节点 ID（如果启用则规范化）
        """
        if not self.encoder:
            return text  # 没有编码器无法规范化
        
        # 编码新文本
        try:
            text_emb = self.encoder.encode(text, convert_to_tensor=True)
        except:
            return text  # 回退到直接使用文本
        
        # 检查与现有节点的相似度
        best_match = None
        best_score = 0.0
        
        for node_id, emb in self.node_embeddings.items():
            try:
                score = util.pytorch_cos_sim(text_emb, emb).item()
                if score > 0.85 and score > best_score:  # 高相似度阈值
                    best_match = node_id
                    best_score = score
            except:
                continue
        
        if best_match:
            # 将此文本添加为变体
            if best_match not in self.node_variants:
                self.node_variants[best_match] = []
            self.node_variants[best_match].append(text)
            return best_match
        else:
            # 创建新节点
            node_id = text
            self.node_text[node_id] = text
            try:
                self.node_embeddings[node_id] = text_emb
            except:
                pass
            return node_id
    
    def index_documents(self, docs: List[str], batch_size: int = 5, show_progress: bool = True) -> int:
        """
        处理文档并更新因果图
        
        Args:
            docs: 文档文本列表
            batch_size: 每批处理的文档数量
            show_progress: 是否显示进度条
            
        Returns:
            添加到图中的三元组数量
        """
        initial_edge_count = self.graph.number_of_edges()
        initial_node_count = self.graph.number_of_nodes()
        
        # 批量处理文档
        all_triples = []
        batch_count = 0
        
        # 创建批次
        doc_batches = [docs[i:i + batch_size] for i in range(0, len(docs), batch_size)]
        
        # 如果可用且请求，使用 tqdm 进行进度跟踪
        try:
            from tqdm import tqdm
            batch_iterator = tqdm(doc_batches, desc="Building causal graph", total=len(doc_batches)) if show_progress else doc_batches
        except ImportError:
            batch_iterator = doc_batches
            if show_progress:
                logger.info(f"处理 {len(docs)} 个文档，分为 {len(doc_batches)} 批（tqdm 不可用，无法显示进度条）")
        
        for batch in batch_iterator:
            batch_triples = []
            batch_count += 1
            
            # 处理批次中的每个文档
            for doc in batch:
                if not doc or len(doc.strip()) < 10:  # 跳过空文档或非常短的文档
                    continue
                    
                try:
                    doc_triples = self.extractor.extract(doc)
                    batch_triples.extend(doc_triples)
                except Exception as e:
                    logger.error(f"从文档中提取三元组时出错: {str(e)}")
            
            # 将批次三元组添加到图
            self.add_triples(batch_triples)
            all_triples.extend(batch_triples)
            
            # 记录批次进度
            if batch_count % 5 == 0 or batch_count == len(doc_batches):
                logger.info(f"已处理批次 {batch_count}/{len(doc_batches)}: " 
                          f"找到 {len(batch_triples)} 个因果关系")
        
        # 记录总体结果
        new_edges = self.graph.number_of_edges() - initial_edge_count
        new_nodes = self.graph.number_of_nodes() - initial_node_count
        
        logger.info(f"索引完成: 已处理 {len(docs)} 个文档")
        logger.info(f"向图添加了 {new_nodes} 个新节点和 {new_edges} 个新关系")
        logger.info(f"图现在有 {self.graph.number_of_nodes()} 个节点和 {self.graph.number_of_edges()} 条边")
        
        return new_edges
    
    def get_graph(self) -> nx.DiGraph:
        """获取当前的因果图"""
        return self.graph
    
    def get_node_variants(self, node_id: str) -> List[str]:
        """获取节点的所有文本变体"""
        variants = self.node_variants.get(node_id, [])
        return [self.node_text[node_id]] + variants
    
    def get_embedding(self, node_id: str) -> Optional[torch.Tensor]:
        """获取节点的嵌入"""
        return self.node_embeddings.get(node_id)
    
    def describe_graph(self) -> str:
        """获取因果图的文本描述"""
        if self.graph.number_of_edges() == 0:
            return "Empty causal graph (no causal relationships found)"
        
        edge_texts = []
        for a, b, data in self.graph.edges(data=True):
            confidence = data.get('weight', 1.0)
            a_text = self.node_text.get(a, a)
            b_text = self.node_text.get(b, b)
            edge_texts.append(f"{a_text} → {b_text} (confidence: {confidence:.2f})")
        
        return "\n".join(edge_texts)
    
    def save(self, filepath: str):
        """将因果图保存到文件"""
        data = {
            'nodes': dict(self.node_text),
            'variants': dict(self.node_variants),
            'edges': [(a, b, dict(data)) for a, b, data in self.graph.edges(data=True)]
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load(self, filepath: str):
        """从文件加载因果图"""
        if not os.path.exists(filepath):
            logger.error(f"未找到图文件: {filepath}")
            return False
        
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            # 重置当前图
            self.graph = nx.DiGraph()
            self.node_text = data.get('nodes', {})
            self.node_variants = data.get('variants', {})
            
            # 重建嵌入
            self.node_embeddings = {}
            if self.encoder:
                for node_id, text in self.node_text.items():
                    try:
                        self.node_embeddings[node_id] = self.encoder.encode(
                            text, convert_to_tensor=True
                        )
                    except:
                        pass
            
            # 添加边
            for a, b, data in data.get('edges', []):
                self.graph.add_edge(a, b, **data)
            
            return True
        except Exception as e:
            logger.error(f"从 {filepath} 加载图时出错: {e}")
            return False
    
    def get_extraction_statistics(self) -> Dict[str, Any]:
        """
        获取关于提取的因果关系的统计信息
        
        Returns:
            包含因果图统计信息的字典
        """
        if not self.graph:
            return {"error": "图为空"}
        
        # 基本图统计
        nodes = self.graph.number_of_nodes()
        edges = self.graph.number_of_edges()
        
        # 节点度统计
        in_degrees = [d for n, d in self.graph.in_degree()]
        out_degrees = [d for n, d in self.graph.out_degree()]
        
        # 查找最高置信度的关系
        edge_confidences = []
        for u, v, data in self.graph.edges(data=True):
            conf = data.get('weight', 0.5)
            edge_confidences.append((u, v, conf))
        
        # 按置信度排序
        edge_confidences.sort(key=lambda x: x[2], reverse=True)
        
        # 获取置信度最高的关系
        top_relationships = []
        if edge_confidences:
            for u, v, conf in edge_confidences[:10]:  # Top 10
                u_text = self.node_text.get(u, str(u))
                v_text = self.node_text.get(v, str(v))
                top_relationships.append({
                    "cause": u_text,
                    "effect": v_text,
                    "confidence": conf
                })
        
        # 识别中心节点（总度最高）
        total_degrees = {n: self.graph.in_degree(n) + self.graph.out_degree(n) 
                        for n in self.graph.nodes()}
        central_nodes = sorted(total_degrees.items(), key=lambda x: x[1], reverse=True)
        
        central_concepts = []
        if central_nodes:
            for node, degree in central_nodes[:10]:  # Top 10
                node_text = self.node_text.get(node, str(node))
                central_concepts.append({
                    "concept": node_text,
                    "connections": degree,
                    "in_degree": self.graph.in_degree(node),
                    "out_degree": self.graph.out_degree(node)
                })
        
        # 测量图连通性
        try:
            import networkx as nx
            is_dag = nx.is_directed_acyclic_graph(self.graph)
            has_cycles = not is_dag
            weakly_connected_components = len(list(nx.weakly_connected_components(self.graph)))
        except:
            is_dag = "Unknown"
            has_cycles = "Unknown"
            weakly_connected_components = "Unknown"
        
        return {
            "graph_statistics": {
                "nodes": nodes,
                "edges": edges,
                "density": edges / (nodes * (nodes - 1)) if nodes > 1 else 0,
                "is_dag": is_dag,
                "has_cycles": has_cycles,
                "components": weakly_connected_components
            },
            "degree_statistics": {
                "max_in_degree": max(in_degrees) if in_degrees else 0,
                "avg_in_degree": sum(in_degrees) / len(in_degrees) if in_degrees else 0,
                "max_out_degree": max(out_degrees) if out_degrees else 0,
                "avg_out_degree": sum(out_degrees) / len(out_degrees) if out_degrees else 0
            },
            "top_relationships": top_relationships,
            "central_concepts": central_concepts
        }
    
    def visualize_graph(self, 
                      output_path: Optional[str] = None, 
                      format: str = "html", 
                      max_nodes: int = 100,
                      min_edge_weight: float = 0.0,
                      highlight_nodes: List[str] = None,
                      title: str = "Causal Knowledge Graph") -> Optional[str]:
        """
        将因果图可视化为交互式网络图
        
        Args:
            output_path: 保存可视化文件的路径
            format: 输出格式 ("html", "png", "json", "networkx")
            max_nodes: 包含的最大节点数（为了可读性）
            min_edge_weight: 包含的最小边权重
            highlight_nodes: 要高亮的节点 ID 列表
            title: 可视化的标题
            
        Returns:
            输出文件的路径，如果格式是 "networkx" 则返回网络数据
        """
        if not self.graph.nodes():
            logger.error("无法可视化空图")
            return None
        
        # 如果图很大，创建包含最重要节点的子图
        graph_to_viz = self.graph
        if self.graph.number_of_nodes() > max_nodes:
            # 将节点重要性计算为边权重之和
            node_importance = {}
            for node in self.graph.nodes():
                in_edges = [(u, v, d.get('weight', 0.5)) for u, v, d in self.graph.in_edges(node, data=True)]
                out_edges = [(u, v, d.get('weight', 0.5)) for u, v, d in self.graph.out_edges(node, data=True)]
                total_weight = sum(w for _, _, w in in_edges + out_edges)
                node_importance[node] = total_weight
            
            # 按重要性排序节点
            important_nodes = sorted(node_importance.items(), key=lambda x: x[1], reverse=True)[:max_nodes]
            important_node_ids = [n for n, _ in important_nodes]
            
            # 创建包含重要节点的子图
            graph_to_viz = self.graph.subgraph(important_node_ids)
            
            logger.info(f"创建了包含 {graph_to_viz.number_of_nodes()} 个节点的可视化子图 " 
                      f"（来自原始 {self.graph.number_of_nodes()} 个节点）")
        
        # 如果指定，应用边权重过滤器
        if min_edge_weight > 0:
            edges_to_remove = [(u, v) for u, v, d in graph_to_viz.edges(data=True) 
                              if d.get('weight', 0.5) < min_edge_weight]
            graph_to_viz.remove_edges_from(edges_to_remove)
            
            # 移除孤立节点
            isolated_nodes = [n for n in graph_to_viz.nodes() if graph_to_viz.degree(n) == 0]
            graph_to_viz.remove_nodes_from(isolated_nodes)
            
            logger.info(f"过滤了权重 < {min_edge_weight} 的边， " 
                      f"结果有 {graph_to_viz.number_of_edges()} 条边和 {graph_to_viz.number_of_nodes()} 个节点")
            
        # 根据指定格式格式化输出
        try:
            if format.lower() == "networkx":
                return graph_to_viz
                
            elif format.lower() == "json":
                # 创建图的 JSON 表示
                nodes_data = []
                for node in graph_to_viz.nodes():
                    node_data = {
                        "id": str(node),
                        "label": self.node_text.get(node, str(node)),
                        "in_degree": graph_to_viz.in_degree(node),
                        "out_degree": graph_to_viz.out_degree(node)
                    }
                    if highlight_nodes and node in highlight_nodes:
                        node_data["highlighted"] = True
                    nodes_data.append(node_data)
                
                edges_data = []
                for u, v, data in graph_to_viz.edges(data=True):
                    edge_data = {
                        "source": str(u),
                        "target": str(v),
                        "weight": data.get('weight', 0.5)
                    }
                    edges_data.append(edge_data)
                
                graph_data = {
                    "nodes": nodes_data,
                    "edges": edges_data,
                    "metadata": {
                        "title": title,
                        "node_count": len(nodes_data),
                        "edge_count": len(edges_data)
                    }
                }
                
                if output_path:
                    with open(output_path, 'w') as f:
                        json.dump(graph_data, f, indent=2)
                    logger.info(f"已将图可视化保存为 JSON 到 {output_path}")
                    return output_path
                else:
                    return json.dumps(graph_data)
                    
            elif format.lower() in ["html", "png"]:
                try:
                    # 尝试使用 pyvis 进行交互式 HTML 可视化
                    from pyvis.network import Network
                    
                    # 创建网络
                    net = Network(height="750px", width="100%", notebook=False, directed=True)
                    net.heading = title
                    
                    # 添加节点
                    for node in graph_to_viz.nodes():
                        node_text = self.node_text.get(node, str(node))
                        node_options = {}
                        
                        # 如果指定，高亮节点
                        if highlight_nodes and node in highlight_nodes:
                            node_options = {
                                "color": "#ff6347",
                                "borderWidth": 2,
                                "borderWidthSelected": 4
                            }
                        
                        net.add_node(node, label=node_text, title=node_text, **node_options)
                    
                    # 添加带权重的边
                    for u, v, data in graph_to_viz.edges(data=True):
                        weight = data.get('weight', 0.5)
                        width = 1 + 4 * weight  # 根据权重缩放宽度
                        title = f"{self.node_text.get(u, str(u))} → {self.node_text.get(v, str(v))} ({weight:.2f})"
                        net.add_edge(u, v, width=width, title=title, value=weight)
                    
                    # 设置物理选项以获得更好的布局
                    net.set_options("""
                    {
                      "physics": {
                        "forceAtlas2Based": {
                          "gravitationalConstant": -50,
                          "centralGravity": 0.01,
                          "springLength": 100,
                          "springConstant": 0.08
                        },
                        "solver": "forceAtlas2Based",
                        "stabilization": {
                          "enabled": true,
                          "iterations": 100
                        }
                      },
                      "edges": {
                        "color": {
                          "inherit": true
                        },
                        "smooth": {
                          "enabled": true,
                          "type": "continuous"
                        },
                        "arrows": {
                          "to": {
                            "enabled": true,
                            "scaleFactor": 0.5
                          }
                        }
                      }
                    }
                    """)
                    
                    # 确定 HTML 和 PNG 文件路径
                    if format.lower() == "png":
                        # PNG 格式：需要先创建临时 HTML，然后转换为 PNG
                        if output_path and output_path.endswith('.png'):
                            png_path = output_path
                            html_path = output_path.replace('.png', '.html')
                        else:
                            png_path = output_path if output_path else "causal_graph.png"
                            html_path = png_path.replace('.png', '.html')
                    else:
                        # HTML 格式：直接使用 output_path
                        html_path = output_path if output_path else "causal_graph.html"
                        png_path = None
                    
                    # 保存为 HTML（PNG 格式时保存为临时 HTML）
                    net.save_graph(html_path)
                    if format.lower() == "html":
                        logger.info(f"已将交互式图可视化保存到 {html_path}")
                        return html_path
                    
                    # 如果请求 PNG，将 HTML 转换为 PNG
                    if format.lower() == "png":
                        try:
                            # 首先尝试使用 playwright
                            from playwright.sync_api import sync_playwright
                            with sync_playwright() as p:
                                browser = p.chromium.launch()
                                page = browser.new_page()
                                page.goto(f"file://{os.path.abspath(html_path)}")
                                page.wait_for_timeout(3000)  # 等待力导向布局稳定
                                page.screenshot(path=png_path, full_page=True)
                                browser.close()
                            logger.info(f"已将静态图图像保存到 {png_path}")
                            # 删除临时 HTML 文件（可选，这里保留以便调试）
                            # os.remove(html_path)
                            return png_path
                        except ImportError:
                            # 回退到 selenium
                            try:
                                import selenium.webdriver
                                from selenium.webdriver.chrome.options import Options
                                chrome_options = Options()
                                chrome_options.add_argument("--headless")
                                chrome_options.add_argument("--disable-gpu")
                                chrome_options.add_argument("--no-sandbox")
                                chrome_options.add_argument("--disable-dev-shm-usage")
                                driver = selenium.webdriver.Chrome(options=chrome_options)
                                driver.get(f"file://{os.path.abspath(html_path)}")
                                driver.implicitly_wait(3)
                                driver.save_screenshot(png_path)
                                driver.quit()
                                logger.info(f"已将静态图图像保存到 {png_path}")
                                # 删除临时 HTML 文件（可选，这里保留以便调试）
                                # os.remove(html_path)
                                return png_path
                            except ImportError:
                                logger.error("PNG 生成需要 playwright 或 selenium，但两者都未安装")
                                logger.error("安装 playwright: pip install playwright && playwright install chromium")
                                logger.error("或安装 selenium: pip install selenium")
                                logger.info(f"改用 HTML 可视化，位于 {html_path}")
                                return html_path
                            except Exception as selenium_error:
                                logger.error(f"Selenium 转换 PNG 时出错: {selenium_error}")
                                logger.info(f"改用 HTML 可视化，位于 {html_path}")
                                return html_path
                        except Exception as e:
                            logger.error(f"Playwright 将 HTML 转换为 PNG 时出错: {e}")
                            logger.error(f"错误详情: {type(e).__name__}: {str(e)}")
                            logger.info(f"改用 HTML 可视化，位于 {html_path}")
                            return html_path
                    
                except ImportError:
                    # 回退到 networkx 绘图功能
                    import matplotlib.pyplot as plt
                    
                    plt.figure(figsize=(12, 10))
                    plt.title(title)
                    
                    # 使用弹簧布局获取节点位置
                    pos = nx.spring_layout(graph_to_viz, seed=42)
                    
                    # 绘制节点
                    node_colors = ['#ff6347' if highlight_nodes and n in highlight_nodes else '#6495ed' 
                                 for n in graph_to_viz.nodes()]
                    nx.draw_networkx_nodes(graph_to_viz, pos, node_color=node_colors, alpha=0.8, node_size=700)
                    
                    # 绘制边，宽度与权重成正比
                    edges = graph_to_viz.edges(data=True)
                    edge_widths = [1 + 3 * data.get('weight', 0.5) for _, _, data in edges]
                    nx.draw_networkx_edges(graph_to_viz, pos, width=edge_widths, alpha=0.7, 
                                         arrows=True, arrowsize=15, arrowstyle='->')
                    
                    # 绘制标签
                    labels = {n: self.node_text.get(n, str(n)) for n in graph_to_viz.nodes()}
                    nx.draw_networkx_labels(graph_to_viz, pos, labels=labels, font_size=10, font_weight='bold')
                    
                    plt.axis('off')
                    
                    # 保存到文件
                    if not output_path:
                        output_path = "causal_graph.png"
                    
                    plt.tight_layout()
                    plt.savefig(output_path, dpi=300, bbox_inches='tight')
                    plt.close()
                    
                    logger.info(f"已将图可视化保存到 {output_path}")
                    return output_path
            
            else:
                logger.error(f"不支持的可视化格式: {format}")
                return None
                
        except Exception as e:
            logger.error(f"可视化图时出错: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return None