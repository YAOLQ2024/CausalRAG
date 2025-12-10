# generator/llm_interface.py
# 处理与本地或远程 LLM 的通信

from typing import Optional, Dict, List, Any, Union
import os
import openai
from openai import OpenAI  # 新的 OpenAI 客户端
import json
import logging

logger = logging.getLogger(__name__)

class LLMInterface:
    """用于与各种 LLM 提供者交互的接口"""
    
    def __init__(self, 
                model: str = "gpt-4o", 
                api_key: Optional[str] = None,
                provider: str = "openai",
                system_message: Optional[str] = None):
        """
        初始化 LLM 接口
        
        Args:
            model: 要使用的模型标识符
            api_key: API 密钥（如果为 None，将尝试从环境变量读取）
            provider: LLM 提供者 ("openai", "anthropic", "local")
            system_message: 可选的系统消息，用于配置模型
        """
        self.model = model
        self.provider = provider.lower()
        self.system_message = system_message or "You are a helpful AI assistant with expertise in causal reasoning."
        
        # 设置 API 凭证
        if self.provider == "openai":
            # 允许通过环境变量自定义 base URL（用于代理服务）
            # 如果未设置，默认使用标准 OpenAI API
            self.openai_base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
            api_key_value = api_key or os.getenv("OPENAI_API_KEY")
            if not api_key_value:
                raise ValueError(
                    "需要 OPENAI_API_KEY。请在环境变量中设置，或通过 api_key 参数传递。"
                )
            self.client = OpenAI(
                api_key=api_key_value,
                base_url=self.openai_base_url
            )
            logger.debug(f"使用 OpenAI API，地址: {self.openai_base_url}")
        elif self.provider == "anthropic":
            import anthropic
            self.client = anthropic.Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))
        elif self.provider == "local":
            # 为本地模型设置（例如，通过 LM Studio API）
            self.base_url = os.getenv("LOCAL_LLM_URL", "http://localhost:1234/v1")
            self.client = OpenAI(base_url=self.base_url, api_key="not-needed")
        else:
            raise ValueError(f"不支持的 LLM 提供者: {provider}")
    
    def generate(self, 
                prompt: str, 
                temperature: float = 0.3, 
                max_tokens: int = 800,
                stream: bool = False,
                json_mode: bool = False) -> Union[str, Dict[str, Any]]:
        """
        使用配置的 LLM 生成文本补全
        
        Args:
            prompt: 发送给模型的提示文本
            temperature: 采样温度 (0-1)
            max_tokens: 生成的最大 token 数
            stream: 是否流式返回响应
            json_mode: 是否请求 JSON 输出格式
            
        Returns:
            生成的文本或结构化响应
        """
        try:
            if self.provider == "openai":
                return self._generate_openai(prompt, temperature, max_tokens, stream, json_mode)
            elif self.provider == "anthropic":
                return self._generate_anthropic(prompt, temperature, max_tokens, stream)
            elif self.provider == "local":
                return self._generate_local(prompt, temperature, max_tokens, stream)
            else:
                raise ValueError(f"不支持的提供者: {self.provider}")
        except Exception as e:
            logging.error(f"生成补全时出错: {e}")
            return f"生成响应时出错: {str(e)}"
    
    def _generate_openai(self, 
                        prompt: str, 
                        temperature: float, 
                        max_tokens: int, 
                        stream: bool,
                        json_mode: bool) -> str:
        """使用 OpenAI API 生成"""
        messages = [
            {"role": "system", "content": self.system_message},
            {"role": "user", "content": prompt}
        ]
        
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        
        if json_mode and "gpt-4o" in self.model:  # 仅适用于某些模型
            kwargs["response_format"] = {"type": "json_object"}
        
        if stream:
            response_stream = self.client.chat.completions.create(**kwargs, stream=True)
            chunks = []
            for chunk in response_stream:
                if chunk.choices[0].delta.content:
                    chunks.append(chunk.choices[0].delta.content)
                    # 如果实现生成器，可以在这里 yield
            return "".join(chunks)
        else:
            try:
                response = self.client.chat.completions.create(**kwargs)
                return response.choices[0].message.content
            except Exception as e:
                error_msg = str(e)
                if "404" in error_msg or "page not found" in error_msg.lower():
                    logger.error(
                        f"API 端点未找到 (404)。请检查您的 OPENAI_BASE_URL: {self.openai_base_url}\n"
                        f"如果使用代理服务，请确保 URL 正确且服务正在运行。\n"
                        f"标准 OpenAI API URL 是: https://api.openai.com/v1"
                    )
                raise
    
    def _generate_anthropic(self, prompt: str, temperature: float, max_tokens: int, stream: bool) -> str:
        """使用 Anthropic API 生成"""
        try:
            import anthropic
            messages = [
                {"role": "system", "content": self.system_message},
                {"role": "user", "content": prompt}
            ]
            
            response = self.client.messages.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens
            )
            return response.content[0].text
        except ImportError:
            return "未安装 Anthropic 包。请使用以下命令安装: pip install anthropic"
        
    def _generate_local(self, prompt: str, temperature: float, max_tokens: int, stream: bool) -> str:
        """使用本地模型 API 生成"""
        messages = [
            {"role": "system", "content": self.system_message},
            {"role": "user", "content": prompt}
        ]
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=stream
        )
        
        if stream:
            chunks = []
            for chunk in response:
                if chunk.choices[0].delta.content:
                    chunks.append(chunk.choices[0].delta.content)
            return "".join(chunks)
        else:
            return response.choices[0].message.content