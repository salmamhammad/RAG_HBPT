# phase7_qwen/clinical_reasoning.py

from .qwen_loader import QwenLoader
from .prompt_builder import PromptBuilder
from typing import Dict, Any, Optional

class ClinicalReasoner:
    def __init__(self, qwen_loader: QwenLoader):
        self.qwen = qwen_loader
        self.prompt_builder = PromptBuilder()

    def answer_query(self, query: str, context: Optional[str] = None) -> str:
        if context is None:
            context = "No additional context provided."
        prompt = self.prompt_builder.build_clinical_reasoning_prompt(query, context)
        response = self.qwen.generate(prompt, max_new_tokens=300, temperature=0.7)
        return response.strip()