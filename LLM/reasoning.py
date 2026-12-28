# LLM/reasoning.py

from .prompt_builder import PromptBuilder
from typing import Dict, Any

class ReasoningEngine:
    def __init__(self):
        self.qwen = qwen_loader
        self.prompt_builder = PromptBuilder()

    def reason_about_treatment(self, patient_data: Dict[str, Any]) -> str:
        prompt = self.prompt_builder.build_reasoning_prompt(patient_data)
        response = self.qwen.generate(prompt, max_new_tokens=400, temperature=0.5)
        return response.strip()