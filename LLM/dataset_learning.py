# LLM/dataset_learning.py


from .prompt_builder import PromptBuilder
from typing import Dict, Any

class DatasetLearner:
    def __init__(self):
        self.qwen = qwen_loader
        self.prompt_builder = PromptBuilder()

    def summarize_dataset(self, dataset_stats: Dict[str, Any]) -> str:
        prompt = self.prompt_builder.build_dataset_learning_prompt(dataset_stats)
        response = self.qwen.generate(prompt, max_new_tokens=300, temperature=0.6)
        return response.strip()