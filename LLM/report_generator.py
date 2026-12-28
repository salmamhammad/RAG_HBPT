# LLM/report_generator.py


from .prompt_builder import PromptBuilder
from typing import Dict, Any

class ReportGenerator:
    def __init__(self, qwen_loader):
        self.qwen = qwen_loader
        self.prompt_builder = PromptBuilder()

    def generate_report(self, patient_data):
        prompt = self.prompt_builder.build_report_prompt(patient_data)
        response = self.qwen.generate(
            prompt,
            max_new_tokens=1024,   
            temperature=0.7,
            do_sample=True,
            top_p=0.9,
        )
        return self._strip_preamble(response)

    @staticmethod
    def _strip_preamble(text: str) -> str:
        """Remove any chain-of-thought / 'Okay, let me...' preamble if the
        model still emits one (e.g. on older tokenizers)."""
        markers = ("Okay, let me", "Let me start", "Sure, here", "Alright,")
        for m in markers:
            idx = text.find(m)
            if idx > 0:     
                text = text[:idx].strip()
                break
        return text.strip()
    
    
    def generate_multitarm_report(self, multiarm_data, patient_summary=""):
        prompt = self.prompt_builder.build_multitarm_report_prompt(
            multiarm_data, patient_summary
        )
        return self.qwen.generate(
            prompt,
            max_new_tokens=1024,
            temperature=0.6,
            do_sample=True,
            top_p=0.9,
        )