# LLM/groq_loader.py 

import os
import logging
from typing import Optional

logger = logging.getLogger(__name__)

class GroqLoader:
    def __init__(self, 
                 api_key: Optional[str] = None,
                 temperature: float = 0.7,
                 max_tokens: int = 2048):
        """
  
        Args:
            api_key: Groq API key. If None, reads from env variable GROQ_API_KEY.
            model_name: Groq model name (e.g., "mixtral-8x7b-32768", "llama3-70b-8192").
            base_url: Groq API endpoint.
            temperature: Default generation temperature.
            max_tokens: Default max tokens per generation.
        """
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY must be provided or set in environment.")
        
        self.model_name = os.getenv("GROQ_API_MODEL")
        self.default_temperature = temperature
        self.default_max_tokens = max_tokens
        self.client = None
        self.loaded = False

    def _ensure_client(self):
        """Lazy initialise the Groq client."""
        if not self.loaded:
            try:
                from groq import Groq
                self.client = Groq(api_key=self.api_key)
                self.loaded = True
                logger.info(f"Groq client initialised with model {self.model_name}")
            except ImportError:
                raise ImportError("Please install groq: pip install groq")
            except Exception as e:
                logger.error(f"Failed to initialise Groq client: {e}")
                raise

    def generate(self, 
                 prompt: str, 
                 max_new_tokens: Optional[int] = None,
                 temperature: Optional[float] = None,
                 do_sample: bool = True,
                 top_p: float = 0.9) -> str:
        """
        Generate text using Groq API.
        
        Args:
            prompt: Input prompt.
            max_new_tokens: Override default max tokens.
            temperature: Override default temperature.
            do_sample: Whether to use sampling (default True).
            top_p: Nucleus sampling parameter.
        Returns:
            Generated text string.
        """
        self._ensure_client()

        max_tokens = max_new_tokens if max_new_tokens is not None else self.default_max_tokens
        temp = temperature if temperature is not None else self.default_temperature

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=temp,
                max_tokens=max_tokens,
                top_p=top_p,
                stream=False,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"Groq API generation failed: {e}")
            raise RuntimeError(f"Groq API error: {e}") from e

   
    def __call__(self, prompt: str, **kwargs) -> str:
        return self.generate(prompt, **kwargs)