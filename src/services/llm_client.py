import os
from huggingface_hub import InferenceClient
from dotenv import load_dotenv
from src.utils.log_config import setup_logger

load_dotenv()


class LLMClient:
    def __init__(
        self,
        model: str = "meta-llama/Llama-3.1-8B-Instruct",
        provider: str = "novita",
    ):
        """
        LLM client using HuggingFace Inference API with a free open-source model.

        Args:
            model: HuggingFace model ID.
            provider: HF inference provider (e.g. "novita", "sambanova", "hf-inference").
        """
        self.logger = setup_logger(__name__)
        self.model = model
        hf_token = (
            os.environ.get("HF_API_KEY")
            or os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGINGFACE_API_KEY")
        )
        self.client = InferenceClient(
            provider=provider,
            token=hf_token,
        )

    def generate_response(self, messages: list, max_tokens: int = 1024) -> str:
        """
        Generates a response from the LLM based on the conversation history.
        Uses chat completion (conversational) API.
        
        Args:
            messages: List of message dicts e.g. [{"role": "user", "content": "hello"}]
        """
        self.logger.info(f"Generating response using {self.model}")

        try:
            response = self.client.chat_completion(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.7,
                top_p=0.9,
            )

            response_text = response.choices[0].message.content
            self.logger.info(f"Response generated successfully ({len(response_text)} chars)")
            return response_text

        except Exception as e:
            self.logger.error(f"HuggingFace LLM generation failed: {e}")
            raise
