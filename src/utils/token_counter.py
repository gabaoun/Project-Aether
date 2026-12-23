import tiktoken

from src.utils.logger import logger


class TokenCounter:
    """
    Approximate token counts for the logs, with what they would cost at the
    OpenAI prices below. The models in use (Gemini, Groq) have their own
    tokenizers and prices, so this compares calls and is not a bill.
    """
    def __init__(self, model_name: str = "gpt-4o-mini") -> None:
        self.model_name = model_name
        try:
            self.encoding = tiktoken.encoding_for_model(model_name)
        except KeyError:
            self.encoding = tiktoken.get_encoding("cl100k_base")
        
        # USD per 1M tokens
        self.cost_per_1m_input = 0.15  
        self.cost_per_1m_output = 0.60 

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        # Text such as "<|endoftext|>" is counted as plain text; by default
        # tiktoken raises on it, which would fail the question.
        return len(self.encoding.encode(text, disallowed_special=()))

    def log_cost(self, operation: str, input_text: str, output_text: str = "") -> None:
        in_tokens = self.count_tokens(input_text)
        out_tokens = self.count_tokens(output_text)
        cost = (in_tokens / 1_000_000) * self.cost_per_1m_input + (out_tokens / 1_000_000) * self.cost_per_1m_output
        logger.info(
            f"[TOKEN_OPT] [{operation}] Est. OpenAI-equivalent cost: ${cost:.6f} | "
            f"Tokens (approx.): {in_tokens} in / {out_tokens} out"
        )
