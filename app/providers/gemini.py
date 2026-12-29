import httpx
from app.core.config import settings


class GeminiLLMProvider:
    """Hosted Gemini Flash-tier provider via REST API (no extra SDK required)."""

    def __init__(
        self,
        api_key: str = settings.gemini_api_key,
        model: str = settings.gemini_model,
    ):
        self.api_key = api_key
        self.model = model or "gemini-3.5-flash-lite"

    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is not set in .env or environment.")

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.0},
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, json=payload)
            if resp.is_error:
                raise RuntimeError(
                    f"Gemini API error ({resp.status_code}): {resp.text}"
                )
            data = resp.json()

        return data["candidates"][0]["content"]["parts"][0]["text"].strip()