import os
import time

from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel

load_dotenv()


class HealthCheck(BaseModel):
    status: str
    model_used: str
    key_principle: str


def call_with_fallback(client: genai.Client, models: list[str], prompt: str) -> HealthCheck:
    for model_name in models:
        for attempt in range(1, 3):
            try:
                interaction = client.interactions.create(
                    model=model_name,
                    input=prompt,
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": HealthCheck.model_json_schema(),
                    },
                )
                return HealthCheck.model_validate_json(interaction.output_text)
            except Exception as exc:
                if "503" in str(exc) or "UNAVAILABLE" in str(exc).upper():
                    wait_s = 2**attempt
                    print(f"[WARN] {model_name} overloaded (attempt {attempt}). Retrying in {wait_s}s...")
                    time.sleep(wait_s)
                else:
                    raise
        print(f"[INFO] Falling back from {model_name} to next model...")
    raise RuntimeError("All configured Gemini models returned 503.")


def main() -> None:
    primary = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
    fallback = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")

    client = genai.Client()
    result = call_with_fallback(
        client=client,
        models=[primary, fallback],
        prompt="Return status='ok', your model name, and one 8-word principle of financial data integrity.",
    )
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()