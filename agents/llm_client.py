import os
import time

from pathlib import Path
from functools import lru_cache
from dotenv import load_dotenv
from groq import Groq


# 1. Load environment variables

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")


# 2. Supported AI models

AVAILABLE_MODELS = {
    "Qwen 3.8 27B": "qwen/qwen3.8-27b",
    "GPT OSS 20B": "openai/gpt-oss-20b",
    "GPT OSS 120B": "openai/gpt-oss-120b"
}

MODEL_NAME = os.getenv(
    "GROQ_MODEL",
    "qwen/qwen3.8-27b"
)


# 3. Create reusable Groq client

@lru_cache(maxsize=1)
def get_client():

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY not found in .env")

    return Groq(
        api_key=api_key,
        timeout=60,
        max_retries=0
    )


# 4. Generate AI response

def generate_response(
    system_prompt,
    user_prompt,
    temperature=0.2,
    max_tokens=2000,
    model=None,
    return_details=False
):

    selected_model = model or MODEL_NAME

    if selected_model not in AVAILABLE_MODELS.values():
        raise ValueError("Unsupported LLM model")

    client = get_client()

    start_time = time.perf_counter()

    response = client.chat.completions.create(
        model=selected_model,

        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],

        temperature=temperature,
        max_completion_tokens=max_tokens
    )

    elapsed_time = time.perf_counter() - start_time

    choice = response.choices[0]

    answer = choice.message.content

    if choice.finish_reason == "length":
        raise ValueError("LLM response was truncated")

    if not answer or not answer.strip():
        raise ValueError("Empty LLM response")

    usage = response.usage

    result = {
        "answer": answer.strip(),

        "model": selected_model,

        "prompt_tokens": (
            usage.prompt_tokens if usage else None
        ),

        "completion_tokens": (
            usage.completion_tokens if usage else None
        ),

        "total_tokens": (
            usage.total_tokens if usage else None
        ),

        "response_time_seconds": round(
            elapsed_time, 3
        ),

        "status": "SUCCESS"
    }

    if return_details:
        return result

    return result["answer"]


# 5. Test the LLM client

if __name__ == "__main__":

    print("WEATHERINTEL AI - LLM CLIENT TEST")
    print("=" * 60)

    print("\nSupported models:")

    for name, model_id in AVAILABLE_MODELS.items():
        print(f"{name}: {model_id}")

    print("\nDefault model:", MODEL_NAME)

    try:

        result = generate_response(

            system_prompt=(
                "You are a weather analysis assistant. "
                "Use only the supplied numerical data. "
                "Do not invent weather conditions. "
                "Model agreement is not a guarantee "
                "of forecast accuracy."
            ),

            user_prompt=(
                "Five forecasting methods predict "
                "rainfall between 27.5 mm and 59.7 mm. "
                "All five predict rain. "
                "Explain their agreement and disagreement "
                "in three simple sentences."
            ),

            model=MODEL_NAME,

            return_details=True
        )

        print("\nAI Response:")
        print(result["answer"])

        print("\nModel:", result["model"])
        print("Prompt tokens:", result["prompt_tokens"])
        print("Completion tokens:", result["completion_tokens"])
        print("Total tokens:", result["total_tokens"])

        print(
            "Response time:",
            result["response_time_seconds"],
            "seconds"
        )

        print("\nStatus:", result["status"])

    except Exception as e:

        print("\nStatus: FAILED")
        print("Error type:", type(e).__name__)

        print(
            "HTTP status:",
            getattr(e, "status_code", "Unknown")
        )