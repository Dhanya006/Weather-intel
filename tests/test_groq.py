import os

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env")

print("API key loaded successfully")

client = Groq(api_key=api_key)

try:

    models = client.models.list()

    print("\nGroq connection: SUCCESS")
    print("\nAvailable models:")
    print("=" * 50)

    for model in sorted(models.data, key=lambda m: m.id):
        print(model.id)

    print("\nTotal available models:", len(models.data))

except Exception as e:

    print("Groq connection: FAILED")
    print("Error type:", type(e).__name__)
    print("HTTP status:", getattr(e, "status_code", "Unknown"))