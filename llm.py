from langchain_openai import ChatOpenAI

VLLM_URL = "http://127.0.0.1:5000/v1"
VLLM_API_KEY = "no-key"
VLLM_MODEL_NAME = "cpatonn/Qwen3-30B-A3B-Thinking-2507-AWQ-4bit"


llm = ChatOpenAI(
    model=VLLM_MODEL_NAME,
    base_url=VLLM_URL,
    api_key=VLLM_API_KEY,
    temperature=0.7
)