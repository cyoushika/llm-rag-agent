import os,json
from pathlib import Path
from dotenv import load_dotenv
import requests

env_file = Path(".env_x86_64")
if not env_file.exists():
    raise FileNotFoundError(".env_arm64 Not Found. Please Copy one from configs/.evn_arm64.example")

load_dotenv(env_file)

# 默认改为 Ollama 11434
BASE_URL = os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
MODEL    = os.getenv("MODEL_NAME", "Qwen3:14b")

url = f"{BASE_URL}/chat/completions"
payload = {
    "model": MODEL,
    "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user",   "content": "Say hello in one sentence."}
    ],
    "temperature": 0.6,
    "max_tokens": 2048
}

try:
    resp = requests.post(url, json=payload, timeout=30)
    resp.raise_for_status()
except requests.exceptions.RequestException as e:
    raise SystemExit(f"[错误] 无法连接到 {url}，请检查 Ollama 是否运行、端口是否正确：{e}")

data = resp.json()
try:
    content = data["choices"][0]["message"]["content"]
    print("[OK] LLM 正常工作（x86_64 - Ollama）:")
    print(content[:200])
except Exception as e:
    print("返回数据格式异常：", json.dumps(data, ensure_ascii=False, indent=2))
    raise