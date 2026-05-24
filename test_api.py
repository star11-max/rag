import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("DASHSCOPE_API_KEY")

if not api_key:
    print("❌ 未在 .env 中找到 DASHSCOPE_API_KEY，请检查配置")
    exit(1)

import dashscope
from http import HTTPStatus

dashscope.api_key = api_key

print("=" * 40)
print("测试 1: Embedding API")
print("=" * 40)
resp = dashscope.TextEmbedding.call(
    model="text-embedding-v1",
    input=["你好世界"]
)
if resp.status_code == HTTPStatus.OK:
    dim = len(resp.output["embeddings"][0]["embedding"])
    print(f"✅ 通过 —向量维度: {dim}")
else:
    print(f"❌ 失败 —{resp.code}: {resp.message}")

print()
print("=" * 40)
print("测试 2: Chat API")
print("=" * 40)
from dashscope import Generation
resp = Generation.call(
    model="qwen-max",
    messages=[{"role": "user", "content": "用一句话介绍你自己"}]
)
print(f"状态码: {resp.status_code}")
print(f"code: {resp.code}")
print(f"message: {resp.message}")
print(f"原始 output: {resp.output}")