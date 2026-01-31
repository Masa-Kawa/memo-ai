#!/usr/bin/env python3
"""
Ollama接続テストスクリプト

LAN内のOllamaサーバー（192.168.10.10:11434）への接続を確認します。

使用方法:
    # 1. まず.envにOLLAMA_API_BASEを設定
    # OLLAMA_API_BASE=http://192.168.10.10:11434
    
    # 2. テスト実行
    python tests/test_ollama.py
"""
import asyncio
import os
import sys
import httpx

# プロジェクトルートをパスに追加
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

# テスト設定
OLLAMA_API_BASE = os.getenv("OLLAMA_API_BASE", "http://192.168.10.10:11434")
TEST_MODEL = os.getenv("OLLAMA_TEST_MODEL", "qwen3:4b")


async def test_ollama_connection():
    """Ollamaサーバーへの疎通確認"""
    print(f"=== Ollama接続テスト ===")
    print(f"サーバー: {OLLAMA_API_BASE}")
    print()
    
    # 1. サーバー疎通確認
    print("1. サーバー疎通確認...")
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{OLLAMA_API_BASE}/api/tags")
            if response.status_code == 200:
                data = response.json()
                models = [m["name"] for m in data.get("models", [])]
                print(f"   ✅ 接続成功！")
                print(f"   利用可能なモデル: {', '.join(models) if models else '(なし)'}")
            else:
                print(f"   ❌ サーバーエラー: {response.status_code}")
                return False
    except Exception as e:
        print(f"   ❌ 接続失敗: {e}")
        return False
    
    # 2. LiteLLM経由でのテスト
    print()
    print(f"2. LiteLLM経由のテスト (モデル: ollama/{TEST_MODEL})...")
    try:
        from api.llm_client import generate_json
        
        result = await generate_json(
            prompt='{"task": "接続テスト"} に対して {"status": "success"} というJSONを返してください',
            model=f"ollama/{TEST_MODEL}"
        )
        print(f"   ✅ LiteLLM呼び出し成功！")
        print(f"   レスポンス: {result['content'][:100]}...")
        return True
        
    except Exception as e:
        print(f"   ❌ LiteLLM呼び出し失敗: {e}")
        return False


if __name__ == "__main__":
    success = asyncio.run(test_ollama_connection())
    print()
    if success:
        print("✅ すべてのテストがパスしました！")
        sys.exit(0)
    else:
        print("❌ テストに失敗しました")
        sys.exit(1)
