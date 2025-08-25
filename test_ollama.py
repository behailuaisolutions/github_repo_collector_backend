# test_ollama.py
import requests
import json

def test_ollama():
    try:
        # Test 1: Check if Ollama is running and what models are available
        print("Checking available models...")
        response = requests.get('http://localhost:11434/api/tags', timeout=10)
        models = response.json()
        print(f"Available models: {models}")
        
        # Test 2: Try to generate a response
        print("\nTesting model generation...")
        response = requests.post(
            'http://localhost:11434/api/generate',
            json={
                'model': 'llama3',
                'prompt': 'Hello, are you working?',
                'stream': False
            },
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            print("✅ SUCCESS! Ollama is working!")
            print(f"Response: {result['response']}")
            return True
        else:
            print(f"❌ Error: HTTP {response.status_code}")
            print(f"Response: {response.text}")
            return False
            
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to Ollama. Make sure 'ollama serve' is running.")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

if __name__ == "__main__":
    test_ollama()