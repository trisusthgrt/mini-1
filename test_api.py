#!/usr/bin/env python3
"""
Test script for the Text-AI Microservice API endpoints.
Make sure the service is running before executing this script.
"""

import requests
import json
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

BASE_URL = "http://localhost:8000"
API_KEY = os.getenv("API_KEY", "my-secret-api-key-12345")

headers = {
    "X-API-KEY": API_KEY,
    "Content-Type": "application/json"
}

def test_root():
    """Test the root endpoint"""
    print("🔍 Testing root endpoint...")
    response = requests.get(f"{BASE_URL}/")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

def test_summarize():
    """Test the summarize endpoint"""
    print("📝 Testing /summarize endpoint...")
    data = {
        "text": "Artificial intelligence (AI) is intelligence demonstrated by machines, in contrast to the natural intelligence displayed by humans and animals. Leading AI textbooks define the field as the study of 'intelligent agents': any device that perceives its environment and takes actions that maximize its chance of successfully achieving its goals. The term 'artificial intelligence' is often used to describe machines that mimic 'cognitive' functions that humans associate with the human mind, such as 'learning' and 'problem solving'.",
        "max_tokens": 100
    }
    
    response = requests.post(f"{BASE_URL}/summarize", headers=headers, json=data)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

def test_sentiment():
    """Test the sentiment endpoint"""
    print("😊 Testing /sentiment endpoint...")
    data = {
        "text": "I absolutely love this new product! It's amazing and works perfectly."
    }
    
    response = requests.post(f"{BASE_URL}/sentiment", headers=headers, json=data)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

def test_paraphrase():
    """Test the paraphrase endpoint"""
    print("🔄 Testing /paraphrase endpoint...")
    data = {
        "text": "The quick brown fox jumps over the lazy dog."
    }
    
    response = requests.post(f"{BASE_URL}/paraphrase", headers=headers, json=data)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

def test_chat():
    """Test the chat endpoint"""
    print("💬 Testing /chat endpoint...")
    data = {
        "messages": [
            {"role": "user", "content": "Hello! Can you tell me a joke?"}
        ]
    }
    
    response = requests.post(f"{BASE_URL}/chat", headers=headers, json=data)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

def test_chat_stream():
    """Test the streaming chat endpoint"""
    print("🌊 Testing /chat-stream endpoint...")
    params = {"message": "Tell me a very short story about a cat"}
    
    response = requests.get(
        f"{BASE_URL}/chat-stream", 
        headers={"X-API-KEY": API_KEY}, 
        params=params, 
        stream=True
    )
    
    print(f"Status: {response.status_code}")
    print("Streaming response:")
    
    for line in response.iter_lines():
        if line:
            decoded_line = line.decode('utf-8')
            if decoded_line.startswith('data: '):
                data_content = decoded_line[6:]  # Remove 'data: ' prefix
                if data_content != '[DONE]':
                    try:
                        parsed_data = json.loads(data_content)
                        if 'token' in parsed_data:
                            print(parsed_data['token'], end='', flush=True)
                        elif 'reply' in parsed_data:
                            print(f"\n\nFull reply: {parsed_data['reply']}")
                    except json.JSONDecodeError:
                        pass
    print("\n")

def test_auth_failure():
    """Test authentication failure"""
    print("🔒 Testing authentication failure...")
    bad_headers = {
        "X-API-KEY": "wrong-key",
        "Content-Type": "application/json"
    }
    
    data = {"text": "This should fail"}
    response = requests.post(f"{BASE_URL}/sentiment", headers=bad_headers, json=data)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

def test_validation_error():
    """Test validation error for short text"""
    print("❌ Testing validation error for short text...")
    data = {"text": "Too short"}  # Less than 50 characters
    
    response = requests.post(f"{BASE_URL}/summarize", headers=headers, json=data)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

if __name__ == "__main__":
    print("🚀 Starting API tests...\n")
    
    try:
        test_root()
        test_summarize()
        test_sentiment()
        test_paraphrase()
        test_chat()
        test_chat_stream()
        test_auth_failure()
        test_validation_error()
        
        print("✅ All tests completed!")
        
    except requests.exceptions.ConnectionError:
        print("❌ Could not connect to the API. Make sure the service is running at http://localhost:8000")
    except Exception as e:
        print(f"❌ An error occurred: {e}")