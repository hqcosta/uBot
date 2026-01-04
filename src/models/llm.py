import requests
from typing import Optional


class LLMService:
    def __init__(self, model: str = "llama2", base_url: str = "http://localhost:11434"):

        self.model = model
        self.base_url = base_url
        self.api_url = f"{base_url}/api/generate"
        self.chat_url = f"{base_url}/api/chat"

    def generate(self, prompt: str, max_tokens: int = 500, temperature: float = 0.7) -> str:
        try:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens
                }
            }

            print(f"Sending request to Ollama with model: {self.model}")
            response = requests.post(self.api_url, json=payload, timeout=120)

            print(f"Ollama response status: {response.status_code}")

            if response.status_code != 200:
                error_detail = response.text
                print(f"Ollama error: {error_detail}")
                return f"Erro Ollama ({response.status_code}): {error_detail}"

            response.raise_for_status()
            result = response.json()

            return result.get("response", "Sem resposta do modelo")

        except requests.exceptions.ConnectionError:
            return "Erro: Ollama não está rodando. Execute 'ollama serve' primeiro."
        except requests.exceptions.Timeout:
            return "Erro: Timeout ao aguardar resposta do Ollama. O modelo pode estar sobrecarregado."
        except Exception as e:
            print(f"Error generating response: {e}")
            return f"Desculpe, ocorreu um erro ao gerar a resposta: {str(e)}"

    def chat(self, system_prompt: str, user_message: str, max_tokens: int = 500) -> str:
        try:
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                "stream": False,
                "options": {
                    "num_predict": max_tokens
                }
            }

            print(f"Sending chat request to Ollama with model: {self.model}")
            response = requests.post(self.chat_url, json=payload, timeout=120)

            print(f"Ollama chat response status: {response.status_code}")

            if response.status_code != 200:
                error_detail = response.text
                print(f"Ollama chat error: {error_detail}")
                return f"Erro Ollama ({response.status_code}): {error_detail}"

            response.raise_for_status()
            result = response.json()

            return result.get("message", {}).get("content", "Sem resposta do modelo")

        except requests.exceptions.ConnectionError:
            return "Erro: Ollama não está rodando. Execute 'ollama serve' primeiro."
        except requests.exceptions.Timeout:
            return "Erro: Timeout ao aguardar resposta do Ollama."
        except Exception as e:
            print(f"Error in chat: {e}")
            return f"Desculpe, ocorreu um erro: {str(e)}"


def get_llm(model: str = "llama3.2:3b") -> LLMService:
    return LLMService(model=model)
