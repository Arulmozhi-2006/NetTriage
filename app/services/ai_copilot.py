import json
import urllib.request
import urllib.error


OLLAMA_URL = "http://localhost:11434"
MODEL_NAME = "qwen2.5:1.5b-instruct"


class AICopilotService:

    def check_connection(self):
        url = f"{OLLAMA_URL}/api/tags"
        request = urllib.request.Request(url, method="GET")

        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                data = json.loads(response.read().decode("utf-8"))

            models = [
                model.get("name", "")
                for model in data.get("models", [])
            ]

            if MODEL_NAME not in models:
                return False, f"Model {MODEL_NAME} is not installed."

            return True, "Ollama is connected and the required model is available."

        except (urllib.error.URLError, TimeoutError, OSError) as error:
            return False, f"Unable to connect to Ollama: {error}"

    def chat(self, messages):
        payload = {
            "model": MODEL_NAME,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0.2
            }
        }

        request = urllib.request.Request(
            f"{OLLAMA_URL}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                result = json.loads(response.read().decode("utf-8"))

            content = result.get("message", {}).get("content", "").strip()

            if not content:
                raise RuntimeError("Ollama returned an empty response.")

            return content

        except urllib.error.HTTPError as error:
            details = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Ollama API error ({error.code}): {details}"
            ) from error

        except urllib.error.URLError as error:
            raise RuntimeError(
                f"Could not reach Ollama: {error.reason}"
            ) from error

        except TimeoutError as error:
            raise RuntimeError("Ollama request timed out.") from error


def create_ai_copilot_service():
    return AICopilotService()
