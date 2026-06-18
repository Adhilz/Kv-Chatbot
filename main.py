from dotenv import load_dotenv
import os

from openai import OpenAI
from openai.types.responses import ResponseInputItemParam

load_dotenv()

LITELLM_BASE_URL = os.getenv("LITELLM_BASE_URL")
LITELLM_API_KEY = os.getenv("LITELLM_API_KEY")


class SimpleAgent:
    def __init__(self, temperature: float, model: str):
        self.temperature = temperature
        self.model = model

        self.client = OpenAI(
            base_url=LITELLM_BASE_URL,
            api_key=LITELLM_API_KEY,
        )

        # Conversation memory stored in RAM
        self._history: list[ResponseInputItemParam] = []

        self.system_prompt = """
You are KV, a helpful AI assistant.

Be conversational and concise.

If the user wants to quit or asks how to quit,
tell them to type '/exit'.
"""

    def prompt(self, message: str):
        # Save user message
        self._history.append(
            {
                "role": "user",
                "content": message,
            }
        )

        response = self.client.responses.create(
            model=self.model,
            input=self._history,
            temperature=self.temperature,
            instructions=self.system_prompt,
        )

        assistant_reply = response.output_text

        # Save assistant reply
        self._history.append(
            {
                "role": "assistant",
                "content": assistant_reply,
            }
        )

        return {
            "content": assistant_reply,
            "input_tokens": response.usage.input_tokens if response.usage else 0,
            "output_tokens": response.usage.output_tokens if response.usage else 0,
        }

    def show_history(self):
        if not self._history:
            print("\nNo conversation history.\n")
            return

        print("\n===== CHAT HISTORY =====")

        for index, msg in enumerate(self._history, start=1):
            print(f"\n{index}. [{msg['role'].upper()}]")
            print(msg["content"])

        print("\n========================\n")

    def clear_history(self):
        self._history.clear()
        print("\nHistory cleared.\n")


def main():
    agent = SimpleAgent(
        temperature=0.7,
        model="openai/gpt-4o-mini",
    )

    print("\nKV Chatbot Started")
    print("\nCommands:")
    print("  /history  - Show conversation history")
    print("  /clear    - Clear conversation history")
    print("  /exit     - Quit the chatbot\n")

    while True:
        user_message = input("You: ").strip()

        if not user_message:
            continue

        if user_message.lower() == "/exit":
            print("\nKV: Goodbye!\n")
            break

        if user_message.lower() == "/history":
            agent.show_history()
            continue

        if user_message.lower() == "/clear":
            agent.clear_history()
            continue

        try:
            result = agent.prompt(user_message)

            print(f"\nKV: {result['content']}\n")

            print(
                f"[tokens: {result['input_tokens']} in, "
                f"{result['output_tokens']} out]\n"
            )

        except Exception as e:
            print(f"\nError: {e}\n")


if __name__ == "__main__":
    main()