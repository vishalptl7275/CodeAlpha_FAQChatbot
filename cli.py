from pathlib import Path
from chatbot import FAQChatbot


def main():
    bot = FAQChatbot(Path(__file__).parent / "data" / "faqs.json")
    print("FAQ Chatbot ready! Type 'quit' to exit.\n")
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBot: Goodbye!")
            break
        if user_input.lower() in {"quit", "exit"}:
            print("Bot: Goodbye!")
            break
        result = bot.get_response(user_input)
        print(f"Bot ({result['confidence']:.2f}): {result['answer']}\n")


if __name__ == "__main__":
    main()
