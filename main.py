from src.agent import run_agent
import os
from dotenv import load_dotenv

def main():
    # Load environment variables
    load_dotenv()
    
    # Check if environment variables are set
    required_vars = ["OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_CHAT_MODEL", "API_VERSION"]
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    
    if missing_vars:
        print("Warning: The following environment variables are not set:")
        for var in missing_vars:
            print(f"- {var}")
        print("Please check your .env file.")
        return
    
    print("🤖 LangGraph Chat Agent")
    print("------------------------")
    print("Type 'exit' to quit")
    
    try:
        while True:
            user_input = input("\nYou: ")
            
            if user_input.lower() in ["exit", "quit"]:
                print("Goodbye!")
                break
            
            # Run the agent with the user input
            try:
                response = run_agent(user_input)
                print(f"\nAgent: {response}")
            except Exception as e:
                print(f"\nError: {str(e)}")
                print("Try again with a different query.")
    except (KeyboardInterrupt, EOFError):
        print("\nSession terminated. Goodbye!")

if __name__ == "__main__":
    main()
