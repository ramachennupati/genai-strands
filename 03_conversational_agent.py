"""
03_conversational_agent.py - Conversational Agent with Memory

This example demonstrates:
- Creating an agent with conversation memory
- Maintaining context across multiple interactions
- Session management
- Conversation history

Prerequisites:
- AWS credentials configured
- Claude 4 Sonnet enabled in Bedrock (us-west-2)
"""

import os
import json
from datetime import datetime
from strands import Agent
from strands.models.bedrock import BedrockModel
from strands_tools import calculator

# Set AWS region
os.environ.setdefault("AWS_DEFAULT_REGION", "us-west-2")


class ConversationMemory:
    """Simple in-memory conversation storage."""

    def __init__(self, max_history: int = 20):
        self.history = []
        self.max_history = max_history
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.metadata = {
            "created_at": datetime.now().isoformat(),
            "turns": 0,
        }

    def add_turn(self, role: str, content: str):
        """Add a conversation turn to history."""
        self.history.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        })
        self.metadata["turns"] += 1

        # Trim history if too long
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]

    def get_context(self) -> str:
        """Get conversation history as context string."""
        if not self.history:
            return ""

        context_parts = ["Previous conversation:"]
        for turn in self.history:
            role = "User" if turn["role"] == "user" else "Assistant"
            context_parts.append(f"{role}: {turn['content']}")

        return "\n".join(context_parts)

    def clear(self):
        """Clear conversation history."""
        self.history = []
        self.metadata["turns"] = 0

    def save_to_file(self, filepath: str):
        """Save conversation to JSON file."""
        data = {
            "session_id": self.session_id,
            "metadata": self.metadata,
            "history": self.history
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

    def load_from_file(self, filepath: str):
        """Load conversation from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        self.session_id = data.get("session_id", self.session_id)
        self.metadata = data.get("metadata", self.metadata)
        self.history = data.get("history", [])


class ConversationalAgent:
    """Agent wrapper with conversation memory."""

    def __init__(self, system_prompt: str = None, tools: list = None):
        self.memory = ConversationMemory()

        # Default system prompt
        self.base_prompt = system_prompt or """You are a helpful AI assistant with excellent memory.
You remember previous parts of our conversation and can refer back to them.
When the user references something from earlier, use the conversation history to provide context-aware responses.
Be friendly, helpful, and maintain continuity in the conversation."""

        # Configure Bedrock model
        self.model = BedrockModel(
            model_id="us.anthropic.claude-sonnet-4-20250514-v1:0",
            region_name="us-west-2",
            temperature=0.7,
            max_tokens=2048,
        )

        # Create base agent
        self.tools = tools or [calculator]
        self._create_agent()

    def _create_agent(self):
        """Create or recreate the agent with current context."""
        context = self.memory.get_context()

        if context:
            full_prompt = f"{self.base_prompt}\n\n{context}\n\nContinue the conversation naturally."
        else:
            full_prompt = self.base_prompt

        self.agent = Agent(
            model=self.model,
            tools=self.tools,
            system_prompt=full_prompt,
        )

    def chat(self, user_message: str) -> str:
        """Process a chat message and return response."""
        # Add user message to memory
        self.memory.add_turn("user", user_message)

        # Recreate agent with updated context
        self._create_agent()

        # Get response
        response = self.agent(user_message)
        response_text = str(response)

        # Add assistant response to memory
        self.memory.add_turn("assistant", response_text)

        return response_text

    def get_summary(self) -> str:
        """Get a summary of the conversation."""
        if not self.memory.history:
            return "No conversation history yet."

        prompt = f"""Based on this conversation history, provide a brief summary:

{self.memory.get_context()}

Summarize the key topics discussed and any conclusions or decisions made."""

        return self.agent(prompt)

    def reset(self):
        """Reset conversation history."""
        self.memory.clear()
        self._create_agent()
        print("Conversation history cleared.")


def interactive_chat():
    """Run an interactive chat session."""
    print("=" * 60)
    print("CONVERSATIONAL AGENT WITH MEMORY")
    print("=" * 60)
    print("\nCommands:")
    print("  /history  - Show conversation history")
    print("  /summary  - Get conversation summary")
    print("  /clear    - Clear conversation history")
    print("  /save     - Save conversation to file")
    print("  /quit     - Exit the chat")
    print("=" * 60)

    agent = ConversationalAgent()

    while True:
        try:
            user_input = input("\nYou: ").strip()

            if not user_input:
                continue

            # Handle commands
            if user_input.lower() == "/quit":
                print("Goodbye!")
                break
            elif user_input.lower() == "/history":
                print("\n--- Conversation History ---")
                for turn in agent.memory.history:
                    role = "You" if turn["role"] == "user" else "AI"
                    print(f"{role}: {turn['content'][:100]}...")
                print("---")
                continue
            elif user_input.lower() == "/summary":
                print("\n--- Conversation Summary ---")
                print(agent.get_summary())
                print("---")
                continue
            elif user_input.lower() == "/clear":
                agent.reset()
                continue
            elif user_input.lower() == "/save":
                filename = f"conversation_{agent.memory.session_id}.json"
                agent.memory.save_to_file(filename)
                print(f"Conversation saved to {filename}")
                continue

            # Regular chat
            response = agent.chat(user_input)
            print(f"\nAssistant: {response}")

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")
            continue


def demo_conversation():
    """Demo a multi-turn conversation showing memory."""
    print("=" * 60)
    print("DEMO: Multi-turn Conversation with Memory")
    print("=" * 60)

    agent = ConversationalAgent()

    # Simulate a multi-turn conversation
    conversations = [
        "Hi! My name is Alex and I'm interested in investing.",
        "I have about $50,000 to invest and I'm 35 years old.",
        "What's my name again, and how much did I say I wanted to invest?",
        "Given my age and investment amount, what asset allocation would you recommend?",
        "Can you calculate what my portfolio might be worth in 20 years if it grows at 7% annually?",
        "Remind me of the key points from our conversation.",
    ]

    for i, message in enumerate(conversations, 1):
        print(f"\n--- Turn {i} ---")
        print(f"User: {message}")
        response = agent.chat(message)
        print(f"Assistant: {response}")

    print("\n" + "=" * 60)
    print("DEMO COMPLETE - Agent remembered context across all turns!")
    print("=" * 60)


def main():
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--demo":
        demo_conversation()
    else:
        interactive_chat()


if __name__ == "__main__":
    main()
