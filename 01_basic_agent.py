"""
01_basic_agent.py - Basic Strands Agent with AWS Bedrock

This example demonstrates:
- Creating a simple agent with Bedrock as the model provider
- Using built-in tools (calculator)
- Basic agent invocation

Prerequisites:
- AWS credentials configured
- Claude 4 Sonnet enabled in Bedrock (us-west-2)
"""

import os
from strands import Agent
from strands_tools import calculator

# Optional: Set AWS region explicitly
os.environ.setdefault("AWS_DEFAULT_REGION", "us-west-2")


def main():
    print("=" * 60)
    print("BASIC STRANDS AGENT WITH AWS BEDROCK")
    print("=" * 60)

    # Create agent with default Bedrock provider (Claude 4 Sonnet)
    # The agent automatically uses AWS credentials from environment
    agent = Agent(
        tools=[calculator],
        system_prompt="""You are a helpful AI assistant with access to a calculator.
        When asked math questions, use the calculator tool to compute accurate results.
        Always show your work and explain the calculation."""
    )

    # Example 1: Simple calculation
    print("\n--- Example 1: Simple Calculation ---")
    response = agent("What is 1764 divided by 42?")
    print(f"Response: {response}")

    # Example 2: Complex calculation
    print("\n--- Example 2: Complex Calculation ---")
    response = agent("Calculate the compound interest on $10,000 at 7% annual rate for 5 years")
    print(f"Response: {response}")

    # Example 3: Multi-step problem
    print("\n--- Example 3: Multi-step Problem ---")
    response = agent("""
    I want to invest $50,000.
    If I split it 60% in stocks (expected 10% return) and 40% in bonds (expected 5% return),
    what would be my total portfolio value after 3 years assuming annual compounding?
    """)
    print(f"Response: {response}")

    print("\n" + "=" * 60)
    print("BASIC AGENT DEMO COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
