# Gen AI Applications with AWS Bedrock & Strands Agents

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![AWS Bedrock](https://img.shields.io/badge/AWS-Bedrock-orange.svg)](https://aws.amazon.com/bedrock/)
[![Strands Agents](https://img.shields.io/badge/Strands-Agents-green.svg)](https://strandsagents.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A collection of sample Gen AI applications built using **AWS Bedrock** and the **Strands Agents SDK**. These examples demonstrate how to build production-ready AI agents with various capabilities including tool use, memory, multi-agent orchestration, and RAG (Retrieval-Augmented Generation).

## Table of Contents

- [Features](#features)
- [Documentation](#documentation)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Examples](#examples)
  - [1. Basic Agent](#1-basic-agent)
  - [2. Stock Analyst Agent](#2-stock-analyst-agent)
  - [3. Conversational Agent with Memory](#3-conversational-agent-with-memory)
  - [4. Multi-Agent System](#4-multi-agent-system)
  - [5. RAG Agent](#5-rag-agent)
- [Custom Tools](#custom-tools)
- [Architecture](#architecture)
- [Configuration](#configuration)
- [Contributing](#contributing)
- [Resources](#resources)
- [License](#license)

## Documentation

| Document | Description |
|----------|-------------|
| [SETUP.md](SETUP.md) | Complete setup guide with AWS configuration and troubleshooting |
| [TUTORIAL.md](TUTORIAL.md) | Step-by-step code explanations for all examples |
| [DIAGRAMS.md](DIAGRAMS.md) | Architecture diagrams, class diagrams, and sequence diagrams |
| [test_setup.py](test_setup.py) | Verification script to test your installation |

## Features

- **AWS Bedrock Integration**: Seamless integration with Claude 4 Sonnet via Amazon Bedrock
- **Custom Tools**: Stock analysis, web fetching, and more
- **Conversation Memory**: Maintain context across multiple interactions
- **Multi-Agent Orchestration**: Coordinate multiple specialized agents
- **RAG Capabilities**: Vector search with FAISS and sentence-transformers
- **Production Ready**: Follows best practices for building AI agents

## Prerequisites

1. **Python 3.10+**
2. **AWS Account** with Bedrock access
3. **AWS CLI** configured with credentials
4. **Model Access**: Enable Claude 4 Sonnet in Amazon Bedrock (us-west-2 region)

### Enable Bedrock Model Access

1. Go to [Amazon Bedrock Console](https://console.aws.amazon.com/bedrock/)
2. Navigate to "Model access" in the left sidebar
3. Request access to "Claude 4 Sonnet" (Anthropic)
4. Wait for approval (usually instant)

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/genai-strands-demo.git
cd genai-strands-demo
```

### 2. Create Virtual Environment

```bash
# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Activate (Linux/Mac)
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure AWS Credentials

```bash
aws configure
# Enter your:
# - AWS Access Key ID
# - AWS Secret Access Key
# - Default region: us-west-2
# - Default output format: json
```

## Project Structure

```
genai-strands-demo/
├── README.md                      # This file
├── requirements.txt               # Python dependencies
├── .gitignore                     # Git ignore file
│
├── 01_basic_agent.py              # Simple agent with calculator
├── 02_stock_analyst_agent.py      # Stock analysis AI agent
├── 03_conversational_agent.py     # Agent with conversation memory
├── 04_multi_agent_system.py       # Multi-agent orchestration
├── 05_rag_agent.py                # RAG with vector search
│
└── tools/
    ├── __init__.py                # Tools package
    ├── stock_tools.py             # Stock analysis tools
    └── web_tools.py               # Web fetching tools
```

## Examples

### 1. Basic Agent

**File:** `01_basic_agent.py`

A simple agent demonstrating basic Strands functionality with a calculator tool.

```bash
python 01_basic_agent.py
```

```python
from strands import Agent
from strands_tools import calculator

agent = Agent(tools=[calculator])
response = agent("What is the square root of 1764?")
print(response)
```

**Output:**
```
The square root of 1764 is 42.
```

---

### 2. Stock Analyst Agent

**File:** `02_stock_analyst_agent.py`

An AI-powered stock analyst with real-time data, technical analysis, and investment recommendations.

```bash
python 02_stock_analyst_agent.py
```

**Features:**
- Real-time stock prices via yfinance
- Technical indicators (RSI, MACD, Bollinger Bands)
- Fundamental analysis (P/E, revenue, margins)
- Earnings information and analyst targets
- News sentiment analysis

**Example Usage:**
```python
from strands import Agent
from tools.stock_tools import get_stock_price, calculate_technical_indicators

agent = Agent(
    tools=[get_stock_price, calculate_technical_indicators],
    system_prompt="You are an expert financial analyst..."
)

response = agent("Analyze NVDA stock with technical indicators")
```

---

### 3. Conversational Agent with Memory

**File:** `03_conversational_agent.py`

An agent that maintains conversation history and context across multiple interactions.

```bash
# Demo mode (shows multi-turn conversation)
python 03_conversational_agent.py --demo

# Interactive mode
python 03_conversational_agent.py
```

**Commands:**
- `/history` - Show conversation history
- `/summary` - Get conversation summary
- `/clear` - Clear conversation history
- `/save` - Save conversation to file
- `/quit` - Exit

**Example:**
```
You: My name is Alex and I have $50,000 to invest.
AI: Nice to meet you, Alex! With $50,000 to invest...

You: What's my name and how much did I say I wanted to invest?
AI: Your name is Alex, and you mentioned you have $50,000 to invest.
```

---

### 4. Multi-Agent System

**File:** `04_multi_agent_system.py`

Orchestrated agents working together in a research pipeline.

```bash
python 04_multi_agent_system.py
```

**Architecture:**
```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  Researcher  │ ──▶ │   Analyst    │ ──▶ │    Writer    │
│    Agent     │     │    Agent     │     │    Agent     │
└──────────────┘     └──────────────┘     └──────────────┘
   Gathers data       Analyzes data       Creates reports
```

**Example:**
```python
orchestrator = InvestmentResearchOrchestrator()

# Full research pipeline
report = orchestrator.run_full_research("NVDA")

# Quick analysis
analysis = orchestrator.run_quick_analysis("AAPL")

# Compare multiple stocks
comparison = orchestrator.compare_stocks(["VRT", "ETN", "AVGO"])
```

---

### 5. RAG Agent

**File:** `05_rag_agent.py`

Retrieval-Augmented Generation agent with vector search capabilities.

```bash
python 05_rag_agent.py
```

**Features:**
- Document chunking and processing
- Vector embeddings with sentence-transformers
- FAISS vector store for similarity search
- Knowledge-grounded responses

**Example:**
```python
rag_agent = RAGAgent()

# Add documents to knowledge base
rag_agent.add_documents([
    "Your document content here...",
    "Another document..."
])

# Query with RAG
response = rag_agent.query("What are the key data center stocks?")
```

## Custom Tools

### Stock Analysis Tools (`tools/stock_tools.py`)

| Tool | Description |
|------|-------------|
| `get_stock_price(ticker)` | Get current stock price and quote |
| `get_stock_info(ticker)` | Get company fundamentals |
| `get_stock_history(ticker, period)` | Get historical price data |
| `calculate_technical_indicators(ticker)` | Calculate RSI, MACD, etc. |
| `get_earnings_info(ticker)` | Get earnings dates and estimates |

### Web Tools (`tools/web_tools.py`)

| Tool | Description |
|------|-------------|
| `fetch_webpage(url)` | Fetch and parse webpage content |
| `extract_financial_news(ticker)` | Get recent news for a stock |

### Creating Custom Tools

```python
from strands import tool

@tool
def my_custom_tool(param1: str, param2: int) -> dict:
    """
    Description of what this tool does.

    Args:
        param1: Description of param1
        param2: Description of param2

    Returns:
        Dictionary with results
    """
    # Your logic here
    return {"result": "value"}

# Use in agent
agent = Agent(tools=[my_custom_tool])
```

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Your Application                         │
├─────────────────────────────────────────────────────────────┤
│                    Strands Agents SDK                        │
│  ┌───────────┐  ┌───────────┐  ┌───────────┐  ┌───────────┐ │
│  │   Agent   │  │   Tools   │  │  Memory   │  │    RAG    │ │
│  └───────────┘  └───────────┘  └───────────┘  └───────────┘ │
├─────────────────────────────────────────────────────────────┤
│                      AWS Bedrock                             │
│  ┌─────────────────────────────────────────────────────────┐│
│  │              Claude 4 Sonnet (Foundation Model)          ││
│  └─────────────────────────────────────────────────────────┘│
├─────────────────────────────────────────────────────────────┤
│                    External Services                         │
│  ┌───────────┐  ┌───────────┐  ┌───────────┐               │
│  │  yfinance │  │   FAISS   │  │  Web APIs │               │
│  └───────────┘  └───────────┘  └───────────┘               │
└─────────────────────────────────────────────────────────────┘
```

## Configuration

### Environment Variables

```bash
# AWS Configuration
export AWS_DEFAULT_REGION=us-west-2
export AWS_ACCESS_KEY_ID=your_access_key
export AWS_SECRET_ACCESS_KEY=your_secret_key

# Optional: Custom model
export BEDROCK_MODEL_ID=us.anthropic.claude-sonnet-4-20250514-v1:0
```

### Model Configuration

```python
from strands.models.bedrock import BedrockModel

model = BedrockModel(
    model_id="us.anthropic.claude-sonnet-4-20250514-v1:0",
    region_name="us-west-2",
    temperature=0.3,      # Lower = more deterministic
    max_tokens=4096,      # Maximum response length
)

agent = Agent(model=model, tools=[...])
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## Resources

- [Strands Agents Documentation](https://strandsagents.com/latest/documentation/docs/)
- [Strands Agents GitHub](https://github.com/strands-agents/sdk-python)
- [AWS Bedrock Documentation](https://docs.aws.amazon.com/bedrock/)
- [Strands Agents Samples](https://github.com/strands-agents/samples)
- [Getting Started Course](https://github.com/aws-samples/sample-getting-started-with-strands-agents-course)
- [AWS Blog: Introducing Strands Agents](https://aws.amazon.com/blogs/opensource/introducing-strands-agents-an-open-source-ai-agents-sdk/)

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

**Built with AWS Bedrock & Strands Agents SDK**
