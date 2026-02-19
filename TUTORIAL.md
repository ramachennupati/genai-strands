# Step-by-Step Code Tutorial

This tutorial provides detailed explanations of each example, breaking down the code line by line to help you understand how to build Gen AI applications with AWS Bedrock and Strands Agents.

## Table of Contents

1. [Understanding Strands Agents](#1-understanding-strands-agents)
2. [Example 1: Basic Agent](#2-example-1-basic-agent)
3. [Example 2: Stock Analyst Agent](#3-example-2-stock-analyst-agent)
4. [Example 3: Conversational Agent](#4-example-3-conversational-agent)
5. [Example 4: Multi-Agent System](#5-example-4-multi-agent-system)
6. [Example 5: RAG Agent](#6-example-5-rag-agent)
7. [Creating Custom Tools](#7-creating-custom-tools)
8. [Best Practices](#8-best-practices)

---

## 1. Understanding Strands Agents

### What is Strands Agents?

Strands Agents is an open-source SDK that provides a model-driven approach to building AI agents. It's used in production by AWS services like Amazon Q Developer and AWS Glue.

### Core Concepts

```
┌─────────────────────────────────────────────────────────┐
│                        AGENT                             │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐     │
│  │    Model    │  │    Tools    │  │   Prompt    │     │
│  │  (Bedrock)  │  │ (Functions) │  │  (System)   │     │
│  └─────────────┘  └─────────────┘  └─────────────┘     │
└─────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────┐
│                    USER MESSAGE                          │
│            "Analyze NVDA stock price"                    │
└─────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────┐
│                   AGENT RESPONSE                         │
│    (Uses tools, generates analysis, returns result)      │
└─────────────────────────────────────────────────────────┘
```

### Key Components

| Component | Description |
|-----------|-------------|
| **Agent** | The main class that orchestrates everything |
| **Model** | The LLM (Claude via Bedrock) that powers the agent |
| **Tools** | Functions the agent can call to perform actions |
| **System Prompt** | Instructions that define the agent's behavior |

---

## 2. Example 1: Basic Agent

**File:** `01_basic_agent.py`

This example demonstrates the simplest possible Strands Agent.

### Complete Code Walkthrough

```python
"""
01_basic_agent.py - Basic Strands Agent with AWS Bedrock
"""

# ============================================================
# STEP 1: Import Required Modules
# ============================================================

import os
from strands import Agent                    # Main Agent class
from strands_tools import calculator         # Built-in calculator tool

# ============================================================
# STEP 2: Configure AWS Region
# ============================================================

# Set the AWS region for Bedrock
# us-west-2 has the best Claude model availability
os.environ.setdefault("AWS_DEFAULT_REGION", "us-west-2")
```

**Explanation:**
- `strands.Agent` is the core class that creates an AI agent
- `strands_tools.calculator` is a pre-built tool for math operations
- We set the AWS region to `us-west-2` where Bedrock models are available

```python
# ============================================================
# STEP 3: Create the Agent
# ============================================================

def main():
    # Create an agent with:
    # - tools: List of functions the agent can use
    # - system_prompt: Instructions for the agent's behavior

    agent = Agent(
        tools=[calculator],  # Give the agent access to calculator
        system_prompt="""You are a helpful AI assistant with access to a calculator.
        When asked math questions, use the calculator tool to compute accurate results.
        Always show your work and explain the calculation."""
    )
```

**Explanation:**
- `Agent()` creates a new agent instance
- `tools=[calculator]` gives the agent access to the calculator function
- `system_prompt` defines how the agent should behave
- By default, the agent uses Claude Sonnet via AWS Bedrock

```python
    # ============================================================
    # STEP 4: Use the Agent
    # ============================================================

    # Simply call the agent with a string message
    # The agent will:
    # 1. Understand the request
    # 2. Decide to use the calculator tool
    # 3. Execute the calculation
    # 4. Return a formatted response

    response = agent("What is 1764 divided by 42?")
    print(f"Response: {response}")
```

**Explanation:**
- Calling `agent("message")` sends the message to the LLM
- The agent automatically decides whether to use tools
- The response is returned as a string

### How Tool Calling Works

```
User: "What is 1764 divided by 42?"
          │
          ▼
┌─────────────────────────────────────┐
│         Claude (via Bedrock)         │
│  "I need to calculate 1764 ÷ 42"    │
│  "I'll use the calculator tool"      │
└─────────────────────────────────────┘
          │
          ▼
┌─────────────────────────────────────┐
│         Calculator Tool              │
│  calculator(1764, "/", 42)          │
│  Returns: 42.0                       │
└─────────────────────────────────────┘
          │
          ▼
┌─────────────────────────────────────┐
│         Claude (via Bedrock)         │
│  "1764 divided by 42 equals 42"     │
└─────────────────────────────────────┘
          │
          ▼
Response: "1764 divided by 42 equals 42"
```

---

## 3. Example 2: Stock Analyst Agent

**File:** `02_stock_analyst_agent.py`

This example shows how to create custom tools and build a specialized agent.

### Understanding Custom Tools

```python
# ============================================================
# STEP 1: Creating a Custom Tool
# ============================================================

# File: tools/stock_tools.py

from strands import tool  # The @tool decorator
import yfinance as yf     # For stock data

@tool
def get_stock_price(ticker: str) -> dict:
    """
    Get the current stock price and basic quote information.

    Args:
        ticker: Stock ticker symbol (e.g., 'AAPL', 'NVDA', 'TSLA')

    Returns:
        Dictionary with current price, change, volume, and market cap
    """
```

**Key Points about @tool decorator:**
- Converts any Python function into a tool the agent can use
- The **docstring** is critical - it tells the LLM what the tool does
- **Type hints** (`: str`, `-> dict`) help the LLM understand parameters
- The LLM reads the docstring to decide when/how to use the tool

```python
    # Implementation
    try:
        stock = yf.Ticker(ticker.upper())  # Create yfinance Ticker object
        info = stock.info                   # Get stock information

        # Extract relevant data
        current_price = info.get('currentPrice', 0)
        previous_close = info.get('previousClose', 0)
        change = current_price - previous_close
        change_pct = (change / previous_close * 100) if previous_close else 0

        # Return structured data
        return {
            "ticker": ticker.upper(),
            "current_price": round(current_price, 2),
            "change": round(change, 2),
            "change_percent": round(change_pct, 2),
            "volume": info.get('volume', 0),
            "market_cap": info.get('marketCap', 0),
        }
    except Exception as e:
        return {"error": f"Failed to get stock price: {str(e)}"}
```

**Best Practices for Tools:**
1. Always handle exceptions gracefully
2. Return structured data (dictionaries work well)
3. Include error information in the return value
4. Use clear, descriptive docstrings

### Creating the Stock Analyst Agent

```python
# ============================================================
# STEP 2: Configure the Model
# ============================================================

from strands.models.bedrock import BedrockModel

# Create a Bedrock model with custom settings
model = BedrockModel(
    model_id="us.anthropic.claude-sonnet-4-20250514-v1:0",  # Model identifier
    region_name="us-west-2",                                  # AWS region
    temperature=0.3,      # Lower = more deterministic/factual
    max_tokens=4096,      # Maximum response length
)
```

**Model Parameters:**
| Parameter | Description | Typical Values |
|-----------|-------------|----------------|
| `temperature` | Randomness/creativity | 0.0-1.0 (lower = more factual) |
| `max_tokens` | Response length limit | 1000-8000 |
| `top_p` | Nucleus sampling | 0.1-1.0 |

```python
# ============================================================
# STEP 3: Create the Agent with Multiple Tools
# ============================================================

agent = Agent(
    model=model,  # Use our custom Bedrock model
    tools=[
        get_stock_price,               # Get current price
        get_stock_info,                # Get company fundamentals
        get_stock_history,             # Get historical data
        calculate_technical_indicators, # Calculate RSI, MACD, etc.
        get_earnings_info,             # Get earnings data
    ],
    system_prompt=STOCK_ANALYST_PROMPT,  # Detailed instructions
)
```

### The System Prompt

```python
STOCK_ANALYST_PROMPT = """You are an expert financial analyst...

Your capabilities:
1. Get real-time stock prices and quotes
2. Analyze company fundamentals (P/E, revenue, margins, etc.)
3. Calculate and interpret technical indicators (RSI, MACD, Moving Averages)
...

When analyzing stocks, you should:
- Always start by getting the current price and basic info
- Look at both technical and fundamental factors
...
"""
```

**System Prompt Tips:**
1. Define the agent's role clearly ("You are an expert...")
2. List available capabilities
3. Provide step-by-step instructions
4. Include output format guidelines
5. Add any disclaimers or constraints

### Using the Stock Analyst

```python
# Single stock analysis
response = agent("""
Please provide a comprehensive analysis of NVDA stock:
1. Get the current stock price
2. Check technical indicators
3. Provide your recommendation
""")

# The agent will:
# 1. Call get_stock_price("NVDA")
# 2. Call calculate_technical_indicators("NVDA")
# 3. Synthesize the data into analysis
# 4. Return a formatted response
```

---

## 4. Example 3: Conversational Agent

**File:** `03_conversational_agent.py`

This example shows how to maintain conversation history across multiple interactions.

### The Memory System

```python
# ============================================================
# STEP 1: Create a Memory Class
# ============================================================

class ConversationMemory:
    """Simple in-memory conversation storage."""

    def __init__(self, max_history: int = 20):
        self.history = []           # List of conversation turns
        self.max_history = max_history
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    def add_turn(self, role: str, content: str):
        """Add a conversation turn to history."""
        self.history.append({
            "role": role,           # "user" or "assistant"
            "content": content,
            "timestamp": datetime.now().isoformat()
        })

        # Keep only the last N turns to avoid context overflow
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]
```

**Why Memory Matters:**
- LLMs are stateless - they don't remember previous messages
- We need to explicitly pass conversation history
- Memory allows multi-turn conversations

### Injecting Memory into the Agent

```python
# ============================================================
# STEP 2: Create Agent with Memory Context
# ============================================================

def _create_agent(self):
    """Create agent with current conversation context."""

    # Get conversation history as a string
    context = self.memory.get_context()

    # Include history in the system prompt
    if context:
        full_prompt = f"""
{self.base_prompt}

{context}

Continue the conversation naturally, remembering what was discussed.
"""
    else:
        full_prompt = self.base_prompt

    # Create new agent with updated context
    self.agent = Agent(
        model=self.model,
        tools=self.tools,
        system_prompt=full_prompt,
    )
```

### Conversation Flow

```python
# ============================================================
# STEP 3: The Chat Method
# ============================================================

def chat(self, user_message: str) -> str:
    """Process a chat message and return response."""

    # 1. Save user message to memory
    self.memory.add_turn("user", user_message)

    # 2. Recreate agent with updated context
    self._create_agent()

    # 3. Get response from agent
    response = self.agent(user_message)
    response_text = str(response)

    # 4. Save assistant response to memory
    self.memory.add_turn("assistant", response_text)

    return response_text
```

### Example Conversation

```
Turn 1:
User: "My name is Alex and I have $50,000 to invest."
Memory: [{"role": "user", "content": "My name is Alex..."}]
Agent: "Nice to meet you, Alex! With $50,000..."
Memory: [{"role": "user", ...}, {"role": "assistant", ...}]

Turn 2:
User: "What's my name and how much do I have?"
Memory now includes Turn 1, so agent knows context
Agent: "Your name is Alex, and you have $50,000 to invest."
```

---

## 5. Example 4: Multi-Agent System

**File:** `04_multi_agent_system.py`

This example demonstrates orchestrating multiple specialized agents.

### The Multi-Agent Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    ORCHESTRATOR                          │
│  (Coordinates the workflow between agents)               │
└─────────────────────────────────────────────────────────┘
          │
          ▼
┌─────────────────────────────────────────────────────────┐
│                  RESEARCHER AGENT                        │
│  - Has access to data gathering tools                    │
│  - Focuses on FACTS, not opinions                        │
│  - Returns structured data                               │
└─────────────────────────────────────────────────────────┘
          │ (passes research data)
          ▼
┌─────────────────────────────────────────────────────────┐
│                   ANALYST AGENT                          │
│  - Has access to analysis tools                          │
│  - Interprets data, identifies trends                    │
│  - Returns insights and recommendations                  │
└─────────────────────────────────────────────────────────┘
          │ (passes analysis)
          ▼
┌─────────────────────────────────────────────────────────┐
│                    WRITER AGENT                          │
│  - No tools needed (just writing)                        │
│  - Creates polished reports                              │
│  - Returns formatted output                              │
└─────────────────────────────────────────────────────────┘
```

### Creating Specialized Agents

```python
# ============================================================
# STEP 1: Researcher Agent (Data Gathering)
# ============================================================

class ResearcherAgent:
    def __init__(self):
        self.model = BedrockModel(
            model_id="us.anthropic.claude-sonnet-4-20250514-v1:0",
            temperature=0.2,  # LOW temperature for factual data
        )

        self.agent = Agent(
            model=self.model,
            tools=[
                get_stock_price,
                get_stock_info,
                get_stock_history,
                get_earnings_info,
            ],
            system_prompt="""You are a financial research specialist.
            Your job is to gather comprehensive data.
            Focus on FACTS and DATA - no opinions or recommendations.
            Be thorough and include specific numbers."""
        )

    def research(self, topic: str):
        result = self.agent(f"Research and gather all data on: {topic}")
        return result
```

**Key Design Points:**
- Low temperature (0.2) for factual responses
- Multiple data-gathering tools
- System prompt emphasizes facts over opinions

```python
# ============================================================
# STEP 2: Analyst Agent (Data Analysis)
# ============================================================

class AnalystAgent:
    def __init__(self):
        self.model = BedrockModel(
            temperature=0.4,  # Slightly higher for analytical insights
        )

        self.agent = Agent(
            model=self.model,
            tools=[calculate_technical_indicators],  # Only analysis tools
            system_prompt="""You are a senior financial analyst.
            Analyze data and provide actionable insights.
            Identify trends, risks, and opportunities.
            Support conclusions with specific data points."""
        )

    def analyze(self, research_data: str, focus: str = None):
        prompt = f"Analyze this data:\n{research_data}"
        if focus:
            prompt += f"\nFocus on: {focus}"
        return self.agent(prompt)
```

```python
# ============================================================
# STEP 3: Writer Agent (Report Generation)
# ============================================================

class WriterAgent:
    def __init__(self):
        self.model = BedrockModel(
            temperature=0.6,  # Higher for creative writing
        )

        self.agent = Agent(
            model=self.model,
            tools=[],  # No tools needed for writing
            system_prompt="""You are a professional financial writer.
            Create clear, compelling investment reports.
            Include specific data points throughout.
            End with actionable conclusions."""
        )

    def write_report(self, research: str, analysis: str):
        prompt = f"""Create a professional report based on:

RESEARCH: {research}

ANALYSIS: {analysis}

Write a comprehensive investment report."""
        return self.agent(prompt)
```

### The Orchestrator

```python
# ============================================================
# STEP 4: Orchestrate the Pipeline
# ============================================================

class InvestmentResearchOrchestrator:
    def __init__(self):
        self.researcher = ResearcherAgent()
        self.analyst = AnalystAgent()
        self.writer = WriterAgent()

    def run_full_research(self, ticker: str) -> str:
        print(f"Researching {ticker}...")

        # Step 1: Gather data
        research = self.researcher.research(ticker)

        # Step 2: Analyze data
        analysis = self.analyst.analyze(
            research,
            focus="investment potential and risks"
        )

        # Step 3: Write report
        report = self.writer.write_report(research, analysis)

        return report
```

### Using the Multi-Agent System

```python
orchestrator = InvestmentResearchOrchestrator()

# Full pipeline
report = orchestrator.run_full_research("NVDA")

# Compare multiple stocks
comparison = orchestrator.compare_stocks(["AAPL", "MSFT", "GOOGL"])
```

---

## 6. Example 5: RAG Agent

**File:** `05_rag_agent.py`

This example shows how to build a Retrieval-Augmented Generation (RAG) system.

### RAG Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    DOCUMENTS                             │
│  "Data centers require copper for wiring..."             │
│  "Nuclear power provides baseload energy..."             │
└─────────────────────────────────────────────────────────┘
          │
          ▼ (1. Chunk & Embed)
┌─────────────────────────────────────────────────────────┐
│                  VECTOR STORE                            │
│  [0.23, 0.87, 0.12, ...] → "Data centers..."            │
│  [0.45, 0.21, 0.98, ...] → "Nuclear power..."           │
└─────────────────────────────────────────────────────────┘
          │
          │ (2. Query: "What is copper used for?")
          ▼
┌─────────────────────────────────────────────────────────┐
│                SIMILARITY SEARCH                         │
│  Query embedding: [0.24, 0.85, 0.15, ...]               │
│  Most similar: "Data centers require copper..."          │
└─────────────────────────────────────────────────────────┘
          │
          ▼ (3. Retrieved context + Query)
┌─────────────────────────────────────────────────────────┐
│                    LLM (Claude)                          │
│  Context: "Data centers require copper for wiring..."    │
│  Query: "What is copper used for?"                       │
│  Response: "Copper is used for wiring in data centers.." │
└─────────────────────────────────────────────────────────┘
```

### Step 1: Document Processing

```python
class DocumentProcessor:
    """Handles document loading and chunking."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(self, text: str) -> List[Document]:
        """Split text into overlapping chunks."""
        chunks = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size

            # Try to break at sentence boundary
            if end < len(text):
                # Find last period, exclamation, or question mark
                for punct in ['. ', '! ', '? ']:
                    last_punct = text[start:end].rfind(punct)
                    if last_punct != -1:
                        end = start + last_punct + len(punct)
                        break

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(Document(content=chunk_text))

            # Move forward with overlap
            start = end - self.chunk_overlap

        return chunks
```

**Why Chunking?**
- LLMs have context limits
- Smaller chunks are more precise for retrieval
- Overlap ensures we don't lose context at boundaries

### Step 2: Embeddings

```python
class EmbeddingModel:
    """Generate vector embeddings for text."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def embed(self, text: str) -> np.ndarray:
        """Convert text to a vector."""
        return self.model.encode(text)
        # Returns: [0.23, 0.87, 0.12, ...] (384 dimensions)
```

**What are Embeddings?**
- Numerical representations of text meaning
- Similar texts have similar vectors
- Enable semantic (meaning-based) search

### Step 3: Vector Store

```python
class SimpleVectorStore:
    """Store and search document embeddings."""

    def __init__(self, embedding_dim: int = 384):
        import faiss
        self.index = faiss.IndexFlatL2(embedding_dim)
        self.documents = []

    def add_documents(self, documents: List[Document]):
        """Add documents to the store."""
        self.documents.extend(documents)
        embeddings = np.array([doc.embedding for doc in documents])
        self.index.add(embeddings.astype('float32'))

    def search(self, query_embedding: np.ndarray, k: int = 5):
        """Find most similar documents."""
        query = np.array([query_embedding]).astype('float32')
        distances, indices = self.index.search(query, k)
        return [self.documents[i] for i in indices[0]]
```

### Step 4: RAG Tool

```python
@tool
def search_knowledge_base(query: str, num_results: int = 5) -> str:
    """
    Search the knowledge base for relevant information.

    Args:
        query: The search query
        num_results: Number of results to return

    Returns:
        Relevant document chunks from the knowledge base
    """
    # 1. Embed the query
    query_embedding = embedding_model.embed(query)

    # 2. Search for similar documents
    results = vector_store.search(query_embedding, k=num_results)

    # 3. Format results for the LLM
    formatted = []
    for i, doc in enumerate(results, 1):
        formatted.append(f"[Source {i}]\\n{doc.content}")

    return "\\n\\n---\\n\\n".join(formatted)
```

### Step 5: RAG Agent

```python
class RAGAgent:
    def __init__(self):
        self.embedding_model = EmbeddingModel()
        self.vector_store = SimpleVectorStore()
        self.processor = DocumentProcessor()

        # Create the retrieval tool
        retrieval_tool = self._create_retrieval_tool()

        # Create agent with RAG capability
        self.agent = Agent(
            model=BedrockModel(...),
            tools=[retrieval_tool],
            system_prompt="""You have access to a knowledge base.
            Use search_knowledge_base to find relevant information.
            Base your answers on the retrieved information.
            Cite your sources."""
        )

    def add_documents(self, texts: List[str]):
        """Add documents to the knowledge base."""
        for text in texts:
            chunks = self.processor.chunk_text(text)
            for chunk in chunks:
                chunk.embedding = self.embedding_model.embed(chunk.content)
            self.vector_store.add_documents(chunks)

    def query(self, question: str) -> str:
        """Ask a question using RAG."""
        return self.agent(question)
```

### Using the RAG Agent

```python
# Create RAG agent
rag = RAGAgent()

# Add documents to knowledge base
rag.add_documents([
    "Data centers require copper for wiring and grounding...",
    "Nuclear power provides reliable baseload energy...",
    "Cooling systems are essential for AI workloads...",
])

# Query with RAG
response = rag.query("What materials are needed for data centers?")
# Agent will:
# 1. Search knowledge base for relevant chunks
# 2. Use retrieved context to generate answer
# 3. Cite sources in response
```

---

## 7. Creating Custom Tools

### Tool Anatomy

```python
from strands import tool

@tool
def my_tool(
    required_param: str,           # Required parameter
    optional_param: int = 10,      # Optional with default
) -> dict:                         # Return type
    """
    Short description of what the tool does.

    This longer description provides more context.
    The LLM reads this to understand when to use the tool.

    Args:
        required_param: Description of this parameter
        optional_param: Description with default value info

    Returns:
        Dictionary containing the results

    Example:
        my_tool("hello", 5) -> {"result": "processed"}
    """
    # Implementation
    result = process(required_param, optional_param)
    return {"result": result, "status": "success"}
```

### Tool Design Principles

1. **Clear Docstrings**: The LLM decides tool usage based on docstrings
2. **Type Hints**: Help the LLM understand parameter types
3. **Error Handling**: Always catch exceptions and return error info
4. **Structured Returns**: Use dictionaries for complex data
5. **Single Responsibility**: Each tool should do one thing well

### Example: Weather Tool

```python
@tool
def get_weather(city: str, units: str = "celsius") -> dict:
    """
    Get current weather for a city.

    Args:
        city: City name (e.g., "New York", "London", "Tokyo")
        units: Temperature units - "celsius" or "fahrenheit"

    Returns:
        Dictionary with temperature, conditions, and humidity
    """
    try:
        # API call would go here
        weather_data = fetch_weather_api(city)

        return {
            "city": city,
            "temperature": weather_data["temp"],
            "units": units,
            "conditions": weather_data["conditions"],
            "humidity": weather_data["humidity"],
        }
    except Exception as e:
        return {
            "error": f"Could not get weather for {city}: {str(e)}",
            "city": city,
        }
```

---

## 8. Best Practices

### Agent Design

| Practice | Description |
|----------|-------------|
| **Focused Prompts** | Keep system prompts clear and specific |
| **Appropriate Temperature** | Low (0.1-0.3) for facts, higher (0.5-0.7) for creativity |
| **Limited Tools** | Give agents only the tools they need |
| **Error Handling** | Always handle tool failures gracefully |

### Tool Design

| Practice | Description |
|----------|-------------|
| **Descriptive Docstrings** | The LLM reads these to understand tools |
| **Structured Returns** | Use dictionaries with consistent keys |
| **Input Validation** | Validate parameters before processing |
| **Timeout Handling** | Add timeouts for external API calls |

### Memory & Context

| Practice | Description |
|----------|-------------|
| **Limit History** | Don't let conversation history grow unbounded |
| **Summarize Old Context** | Compress old messages to save tokens |
| **Clear Sessions** | Allow users to start fresh conversations |

### Production Considerations

| Practice | Description |
|----------|-------------|
| **Logging** | Log all agent interactions for debugging |
| **Rate Limiting** | Respect API rate limits |
| **Caching** | Cache expensive tool results |
| **Monitoring** | Track response times and errors |

---

## Next Steps

1. **Modify the Examples**: Try changing system prompts and tools
2. **Create New Tools**: Build tools for your specific use case
3. **Combine Patterns**: Mix RAG with multi-agent systems
4. **Deploy**: Use AWS Lambda or ECS for production deployment

Happy building! 🚀
