# Architecture & Design Diagrams

This document provides visual representations of the Gen AI Strands Demo project architecture, class structures, and interaction flows.

> **Note:** These diagrams use [Mermaid](https://mermaid.js.org/) syntax and render natively on GitHub.

## Table of Contents

1. [System Architecture](#1-system-architecture)
2. [Class Diagrams](#2-class-diagrams)
3. [Sequence Diagrams](#3-sequence-diagrams)
4. [Component Diagrams](#4-component-diagrams)
5. [Data Flow Diagrams](#5-data-flow-diagrams)

---

## 1. System Architecture

### High-Level Architecture

```mermaid
flowchart TB
    subgraph Application["Application Layer"]
        A1[01_basic_agent.py]
        A2[02_stock_analyst_agent.py]
        A3[03_conversational_agent.py]
        A4[04_multi_agent_system.py]
        A5[05_rag_agent.py]
    end

    subgraph SDK["Strands Agents SDK"]
        Agent[Agent]
        Tools[Tools Framework]
        Memory[Memory Management]
        Models[Model Providers]
    end

    subgraph CustomTools["Custom Tools"]
        ST[Stock Tools]
        WT[Web Tools]
    end

    subgraph AWS["AWS Cloud"]
        Bedrock[Amazon Bedrock]
        Claude[Claude 4 Sonnet]
    end

    subgraph External["External Services"]
        YF[yfinance API]
        Web[Web APIs]
    end

    subgraph Storage["Local Storage"]
        FAISS[FAISS Vector Store]
        Files[File System]
    end

    Application --> SDK
    SDK --> AWS
    CustomTools --> External
    A5 --> Storage
    Agent --> Tools
    Agent --> Memory
    Agent --> Models
    Models --> Bedrock
    Bedrock --> Claude
```

### AWS Bedrock Integration

```mermaid
flowchart LR
    subgraph App["Python Application"]
        Agent[Strands Agent]
        BM[BedrockModel]
    end

    subgraph AWS["AWS"]
        subgraph Bedrock["Amazon Bedrock"]
            RT[bedrock-runtime]
            FM[Foundation Models]
        end
        IAM[IAM Authentication]
    end

    subgraph Models["Available Models"]
        CS[Claude 4 Sonnet]
        CH[Claude 3 Haiku]
        CO[Claude 3 Opus]
    end

    Agent --> BM
    BM -->|boto3| RT
    RT --> FM
    FM --> Models
    App -->|AWS Credentials| IAM
    IAM -->|Authorize| Bedrock
```

---

## 2. Class Diagrams

### Core Agent Structure

```mermaid
classDiagram
    class Agent {
        +model: Model
        +tools: List~Tool~
        +system_prompt: str
        +messages: List~Message~
        +__call__(prompt: str) Response
        +add_tool(tool: Tool)
        +set_system_prompt(prompt: str)
    }

    class BedrockModel {
        +model_id: str
        +region_name: str
        +temperature: float
        +max_tokens: int
        +invoke(messages: List) Response
    }

    class Tool {
        +name: str
        +description: str
        +parameters: dict
        +__call__(*args, **kwargs) Any
    }

    class Response {
        +content: str
        +tool_calls: List~ToolCall~
        +usage: Usage
    }

    Agent --> BedrockModel : uses
    Agent --> Tool : contains
    Agent --> Response : returns
```

### Stock Tools Classes

```mermaid
classDiagram
    class StockTools {
        <<module>>
    }

    class get_stock_price {
        +ticker: str
        +returns: dict
        -price: float
        -change: float
        -change_percent: float
        -volume: int
    }

    class get_stock_info {
        +ticker: str
        +returns: dict
        -company_name: str
        -sector: str
        -market_cap: float
        -pe_ratio: float
    }

    class get_stock_history {
        +ticker: str
        +period: str
        +returns: dict
        -dates: List
        -prices: List
        -volumes: List
    }

    class calculate_technical_indicators {
        +ticker: str
        +returns: dict
        -rsi: float
        -macd: dict
        -bollinger_bands: dict
        -sma_20: float
        -sma_50: float
    }

    class get_earnings_info {
        +ticker: str
        +returns: dict
        -next_earnings_date: str
        -eps_estimate: float
        -revenue_estimate: float
    }

    StockTools --> get_stock_price
    StockTools --> get_stock_info
    StockTools --> get_stock_history
    StockTools --> calculate_technical_indicators
    StockTools --> get_earnings_info
```

### Conversational Agent Classes

```mermaid
classDiagram
    class ConversationalAgent {
        +agent: Agent
        +memory: ConversationMemory
        +chat(message: str) str
        +get_history() List
        +clear_history()
        +save_conversation(filepath: str)
    }

    class ConversationMemory {
        +messages: List~Message~
        +max_messages: int
        +add_message(role: str, content: str)
        +get_messages() List
        +get_summary() str
        +clear()
        +to_dict() dict
    }

    class Message {
        +role: str
        +content: str
        +timestamp: datetime
        +metadata: dict
    }

    ConversationalAgent --> ConversationMemory : has
    ConversationMemory --> Message : contains
```

### Multi-Agent System Classes

```mermaid
classDiagram
    class InvestmentResearchOrchestrator {
        +researcher: ResearcherAgent
        +analyst: AnalystAgent
        +writer: WriterAgent
        +run_full_research(ticker: str) Report
        +run_quick_analysis(ticker: str) Analysis
        +compare_stocks(tickers: List) Comparison
    }

    class ResearcherAgent {
        +agent: Agent
        +tools: List~Tool~
        +gather_data(ticker: str) dict
        +get_market_context() dict
    }

    class AnalystAgent {
        +agent: Agent
        +analyze(data: dict) Analysis
        +calculate_metrics(data: dict) Metrics
        +generate_signals(data: dict) Signals
    }

    class WriterAgent {
        +agent: Agent
        +create_report(analysis: Analysis) Report
        +format_summary(data: dict) str
        +generate_recommendations(analysis: Analysis) List
    }

    class Report {
        +title: str
        +summary: str
        +sections: List~Section~
        +recommendations: List
        +generated_at: datetime
    }

    InvestmentResearchOrchestrator --> ResearcherAgent
    InvestmentResearchOrchestrator --> AnalystAgent
    InvestmentResearchOrchestrator --> WriterAgent
    WriterAgent --> Report : creates
```

### RAG Agent Classes

```mermaid
classDiagram
    class RAGAgent {
        +agent: Agent
        +vector_store: SimpleVectorStore
        +embedding_model: EmbeddingModel
        +document_processor: DocumentProcessor
        +add_documents(docs: List~str~)
        +query(question: str) str
        +search(query: str, k: int) List
    }

    class DocumentProcessor {
        +chunk_size: int
        +chunk_overlap: int
        +process(text: str) List~Chunk~
        +split_into_chunks(text: str) List
        +clean_text(text: str) str
    }

    class EmbeddingModel {
        +model_name: str
        +model: SentenceTransformer
        +embed(text: str) ndarray
        +embed_batch(texts: List) ndarray
    }

    class SimpleVectorStore {
        +index: faiss.Index
        +documents: List~str~
        +embeddings: ndarray
        +add(documents: List, embeddings: ndarray)
        +search(query_embedding: ndarray, k: int) List
        +save(path: str)
        +load(path: str)
    }

    class Chunk {
        +content: str
        +metadata: dict
        +embedding: ndarray
    }

    RAGAgent --> DocumentProcessor
    RAGAgent --> EmbeddingModel
    RAGAgent --> SimpleVectorStore
    DocumentProcessor --> Chunk : creates
    SimpleVectorStore --> Chunk : stores
```

---

## 3. Sequence Diagrams

### Basic Agent Interaction

```mermaid
sequenceDiagram
    participant User
    participant Agent
    participant BedrockModel
    participant Claude as Claude 4 Sonnet
    participant Tool as Calculator Tool

    User->>Agent: "What is sqrt(1764)?"
    Agent->>BedrockModel: invoke(messages)
    BedrockModel->>Claude: API Request
    Claude-->>BedrockModel: Tool Call: calculator(sqrt, 1764)
    BedrockModel-->>Agent: Response with tool_call
    Agent->>Tool: execute(sqrt, 1764)
    Tool-->>Agent: 42
    Agent->>BedrockModel: invoke(messages + tool_result)
    BedrockModel->>Claude: API Request
    Claude-->>BedrockModel: "The square root of 1764 is 42"
    BedrockModel-->>Agent: Final Response
    Agent-->>User: "The square root of 1764 is 42"
```

### Stock Analysis Flow

```mermaid
sequenceDiagram
    participant User
    participant Agent as Stock Analyst Agent
    participant Model as Bedrock/Claude
    participant Price as get_stock_price
    participant Tech as calculate_technical_indicators
    participant Info as get_stock_info
    participant YF as yfinance API

    User->>Agent: "Analyze NVDA stock"
    Agent->>Model: Process request
    Model-->>Agent: Tool calls needed

    par Parallel Tool Execution
        Agent->>Price: get_stock_price("NVDA")
        Price->>YF: Fetch quote
        YF-->>Price: Quote data
        Price-->>Agent: {price, change, volume}
    and
        Agent->>Tech: calculate_technical_indicators("NVDA")
        Tech->>YF: Fetch history
        YF-->>Tech: Historical data
        Tech-->>Agent: {rsi, macd, bollinger}
    and
        Agent->>Info: get_stock_info("NVDA")
        Info->>YF: Fetch info
        YF-->>Info: Company data
        Info-->>Agent: {pe_ratio, market_cap}
    end

    Agent->>Model: Process tool results
    Model-->>Agent: Generate analysis
    Agent-->>User: Comprehensive stock analysis
```

### Conversational Agent with Memory

```mermaid
sequenceDiagram
    participant User
    participant CA as Conversational Agent
    participant Memory as ConversationMemory
    participant Agent as Strands Agent
    participant Model as Bedrock/Claude

    User->>CA: "My name is Alex"
    CA->>Memory: add_message("user", "My name is Alex")
    CA->>Agent: Process with history
    Agent->>Model: invoke(system_prompt + history)
    Model-->>Agent: "Nice to meet you, Alex!"
    Agent-->>CA: Response
    CA->>Memory: add_message("assistant", response)
    CA-->>User: "Nice to meet you, Alex!"

    User->>CA: "What's my name?"
    CA->>Memory: add_message("user", "What's my name?")
    CA->>Memory: get_messages()
    Memory-->>CA: [previous messages]
    CA->>Agent: Process with full history
    Agent->>Model: invoke(history includes "My name is Alex")
    Model-->>Agent: "Your name is Alex"
    Agent-->>CA: Response
    CA->>Memory: add_message("assistant", response)
    CA-->>User: "Your name is Alex"
```

### Multi-Agent Research Pipeline

```mermaid
sequenceDiagram
    participant User
    participant Orch as Orchestrator
    participant Res as Researcher Agent
    participant Ana as Analyst Agent
    participant Wri as Writer Agent
    participant Tools as Stock Tools
    participant Model as Bedrock/Claude

    User->>Orch: run_full_research("NVDA")

    rect rgb(200, 220, 240)
        Note over Orch,Tools: Phase 1: Research
        Orch->>Res: gather_data("NVDA")
        Res->>Tools: get_stock_price, get_stock_info
        Tools-->>Res: Raw data
        Res->>Model: Summarize findings
        Model-->>Res: Research summary
        Res-->>Orch: research_data
    end

    rect rgb(220, 240, 200)
        Note over Orch,Model: Phase 2: Analysis
        Orch->>Ana: analyze(research_data)
        Ana->>Model: Analyze data
        Model-->>Ana: Insights & metrics
        Ana-->>Orch: analysis_results
    end

    rect rgb(240, 220, 200)
        Note over Orch,Model: Phase 3: Report Writing
        Orch->>Wri: create_report(analysis_results)
        Wri->>Model: Generate report
        Model-->>Wri: Formatted report
        Wri-->>Orch: final_report
    end

    Orch-->>User: Investment Research Report
```

### RAG Query Flow

```mermaid
sequenceDiagram
    participant User
    participant RAG as RAG Agent
    participant DP as Document Processor
    participant EM as Embedding Model
    participant VS as Vector Store
    participant Agent as Strands Agent
    participant Model as Bedrock/Claude

    Note over RAG,VS: Document Ingestion (One-time)
    RAG->>DP: process(documents)
    DP-->>RAG: chunks[]
    RAG->>EM: embed_batch(chunks)
    EM-->>RAG: embeddings[]
    RAG->>VS: add(chunks, embeddings)

    Note over User,Model: Query Processing
    User->>RAG: query("What are data center stocks?")
    RAG->>EM: embed(query)
    EM-->>RAG: query_embedding
    RAG->>VS: search(query_embedding, k=3)
    VS-->>RAG: relevant_chunks[]

    RAG->>Agent: Process with context
    Note right of Agent: System prompt +<br/>Retrieved chunks +<br/>User query
    Agent->>Model: invoke(augmented_prompt)
    Model-->>Agent: Grounded response
    Agent-->>RAG: Response
    RAG-->>User: Answer based on documents
```

---

## 4. Component Diagrams

### Tools Architecture

```mermaid
flowchart TB
    subgraph ToolsPackage["tools/ Package"]
        Init["__init__.py"]

        subgraph StockTools["stock_tools.py"]
            GSP[get_stock_price]
            GSI[get_stock_info]
            GSH[get_stock_history]
            CTI[calculate_technical_indicators]
            GEI[get_earnings_info]
        end

        subgraph WebTools["web_tools.py"]
            FW[fetch_webpage]
            EFN[extract_financial_news]
            WS[web_search]
        end
    end

    subgraph Decorator["@tool Decorator"]
        TD[Tool Definition]
        PS[Parameter Schema]
        RT[Return Type]
    end

    subgraph External["External APIs"]
        YF[yfinance]
        REQ[requests]
        BS4[BeautifulSoup]
    end

    Init --> StockTools
    Init --> WebTools
    StockTools --> Decorator
    WebTools --> Decorator
    StockTools --> YF
    WebTools --> REQ
    WebTools --> BS4
```

### Memory System

```mermaid
flowchart TB
    subgraph MemorySystem["Memory Management"]
        CM[ConversationMemory]

        subgraph Storage["Message Storage"]
            ML[Message List]
            MM[Message Metadata]
            TS[Timestamps]
        end

        subgraph Operations["Operations"]
            Add[Add Message]
            Get[Get History]
            Sum[Summarize]
            Clear[Clear]
            Save[Save to File]
        end
    end

    subgraph Agent["Agent Integration"]
        SA[Strands Agent]
        SP[System Prompt]
        MC[Message Context]
    end

    CM --> Storage
    CM --> Operations
    SA --> CM
    SP --> SA
    CM --> MC
    MC --> SA
```

### RAG Pipeline

```mermaid
flowchart LR
    subgraph Input["Input"]
        Docs[Documents]
        Query[User Query]
    end

    subgraph Processing["Document Processing"]
        Chunk[Chunking]
        Clean[Text Cleaning]
        Meta[Metadata Extraction]
    end

    subgraph Embedding["Embedding Layer"]
        ST[SentenceTransformer]
        Vec[Vector Generation]
    end

    subgraph Storage["Vector Storage"]
        FAISS[FAISS Index]
        DocStore[Document Store]
    end

    subgraph Retrieval["Retrieval"]
        QE[Query Embedding]
        Sim[Similarity Search]
        TopK[Top-K Results]
    end

    subgraph Generation["Generation"]
        Context[Context Assembly]
        Agent[Strands Agent]
        Response[Final Response]
    end

    Docs --> Processing
    Processing --> Embedding
    Embedding --> Storage

    Query --> QE
    QE --> Sim
    Storage --> Sim
    Sim --> TopK
    TopK --> Context
    Context --> Agent
    Agent --> Response
```

---

## 5. Data Flow Diagrams

### Agent Request/Response Flow

```mermaid
flowchart TB
    subgraph Input["User Input"]
        UP[User Prompt]
        CTX[Context/History]
    end

    subgraph AgentProcessing["Agent Processing"]
        SP[System Prompt]
        TL[Tool List]
        MF[Message Formatting]
    end

    subgraph ModelInvocation["Model Invocation"]
        BR[Bedrock Runtime]
        CL[Claude Model]
        TC[Tool Calls]
        TR[Tool Results]
    end

    subgraph ToolExecution["Tool Execution"]
        TE[Tool Executor]
        ET[External APIs]
        RS[Results]
    end

    subgraph Output["Output"]
        FR[Final Response]
        UO[User Output]
    end

    UP --> MF
    CTX --> MF
    SP --> MF
    TL --> MF
    MF --> BR
    BR --> CL
    CL --> TC
    TC --> TE
    TE --> ET
    ET --> RS
    RS --> TR
    TR --> BR
    BR --> CL
    CL --> FR
    FR --> UO
```

### Stock Analysis Data Flow

```mermaid
flowchart LR
    subgraph UserRequest["User Request"]
        Q[Query: Analyze NVDA]
    end

    subgraph DataCollection["Data Collection"]
        direction TB
        P[Price Data]
        H[Historical Data]
        F[Fundamentals]
        E[Earnings]
        N[News]
    end

    subgraph DataSources["Data Sources"]
        YF[yfinance API]
        WEB[Web Sources]
    end

    subgraph Analysis["Analysis"]
        TA[Technical Analysis]
        FA[Fundamental Analysis]
        SA[Sentiment Analysis]
    end

    subgraph ModelProcessing["Model Processing"]
        AGG[Aggregate Data]
        LLM[Claude Analysis]
        GEN[Generate Insights]
    end

    subgraph Output["Output"]
        REP[Analysis Report]
        REC[Recommendations]
    end

    Q --> DataCollection
    DataCollection --> YF
    DataCollection --> WEB
    YF --> Analysis
    WEB --> Analysis
    Analysis --> AGG
    AGG --> LLM
    LLM --> GEN
    GEN --> REP
    GEN --> REC
```

### Multi-Agent Data Flow

```mermaid
flowchart TB
    subgraph Input["Input"]
        UR[User Request]
        TK[Ticker Symbol]
    end

    subgraph Orchestrator["Orchestrator"]
        CO[Coordinate Agents]
        AG[Aggregate Results]
        QC[Quality Control]
    end

    subgraph ResearchPhase["Research Phase"]
        RA[Researcher Agent]
        RD[Raw Data]
        RC[Research Context]
    end

    subgraph AnalysisPhase["Analysis Phase"]
        AA[Analyst Agent]
        MT[Metrics]
        IN[Insights]
        SG[Signals]
    end

    subgraph WritingPhase["Writing Phase"]
        WA[Writer Agent]
        DR[Draft Report]
        FR[Final Report]
    end

    subgraph Output["Output"]
        RP[Report]
        RC2[Recommendations]
        SM[Summary]
    end

    UR --> CO
    TK --> CO
    CO --> RA
    RA --> RD
    RD --> RC
    RC --> AG
    AG --> AA
    AA --> MT
    AA --> IN
    AA --> SG
    MT --> AG
    IN --> AG
    SG --> AG
    AG --> WA
    WA --> DR
    DR --> QC
    QC --> FR
    FR --> RP
    FR --> RC2
    FR --> SM
```

---

## Diagram Legend

| Symbol | Meaning |
|--------|---------|
| Rectangle | Process/Component |
| Rounded Rectangle | Start/End |
| Diamond | Decision |
| Cylinder | Database/Storage |
| Arrow | Data/Control Flow |
| Dashed Line | Optional/Async |
| Colored Box | Grouped Components |

---

## Viewing These Diagrams

### On GitHub
These diagrams render automatically when viewing this file on GitHub.

### Locally
1. **VS Code**: Install "Markdown Preview Mermaid Support" extension
2. **JetBrains IDEs**: Built-in Mermaid support in Markdown preview
3. **Online**: Copy diagram code to [Mermaid Live Editor](https://mermaid.live/)

### Export Options
- **PNG/SVG**: Use Mermaid CLI (`npm install -g @mermaid-js/mermaid-cli`)
- **PDF**: Use browser print from GitHub view

---

**Generated for Gen AI Strands Demo Project**
