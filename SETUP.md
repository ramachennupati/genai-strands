# Complete Setup Guide

This guide provides detailed step-by-step instructions to set up and run the Gen AI applications with AWS Bedrock and Strands Agents.

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [AWS Account Setup](#2-aws-account-setup)
3. [Enable Bedrock Model Access](#3-enable-bedrock-model-access)
4. [Local Environment Setup](#4-local-environment-setup)
5. [Configure AWS Credentials](#5-configure-aws-credentials)
6. [Install Dependencies](#6-install-dependencies)
7. [Verify Installation](#7-verify-installation)
8. [Running the Examples](#8-running-the-examples)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. Prerequisites

Before you begin, ensure you have the following installed:

### Required Software

| Software | Version | Download Link |
|----------|---------|---------------|
| Python | 3.10 or higher | [python.org](https://www.python.org/downloads/) |
| Git | Latest | [git-scm.com](https://git-scm.com/downloads) |
| AWS CLI | v2 | [AWS CLI Install](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html) |

### Verify Installations

Open a terminal and run:

```bash
# Check Python version (should be 3.10+)
python --version

# Check Git version
git --version

# Check AWS CLI version
aws --version
```

**Expected Output:**
```
Python 3.10.x or higher
git version 2.x.x
aws-cli/2.x.x
```

---

## 2. AWS Account Setup

### If You Don't Have an AWS Account

1. Go to [AWS Sign Up](https://portal.aws.amazon.com/billing/signup)
2. Follow the registration process
3. Add a payment method (required, but free tier available)
4. Verify your identity
5. Select the free support plan

### Create an IAM User for Bedrock Access

1. Log into [AWS Console](https://console.aws.amazon.com/)
2. Go to **IAM** (Identity and Access Management)
3. Click **Users** → **Add users**
4. Username: `bedrock-user`
5. Select **Access key - Programmatic access**
6. Click **Next: Permissions**
7. Click **Attach existing policies directly**
8. Search and select: `AmazonBedrockFullAccess`
9. Click **Next** → **Create user**
10. **IMPORTANT:** Download the CSV or copy the:
    - Access Key ID
    - Secret Access Key

⚠️ **Save these credentials securely - you won't be able to see the secret key again!**

---

## 3. Enable Bedrock Model Access

Amazon Bedrock requires explicit model access enablement.

### Step-by-Step:

1. Go to [Amazon Bedrock Console](https://console.aws.amazon.com/bedrock/)

2. **Select Region:** Choose `us-west-2` (Oregon) from the top-right dropdown
   - This region has the best model availability

3. In the left sidebar, click **Model access**

4. Click **Manage model access** (or **Modify model access**)

5. Find **Anthropic** section and check:
   - ✅ Claude 3.5 Sonnet
   - ✅ Claude 3 Sonnet
   - ✅ Claude 3 Haiku (optional, for faster/cheaper tests)

6. Click **Request model access**

7. Wait for approval (usually instant, sometimes up to 24 hours)

8. Verify: Status should show **Access granted** ✓

### Verify Model Access via CLI

```bash
aws bedrock list-foundation-models --region us-west-2 --query "modelSummaries[?contains(modelId, 'claude')].[modelId, modelName]" --output table
```

---

## 4. Local Environment Setup

### Clone the Repository

```bash
# Clone the repo
git clone https://github.com/ramachennupati/genai-strands.git

# Navigate to project directory
cd genai-strands
```

### Create Virtual Environment

**Windows (PowerShell):**
```powershell
# Create virtual environment
python -m venv .venv

# Activate virtual environment
.\.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
# Create virtual environment
python -m venv .venv

# Activate virtual environment
.venv\Scripts\activate.bat
```

**Linux/macOS:**
```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment
source .venv/bin/activate
```

### Verify Virtual Environment

Your terminal prompt should now show `(.venv)` at the beginning:
```
(.venv) C:\Users\kisho\genai-strands>
```

---

## 5. Configure AWS Credentials

### Option A: Using AWS Configure (Recommended)

```bash
aws configure
```

Enter the following when prompted:
```
AWS Access Key ID [None]: YOUR_ACCESS_KEY_ID
AWS Secret Access Key [None]: YOUR_SECRET_ACCESS_KEY
Default region name [None]: us-west-2
Default output format [None]: json
```

### Option B: Using Environment Variables

**Windows (PowerShell):**
```powershell
$env:AWS_ACCESS_KEY_ID = "YOUR_ACCESS_KEY_ID"
$env:AWS_SECRET_ACCESS_KEY = "YOUR_SECRET_ACCESS_KEY"
$env:AWS_DEFAULT_REGION = "us-west-2"
```

**Linux/macOS:**
```bash
export AWS_ACCESS_KEY_ID="YOUR_ACCESS_KEY_ID"
export AWS_SECRET_ACCESS_KEY="YOUR_SECRET_ACCESS_KEY"
export AWS_DEFAULT_REGION="us-west-2"
```

### Option C: Using Credentials File

Create/edit `~/.aws/credentials`:
```ini
[default]
aws_access_key_id = YOUR_ACCESS_KEY_ID
aws_secret_access_key = YOUR_SECRET_ACCESS_KEY
```

Create/edit `~/.aws/config`:
```ini
[default]
region = us-west-2
output = json
```

### Verify AWS Configuration

```bash
# Check current identity
aws sts get-caller-identity

# Test Bedrock access
aws bedrock list-foundation-models --region us-west-2 --query "modelSummaries[0].modelId"
```

---

## 6. Install Dependencies

### Install All Required Packages

```bash
# Make sure virtual environment is activated
# (.venv) should appear in your prompt

# Install dependencies
pip install -r requirements.txt
```

### What Gets Installed

| Package | Purpose |
|---------|---------|
| `strands-agents` | Core Strands Agents SDK |
| `strands-agents-tools` | Built-in tools (calculator, etc.) |
| `boto3` | AWS SDK for Python |
| `yfinance` | Stock market data |
| `pandas` | Data manipulation |
| `numpy` | Numerical operations |
| `sentence-transformers` | Text embeddings for RAG |
| `faiss-cpu` | Vector similarity search |
| `requests` | HTTP requests |
| `beautifulsoup4` | Web scraping |
| `rich` | Pretty terminal output |

### Verify Installation

```bash
# Check strands-agents is installed
pip show strands-agents

# Check all packages
pip list | grep -E "strands|boto3|yfinance"
```

---

## 7. Verify Installation

### Quick Test Script

Create a test file `test_setup.py`:

```python
#!/usr/bin/env python
"""Test script to verify installation."""

import sys

def test_imports():
    """Test all required imports."""
    print("Testing imports...")

    try:
        import strands
        print("✓ strands-agents")
    except ImportError as e:
        print(f"✗ strands-agents: {e}")
        return False

    try:
        import boto3
        print("✓ boto3")
    except ImportError as e:
        print(f"✗ boto3: {e}")
        return False

    try:
        import yfinance
        print("✓ yfinance")
    except ImportError as e:
        print(f"✗ yfinance: {e}")
        return False

    return True

def test_aws():
    """Test AWS connectivity."""
    print("\nTesting AWS connection...")

    try:
        import boto3
        sts = boto3.client('sts')
        identity = sts.get_caller_identity()
        print(f"✓ AWS Account: {identity['Account']}")
        print(f"✓ AWS User: {identity['Arn']}")
        return True
    except Exception as e:
        print(f"✗ AWS connection failed: {e}")
        return False

def test_bedrock():
    """Test Bedrock access."""
    print("\nTesting Bedrock access...")

    try:
        import boto3
        bedrock = boto3.client('bedrock', region_name='us-west-2')
        models = bedrock.list_foundation_models()
        claude_models = [m for m in models['modelSummaries'] if 'claude' in m['modelId'].lower()]
        print(f"✓ Bedrock accessible")
        print(f"✓ Claude models available: {len(claude_models)}")
        return True
    except Exception as e:
        print(f"✗ Bedrock access failed: {e}")
        return False

if __name__ == "__main__":
    print("=" * 50)
    print("Gen AI Strands Setup Verification")
    print("=" * 50)

    all_passed = True
    all_passed &= test_imports()
    all_passed &= test_aws()
    all_passed &= test_bedrock()

    print("\n" + "=" * 50)
    if all_passed:
        print("✓ All tests passed! You're ready to go.")
    else:
        print("✗ Some tests failed. Please check the errors above.")
    print("=" * 50)

    sys.exit(0 if all_passed else 1)
```

Run the test:
```bash
python test_setup.py
```

**Expected Output:**
```
==================================================
Gen AI Strands Setup Verification
==================================================
Testing imports...
✓ strands-agents
✓ boto3
✓ yfinance

Testing AWS connection...
✓ AWS Account: 123456789012
✓ AWS User: arn:aws:iam::123456789012:user/bedrock-user

Testing Bedrock access...
✓ Bedrock accessible
✓ Claude models available: 6

==================================================
✓ All tests passed! You're ready to go.
==================================================
```

---

## 8. Running the Examples

### Example 1: Basic Agent

```bash
python 01_basic_agent.py
```

**What it does:**
- Creates a simple agent with a calculator tool
- Demonstrates basic Strands Agent usage
- Shows how to invoke tools

### Example 2: Stock Analyst Agent

```bash
python 02_stock_analyst_agent.py
```

**What it does:**
- Analyzes stocks using real-time data
- Calculates technical indicators
- Provides investment insights

### Example 3: Conversational Agent

```bash
# Interactive mode
python 03_conversational_agent.py

# Demo mode (automated conversation)
python 03_conversational_agent.py --demo
```

**What it does:**
- Maintains conversation history
- Remembers context across turns
- Supports session management

### Example 4: Multi-Agent System

```bash
python 04_multi_agent_system.py
```

**What it does:**
- Orchestrates multiple specialized agents
- Researcher → Analyst → Writer pipeline
- Generates comprehensive reports

### Example 5: RAG Agent

```bash
python 05_rag_agent.py
```

**What it does:**
- Loads documents into vector store
- Performs semantic search
- Provides knowledge-grounded answers

---

## 9. Troubleshooting

### Common Issues and Solutions

#### Issue: "ModuleNotFoundError: No module named 'strands'"

**Solution:**
```bash
# Make sure virtual environment is activated
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\activate     # Windows

# Reinstall packages
pip install -r requirements.txt
```

#### Issue: "botocore.exceptions.NoCredentialsError"

**Solution:**
```bash
# Reconfigure AWS credentials
aws configure

# Or check if credentials file exists
cat ~/.aws/credentials
```

#### Issue: "AccessDeniedException: You don't have access to the model"

**Solution:**
1. Go to [Bedrock Console](https://console.aws.amazon.com/bedrock/)
2. Navigate to Model Access
3. Request access to Claude models
4. Wait for approval

#### Issue: "ResourceNotFoundException: Could not find model"

**Solution:**
- Make sure you're using `us-west-2` region
- Update the model ID in the code if needed:
```python
model = BedrockModel(
    model_id="anthropic.claude-3-sonnet-20240229-v1:0",  # Try this
    region_name="us-west-2"
)
```

#### Issue: "yfinance: No data found for ticker"

**Solution:**
- Check if the ticker symbol is correct
- Some tickers may not be available
- Try with well-known tickers like "AAPL", "MSFT", "NVDA"

#### Issue: "FAISS installation failed"

**Solution:**
```bash
# Try installing faiss-cpu specifically
pip uninstall faiss-cpu faiss
pip install faiss-cpu
```

### Getting Help

1. Check the [Strands Agents Documentation](https://strandsagents.com/latest/documentation/docs/)
2. Review [AWS Bedrock Documentation](https://docs.aws.amazon.com/bedrock/)
3. Open an issue on this repository

---

## Next Steps

Once setup is complete:

1. Start with `01_basic_agent.py` to understand the basics
2. Read through `TUTORIAL.md` for detailed code explanations
3. Modify the examples to build your own agents
4. Explore the custom tools in the `tools/` directory

Happy coding! 🚀
