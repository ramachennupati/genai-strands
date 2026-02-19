#!/usr/bin/env python
"""
test_setup.py - Verify installation and configuration

Run this script to check if everything is set up correctly:
    python test_setup.py

This script tests:
1. Required Python packages are installed
2. AWS credentials are configured
3. Bedrock access is working
4. Claude models are available
"""

import sys


def print_header(text: str):
    """Print a formatted header."""
    print("\n" + "=" * 50)
    print(text)
    print("=" * 50)


def print_result(name: str, success: bool, message: str = ""):
    """Print a test result."""
    status = "✓" if success else "✗"
    print(f"  {status} {name}")
    if message and not success:
        print(f"    └─ {message}")


def test_python_version():
    """Check Python version."""
    print_header("Checking Python Version")

    version = sys.version_info
    required = (3, 10)

    if version >= required:
        print_result(
            f"Python {version.major}.{version.minor}.{version.micro}",
            True
        )
        return True
    else:
        print_result(
            f"Python {version.major}.{version.minor}",
            False,
            f"Requires Python {required[0]}.{required[1]}+"
        )
        return False


def test_imports():
    """Test all required imports."""
    print_header("Checking Required Packages")

    packages = [
        ("strands", "strands-agents"),
        ("strands_tools", "strands-agents-tools"),
        ("boto3", "boto3"),
        ("botocore", "botocore"),
        ("yfinance", "yfinance"),
        ("pandas", "pandas"),
        ("numpy", "numpy"),
        ("requests", "requests"),
    ]

    optional_packages = [
        ("sentence_transformers", "sentence-transformers"),
        ("faiss", "faiss-cpu"),
    ]

    all_passed = True

    for module_name, package_name in packages:
        try:
            __import__(module_name)
            print_result(package_name, True)
        except ImportError as e:
            print_result(package_name, False, str(e))
            all_passed = False

    print("\n  Optional packages:")
    for module_name, package_name in optional_packages:
        try:
            __import__(module_name)
            print_result(package_name, True)
        except ImportError:
            print_result(package_name, False, "Optional - needed for RAG")

    return all_passed


def test_aws_credentials():
    """Test AWS credentials configuration."""
    print_header("Checking AWS Credentials")

    try:
        import boto3
        from botocore.exceptions import NoCredentialsError, ClientError

        # Try to get caller identity
        sts = boto3.client('sts')
        identity = sts.get_caller_identity()

        print_result("AWS Credentials", True)
        print(f"    └─ Account: {identity['Account']}")
        print(f"    └─ User ARN: {identity['Arn']}")

        return True

    except NoCredentialsError:
        print_result(
            "AWS Credentials",
            False,
            "No credentials found. Run 'aws configure'"
        )
        return False
    except ClientError as e:
        print_result(
            "AWS Credentials",
            False,
            f"Invalid credentials: {e}"
        )
        return False
    except Exception as e:
        print_result("AWS Credentials", False, str(e))
        return False


def test_bedrock_access():
    """Test Bedrock service access."""
    print_header("Checking Bedrock Access")

    try:
        import boto3
        from botocore.exceptions import ClientError

        # Try to list foundation models
        bedrock = boto3.client('bedrock', region_name='us-west-2')
        response = bedrock.list_foundation_models()

        models = response.get('modelSummaries', [])
        print_result("Bedrock Service", True)
        print(f"    └─ Available models: {len(models)}")

        # Check for Claude models
        claude_models = [
            m for m in models
            if 'claude' in m.get('modelId', '').lower()
        ]

        if claude_models:
            print_result("Claude Models", True)
            print(f"    └─ Claude models available: {len(claude_models)}")
            for model in claude_models[:3]:
                print(f"       - {model['modelId']}")
            if len(claude_models) > 3:
                print(f"       - ... and {len(claude_models) - 3} more")
        else:
            print_result(
                "Claude Models",
                False,
                "No Claude models found. Check model access in Bedrock console."
            )
            return False

        return True

    except ClientError as e:
        error_code = e.response.get('Error', {}).get('Code', '')
        if error_code == 'AccessDeniedException':
            print_result(
                "Bedrock Service",
                False,
                "Access denied. Add AmazonBedrockFullAccess policy to your user."
            )
        else:
            print_result("Bedrock Service", False, str(e))
        return False
    except Exception as e:
        print_result("Bedrock Service", False, str(e))
        return False


def test_bedrock_invoke():
    """Test actually invoking a Bedrock model."""
    print_header("Testing Model Invocation")

    try:
        import boto3
        import json

        bedrock_runtime = boto3.client(
            'bedrock-runtime',
            region_name='us-west-2'
        )

        # Simple test message
        body = json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 100,
            "messages": [
                {"role": "user", "content": "Say 'Hello, Strands!' and nothing else."}
            ]
        })

        # Try to invoke Claude
        response = bedrock_runtime.invoke_model(
            modelId="anthropic.claude-3-haiku-20240307-v1:0",  # Use Haiku for quick test
            body=body,
            contentType="application/json",
            accept="application/json"
        )

        result = json.loads(response['body'].read())
        output = result.get('content', [{}])[0].get('text', '')

        print_result("Model Invocation", True)
        print(f"    └─ Response: {output[:50]}...")

        return True

    except Exception as e:
        error_msg = str(e)
        if "AccessDeniedException" in error_msg:
            print_result(
                "Model Invocation",
                False,
                "Model access not enabled. Enable Claude in Bedrock console."
            )
        else:
            print_result("Model Invocation", False, error_msg[:100])
        return False


def test_strands_agent():
    """Test creating a simple Strands agent."""
    print_header("Testing Strands Agent")

    try:
        from strands import Agent
        from strands_tools import calculator

        # Create a simple agent
        agent = Agent(tools=[calculator])

        print_result("Agent Creation", True)
        print("    └─ Agent created successfully")

        # Note: We don't actually invoke the agent here to save API calls
        print("    └─ Skipping invocation test (saves API cost)")

        return True

    except Exception as e:
        print_result("Agent Creation", False, str(e))
        return False


def test_custom_tools():
    """Test custom tools can be loaded."""
    print_header("Testing Custom Tools")

    try:
        # Try to import custom tools
        sys.path.insert(0, '.')
        from tools import get_stock_price, get_stock_info

        print_result("Custom Tools Import", True)

        # Test stock tools with a quick API call
        import yfinance as yf
        ticker = yf.Ticker("AAPL")
        info = ticker.info
        if info:
            print_result("yfinance API", True)
            print(f"    └─ AAPL current price: ${info.get('currentPrice', 'N/A')}")
        else:
            print_result("yfinance API", False, "No data returned")

        return True

    except ImportError as e:
        print_result("Custom Tools Import", False, str(e))
        return False
    except Exception as e:
        print_result("Tool Test", False, str(e))
        return False


def main():
    """Run all tests."""
    print("\n" + "=" * 50)
    print("  GEN AI STRANDS - SETUP VERIFICATION")
    print("=" * 50)

    results = []

    # Run tests
    results.append(("Python Version", test_python_version()))
    results.append(("Package Imports", test_imports()))
    results.append(("AWS Credentials", test_aws_credentials()))
    results.append(("Bedrock Access", test_bedrock_access()))
    results.append(("Model Invocation", test_bedrock_invoke()))
    results.append(("Strands Agent", test_strands_agent()))
    results.append(("Custom Tools", test_custom_tools()))

    # Summary
    print_header("SUMMARY")

    passed = sum(1 for _, r in results if r)
    total = len(results)

    for name, result in results:
        print_result(name, result)

    print("\n" + "-" * 50)
    if passed == total:
        print(f"  ✓ All {total} tests passed!")
        print("  ✓ You're ready to run the examples!")
        print("-" * 50)
        return 0
    else:
        print(f"  ✗ {passed}/{total} tests passed")
        print("  Please fix the failed tests above.")
        print("-" * 50)
        return 1


if __name__ == "__main__":
    sys.exit(main())
