"""
04_multi_agent_system.py - Multi-Agent System with Orchestration

This example demonstrates:
- Creating multiple specialized agents
- Agent orchestration and coordination
- Passing information between agents
- Building a research workflow

Use Case: Investment Research Pipeline
- Researcher Agent: Gathers data
- Analyst Agent: Analyzes data
- Writer Agent: Creates reports

Prerequisites:
- AWS credentials configured
- Claude 4 Sonnet enabled in Bedrock (us-west-2)
"""

import os
from dataclasses import dataclass
from typing import List, Dict, Any
from strands import Agent
from strands.models.bedrock import BedrockModel
from tools.stock_tools import (
    get_stock_price,
    get_stock_info,
    get_stock_history,
    calculate_technical_indicators,
    get_earnings_info,
)
from tools.web_tools import extract_financial_news

# Set AWS region
os.environ.setdefault("AWS_DEFAULT_REGION", "us-west-2")


@dataclass
class AgentResult:
    """Container for agent output."""
    agent_name: str
    task: str
    result: str
    metadata: Dict[str, Any] = None


class ResearcherAgent:
    """Agent specialized in gathering data and information."""

    def __init__(self):
        self.model = BedrockModel(
            model_id="us.anthropic.claude-sonnet-4-20250514-v1:0",
            region_name="us-west-2",
            temperature=0.2,  # Low temperature for factual data
        )

        self.agent = Agent(
            model=self.model,
            tools=[
                get_stock_price,
                get_stock_info,
                get_stock_history,
                get_earnings_info,
                extract_financial_news,
            ],
            system_prompt="""You are a financial research specialist.
Your job is to gather comprehensive data about stocks and companies.

When researching a stock:
1. Get current price and key metrics
2. Get company information and fundamentals
3. Get historical performance data
4. Check earnings information
5. Get recent news

Present all data in a structured format with clear sections.
Focus on FACTS and DATA - no opinions or recommendations.
Be thorough and include specific numbers."""
        )

    def research(self, topic: str) -> AgentResult:
        """Conduct research on a topic."""
        print(f"\n[RESEARCHER] Starting research on: {topic}")
        result = self.agent(f"Research and gather all available data on: {topic}")
        return AgentResult(
            agent_name="Researcher",
            task=f"Research: {topic}",
            result=str(result),
            metadata={"topic": topic}
        )


class AnalystAgent:
    """Agent specialized in analyzing data and providing insights."""

    def __init__(self):
        self.model = BedrockModel(
            model_id="us.anthropic.claude-sonnet-4-20250514-v1:0",
            region_name="us-west-2",
            temperature=0.4,
        )

        self.agent = Agent(
            model=self.model,
            tools=[calculate_technical_indicators],
            system_prompt="""You are a senior financial analyst.
Your job is to analyze data and provide actionable insights.

When analyzing:
1. Identify key trends and patterns
2. Compare metrics to industry benchmarks
3. Assess strengths and weaknesses
4. Identify risks and opportunities
5. Consider technical indicators

Provide structured analysis with:
- Key Findings
- Trend Analysis
- Risk Assessment
- Opportunity Assessment
- Bull/Bear Cases

Be analytical and objective. Support conclusions with specific data points."""
        )

    def analyze(self, research_data: str, focus: str = None) -> AgentResult:
        """Analyze research data."""
        print(f"\n[ANALYST] Analyzing data...")

        prompt = f"""Analyze this research data and provide insights:

{research_data}

"""
        if focus:
            prompt += f"\nFocus particularly on: {focus}"

        result = self.agent(prompt)
        return AgentResult(
            agent_name="Analyst",
            task="Data Analysis",
            result=str(result),
            metadata={"focus": focus}
        )


class WriterAgent:
    """Agent specialized in creating reports and summaries."""

    def __init__(self):
        self.model = BedrockModel(
            model_id="us.anthropic.claude-sonnet-4-20250514-v1:0",
            region_name="us-west-2",
            temperature=0.6,  # Slightly higher for creative writing
        )

        self.agent = Agent(
            model=self.model,
            tools=[],  # Writer doesn't need tools
            system_prompt="""You are a professional financial writer and editor.
Your job is to create clear, compelling investment reports.

When writing reports:
1. Start with an executive summary
2. Organize information logically
3. Use clear, professional language
4. Include specific data points
5. Highlight key takeaways
6. End with actionable conclusions

Format your reports with:
- Executive Summary
- Company Overview
- Financial Analysis
- Technical Analysis
- Risk Factors
- Investment Thesis
- Recommendation

Write for a sophisticated investor audience.
Be clear, concise, and professional."""
        )

    def write_report(self, research_data: str, analysis: str, report_type: str = "full") -> AgentResult:
        """Write a report based on research and analysis."""
        print(f"\n[WRITER] Creating {report_type} report...")

        prompt = f"""Create a professional investment report based on this research and analysis:

RESEARCH DATA:
{research_data}

ANALYSIS:
{analysis}

Create a {report_type} investment report with clear sections and actionable insights.
Include specific numbers and data points throughout.
End with a clear recommendation."""

        result = self.agent(prompt)
        return AgentResult(
            agent_name="Writer",
            task=f"Write {report_type} report",
            result=str(result),
            metadata={"report_type": report_type}
        )


class InvestmentResearchOrchestrator:
    """Orchestrates multiple agents to produce investment research."""

    def __init__(self):
        self.researcher = ResearcherAgent()
        self.analyst = AnalystAgent()
        self.writer = WriterAgent()
        self.workflow_results: List[AgentResult] = []

    def run_full_research(self, ticker: str) -> str:
        """Run the complete research pipeline."""
        print("=" * 60)
        print(f"INVESTMENT RESEARCH PIPELINE: {ticker}")
        print("=" * 60)

        self.workflow_results = []

        # Step 1: Research
        print("\n[STEP 1/3] Gathering Research Data...")
        research_result = self.researcher.research(ticker)
        self.workflow_results.append(research_result)
        print(f"[STEP 1/3] Research complete. Data gathered.")

        # Step 2: Analysis
        print("\n[STEP 2/3] Analyzing Data...")
        analysis_result = self.analyst.analyze(
            research_result.result,
            focus="investment potential and risks"
        )
        self.workflow_results.append(analysis_result)
        print(f"[STEP 2/3] Analysis complete.")

        # Step 3: Report Writing
        print("\n[STEP 3/3] Writing Report...")
        report_result = self.writer.write_report(
            research_result.result,
            analysis_result.result,
            report_type="comprehensive"
        )
        self.workflow_results.append(report_result)
        print(f"[STEP 3/3] Report complete.")

        print("\n" + "=" * 60)
        print("PIPELINE COMPLETE")
        print("=" * 60)

        return report_result.result

    def run_quick_analysis(self, ticker: str) -> str:
        """Run a quick analysis without full report."""
        print("=" * 60)
        print(f"QUICK ANALYSIS: {ticker}")
        print("=" * 60)

        # Research
        research_result = self.researcher.research(ticker)

        # Quick analysis
        analysis_result = self.analyst.analyze(
            research_result.result,
            focus="key metrics and quick assessment"
        )

        return analysis_result.result

    def compare_stocks(self, tickers: List[str]) -> str:
        """Compare multiple stocks using the multi-agent pipeline."""
        print("=" * 60)
        print(f"COMPARATIVE ANALYSIS: {', '.join(tickers)}")
        print("=" * 60)

        all_research = []

        # Research each stock
        for ticker in tickers:
            research_result = self.researcher.research(ticker)
            all_research.append(f"\n=== {ticker} ===\n{research_result.result}")

        combined_research = "\n".join(all_research)

        # Comparative analysis
        analysis_result = self.analyst.analyze(
            combined_research,
            focus="comparative analysis and ranking"
        )

        # Comparison report
        report_result = self.writer.write_report(
            combined_research,
            analysis_result.result,
            report_type="comparison"
        )

        return report_result.result


def main():
    print("=" * 60)
    print("MULTI-AGENT INVESTMENT RESEARCH SYSTEM")
    print("Powered by AWS Bedrock & Strands Agents")
    print("=" * 60)

    # Create orchestrator
    orchestrator = InvestmentResearchOrchestrator()

    # Example 1: Full research on a single stock
    print("\n" + "=" * 60)
    print("EXAMPLE 1: Full Research Pipeline")
    print("=" * 60)
    report = orchestrator.run_full_research("NVDA")
    print("\n--- FINAL REPORT ---")
    print(report)

    # Example 2: Quick analysis
    print("\n" + "=" * 60)
    print("EXAMPLE 2: Quick Analysis")
    print("=" * 60)
    quick = orchestrator.run_quick_analysis("AAPL")
    print("\n--- QUICK ANALYSIS ---")
    print(quick)

    # Example 3: Stock comparison
    print("\n" + "=" * 60)
    print("EXAMPLE 3: Comparative Analysis")
    print("=" * 60)
    comparison = orchestrator.compare_stocks(["VRT", "ETN", "AVGO"])
    print("\n--- COMPARISON REPORT ---")
    print(comparison)

    print("\n" + "=" * 60)
    print("MULTI-AGENT DEMO COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
