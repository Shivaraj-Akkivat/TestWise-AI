"""Evaluation for TestWise AI using DeepEval and Ragas.

Both tools use an LLM-as-a-Judge: a judge LLM (Gemini) scores the
quality of our RAG answers on metrics like faithfulness and relevancy.
"""

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase
from deepeval.models import GeminiModel

from src.config import get_api_key
from src.rag import build_index, get_retriever, generate_answer


def build_judge_model() -> GeminiModel:
    """Create the Gemini judge model DeepEval/Ragas will use to score.

    WHY: The judge LLM reads a question, answer and context, then gives
    a score. We reuse our own Gemini key for this.
    """
    return GeminiModel(model="gemini-3.5-flash-lite",
                       api_key=get_api_key())


def evaluate_one(question: str) -> dict:
    """Run the full RAG pipeline on one question, then score it.

    Steps:
    1. Retrieve relevant context from ChromaDB.
    2. Generate an answer with Gemini.
    3. Score with DeepEval metrics.

    Returns a dict with the answer and metric scores.
    """
    judge = build_judge_model()
    retriever = get_retriever()
    context_chunks = [d.page_content for d in retriever.invoke(question)]
    answer = generate_answer(question, context_chunks)

    test_case = LLMTestCase(
        input=question,
        actual_output=answer,
        retrieval_context=context_chunks,
    )

    relevancy = AnswerRelevancyMetric(threshold=0.5, model=judge)
    faithfulness = FaithfulnessMetric(threshold=0.5, model=judge)
    relevancy.measure(test_case)
    faithfulness.measure(test_case)

    return {
        "question": question,
        "answer": answer,
        "answer_relevancy": relevancy.score,
        "faithfulness": faithfulness.score,
    }