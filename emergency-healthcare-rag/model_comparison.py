#!/usr/bin/env python3
"""
Compare different Ollama models for medical question answering performance.
Tests multiple models on the same set of examples to find the best performer.
"""

import json
import time
import requests
import random
import argparse
from datetime import datetime
from loguru import logger
from typing import List, Dict, Tuple, Any, Optional
from rag import get_rag_context
from medical_specialties import get_topic_hints_for_statement

# Models to test
MODELS_TO_TEST = [
    "llama3.2:3b",      # Current baseline
    "llama3.1:8b",      # Larger LLaMA 
    "mistral:7b",       # Mistral (known for reasoning)
    "qwen2.5:7b",       # Qwen (strong performance)
    "gemma2:2b"         # Fast smaller model
]

def load_test_examples(num_examples: int = 20) -> List[Dict]:
    """Load a balanced set of test examples."""
    from pathlib import Path
    
    examples = []
    
    statements_dir = Path("data/train/statements")
    answers_dir = Path("data/train/answers")
    
    # Get all statement files
    statement_files = sorted(statements_dir.glob("statement_*.txt"))
    
    for statement_file in statement_files:
        # Extract ID from filename (e.g., statement_0001.txt -> 1)
        statement_id = int(statement_file.stem.split('_')[1])
        
        # Load statement
        with open(statement_file, 'r', encoding='utf-8') as f:
            statement = f.read().strip()
        
        # Load corresponding answer
        answer_file = answers_dir / f"statement_{statement_id:04d}.json"
        if answer_file.exists():
            with open(answer_file, 'r') as f:
                answer = json.load(f)
            
            examples.append({
                'id': statement_id,
                'statement': statement,
                'statement_is_true': answer['statement_is_true'],
                'statement_topic': answer['statement_topic']
            })
        else:
            logger.warning(f"No answer file found for statement {statement_id}")
    
    if not examples:
        logger.error("No training examples found!")
        return []
    
    logger.info(f"Loaded {len(examples)} training examples")
    
    # Select balanced sample
    true_examples = [ex for ex in examples if ex['statement_is_true'] == 1]
    false_examples = [ex for ex in examples if ex['statement_is_true'] == 0]
    
    logger.info(f"Found {len(true_examples)} true examples, {len(false_examples)} false examples")
    
    num_each = num_examples // 2
    selected_examples = []
    
    if true_examples:
        selected_examples.extend(random.sample(true_examples, min(num_each, len(true_examples))))
    if false_examples:
        selected_examples.extend(random.sample(false_examples, min(num_each, len(false_examples))))
    
    random.shuffle(selected_examples)
    return selected_examples[:num_examples]

def predict_with_model(statement: str, model: str) -> Tuple[int, int, float]:
    """Make prediction with specified model and return (truth, topic, time)."""
    start_time = time.time()
    
    # Load topics for context
    with open('data/topics.json', 'r') as f:
        topics = json.load(f)
    
    # Get relevant medical context using RAG
    rag_context = get_rag_context(statement)
    
    # Get topic classification hints
    topic_hints = get_topic_hints_for_statement(statement)
    
    # Create list of topics for the prompt
    topic_list = "\n".join([f"{topic_id}: {topic_name}" for topic_name, topic_id in topics.items()])
    
    # Enhanced prompt with RAG context
    if rag_context:
        prompt = f"""You are a senior emergency medicine physician with expertise in evidence-based medicine. Your task is to CRITICALLY evaluate this medical statement for accuracy and classify its topic.

MEDICAL STATEMENT: "{statement}"

RELEVANT MEDICAL CONTEXT FROM STATPEARLS:
{rag_context}

CRITICAL EVALUATION PROCESS:
1. Compare the statement against the medical context above
2. Look for specific numerical values, dosages, or criteria that might be incorrect
3. Check if the statement contains any exaggerations or overgeneralizations
4. Identify any outdated or non-standard medical practices mentioned

IMPORTANT: Medical statements can be true OR false with equal likelihood. Evaluate based on evidence:
- TRUE: Statement is supported by the medical literature and context
- FALSE: Statement contradicts established medical knowledge or contains factual errors

Be thorough but not overly skeptical. Many statements contain accurate medical information.

AVAILABLE TOPICS:
{topic_list}

TOPIC CLASSIFICATION HINTS:
{topic_hints}

EXAMPLES OF PROPER EVALUATION:

Example 1 (TRUE statement):
Statement: "Acute appendicitis is the most common surgical emergency"
Context: "Acute appendicitis accounts for the majority of emergency abdominal surgeries"
Analysis: Statement aligns with medical context about appendicitis prevalence
Response: {{"statement_is_true": 1, "statement_topic": 2}}

Example 2 (FALSE statement):
Statement: "The mortality rate for cardiac arrest is 50%"  
Context: "Survival rates for out-of-hospital cardiac arrest range from 8-12%"
Analysis: Statement claims 50% mortality (50% survival), but context shows 8-12% survival (88-92% mortality)
Response: {{"statement_is_true": 0, "statement_topic": 14}}

Example 3 (TRUE with specific numbers):
Statement: "Normal creatinine levels are 0.6-1.2 mg/dL for males"
Context: "Reference ranges for serum creatinine: males 0.6-1.2 mg/dL, females 0.5-1.1 mg/dL"  
Analysis: Statement matches established reference ranges exactly
Response: {{"statement_is_true": 1, "statement_topic": 113}}

NOW EVALUATE THE ACTUAL STATEMENT:

Analyze the statement carefully and respond in EXACTLY this JSON format:
{{"statement_is_true": X, "statement_topic": Y}}

Where:
- statement_is_true: 1 for TRUE (supported by evidence), 0 for FALSE (contradicts evidence or contains errors)
- statement_topic: the most specific and relevant topic ID (0-114)

JSON Response:"""
    else:
        # Fallback prompt without RAG
        prompt = f"""You are an expert emergency medicine physician. Evaluate this medical statement for accuracy and classify its topic.

MEDICAL STATEMENT: "{statement}"

AVAILABLE TOPICS:
{topic_list}

Respond in EXACTLY this JSON format (no additional text):
{{"statement_is_true": X, "statement_topic": Y}}

Where:
- statement_is_true: 1 for TRUE, 0 for FALSE
- statement_topic: the most relevant topic ID (0-114)

JSON Response:"""

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "top_p": 0.85,
                    "num_predict": 100,
                    "repeat_penalty": 1.0,
                }
            },
            timeout=60  # Longer timeout for larger models
        )
        
        if response.status_code == 200:
            result = response.json()
            response_text = result.get("response", "")
            
            # Parse JSON from response
            try:
                # Find JSON in response
                json_start = response_text.find("{")
                json_end = response_text.rfind("}") + 1
                if json_start != -1 and json_end > json_start:
                    json_str = response_text[json_start:json_end]
                    prediction = json.loads(json_str)
                    
                    # Validate prediction format
                    if "statement_is_true" in prediction and "statement_topic" in prediction:
                        is_true = int(prediction["statement_is_true"])
                        topic = int(prediction["statement_topic"])
                        
                        # Validate ranges
                        if is_true in [0, 1] and 0 <= topic <= 114:
                            elapsed = time.time() - start_time
                            return is_true, topic, elapsed
                
            except (json.JSONDecodeError, ValueError, KeyError) as e:
                logger.warning(f"Failed to parse {model} JSON response: {e}")
    
    except Exception as e:
        logger.error(f"Error calling {model}: {e}")
    
    # Fallback - return defaults
    elapsed = time.time() - start_time
    return 1, 0, elapsed

def test_model_performance(model: str, test_examples: List[Dict]) -> Dict[str, Any]:
    """Test a single model on all examples and return performance metrics."""
    logger.info(f"Testing model: {model}")
    
    results = {
        "model": model,
        "total_examples": len(test_examples),
        "truth_correct": 0,
        "topic_correct": 0,
        "both_correct": 0,
        "times": [],
        "predictions": [],
        "errors": []
    }
    
    for i, example in enumerate(test_examples):
        statement = example['statement']
        expected_truth = example['statement_is_true']
        expected_topic = example['statement_topic']
        
        print(f"  {i+1}/{len(test_examples)} - Testing: {statement[:50]}...")
        
        # Make prediction
        pred_truth, pred_topic, pred_time = predict_with_model(statement, model)
        
        # Check accuracy
        truth_correct = pred_truth == expected_truth
        topic_correct = pred_topic == expected_topic
        both_correct = truth_correct and topic_correct
        
        # Update counters
        if truth_correct:
            results["truth_correct"] += 1
        if topic_correct:
            results["topic_correct"] += 1
        if both_correct:
            results["both_correct"] += 1
        
        results["times"].append(pred_time)
        results["predictions"].append({
            "statement": statement,
            "expected": {"truth": expected_truth, "topic": expected_topic},
            "predicted": {"truth": pred_truth, "topic": pred_topic},
            "correct": {"truth": truth_correct, "topic": topic_correct, "both": both_correct},
            "time": pred_time
        })
        
        if not both_correct:
            results["errors"].append({
                "statement": statement[:100],
                "expected": f"truth={expected_truth}, topic={expected_topic}",
                "predicted": f"truth={pred_truth}, topic={pred_topic}"
            })
    
    # Calculate final metrics
    if results["total_examples"] > 0:
        results["truth_accuracy"] = results["truth_correct"] / results["total_examples"]
        results["topic_accuracy"] = results["topic_correct"] / results["total_examples"]
        results["both_accuracy"] = results["both_correct"] / results["total_examples"]
    else:
        results["truth_accuracy"] = 0.0
        results["topic_accuracy"] = 0.0
        results["both_accuracy"] = 0.0
    
    if results["times"]:
        results["avg_time"] = sum(results["times"]) / len(results["times"])
        results["max_time"] = max(results["times"])
        results["total_time"] = sum(results["times"])
    else:
        results["avg_time"] = 0.0
        results["max_time"] = 0.0
        results["total_time"] = 0.0
    
    return results

def run_model_comparison(num_examples: int = 10, models: Optional[List[str]] = None):
    """Run comparison across multiple models."""
    if models is None:
        models = MODELS_TO_TEST
    
    logger.info(f"Starting model comparison with {num_examples} examples")
    logger.info(f"Testing models: {', '.join(models)}")
    
    # Load test examples (same for all models)
    random.seed(42)  # Ensure reproducible results
    test_examples = load_test_examples(num_examples)
    
    results = {}
    
    # Test each model
    for model in models:
        try:
            model_results = test_model_performance(model, test_examples)
            results[model] = model_results
        except Exception as e:
            logger.error(f"Failed to test model {model}: {e}")
            continue
    
    # Generate comparison report
    print("\n" + "="*80)
    print("🏆 MODEL COMPARISON RESULTS")
    print("="*80)
    
    # Sort models by overall performance (both_accuracy + speed bonus)
    model_scores = []
    for model, result in results.items():
        # Performance score: weighted combination of accuracy and speed
        speed_bonus = max(0, (5.0 - result["avg_time"]) / 5.0 * 0.1)  # Up to 10% bonus for speed
        score = result["both_accuracy"] + speed_bonus
        model_scores.append((score, model, result))
    
    model_scores.sort(reverse=True)
    
    print(f"📊 Performance Summary ({num_examples} examples)")
    print("-" * 80)
    print(f"{'Rank':<4} {'Model':<15} {'Truth%':<8} {'Topic%':<8} {'Both%':<8} {'AvgTime':<8} {'Score':<8}")
    print("-" * 80)
    
    for rank, (score, model, result) in enumerate(model_scores, 1):
        print(f"{rank:<4} {model:<15} {result['truth_accuracy']*100:>6.1f}% {result['topic_accuracy']*100:>6.1f}% "
              f"{result['both_accuracy']*100:>6.1f}% {result['avg_time']:>6.2f}s {score:>6.3f}")
    
    print("\n📈 Detailed Results")
    print("-" * 80)
    
    for score, model, result in model_scores:
        print(f"\n🔍 {model}")
        print(f"  Truth Accuracy:  {result['truth_accuracy']*100:.1f}% ({result['truth_correct']}/{result['total_examples']})")
        print(f"  Topic Accuracy:  {result['topic_accuracy']*100:.1f}% ({result['topic_correct']}/{result['total_examples']})")
        print(f"  Both Correct:    {result['both_accuracy']*100:.1f}% ({result['both_correct']}/{result['total_examples']})")
        print(f"  Average Time:    {result['avg_time']:.2f}s")
        print(f"  Max Time:        {result['max_time']:.2f}s")
        print(f"  Speed Check:     {'✅ PASS' if result['avg_time'] < 5.0 else '❌ FAIL'} (<5s)")
        
        if result['errors']:
            print(f"  Sample Errors:   {len(result['errors'])} total")
            for i, error in enumerate(result['errors'][:3]):  # Show first 3 errors
                print(f"    {i+1}. {error['statement']}")
                print(f"       Expected: {error['expected']}")
                print(f"       Got:      {error['predicted']}")
    
    # Save detailed results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = f"model_comparison_results_{timestamp}.json"
    
    # Prepare results for JSON serialization
    json_results = {}
    for model, result in results.items():
        json_results[model] = {
            k: v for k, v in result.items() 
            if k not in ['predictions']  # Skip detailed predictions to reduce file size
        }
    
    with open(results_file, 'w') as f:
        json.dump({
            "timestamp": timestamp,
            "num_examples": num_examples,
            "models_tested": list(results.keys()),
            "results": json_results,
            "ranking": [(model, score) for score, model, _ in model_scores]
        }, f, indent=2)
    
    print(f"\n💾 Detailed results saved to: {results_file}")
    
    # Recommendation
    if model_scores:
        best_model = model_scores[0][1]
        best_result = model_scores[0][2]
        print(f"\n🎯 RECOMMENDATION")
        print(f"   Best Overall Model: {best_model}")
        print(f"   Performance: {best_result['both_accuracy']*100:.1f}% both correct, {best_result['avg_time']:.2f}s avg time")
        if best_model != "llama3.2:3b":
            print(f"   🔄 Consider switching from llama3.2:3b to {best_model}")
        else:
            print(f"   ✅ Current model llama3.2:3b is performing optimally")
    
    return results

def main():
    parser = argparse.ArgumentParser(description="Compare Ollama models for medical question answering")
    parser.add_argument("--examples", "-n", type=int, default=10, help="Number of test examples (default: 10)")
    parser.add_argument("--models", "-m", nargs="+", help="Specific models to test (default: all available)")
    parser.add_argument("--quick", "-q", action="store_true", help="Quick test with 5 examples")
    
    args = parser.parse_args()
    
    if args.quick:
        args.examples = 5
    
    models_to_test = args.models if args.models else MODELS_TO_TEST
    
    # Filter to only available models
    try:
        available_models = []
        for model in models_to_test:
            response = requests.post("http://localhost:11434/api/show", json={"name": model}, timeout=5)
            if response.status_code == 200:
                available_models.append(model)
            else:
                logger.warning(f"Model {model} not available")
        
        if not available_models:
            logger.error("No models available for testing")
            return
        
        run_model_comparison(args.examples, available_models)
        
    except Exception as e:
        logger.error(f"Error during model comparison: {e}")

if __name__ == "__main__":
    main()
