#!/usr/bin/env python3
"""
Test script to evaluate multiple examples from the training data
"""
import json
import os
import time
from model import predict
from loguru import logger

def load_statement_and_answer(statement_id: int):
    """Load a statement and its corresponding answer"""
    statement_file = f"data/train/statements/statement_{statement_id:04d}.txt"
    answer_file = f"data/train/answers/statement_{statement_id:04d}.json"
    
    with open(statement_file, 'r') as f:
        statement = f.read().strip()
    
    with open(answer_file, 'r') as f:
        answer = json.load(f)
    
    return statement, answer

def test_multiple_examples(test_ids):
    """Test multiple examples and report results"""
    results = []
    total_time = 0
    
    print(f"🧪 Testing {len(test_ids)} examples with Ollama model...")
    print("=" * 80)
    
    for i, statement_id in enumerate(test_ids):
        print(f"\n📝 Test {i+1}/{len(test_ids)} - Statement {statement_id:04d}")
        print("-" * 50)
        
        try:
            # Load data
            statement, true_answer = load_statement_and_answer(statement_id)
            
            # Display statement (truncated)
            statement_preview = statement[:100] + "..." if len(statement) > 100 else statement
            print(f"Statement: {statement_preview}")
            print(f"Expected: true={true_answer['statement_is_true']}, topic={true_answer['statement_topic']}")
            
            # Make prediction
            start_time = time.time()
            pred_is_true, pred_topic = predict(statement)
            elapsed = time.time() - start_time
            total_time += elapsed
            
            print(f"Predicted: true={pred_is_true}, topic={pred_topic}")
            print(f"Time: {elapsed:.2f}s")
            
            # Check accuracy
            truth_correct = (pred_is_true == true_answer['statement_is_true'])
            topic_correct = (pred_topic == true_answer['statement_topic'])
            both_correct = truth_correct and topic_correct
            
            print(f"✅ Truth: {'✓' if truth_correct else '✗'} | Topic: {'✓' if topic_correct else '✗'} | Both: {'✓' if both_correct else '✗'}")
            
            results.append({
                'statement_id': statement_id,
                'truth_correct': truth_correct,
                'topic_correct': topic_correct,
                'both_correct': both_correct,
                'time': elapsed,
                'statement': statement,
                'true_answer': true_answer,
                'prediction': {'statement_is_true': pred_is_true, 'statement_topic': pred_topic}
            })
            
        except Exception as e:
            logger.error(f"Failed on statement {statement_id}: {e}")
            results.append({
                'statement_id': statement_id,
                'truth_correct': False,
                'topic_correct': False,
                'both_correct': False,
                'time': 0,
                'error': str(e)
            })
    
    # Calculate summary stats
    print("\n" + "=" * 80)
    print("📊 SUMMARY RESULTS")
    print("=" * 80)
    
    truth_accuracy = sum(1 for r in results if r['truth_correct']) / len(results)
    topic_accuracy = sum(1 for r in results if r['topic_correct']) / len(results)
    both_accuracy = sum(1 for r in results if r['both_correct']) / len(results)
    avg_time = total_time / len(results)
    max_time = max(r['time'] for r in results)
    
    print(f"🎯 Truth Accuracy: {truth_accuracy:.1%} ({sum(1 for r in results if r['truth_correct'])}/{len(results)})")
    print(f"🎯 Topic Accuracy: {topic_accuracy:.1%} ({sum(1 for r in results if r['topic_correct'])}/{len(results)})")
    print(f"🎯 Both Correct: {both_accuracy:.1%} ({sum(1 for r in results if r['both_correct'])}/{len(results)})")
    print(f"⏱️  Average Time: {avg_time:.2f}s")
    print(f"⏱️  Max Time: {max_time:.2f}s")
    print(f"⏱️  Total Time: {total_time:.2f}s")
    
    # Check constraint compliance
    constraint_ok = max_time <= 5.0
    print(f"⚡ Speed Constraint (<5s): {'✅ PASS' if constraint_ok else '❌ FAIL'}")
    
    return results

if __name__ == "__main__":
    # Test a diverse set of examples
    test_cases = [
        1,   # Testicular torsion (we know this works)
        5,   # Pulmonary hypertension (expected false)
        10,  # Pulmonary embolism (expected true) 
        15,  # Random example
        25,  # Random example
        50,  # Random example
        75,  # Random example
        100, # Random example
        150, # Random example
        199  # Last example
    ]
    
    results = test_multiple_examples(test_cases)
    
    # Save results for analysis
    with open('test_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n💾 Results saved to test_results.json")
