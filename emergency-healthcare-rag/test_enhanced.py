#!/usr/bin/env python3
"""
Enhanced testing system with randomization and comprehensive analysis
"""

import os
import json
import random
import time
import argparse
from pathlib import Path
from typing import List, Dict, Tuple
from loguru import logger
from model import predict

def load_all_examples() -> List[Dict]:
    """Load all available training examples"""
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
                'true_answer': answer,
                'file': statement_file.name
            })
        else:
            logger.warning(f"No answer file found for statement {statement_id}")
    
    logger.info(f"Loaded {len(examples)} training examples")
    return examples

def analyze_dataset(examples: List[Dict]) -> Dict:
    """Analyze the dataset to understand distribution"""
    analysis = {
        'total_examples': len(examples),
        'true_statements': 0,
        'false_statements': 0,
        'topic_distribution': {},
        'statement_lengths': []
    }
    
    for example in examples:
        # Truth distribution
        if example['true_answer']['statement_is_true'] == 1:
            analysis['true_statements'] += 1
        else:
            analysis['false_statements'] += 1
        
        # Topic distribution
        topic = example['true_answer']['statement_topic']
        analysis['topic_distribution'][topic] = analysis['topic_distribution'].get(topic, 0) + 1
        
        # Statement length
        analysis['statement_lengths'].append(len(example['statement'].split()))
    
    return analysis

def select_balanced_sample(examples: List[Dict], sample_size: int, balance_true_false: bool = True) -> List[Dict]:
    """Select a balanced sample of examples"""
    if sample_size >= len(examples):
        return examples
    
    if balance_true_false:
        # Separate true and false statements
        true_statements = [ex for ex in examples if ex['true_answer']['statement_is_true'] == 1]
        false_statements = [ex for ex in examples if ex['true_answer']['statement_is_true'] == 0]
        
        # Sample equally from both
        half_size = sample_size // 2
        
        selected_true = random.sample(true_statements, min(half_size, len(true_statements)))
        selected_false = random.sample(false_statements, min(sample_size - len(selected_true), len(false_statements)))
        
        sample = selected_true + selected_false
        random.shuffle(sample)  # Randomize order
        
        logger.info(f"Selected balanced sample: {len(selected_true)} true, {len(selected_false)} false")
    else:
        sample = random.sample(examples, sample_size)
    
    return sample

def test_examples(examples: List[Dict], save_results: bool = True) -> Dict:
    """Test examples and return comprehensive results"""
    results = {
        'examples_tested': len(examples),
        'truth_correct': 0,
        'topic_correct': 0,
        'both_correct': 0,
        'times': [],
        'detailed_results': []
    }
    
    print(f"🧪 Testing {len(examples)} examples with enhanced randomized system...")
    print("=" * 80)
    
    for i, example in enumerate(examples, 1):
        print(f"\n📝 Test {i}/{len(examples)} - Statement {example['id']:04d}")
        print("-" * 50)
        
        # Truncate long statements for display
        statement_display = example['statement']
        if len(statement_display) > 100:
            statement_display = statement_display[:97] + "..."
        print(f"Statement: {statement_display}")
        
        expected_true = example['true_answer']['statement_is_true']
        expected_topic = example['true_answer']['statement_topic']
        print(f"Expected: true={expected_true}, topic={expected_topic}")
        
        # Make prediction
        start_time = time.time()
        try:
            pred_true, pred_topic = predict(example['statement'])
            prediction_time = time.time() - start_time
        except Exception as e:
            logger.error(f"Prediction failed for statement {example['id']}: {e}")
            pred_true, pred_topic = 1, 0  # fallback
            prediction_time = 0
        
        print(f"Predicted: true={pred_true}, topic={pred_topic}")
        print(f"Time: {prediction_time:.2f}s")
        
        # Evaluate results
        truth_correct = (pred_true == expected_true)
        topic_correct = (pred_topic == expected_topic)
        both_correct = truth_correct and topic_correct
        
        if truth_correct:
            results['truth_correct'] += 1
        if topic_correct:
            results['topic_correct'] += 1
        if both_correct:
            results['both_correct'] += 1
        
        results['times'].append(prediction_time)
        
        # Store detailed result
        detailed_result = {
            'statement_id': example['id'],
            'statement': example['statement'],
            'expected': {
                'statement_is_true': expected_true,
                'statement_topic': expected_topic
            },
            'predicted': {
                'statement_is_true': pred_true,
                'statement_topic': pred_topic
            },
            'correct': {
                'truth': truth_correct,
                'topic': topic_correct,
                'both': both_correct
            },
            'time': prediction_time
        }
        results['detailed_results'].append(detailed_result)
        
        # Display result
        truth_icon = "✓" if truth_correct else "✗"
        topic_icon = "✓" if topic_correct else "✗"
        both_icon = "✓" if both_correct else "✗"
        print(f"✅ Truth: {truth_icon} | Topic: {topic_icon} | Both: {both_icon}")
        
        # Show progress every 10 examples
        if i % 10 == 0:
            current_truth_acc = (results['truth_correct'] / i) * 100
            current_topic_acc = (results['topic_correct'] / i) * 100
            print(f"\n📊 Progress: {current_truth_acc:.1f}% truth, {current_topic_acc:.1f}% topic accuracy")
    
    # Calculate final metrics
    total = len(examples)
    if total == 0:
        print("⚠️  No examples to test!")
        return results
    
    truth_accuracy = (results['truth_correct'] / total) * 100
    topic_accuracy = (results['topic_correct'] / total) * 100
    both_accuracy = (results['both_correct'] / total) * 100
    avg_time = sum(results['times']) / len(results['times']) if results['times'] else 0
    max_time = max(results['times']) if results['times'] else 0
    total_time = sum(results['times'])
    
    print("\n" + "=" * 80)
    print("📊 COMPREHENSIVE RESULTS")
    print("=" * 80)
    print(f"🎯 Truth Accuracy: {truth_accuracy:.1f}% ({results['truth_correct']}/{total})")
    print(f"🎯 Topic Accuracy: {topic_accuracy:.1f}% ({results['topic_correct']}/{total})")
    print(f"🎯 Both Correct: {both_accuracy:.1f}% ({results['both_correct']}/{total})")
    print(f"⏱️  Average Time: {avg_time:.2f}s")
    print(f"⏱️  Max Time: {max_time:.2f}s")
    print(f"⏱️  Total Time: {total_time:.2f}s")
    print(f"⚡ Speed Constraint (<5s): {'✅ PASS' if max_time < 5 else '❌ FAIL'}")
    
    # Additional analysis
    results['summary'] = {
        'truth_accuracy': truth_accuracy,
        'topic_accuracy': topic_accuracy,
        'both_accuracy': both_accuracy,
        'avg_time': avg_time,
        'max_time': max_time,
        'total_time': total_time,
        'speed_pass': max_time < 5
    }
    
    # Save results
    if save_results:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        results_file = f"test_results_enhanced_{timestamp}.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n💾 Detailed results saved to {results_file}")
    
    return results

def analyze_errors(results: Dict) -> None:
    """Analyze common error patterns"""
    print("\n" + "=" * 80)
    print("🔍 ERROR ANALYSIS")
    print("=" * 80)
    
    truth_errors = []
    topic_errors = []
    
    for result in results['detailed_results']:
        if not result['correct']['truth']:
            truth_errors.append(result)
        if not result['correct']['topic']:
            topic_errors.append(result)
    
    print(f"\n📉 Truth Prediction Errors: {len(truth_errors)}")
    if truth_errors:
        # Analyze false positive vs false negative
        false_positives = [r for r in truth_errors if r['predicted']['statement_is_true'] == 1]
        false_negatives = [r for r in truth_errors if r['predicted']['statement_is_true'] == 0]
        
        print(f"   • False Positives (predicted true, actually false): {len(false_positives)}")
        print(f"   • False Negatives (predicted false, actually true): {len(false_negatives)}")
        
        # Show examples
        if false_positives:
            print(f"\n   Example False Positive:")
            fp = false_positives[0]
            statement_short = fp['statement'][:100] + "..." if len(fp['statement']) > 100 else fp['statement']
            print(f"   Statement: {statement_short}")
    
    print(f"\n📉 Topic Prediction Errors: {len(topic_errors)}")
    if topic_errors:
        # Find most common topic confusions
        topic_confusions = {}
        for error in topic_errors:
            expected = error['expected']['statement_topic']
            predicted = error['predicted']['statement_topic']
            key = f"{expected}→{predicted}"
            topic_confusions[key] = topic_confusions.get(key, 0) + 1
        
        # Show top confusions
        sorted_confusions = sorted(topic_confusions.items(), key=lambda x: x[1], reverse=True)
        print("   Most common topic confusions:")
        for confusion, count in sorted_confusions[:5]:
            print(f"   • {confusion}: {count} times")

def main():
    """Main testing function"""
    parser = argparse.ArgumentParser(description='Enhanced medical statement testing')
    parser.add_argument('--sample-size', type=int, default=30, help='Number of examples to test')
    parser.add_argument('--seed', type=int, default=None, help='Random seed for reproducibility')
    parser.add_argument('--balance', action='store_true', help='Balance true/false statements')
    parser.add_argument('--analyze-dataset', action='store_true', help='Analyze the full dataset')
    parser.add_argument('--full-test', action='store_true', help='Test all 200 examples')
    
    args = parser.parse_args()
    
    # Set random seed for reproducibility
    if args.seed:
        random.seed(args.seed)
        print(f"🎲 Random seed set to: {args.seed}")
    
    # Load all examples
    print("📂 Loading training examples...")
    all_examples = load_all_examples()
    
    if not all_examples:
        print("❌ No examples found!")
        return
    
    # Dataset analysis
    if args.analyze_dataset:
        print("\n📊 Dataset Analysis:")
        analysis = analyze_dataset(all_examples)
        print(f"Total examples: {analysis['total_examples']}")
        print(f"True statements: {analysis['true_statements']} ({(analysis['true_statements']/analysis['total_examples']*100):.1f}%)")
        print(f"False statements: {analysis['false_statements']} ({(analysis['false_statements']/analysis['total_examples']*100):.1f}%)")
        print(f"Average statement length: {sum(analysis['statement_lengths'])/len(analysis['statement_lengths']):.1f} words")
        print(f"Unique topics: {len(analysis['topic_distribution'])}")
        
        # Show most common topics
        sorted_topics = sorted(analysis['topic_distribution'].items(), key=lambda x: x[1], reverse=True)
        print("\nMost common topics:")
        for topic, count in sorted_topics[:10]:
            print(f"  Topic {topic}: {count} examples")
    
    # Select examples to test
    if args.full_test:
        test_examples_list = all_examples
        print(f"\n🚀 Running FULL TEST on all {len(test_examples_list)} examples")
    else:
        test_examples_list = select_balanced_sample(all_examples, args.sample_size, args.balance)
        print(f"\n🚀 Running test on {len(test_examples_list)} randomly selected examples")
    
    # Run tests
    results = test_examples(test_examples_list)
    
    # Error analysis
    analyze_errors(results)
    
    print(f"\n✅ Testing complete!")

if __name__ == "__main__":
    main()
