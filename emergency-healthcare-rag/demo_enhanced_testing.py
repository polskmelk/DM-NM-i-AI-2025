#!/usr/bin/env python3
"""
Quick demonstration of the enhanced testing capabilities
"""

import subprocess
import sys

def run_test(description, command):
    """Run a test and display results"""
    print(f"\n{'='*60}")
    print(f"🔬 {description}")
    print('='*60)
    
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True, cwd=".")
        print(result.stdout)
        if result.stderr:
            print("Errors:", result.stderr)
    except Exception as e:
        print(f"Error running test: {e}")

def main():
    print("🚀 ENHANCED TESTING SYSTEM DEMONSTRATION")
    print("This shows the capabilities of the new randomized testing system")
    
    # Activate virtual environment
    venv_python = "/home/polskmelk/DM-NM-i-AI-2025/.venv/bin/python"
    
    print("\n📊 1. DATASET ANALYSIS")
    print("First, let's analyze the complete dataset...")
    run_test(
        "Dataset Analysis - Understanding what we have",
        f"{venv_python} test_enhanced.py --analyze-dataset --sample-size 0"
    )
    
    print("\n🎲 2. DIFFERENT RANDOM SAMPLES")
    print("Testing with different random seeds to show variety...")
    
    run_test(
        "Random Sample 1 (seed=100)",
        f"{venv_python} test_enhanced.py --sample-size 5 --balance --seed 100"
    )
    
    run_test(
        "Random Sample 2 (seed=200)", 
        f"{venv_python} test_enhanced.py --sample-size 5 --balance --seed 200"
    )
    
    print("\n⚖️ 3. BALANCED vs UNBALANCED SAMPLING")
    
    run_test(
        "Balanced sampling (equal true/false)",
        f"{venv_python} test_enhanced.py --sample-size 8 --balance --seed 300"
    )
    
    run_test(
        "Unbalanced sampling (natural distribution)",
        f"{venv_python} test_enhanced.py --sample-size 8 --seed 300"
    )
    
    print("\n🎯 SUMMARY OF ENHANCED TESTING FEATURES:")
    print("✅ Randomized example selection")
    print("✅ Balanced true/false sampling option") 
    print("✅ Reproducible results with seed")
    print("✅ Comprehensive error analysis")
    print("✅ All 200 training examples available")
    print("✅ Dataset distribution analysis")
    print("✅ Detailed timing and performance metrics")
    print("✅ Progress tracking during long tests")
    print("✅ Topic confusion matrix")
    print("✅ Saved detailed results for analysis")
    
    print(f"\n🔧 USAGE EXAMPLES:")
    print(f"# Test 20 random balanced examples:")
    print(f"{venv_python} test_enhanced.py --sample-size 20 --balance")
    print(f"\n# Test all 200 examples:")
    print(f"{venv_python} test_enhanced.py --full-test")
    print(f"\n# Quick analysis of dataset:")
    print(f"{venv_python} test_enhanced.py --analyze-dataset --sample-size 0")

if __name__ == "__main__":
    main()
