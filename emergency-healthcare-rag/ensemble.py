"""
Ensemble approach for better accuracy
"""
import json
from model import predict_with_ollama
from typing import Tuple, List

def ensemble_predict(statement: str) -> Tuple[int, int]:
    """
    Use ensemble of different approaches for better accuracy
    """
    predictions = []
    
    # Prediction 1: Current enhanced model
    try:
        pred1 = predict_with_ollama(statement)
        predictions.append(pred1)
    except:
        pass
    
    # Prediction 2: More conservative model (higher temperature)
    try:
        pred2 = predict_with_ollama(statement, temperature=0.3)
        predictions.append(pred2)
    except:
        pass
    
    # Prediction 3: Focus on numerical contradictions
    try:
        pred3 = predict_with_numerical_focus(statement)
        predictions.append(pred3)
    except:
        pass
    
    if not predictions:
        return 1, 0  # fallback
    
    # Majority vote for truth
    truth_votes = [p[0] for p in predictions]
    truth_result = max(set(truth_votes), key=truth_votes.count)
    
    # Average for topic (or most frequent)
    topic_votes = [p[1] for p in predictions]
    topic_result = max(set(topic_votes), key=topic_votes.count)
    
    return truth_result, topic_result

def predict_with_numerical_focus(statement: str) -> Tuple[int, int]:
    """
    Special prediction focusing on numerical accuracy
    """
    # Extract numbers from statement
    import re
    numbers = re.findall(r'\d+(?:\.\d+)?', statement)
    
    if not numbers:
        return predict_with_ollama(statement)
    
    # Create special prompt focusing on numerical verification
    prompt_addition = f"""
CRITICAL: This statement contains specific numbers: {', '.join(numbers)}
Pay special attention to verifying these numerical values against medical literature.
Common errors include:
- Incorrect percentages or rates
- Wrong dosages or measurements  
- Inaccurate time intervals
- False statistical claims
"""
    
    return predict_with_ollama(statement, extra_instructions=prompt_addition)
