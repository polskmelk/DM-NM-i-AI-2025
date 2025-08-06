import json
import os
from typing import Tuple
import requests
import time
from loguru import logger
from rag import get_rag_context
from medical_specialties import get_topic_hints_for_statement

# Configuration: Default model to use
DEFAULT_MODEL = "llama3.2:3b"  # Best performing model for medical RAG
ALTERNATIVE_MODELS = [
    "mistral:7b",     # Good accuracy but slower
    "llama3.1:8b",    # Larger but slower
    "qwen2.5:7b",     # Alternative option
    "gemma2:2b"       # Fastest but lower accuracy
]

# Global flag to track if model is warmed up
_model_warmed = False

def warm_up_model(model=DEFAULT_MODEL):
    """Pre-warm the model to avoid cold start delays"""
    global _model_warmed
    if _model_warmed:
        return
    
    logger.info("Warming up Ollama model...")
    try:
        # Simple warm-up request
        requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model,
                "prompt": "Test",
                "stream": False,
                "options": {"num_predict": 1}
            },
            timeout=30
        )
        _model_warmed = True
        logger.info("Model warmed up successfully")
    except Exception as e:
        logger.warning(f"Model warm-up failed: {e}")

### CALL YOUR CUSTOM MODEL VIA THIS FUNCTION ###
def predict(statement: str) -> Tuple[int, int]:
    """
    Predict both binary classification (true/false) and topic classification for a medical statement.
    
    Args:
        statement (str): The medical statement to classify
        
    Returns:
        Tuple[int, int]: (statement_is_true, statement_topic)
            - statement_is_true: 1 if true, 0 if false
            - statement_topic: topic ID from 0-114
    """
    # Warm up model on first call
    warm_up_model()
    
    try:
        # Use Ollama for both predictions
        statement_is_true, statement_topic = predict_with_ollama(statement)
        return statement_is_true, statement_topic
    except Exception as e:
        logger.error(f"Ollama prediction failed: {e}, falling back to baseline")
        # Fallback to baseline if Ollama fails
        statement_is_true = 1
        statement_topic = match_topic(statement)
        return statement_is_true, statement_topic

def predict_with_ollama(statement, model=DEFAULT_MODEL):
    """
    VRAM-OPTIMIZED: Use single model with advanced techniques for 8GB GPU constraint
    
    Args:
        statement (str): The medical statement to evaluate
        model_name (str): The ollama model to use
        
    Returns:
        Tuple[int, int]: (statement_is_true, statement_topic)
    """
    start_time = time.time()
    
    # Load topics for context
    script_dir = os.path.dirname(os.path.abspath(__file__))
    topics_file = os.path.join(script_dir, 'data', 'topics.json')
    with open(topics_file, 'r') as f:
        topics = json.load(f)
    
    # Get relevant medical context using RAG
    logger.info("Retrieving relevant medical context...")
    rag_context = get_rag_context(statement)
    
    # Get topic classification hints
    topic_hints = get_topic_hints_for_statement(statement)
    
    # VRAM OPTIMIZATION: Advanced single-model approach
    analysis = _analyze_statement_optimized(statement)
    
    # Create specialized prompts for sequential sampling
    prompts = _create_specialized_prompts(statement, rag_context, topics, topic_hints, analysis)
    
    # Sequential sampling with optimized timeouts for competition
    predictions = []
    max_attempts = 2  # Reduced for time constraints
    
    for i, prompt in enumerate(prompts[:max_attempts]):
        # Use different temperatures for diversity
        temp = [0.1, 0.2][i]
        try:
            pred = _call_model_optimized(prompt, model, temp, timeout=15)  # Reduced timeout
            if pred and pred != (1, 0):  # Avoid fallback responses
                predictions.append(pred)
        except Exception as e:
            logger.warning(f"Prompt {i+1} failed: {e}")
    
    # Intelligent consensus with fallback
    if predictions:
        result = _get_weighted_consensus(predictions, analysis)
    else:
        logger.warning("All attempts failed, using intelligent fallback")
        result = _intelligent_fallback(statement, topics, analysis)
    
    elapsed = time.time() - start_time
    logger.info(f"VRAM-optimized prediction time: {elapsed:.2f}s")
    return result

def _create_specialized_prompts(statement: str, rag_context: str, topics: dict, topic_hints: str, analysis: dict) -> list:
    """Create specialized prompts for VRAM-optimized sequential sampling"""
    
    topic_list = "\n".join([f"{topic_id}: {topic_name}" for topic_name, topic_id in topics.items()])
    
    # Focus instruction based on statement type
    if analysis['has_numbers']:
        focus = "CRITICAL: This statement contains numerical values. Verify EVERY number against medical standards."
    elif analysis['has_absolutes']:
        focus = "CRITICAL: This statement uses absolute terms. Check if medical exceptions exist."
    else:
        focus = "Evaluate systematically for medical accuracy."
    
    prompts = []
    
    # Prompt 1: Primary medical evaluation (most important)
    prompts.append(f"""You are a senior emergency physician with board certification. Evaluate this medical statement with examination-level rigor.

{focus}

STATEMENT: "{statement}"

MEDICAL CONTEXT: {rag_context if rag_context else "Use medical training"}

EVALUATION PROTOCOL:
1. VERIFY: All numbers, dosages, ranges, percentages
2. ASSESS: Clinical relationships and causality  
3. CHECK: Against current medical guidelines
4. IDENTIFY: Overgeneralizations or missing exceptions

EXAMPLES:
✓ TRUE: "Normal heart rate is 60-100 bpm" (standard range)
✗ FALSE: "All chest pain requires catheterization" (overgeneralization)
✗ FALSE: "Sepsis mortality is 15%" (actual: 25-50%)

STATEMENT TYPE: {analysis['statement_type']}
TOPICS: {topic_list}
HINTS: {topic_hints}

Both true and false statements are equally likely. Base decision on medical evidence only.

JSON: {{"statement_is_true": X, "statement_topic": Y}}""")

    # Prompt 2: Error-focused evaluation (secondary validation)
    prompts.append(f"""You are a medical error detection specialist. Your job is identifying factual inaccuracies in medical statements.

VERIFY: "{statement}"

CONTEXT: {rag_context if rag_context else "Medical knowledge"}

ERROR DETECTION:
□ Numbers vs. medical standards
□ Absolute claims vs. known exceptions  
□ Current vs. outdated practices
□ Statistical accuracy

FOCUS: {f"VERIFY ALL NUMBERS" if analysis['has_numbers'] else f"CHECK ABSOLUTES" if analysis['has_absolutes'] else "GENERAL ACCURACY"}

TOPICS: {topic_list}

JSON: {{"statement_is_true": X, "statement_topic": Y}}""")

    return prompts

def _call_model_optimized(prompt: str, model: str, temperature: float, timeout: int = 15) -> tuple:
    """Optimized model call with reduced timeout for competition constraints"""
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "top_p": 0.9,
                    "num_predict": 80,      # Reduced for speed
                    "repeat_penalty": 1.0,
                    "num_ctx": 3072,        # Optimized for 3B model
                    "num_thread": 8,        # Use available CPU threads
                }
            },
            timeout=timeout
        )
        
        if response.status_code == 200:
            result = response.json()
            response_text = result.get("response", "")
            parsed = _parse_json_response_safe(response_text)
            if parsed and parsed != (1, 0):  # Avoid generic fallbacks
                return parsed
    except Exception as e:
        logger.warning(f"Optimized model call failed: {e}")
    return (1, 0)  # Fallback

def _get_weighted_consensus(predictions: list, analysis: dict) -> tuple:
    """Weighted consensus for VRAM-optimized predictions"""
    if not predictions:
        return (1, 0)
    
    # Simple majority vote with quality weighting
    weights = []
    for i, pred in enumerate(predictions):
        weight = 1.0
        # Give higher weight to first (primary) prediction for complex statements
        if i == 0 and analysis['complexity'] == 'high':
            weight = 1.5
        weights.append(weight)
    
    # Weighted voting
    weighted_true = sum(w for w, p in zip(weights, predictions) if p[0] == 1)
    total_weight = sum(weights)
    
    is_true = 1 if weighted_true > total_weight / 2 else 0
    
    # Most common topic
    topics = [p[1] for p in predictions]
    topic = max(set(topics), key=topics.count)
    
    return is_true, topic

def _intelligent_fallback(statement: str, topics: dict, analysis: dict) -> tuple:
    """Intelligent fallback based on statement analysis"""
    import re
    
    # Evidence-based heuristics
    statement_lower = statement.lower()
    
    # High-risk patterns that are often false
    high_risk_false = [
        analysis['has_absolutes'] and not analysis['has_qualifiers'],  # Absolutes without qualifiers
        'all patients' in statement_lower,
        'never' in statement_lower and 'contraindicated' not in statement_lower,
        'always' in statement_lower and 'should' not in statement_lower,
        '100%' in statement or '0%' in statement,  # Absolute percentages
    ]
    
    # Patterns suggesting truth
    likely_true = [
        'normal range' in statement_lower,
        'first-line' in statement_lower,
        'contraindicated' in statement_lower,
        any(word in statement_lower for word in ['recommended', 'guidelines', 'standard']),
        analysis['complexity'] == 'low' and not analysis['has_absolutes']
    ]
    
    # Decision logic
    false_signals = sum(high_risk_false)
    true_signals = sum(likely_true)
    
    if false_signals > true_signals:
        is_true = 0
    elif true_signals > false_signals:
        is_true = 1
    else:
        # Conservative default for ambiguous cases
        is_true = 1
    
    # Topic matching
    best_topic = match_topic(statement)
    
    return is_true, best_topic

def _analyze_statement_optimized(statement: str) -> dict:
    """Analyze statement for optimization strategies"""
    import re
    
    statement_lower = statement.lower()
    
    # Classify statement type for specialized handling
    statement_type = "general_medical"
    if any(word in statement_lower for word in ['dosage', 'mg', 'ml', 'units', '%', 'range']):
        statement_type = "numerical_clinical"
    elif any(word in statement_lower for word in ['always', 'never', 'all', 'none', 'every']):
        statement_type = "absolute_claim"
    elif any(word in statement_lower for word in ['study', 'trial', 'research', 'evidence']):
        statement_type = "research_based"
    elif any(word in statement_lower for word in ['procedure', 'surgery', 'technique']):
        statement_type = "procedural"
    
    return {
        'has_numbers': bool(re.search(r'\d+', statement)),
        'has_percentages': bool(re.search(r'\d+%', statement)),
        'has_absolutes': any(word in statement_lower for word in ['always', 'never', 'all', 'none', 'every']),
        'has_qualifiers': any(word in statement_lower for word in ['most', 'some', 'many', 'often', 'usually']),
        'word_count': len(statement.split()),
        'complexity': 'high' if len(statement.split()) > 25 else 'medium' if len(statement.split()) > 15 else 'low',
        'statement_type': statement_type
    }

def _create_optimized_prompt(statement: str, rag_context: str, topics: dict, topic_hints: str, analysis: dict) -> str:
    """Create optimized prompt based on statement analysis"""
    
    topic_list = "\n".join([f"{topic_id}: {topic_name}" for topic_name, topic_id in topics.items()])
    
    # Customize instructions based on analysis
    if analysis['has_numbers']:
        focus = "Pay special attention to NUMERICAL ACCURACY. Verify all numbers, percentages, dosages, and ranges against medical standards."
    elif analysis['has_absolutes']:
        focus = "This statement contains ABSOLUTE terms. Check carefully if these absolutes are medically justified or if exceptions exist."
    elif analysis['complexity'] == 'high':
        focus = "This is a COMPLEX statement. Break it down into components and verify each part systematically."
    else:
        focus = "Evaluate this statement systematically for medical accuracy."
    
    return f"""You are a board-certified emergency medicine physician with 20+ years of experience. You are evaluating medical statements with the same rigor as a medical board examination.

{focus}

STATEMENT: "{statement}"

MEDICAL REFERENCE CONTEXT:
{rag_context if rag_context else "Use your comprehensive medical training and knowledge"}

STATEMENT ANALYSIS:
- Contains numbers: {analysis['has_numbers']}
- Has absolute terms: {analysis['has_absolutes']}
- Complexity: {analysis['complexity']}

SYSTEMATIC EVALUATION PROTOCOL:

1. FACTUAL VERIFICATION:
   - Cross-reference numerical values with standard medical references
   - Verify drug names, dosages, and clinical protocols
   - Check anatomical and physiological accuracy

2. CLINICAL REASONING:
   - Assess cause-and-effect relationships for medical plausibility
   - Evaluate treatment appropriateness and contraindications
   - Consider patient populations and special circumstances

3. EVIDENCE ASSESSMENT:
   - Compare against current medical guidelines and literature
   - Identify outdated or superseded medical practices
   - Consider strength of supporting evidence

4. CRITICAL ANALYSIS:
   - Question overgeneralizations and absolute statements
   - Look for exceptions and limitations not mentioned
   - Assess scope and applicability

EVALUATION EXAMPLES:

✓ TRUE Example: "Normal adult heart rate is 60-100 bpm"
Analysis: Matches established reference ranges
Evidence: Standard clinical parameter

✗ FALSE Example: "All patients with chest pain need immediate catheterization"
Analysis: "All" is overgeneralization - many chest pain causes don't require catheterization
Error: Absolute statement without proper clinical qualification

✗ FALSE Example: "Mortality rate for sepsis is 15%"
Analysis: Actual sepsis mortality is 25-50% depending on severity
Error: Numerical inaccuracy

AVAILABLE TOPICS:
{topic_list}

TOPIC HINTS: {topic_hints}

IMPORTANT: Both true and false statements appear equally in this evaluation. Base your decision strictly on medical accuracy, not conservatism.

Respond in this exact JSON format:
{{"statement_is_true": X, "statement_topic": Y}}

Where X is 1 for TRUE or 0 for FALSE, Y is topic ID (0-114).

Response:"""

def _call_model_with_temperature(statement: str, prompt: str, model: str, temperature: float) -> tuple:
    """Call model with specific temperature"""
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "top_p": 0.9,
                    "num_predict": 120,
                    "repeat_penalty": 1.0,
                }
            },
            timeout=40
        )
        
        if response.status_code == 200:
            result = response.json()
            response_text = result.get("response", "")
            parsed = _parse_json_response_safe(response_text)
            if parsed:
                return parsed
    except Exception as e:
        logger.warning(f"Model call failed: {e}")
    return (1, 0)  # Default fallback

def _parse_json_response_safe(response_text: str) -> tuple:
    """Safely parse JSON response"""
    try:
        json_start = response_text.find("{")
        json_end = response_text.rfind("}") + 1
        if json_start != -1 and json_end > json_start:
            json_str = response_text[json_start:json_end]
            prediction = json.loads(json_str)
            
            if "statement_is_true" in prediction and "statement_topic" in prediction:
                is_true = int(prediction["statement_is_true"])
                topic = int(prediction["statement_topic"])
                
                if is_true in [0, 1] and 0 <= topic <= 114:
                    return is_true, topic
    except Exception as e:
        logger.warning(f"JSON parsing failed: {e}")
    return (1, 0)  # Default fallback

def _get_consensus_prediction(predictions: list) -> tuple:
    """Get consensus from multiple predictions"""
    if not predictions:
        return 1, 0
    
    # Majority vote for truth value
    true_votes = sum(1 for pred in predictions if pred[0] == 1)
    is_true = 1 if true_votes >= len(predictions) / 2 else 0
    
    # Most common topic
    topics = [pred[1] for pred in predictions]
    topic = max(set(topics), key=topics.count)
    
    return is_true, topic

def _fallback_prediction(statement: str, topics: dict) -> tuple:
    """Fallback prediction using heuristics"""
    import re
    
    # Simple heuristics based on statement analysis
    has_absolutes = any(word in statement.lower() for word in ['always', 'never', 'all', 'none'])
    has_numbers = bool(re.search(r'\d+', statement))
    
    # Conservative approach for complex statements
    if has_absolutes and not any(word in statement.lower() for word in ['most', 'some', 'usually']):
        is_true = 0  # Absolute statements often have exceptions
    elif has_numbers and len(statement.split()) > 20:
        is_true = 0  # Complex numerical statements need verification
    else:
        is_true = 1  # Default for simpler statements
    
    # Topic matching
    statement_lower = statement.lower()
    best_topic = 0
    max_matches = 0
    
    for topic_name, topic_id in topics.items():
        keywords = topic_name.lower().replace('_', ' ').split()
        matches = sum(1 for keyword in keywords if keyword in statement_lower)
        if matches > max_matches:
            max_matches = matches
            best_topic = topic_id
    
    return is_true, best_topic

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,   # Slightly higher for less conservative responses
                    "top_p": 0.85,        # Balanced sampling
                    "num_predict": 100,   # More tokens for better reasoning
                    "repeat_penalty": 1.0, # No penalty for medical terminology repetition
                }
            },
            timeout=45  # Increased timeout for RAG processing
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
                            logger.info(f"Ollama prediction time: {elapsed:.2f}s")
                            return is_true, topic
                
            except (json.JSONDecodeError, ValueError, KeyError) as e:
                logger.warning(f"Failed to parse Ollama JSON response: {e}")
                logger.warning(f"Raw response: {response_text[:200]}")
    
    except Exception as e:
        logger.error(f"Error calling Ollama: {e}")
    
    # Fallback to keyword matching if Ollama fails
    logger.warning("Ollama failed, using keyword matching fallback")
    return 1, match_topic(statement)

def match_topic(statement: str) -> int:

    """
    Simple keyword matching to find the best topic match.
    """
    # Load topics mapping
    with open('data/topics.json', 'r') as f:
        topics = json.load(f)
    
    statement_lower = statement.lower()
    best_topic = 0
    max_matches = 0
    
    for topic_name, topic_id in topics.items():
        # Extract keywords from topic name
        keywords = topic_name.lower().replace('_', ' ').replace('(', '').replace(')', '').split()
        
        # Count keyword matches in statement
        matches = sum(1 for keyword in keywords if keyword in statement_lower)
        
        if matches > max_matches:
            max_matches = matches
            best_topic = topic_id
    
    return best_topic
