import json
from typing import Tuple
import requests
import time
from loguru import logger
from rag import get_rag_context

# Global flag to track if model is warmed up
_model_warmed = False

def warm_up_model(model="llama3.2:3b"):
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

def predict_with_ollama(statement, model="llama3.2:3b"):
    """
    Use Ollama with RAG to predict both binary classification and topic classification.
    
    Args:
        statement (str): The medical statement to evaluate
        model_name (str): The ollama model to use
        
    Returns:
        Tuple[int, int]: (statement_is_true, statement_topic)
    """
    start_time = time.time()
    
    # Load topics for context
    with open('data/topics.json', 'r') as f:
        topics = json.load(f)
    
    # Get relevant medical context using RAG
    logger.info("Retrieving relevant medical context...")
    rag_context = get_rag_context(statement)
    
    # Create list of topics for the prompt
    topic_list = "\n".join([f"{topic_id}: {topic_name}" for topic_name, topic_id in topics.items()])
    
    # Enhanced prompt with RAG context (simplified)
    if rag_context:
        prompt = f"""You are an expert emergency medicine physician. Evaluate this medical statement for accuracy and classify its topic.

MEDICAL STATEMENT: "{statement}"

RELEVANT MEDICAL CONTEXT:
{rag_context}

Use the medical context above to help evaluate the statement's accuracy and identify the correct topic.

AVAILABLE TOPICS:
{topic_list}

Respond in EXACTLY this JSON format (no additional text):
{{"statement_is_true": X, "statement_topic": Y}}

Where:
- statement_is_true: 1 for TRUE, 0 for FALSE
- statement_topic: the most relevant topic ID (0-114)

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
                    "temperature": 0.1,  # Balanced temperature
                    "top_p": 0.9,
                    "num_predict": 50,  # Limit for speed
                    "repeat_penalty": 1.0,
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
