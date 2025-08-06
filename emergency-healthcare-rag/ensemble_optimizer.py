"""
Advanced Ensemble Optimization Strategies for Medical Statement Classification
"""

import json
import requests
import time
from typing import List, Tuple, Dict, Any
from loguru import logger
from rag import get_rag_context
import statistics
from concurrent.futures import ThreadPoolExecutor
import threading

class MedicalEnsemblePredictor:
    """
    Advanced ensemble predictor using multiple models and strategies
    """
    
    def __init__(self):
        self.models = [
            "llama3.2:3b",  # Fast and accurate
            "mistral:7b",   # Different reasoning approach
            "llama3.1:8b",  # Larger context window
        ]
        self.confidence_threshold = 0.7
        self.lock = threading.Lock()
        
    def predict_with_confidence_voting(self, statement: str) -> Tuple[int, int, float]:
        """
        Use multiple models with confidence voting
        """
        predictions = []
        confidences = []
        
        # Get RAG context once for all models
        rag_context = get_rag_context(statement)
        
        # Run predictions in parallel for speed
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = []
            for model in self.models:
                future = executor.submit(self._single_model_prediction, statement, model, rag_context)
                futures.append(future)
            
            for future in futures:
                try:
                    pred, conf = future.result(timeout=20)
                    predictions.append(pred)
                    confidences.append(conf)
                except Exception as e:
                    logger.warning(f"Model prediction failed: {e}")
        
        if not predictions:
            return 1, 0, 0.5  # Fallback
        
        # Weighted voting based on model confidence
        true_votes = sum(1 for p in predictions if p[0] == 1)
        false_votes = len(predictions) - true_votes
        
        # Calculate weighted confidence
        avg_confidence = statistics.mean(confidences) if confidences else 0.5
        
        # Final prediction
        is_true = 1 if true_votes > false_votes else 0
        topic = statistics.mode([p[1] for p in predictions])
        
        return is_true, topic, avg_confidence
    
    def _single_model_prediction(self, statement: str, model: str, rag_context: str) -> Tuple[Tuple[int, int], float]:
        """
        Get prediction from a single model with confidence estimation
        """
        try:
            # Enhanced prompt with uncertainty quantification
            prompt = self._create_enhanced_prompt(statement, rag_context, include_confidence=True)
            
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.15,
                        "top_p": 0.9,
                        "num_predict": 150,
                    }
                },
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                response_text = result.get("response", "")
                
                # Parse JSON response
                prediction, confidence = self._parse_response_with_confidence(response_text)
                return prediction, confidence
                
        except Exception as e:
            logger.error(f"Model {model} prediction failed: {e}")
        
        return (1, 0), 0.5  # Fallback
    
    def _create_enhanced_prompt(self, statement: str, rag_context: str, include_confidence: bool = False) -> str:
        """
        Create enhanced prompt with medical reasoning steps
        """
        
        confidence_instructions = """
Also provide your confidence level (0.0-1.0):
- 1.0: Completely certain based on strong evidence
- 0.8-0.9: Very confident, clear medical consensus
- 0.6-0.7: Moderately confident, some uncertainty
- 0.4-0.5: Uncertain, conflicting evidence
- 0.0-0.3: Very uncertain, insufficient evidence
""" if include_confidence else ""
        
        topics_json = self._load_topics()
        topic_list = "\n".join([f"{tid}: {name}" for name, tid in topics_json.items()])
        
        return f"""You are a senior emergency physician with 20+ years of experience. Evaluate this medical statement using evidence-based reasoning.

STATEMENT: "{statement}"

MEDICAL EVIDENCE:
{rag_context if rag_context else "No specific context available - use general medical knowledge"}

EVALUATION FRAMEWORK:
1. NUMERICAL ACCURACY: Check all numbers, percentages, ranges, and dosages
2. CLINICAL CORRELATION: Verify relationships between symptoms, treatments, outcomes
3. TEMPORAL FACTORS: Assess timing, duration, and progression claims
4. SCOPE LIMITATIONS: Identify overgeneralizations or absolute statements
5. CURRENT STANDARDS: Ensure alignment with current medical guidelines

CRITICAL THINKING CHECKLIST:
□ Are the numerical values cited correctly?
□ Is the statement too absolute ("always", "never", "all patients")?
□ Does it contradict established medical principles?
□ Are there exceptions not mentioned?
□ Is it current medical practice?

TOPICS:
{topic_list}

REASONING PROCESS:
1. Identify key medical concepts in the statement
2. Compare against provided evidence and medical knowledge
3. Check for numerical accuracy and clinical plausibility
4. Consider exceptions and limitations
5. Make evidence-based determination

{confidence_instructions}

Respond in JSON format:
{{"statement_is_true": X, "statement_topic": Y, "confidence": Z, "reasoning": "brief explanation"}}

Response:"""
    
    def _parse_response_with_confidence(self, response_text: str) -> Tuple[Tuple[int, int], float]:
        """
        Parse model response including confidence
        """
        try:
            json_start = response_text.find("{")
            json_end = response_text.rfind("}") + 1
            if json_start != -1 and json_end > json_start:
                json_str = response_text[json_start:json_end]
                prediction = json.loads(json_str)
                
                is_true = int(prediction.get("statement_is_true", 1))
                topic = int(prediction.get("statement_topic", 0))
                confidence = float(prediction.get("confidence", 0.5))
                
                return (is_true, topic), confidence
        except Exception as e:
            logger.warning(f"Failed to parse confidence response: {e}")
        
        return (1, 0), 0.5
    
    def _load_topics(self) -> dict:
        """Load topics mapping"""
        with open('data/topics.json', 'r') as f:
            return json.load(f)

class NumericAccuracyChecker:
    """
    Specialized checker for numerical medical statements
    """
    
    def __init__(self):
        self.medical_ranges = {
            # Common medical reference ranges and values
            "normal_heart_rate": (60, 100),
            "normal_bp_systolic": (90, 140),
            "normal_bp_diastolic": (60, 90),
            "normal_temp_f": (97.0, 99.5),
            "normal_temp_c": (36.1, 37.5),
            "normal_glucose": (70, 100),
            "normal_creatinine_male": (0.6, 1.2),
            "normal_creatinine_female": (0.5, 1.1),
        }
    
    def extract_numbers(self, statement: str) -> List[float]:
        """Extract all numerical values from statement"""
        import re
        numbers = re.findall(r'\d+\.?\d*', statement)
        return [float(n) for n in numbers]
    
    def validate_medical_ranges(self, statement: str) -> Dict[str, Any]:
        """
        Validate numerical values against known medical ranges
        """
        numbers = self.extract_numbers(statement)
        statement_lower = statement.lower()
        
        validation_results = {
            "numbers_found": numbers,
            "potential_issues": [],
            "confidence_modifier": 0.0
        }
        
        # Check for common medical values
        if "heart rate" in statement_lower or "bpm" in statement_lower:
            for num in numbers:
                if num < 30 or num > 220:
                    validation_results["potential_issues"].append(f"Unusual heart rate: {num}")
                    validation_results["confidence_modifier"] -= 0.2
        
        if "blood pressure" in statement_lower or "mmhg" in statement_lower:
            for num in numbers:
                if num < 50 or num > 300:
                    validation_results["potential_issues"].append(f"Unusual BP value: {num}")
                    validation_results["confidence_modifier"] -= 0.2
        
        # Add more medical range validations as needed
        
        return validation_results

def create_optimized_prompt(statement: str, rag_context: str) -> str:
    """
    Create optimized prompt using best practices from analysis
    """
    
    # Load topics
    with open('data/topics.json', 'r') as f:
        topics = json.load(f)
    topic_list = "\n".join([f"{tid}: {name}" for name, tid in topics.items()])
    
    return f"""You are an expert emergency medicine physician. Your task is to evaluate medical statements with the same rigor as a medical board examination.

STATEMENT TO EVALUATE: "{statement}"

MEDICAL REFERENCE CONTEXT:
{rag_context if rag_context else "Use your comprehensive medical training"}

SYSTEMATIC EVALUATION APPROACH:

1. FACTUAL ACCURACY CHECK:
   - Verify all numerical values (dosages, percentages, normal ranges)
   - Check drug names, procedures, and anatomical references
   - Validate statistical claims and study results

2. CLINICAL REASONING:
   - Assess cause-and-effect relationships
   - Evaluate treatment protocols and contraindications
   - Consider patient populations and exceptions

3. EVIDENCE-BASED VALIDATION:
   - Compare against current medical guidelines
   - Check for outdated practices or recommendations
   - Assess alignment with evidence-based medicine

4. STATEMENT CHARACTERISTICS:
   - Identify absolute vs. qualified language
   - Note any overgeneralizations or exceptions
   - Evaluate scope and limitations

CRITICAL ANALYSIS EXAMPLES:

FALSE Example: "Aspirin should never be given to children"
Analysis: Too absolute - aspirin has specific pediatric uses (e.g., Kawasaki disease)
Issues: "Never" is overgeneralization

TRUE Example: "Normal adult resting heart rate is 60-100 bpm"
Analysis: Matches established medical reference ranges
Evidence: Well-documented clinical standard

FALSE Example: "90% of heart attacks occur in men"
Analysis: Factually incorrect - gender distribution is more balanced
Issues: Statistical inaccuracy

TOPIC CLASSIFICATION:
{topic_list}

Based on your systematic evaluation, provide your assessment in this exact JSON format:

{{"statement_is_true": X, "statement_topic": Y}}

Where:
- statement_is_true: 1 if the statement is medically accurate, 0 if it contains errors or is misleading
- statement_topic: the most relevant topic ID (0-114)

Remember: Both true and false statements are equally likely. Focus on medical accuracy, not conservatism.

JSON Response:"""
