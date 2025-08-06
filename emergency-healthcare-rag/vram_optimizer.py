"""
VRAM-Optimized Performance Strategy for 8GB GPU
Single-model optimization for maximum accuracy within hardware constraints
"""

import json
import os
import requests
import time
from typing import Tuple, Dict, List
from loguru import logger
from rag import get_rag_context
from medical_specialties import get_topic_hints_for_statement

class VRAMOptimizedPredictor:
    """
    High-performance single-model predictor optimized for 8GB VRAM
    Uses advanced prompting and multiple sampling instead of multiple models
    """
    
    def __init__(self):
        self.model = "llama3.2:3b"  # Best performance/VRAM ratio
        self.confidence_threshold = 0.7
        
    def predict_optimized(self, statement: str) -> Tuple[int, int]:
        """
        Optimized prediction using advanced single-model techniques
        """
        # 1. Enhanced RAG context
        rag_context = get_rag_context(statement)
        topic_hints = get_topic_hints_for_statement(statement)
        
        # 2. Statement analysis for prompt optimization
        analysis = self._analyze_statement(statement)
        
        # 3. Create multiple specialized prompts
        prompts = self._create_multiple_specialized_prompts(statement, rag_context, topic_hints, analysis)
        
        # 4. Sequential sampling with different strategies
        predictions = []
        for i, prompt in enumerate(prompts):
            # Use different temperatures for diversity
            temp = [0.1, 0.15, 0.2][i % 3]
            pred = self._call_model_sequential(prompt, temp, timeout=20)
            if pred:
                predictions.append(pred)
                
        # 5. Intelligent consensus
        return self._smart_consensus(predictions, analysis)
    
    def _analyze_statement(self, statement: str) -> Dict:
        """Enhanced statement analysis for optimization"""
        import re
        
        analysis = {
            'word_count': len(statement.split()),
            'has_numbers': bool(re.search(r'\d+', statement)),
            'has_percentages': bool(re.search(r'\d+%', statement)),
            'has_absolutes': any(word in statement.lower() for word in ['always', 'never', 'all', 'none', 'every']),
            'has_qualifiers': any(word in statement.lower() for word in ['most', 'some', 'many', 'often', 'usually', 'typically']),
            'medical_density': self._count_medical_terms(statement),
            'complexity_score': self._calculate_complexity(statement),
            'statement_type': self._classify_statement_type(statement)
        }
        return analysis
    
    def _count_medical_terms(self, statement: str) -> int:
        """Count medical terminology density"""
        medical_terms = [
            'acute', 'chronic', 'syndrome', 'disease', 'disorder', 'treatment', 'therapy',
            'diagnosis', 'patient', 'clinical', 'medical', 'blood', 'pressure', 'heart',
            'cardiac', 'pulmonary', 'respiratory', 'infection', 'antibiotic', 'surgery'
        ]
        return sum(1 for term in medical_terms if term in statement.lower())
    
    def _calculate_complexity(self, statement: str) -> str:
        """Calculate statement complexity"""
        word_count = len(statement.split())
        medical_count = self._count_medical_terms(statement)
        has_numbers = bool(re.search(r'\d+', statement))
        
        score = word_count * 0.1 + medical_count * 2 + (5 if has_numbers else 0)
        
        if score > 15:
            return "high"
        elif score > 8:
            return "medium"
        else:
            return "low"
    
    def _classify_statement_type(self, statement: str) -> str:
        """Classify statement type for specialized handling"""
        statement_lower = statement.lower()
        
        if any(word in statement_lower for word in ['dosage', 'mg', 'ml', 'units', '%']):
            return "numerical_clinical"
        elif any(word in statement_lower for word in ['always', 'never', 'all', 'none']):
            return "absolute_claim"
        elif any(word in statement_lower for word in ['study', 'trial', 'research', 'evidence']):
            return "research_based"
        elif any(word in statement_lower for word in ['procedure', 'surgery', 'technique']):
            return "procedural"
        else:
            return "general_medical"
    
    def _create_multiple_specialized_prompts(self, statement: str, rag_context: str, topic_hints: str, analysis: Dict) -> List[str]:
        """Create multiple specialized prompts for sequential sampling"""
        
        # Load topics
        script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        topics_file = os.path.join(script_dir, 'emergency-healthcare-rag', 'data', 'topics.json')
        with open(topics_file, 'r') as f:
            topics = json.load(f)
        topic_list = "\n".join([f"{tid}: {name}" for name, tid in topics.items()])
        
        prompts = []
        
        # Prompt 1: Evidence-based medical evaluation
        prompts.append(f"""You are a board-certified emergency medicine physician with 20+ years of clinical experience. Evaluate this medical statement with the rigor of a medical board examination.

STATEMENT: "{statement}"

MEDICAL EVIDENCE:
{rag_context if rag_context else "Use your comprehensive medical training"}

SYSTEMATIC EVALUATION:
1. FACTUAL VERIFICATION: Check all numbers, dosages, procedures against medical standards
2. CLINICAL CORRELATION: Assess medical relationships and causality
3. EVIDENCE BASE: Compare against current guidelines and literature
4. SCOPE ANALYSIS: Identify overgeneralizations or missing qualifiers

STATEMENT CHARACTERISTICS:
- Type: {analysis['statement_type']}
- Complexity: {analysis['complexity_score']}
- Medical density: {analysis['medical_density']} terms

CRITICAL THINKING: Both true and false statements are equally likely. Focus on medical accuracy.

TOPICS: {topic_list}
HINTS: {topic_hints}

JSON Response: {{"statement_is_true": X, "statement_topic": Y}}""")

        # Prompt 2: Error detection focus
        prompts.append(f"""You are a medical fact-checker specializing in identifying errors in medical statements. Your expertise is in catching subtle inaccuracies.

STATEMENT TO VERIFY: "{statement}"

REFERENCE CONTEXT: {rag_context if rag_context else "Medical knowledge base"}

ERROR DETECTION CHECKLIST:
□ Numerical accuracy (dosages, percentages, normal ranges)
□ Absolute language appropriateness ("always", "never", "all")
□ Statistical claim verification
□ Temporal factors (timing, duration)
□ Population specificity and exceptions
□ Current vs. outdated practices

ANALYSIS FOCUS:
{f"NUMERICAL VERIFICATION REQUIRED - Check all numbers carefully" if analysis['has_numbers'] else ""}
{f"ABSOLUTE LANGUAGE DETECTED - Verify if exceptions exist" if analysis['has_absolutes'] else ""}

TOPICS: {topic_list}

Respond: {{"statement_is_true": X, "statement_topic": Y}}""")

        # Prompt 3: Conservative medical evaluation
        prompts.append(f"""You are a senior attending physician teaching medical students. Evaluate this statement as you would in a clinical teaching scenario.

CLINICAL STATEMENT: "{statement}"

TEACHING CONTEXT: {rag_context if rag_context else "Standard medical knowledge"}

EDUCATIONAL EVALUATION:
- Is this statement medically sound for teaching?
- Are there important exceptions students should know?
- Does it represent current best practices?
- Would this mislead or properly educate students?

TEACHING ASSESSMENT:
- Accuracy for medical education: Critical
- Scope appropriateness: Essential
- Current guideline alignment: Required

TOPICS: {topic_list}

Response: {{"statement_is_true": X, "statement_topic": Y}}""")

        return prompts
    
    def _call_model_sequential(self, prompt: str, temperature: float, timeout: int = 20) -> Tuple[int, int]:
        """Call model with specific parameters and timeout"""
        try:
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": temperature,
                        "top_p": 0.9,
                        "num_predict": 100,
                        "repeat_penalty": 1.0,
                        "num_ctx": 4096,  # Optimal context for 3B model
                    }
                },
                timeout=timeout
            )
            
            if response.status_code == 200:
                result = response.json()
                response_text = result.get("response", "")
                return self._parse_json_response(response_text)
                
        except Exception as e:
            logger.warning(f"Model call failed: {e}")
        
        return (1, 0)  # Fallback
    
    def _parse_json_response(self, response_text: str) -> Tuple[int, int]:
        """Parse JSON response safely"""
        try:
            import json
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
        
        return (1, 0)
    
    def _smart_consensus(self, predictions: List[Tuple[int, int]], analysis: Dict) -> Tuple[int, int]:
        """Intelligent consensus with statement-specific logic"""
        if not predictions:
            return self._fallback_prediction(analysis)
        
        # Weight predictions based on statement characteristics
        weights = []
        for i, pred in enumerate(predictions):
            weight = 1.0
            
            # Give more weight to error-detection prompt for complex statements
            if i == 1 and analysis['complexity_score'] == 'high':
                weight = 1.5
            
            # Give more weight to conservative evaluation for absolute statements
            if i == 2 and analysis['has_absolutes']:
                weight = 1.3
                
            weights.append(weight)
        
        # Weighted voting
        weighted_true_votes = sum(weight for weight, pred in zip(weights, predictions) if pred[0] == 1)
        total_weight = sum(weights)
        
        is_true = 1 if weighted_true_votes > total_weight / 2 else 0
        
        # Topic consensus
        topics = [pred[1] for pred in predictions]
        topic = max(set(topics), key=topics.count)
        
        return is_true, topic
    
    def _fallback_prediction(self, analysis: Dict) -> Tuple[int, int]:
        """Fallback using statement analysis heuristics"""
        # Heuristic-based prediction
        if analysis['has_absolutes'] and not analysis['has_qualifiers']:
            is_true = 0  # Absolute statements often have exceptions
        elif analysis['complexity_score'] == 'high' and analysis['has_numbers']:
            is_true = 0  # Complex numerical statements are risky
        else:
            is_true = 1  # Conservative default
        
        return is_true, 0

# Integration function
def predict_vram_optimized(statement: str) -> Tuple[int, int]:
    """
    VRAM-optimized prediction function for 8GB GPU
    """
    predictor = VRAMOptimizedPredictor()
    return predictor.predict_optimized(statement)
