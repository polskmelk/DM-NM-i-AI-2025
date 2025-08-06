"""
Immediate Optimization Strategies for Medical Statement Classification
No additional dependencies required - works with existing system
"""

import json
import os
import re
import requests
import time
from typing import Tuple, Dict, List, Any
from loguru import logger
from rag import get_rag_context

class ImmediateOptimizer:
    """
    Optimization strategies that can be implemented immediately
    """
    
    def __init__(self):
        self.medical_keywords = self._load_medical_keywords()
        self.numerical_validators = self._setup_numerical_validators()
        
    def predict_optimized(self, statement: str) -> Tuple[int, int]:
        """
        Optimized prediction with enhanced prompting and validation
        """
        # 1. Enhanced RAG context
        rag_context = get_rag_context(statement)
        
        # 2. Statement analysis
        analysis = self._analyze_statement(statement)
        
        # 3. Enhanced prompt creation
        prompt = self._create_optimized_prompt(statement, rag_context, analysis)
        
        # 4. Multiple attempts with different temperatures
        predictions = []
        for temp in [0.1, 0.2, 0.3]:
            pred = self._call_model_with_temp(prompt, temp)
            if pred:
                predictions.append(pred)
        
        # 5. Consensus or fallback
        if predictions:
            return self._get_consensus_prediction(predictions)
        else:
            return self._fallback_prediction(statement)
    
    def _analyze_statement(self, statement: str) -> Dict[str, Any]:
        """
        Analyze statement for key characteristics
        """
        analysis = {
            'has_numbers': bool(re.search(r'\d+', statement)),
            'has_percentages': bool(re.search(r'\d+%', statement)),
            'has_absolutes': any(word in statement.lower() for word in ['always', 'never', 'all', 'none', 'every']),
            'has_qualifiers': any(word in statement.lower() for word in ['most', 'some', 'many', 'often', 'usually']),
            'length': len(statement.split()),
            'complexity': self._assess_complexity(statement),
            'medical_terms': self._count_medical_terms(statement),
            'numerical_data': self._extract_numerical_data(statement)
        }
        return analysis
    
    def _assess_complexity(self, statement: str) -> str:
        """Assess statement complexity"""
        word_count = len(statement.split())
        medical_term_count = self._count_medical_terms(statement)
        has_numbers = bool(re.search(r'\d+', statement))
        
        if word_count > 30 or medical_term_count > 5 or has_numbers:
            return "high"
        elif word_count > 15 or medical_term_count > 2:
            return "medium"
        else:
            return "low"
    
    def _count_medical_terms(self, statement: str) -> int:
        """Count medical terminology in statement"""
        medical_count = 0
        statement_lower = statement.lower()
        
        for term in self.medical_keywords:
            if term in statement_lower:
                medical_count += 1
        
        return medical_count
    
    def _extract_numerical_data(self, statement: str) -> Dict[str, List]:
        """Extract all numerical data from statement"""
        return {
            'numbers': re.findall(r'\d+\.?\d*', statement),
            'percentages': re.findall(r'\d+\.?\d*%', statement),
            'ranges': re.findall(r'\d+\.?\d*[-–]\d+\.?\d*', statement),
            'dosages': re.findall(r'\d+\.?\d*\s*(?:mg|g|ml|mcg|units?)\b', statement, re.IGNORECASE),
            'time_periods': re.findall(r'\d+\.?\d*\s*(?:hours?|days?|weeks?|months?)\b', statement, re.IGNORECASE)
        }
    
    def _create_optimized_prompt(self, statement: str, rag_context: str, analysis: Dict) -> str:
        """
        Create optimized prompt based on statement analysis
        """
        # Load topics
        script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        topics_file = os.path.join(script_dir, 'emergency-healthcare-rag', 'data', 'topics.json')
        with open(topics_file, 'r') as f:
            topics = json.load(f)
        topic_list = "\n".join([f"{tid}: {name}" for name, tid in topics.items()])
        
        # Customize prompt based on analysis
        if analysis['complexity'] == 'high':
            complexity_instruction = "This is a COMPLEX medical statement. Take extra time to analyze each component carefully."
        elif analysis['has_numbers']:
            complexity_instruction = "This statement contains NUMERICAL VALUES. Verify all numbers against medical standards."
        elif analysis['has_absolutes']:
            complexity_instruction = "This statement contains ABSOLUTE terms. Check if exceptions exist."
        else:
            complexity_instruction = "Analyze this statement systematically."
        
        # Create specific instructions based on content
        specific_instructions = []
        if analysis['has_percentages']:
            specific_instructions.append("✓ Verify statistical percentages against known medical data")
        if analysis['has_absolutes']:
            specific_instructions.append("✓ Check if absolute terms are medically justified")
        if analysis['numerical_data']['dosages']:
            specific_instructions.append("✓ Validate drug dosages against standard protocols")
        if analysis['numerical_data']['ranges']:
            specific_instructions.append("✓ Confirm normal ranges match established reference values")
        
        instructions = "\n".join(specific_instructions) if specific_instructions else "✓ Perform comprehensive medical evaluation"
        
        return f"""You are a board-certified emergency medicine physician with expertise in evidence-based medicine. You are evaluating medical statements with the rigor of a medical licensing examination.

{complexity_instruction}

STATEMENT: "{statement}"

MEDICAL REFERENCE CONTEXT:
{rag_context if rag_context else "Use your comprehensive medical training"}

STATEMENT ANALYSIS:
- Complexity: {analysis['complexity']}
- Contains numbers: {analysis['has_numbers']}
- Medical terminology density: {analysis['medical_terms']} terms
- Has absolute language: {analysis['has_absolutes']}

SPECIFIC EVALUATION TASKS:
{instructions}

SYSTEMATIC EVALUATION PROTOCOL:

1. FACTUAL VERIFICATION:
   - Cross-reference all numerical values with standard medical references
   - Verify drug names, dosages, and administration routes
   - Check anatomical and physiological accuracy

2. CLINICAL CORRELATION:
   - Assess logical relationships between causes and effects
   - Evaluate treatment appropriateness for conditions
   - Consider contraindications and special populations

3. EVIDENCE ASSESSMENT:
   - Compare against current medical guidelines and literature
   - Identify outdated or superseded practices
   - Consider strength of supporting evidence

4. SCOPE EVALUATION:
   - Identify overgeneralizations or inappropriate absolute statements
   - Consider exceptions and special circumstances
   - Assess population specificity

CRITICAL THINKING EXAMPLES:

Example 1 - FALSE Statement:
"Normal blood pressure is defined as less than 100/60 mmHg"
Analysis: Values are too low - normal BP is <120/80 mmHg
Error Type: Numerical inaccuracy

Example 2 - TRUE Statement:
"Epinephrine is the first-line treatment for anaphylaxis"
Analysis: Correct per current guidelines
Evidence: Strong consensus in emergency medicine

Example 3 - FALSE Statement:
"All patients with chest pain require immediate cardiac catheterization"
Analysis: "All" is overgeneralization - many chest pain causes don't require cath
Error Type: Absolute language without proper qualification

TOPICS AVAILABLE:
{topic_list}

FINAL ASSESSMENT:
Based on your systematic evaluation, determine:
1. Is the statement medically accurate? (TRUE/FALSE)
2. What is the most relevant medical topic?

Remember: Both true and false statements appear equally in this dataset. Base your decision solely on medical accuracy, not conservatism.

Respond in this exact JSON format:
{{"statement_is_true": X, "statement_topic": Y}}

Where X is 1 for TRUE or 0 for FALSE, and Y is the topic ID (0-114).

Response:"""
    
    def _call_model_with_temp(self, prompt: str, temperature: float) -> Tuple[int, int]:
        """
        Call model with specific temperature
        """
        try:
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": "llama3.2:3b",
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": temperature,
                        "top_p": 0.9,
                        "num_predict": 100,
                        "repeat_penalty": 1.0,
                    }
                },
                timeout=35
            )
            
            if response.status_code == 200:
                result = response.json()
                response_text = result.get("response", "")
                return self._parse_json_response(response_text)
                
        except Exception as e:
            logger.warning(f"Model call failed with temp {temperature}: {e}")
        
        return None
    
    def _parse_json_response(self, response_text: str) -> Tuple[int, int]:
        """
        Parse JSON response from model
        """
        try:
            # Find JSON in response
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
        
        return None
    
    def _get_consensus_prediction(self, predictions: List[Tuple[int, int]]) -> Tuple[int, int]:
        """
        Get consensus from multiple predictions
        """
        if not predictions:
            return 1, 0
        
        # Majority vote for statement_is_true
        true_votes = sum(1 for pred in predictions if pred[0] == 1)
        is_true = 1 if true_votes > len(predictions) / 2 else 0
        
        # Most common topic
        topics = [pred[1] for pred in predictions]
        topic = max(set(topics), key=topics.count)
        
        return is_true, topic
    
    def _fallback_prediction(self, statement: str) -> Tuple[int, int]:
        """
        Fallback prediction using keyword analysis
        """
        analysis = self._analyze_statement(statement)
        
        # Simple heuristics for fallback
        if analysis['has_absolutes'] and not analysis['has_qualifiers']:
            # Statements with absolutes but no qualifiers are often false
            is_true = 0
        elif analysis['has_numbers'] and analysis['complexity'] == 'high':
            # Complex numerical statements need careful verification
            is_true = 0
        else:
            # Default to true for simpler statements
            is_true = 1
        
        # Simple topic matching
        topic = self._match_topic_keywords(statement)
        
        return is_true, topic
    
    def _match_topic_keywords(self, statement: str) -> int:
        """
        Match topic based on keywords
        """
        script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        topics_file = os.path.join(script_dir, 'emergency-healthcare-rag', 'data', 'topics.json')
        with open(topics_file, 'r') as f:
            topics = json.load(f)
        
        statement_lower = statement.lower()
        best_topic = 0
        max_matches = 0
        
        for topic_name, topic_id in topics.items():
            keywords = topic_name.lower().replace('_', ' ').replace('(', '').replace(')', '').split()
            matches = sum(1 for keyword in keywords if keyword in statement_lower)
            
            if matches > max_matches:
                max_matches = matches
                best_topic = topic_id
        
        return best_topic
    
    def _load_medical_keywords(self) -> List[str]:
        """
        Load common medical keywords
        """
        return [
            'acute', 'chronic', 'syndrome', 'disease', 'disorder', 'condition',
            'treatment', 'therapy', 'medication', 'drug', 'antibiotic', 'antiviral',
            'diagnosis', 'diagnostic', 'patient', 'clinical', 'medical', 'hospital',
            'emergency', 'urgent', 'critical', 'severe', 'mild', 'moderate',
            'blood', 'pressure', 'heart', 'cardiac', 'cardiovascular', 'pulmonary',
            'respiratory', 'kidney', 'renal', 'liver', 'hepatic', 'brain', 'neurological',
            'infection', 'infectious', 'inflammatory', 'surgery', 'surgical', 'procedure',
            'intervention', 'complication', 'symptom', 'sign', 'manifestation'
        ]
    
    def _setup_numerical_validators(self) -> Dict:
        """
        Setup numerical validation ranges
        """
        return {
            'normal_ranges': {
                'heart_rate': (60, 100),
                'systolic_bp': (90, 120),
                'diastolic_bp': (60, 80),
                'body_temp_f': (97, 99.5),
                'glucose': (70, 100),
                'creatinine': (0.6, 1.2)
            }
        }

# Main optimization function
def predict_with_optimization(statement: str) -> Tuple[int, int]:
    """
    Main function to use optimized prediction
    """
    optimizer = ImmediateOptimizer()
    return optimizer.predict_optimized(statement)
