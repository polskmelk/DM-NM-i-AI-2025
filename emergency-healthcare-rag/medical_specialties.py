"""
Enhanced topic mapping with medical specialty groupings for better classification
"""

# Medical specialty groupings to help with topic classification
MEDICAL_SPECIALTIES = {
    "Cardiovascular": [4, 7, 10, 11, 12, 15, 38, 39, 76, 80, 82],  # ACS, MI, Aortic, Arrhythmias, etc.
    "Respiratory": [8, 13, 14, 19, 45, 67, 74, 88],  # ARDS, Pneumonia, Asthma, etc.
    "Trauma": [0, 16, 26, 35, 36, 37, 39, 79],  # Abdominal trauma, Blunt trauma, Spinal, etc.
    "Gastrointestinal": [1, 2, 3, 6, 17, 28, 34, 56, 57, 67],  # Abdomen, Appendicitis, Cholecystitis, etc.
    "Neurological": [18, 40, 48, 75, 79],  # Brain death, Stroke, Meningitis, etc.
    "Renal": [5, 113],  # AKI, Urinalysis
    "Endocrine": [30, 101, 104, 113],  # DKA, Metabolic, etc.
    "Infectious": [48, 61],  # Meningitis, Pneumonia types
    "Toxicology": [53, 108],  # Poisoning, Drug screening
    "Diagnostic": [20, 27, 63, 83, 84, 85, 86, 96, 99, 105, 109],  # ECG, Imaging, Labs
    "Pediatric": [1, 21, 78],  # Pediatric conditions
    "Emergency_Procedures": [88, 91],  # Bronchoscopy, procedures
}

def get_specialty_for_topic(topic_id: int) -> str:
    """Get the medical specialty for a given topic ID"""
    for specialty, topics in MEDICAL_SPECIALTIES.items():
        if topic_id in topics:
            return specialty
    return "General"

def get_topic_hints_for_statement(statement: str) -> str:
    """Generate topic classification hints based on statement content"""
    statement_lower = statement.lower()
    hints = []
    
    # Cardiovascular keywords
    if any(word in statement_lower for word in [
        'cardiac', 'heart', 'coronary', 'artery', 'myocardial', 'infarction', 'ecg', 'ekg',
        'catheterization', 'angiography', 'blood pressure', 'hypertension', 'syncope',
        'arrhythmia', 'fibrillation', 'tachycardia', 'aortic', 'angina'
    ]):
        topics = MEDICAL_SPECIALTIES["Cardiovascular"]
        hints.append(f"Cardiovascular conditions: Consider topics {topics}")
    
    # Respiratory keywords
    if any(word in statement_lower for word in [
        'lung', 'respiratory', 'breathing', 'oxygen', 'pneumonia', 'ards', 'asthma',
        'bronchoscopy', 'pulmonary', 'embolism', 'hypoxia', 'ventilation'
    ]):
        topics = MEDICAL_SPECIALTIES["Respiratory"] 
        hints.append(f"Respiratory conditions: Consider topics {topics}")
    
    # Trauma keywords
    if any(word in statement_lower for word in [
        'trauma', 'injury', 'bleeding', 'hemorrhage', 'fracture', 'spinal', 'cervical',
        'blunt', 'penetrating', 'hemothorax', 'pneumothorax'
    ]):
        topics = MEDICAL_SPECIALTIES["Trauma"]
        hints.append(f"Trauma conditions: Consider topics {topics}")
    
    # GI keywords
    if any(word in statement_lower for word in [
        'abdomen', 'abdominal', 'gastric', 'peptic', 'liver', 'bowel', 'appendicitis',
        'cholecystitis', 'obstruction', 'ulcer', 'gi', 'gastrointestinal'
    ]):
        topics = MEDICAL_SPECIALTIES["Gastrointestinal"]
        hints.append(f"Gastrointestinal conditions: Consider topics {topics}")
    
    # Neurological keywords
    if any(word in statement_lower for word in [
        'brain', 'stroke', 'neurologic', 'meningitis', 'consciousness', 'coma',
        'traumatic brain', 'intracranial'
    ]):
        topics = MEDICAL_SPECIALTIES["Neurological"]
        hints.append(f"Neurological conditions: Consider topics {topics}")
    
    # Lab/Diagnostic keywords
    if any(word in statement_lower for word in [
        'laboratory', 'blood', 'urine', 'creatinine', 'troponin', 'bnp', 'abg',
        'arterial blood gas', 'hematocrit', 'coagulation', 'pt', 'ptt', 'inr'
    ]):
        topics = MEDICAL_SPECIALTIES["Diagnostic"]
        hints.append(f"Diagnostic/Laboratory: Consider topics {topics}")
    
    return "\n".join(hints) if hints else ""
