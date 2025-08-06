"""
Topic classification enhancement strategies
"""

def get_topic_hints(statement: str) -> str:
    """
    Provide topic classification hints based on statement content
    """
    statement_lower = statement.lower()
    hints = []
    
    # Cardiovascular hints
    if any(word in statement_lower for word in ['heart', 'cardiac', 'coronary', 'artery', 'blood pressure', 'ecg', 'catheterization']):
        hints.append("Consider cardiovascular topics (14-25, 38-39, 76)")
    
    # Respiratory hints  
    if any(word in statement_lower for word in ['lung', 'respiratory', 'breathing', 'oxygen', 'pneumonia', 'ards']):
        hints.append("Consider respiratory topics (8, 16-17, 67)")
    
    # Trauma hints
    if any(word in statement_lower for word in ['trauma', 'injury', 'bleeding', 'hemorrhage', 'fracture']):
        hints.append("Consider trauma topics (35-39)")
    
    # Pediatric hints
    if any(word in statement_lower for word in ['neonatal', 'pediatric', 'child', 'infant']):
        hints.append("Consider pediatric topics (78-79)")
    
    # Gastrointestinal hints
    if any(word in statement_lower for word in ['abdomen', 'gastric', 'peptic', 'liver', 'bowel']):
        hints.append("Consider GI topics (50, 56-57)")
    
    return "\n".join(hints) if hints else ""
