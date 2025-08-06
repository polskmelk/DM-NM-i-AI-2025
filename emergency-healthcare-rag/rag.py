"""
Simple RAG (Retrieval-Augmented Generation) implementation for medical documents
"""
import os
import json
from typing import List, Tuple, Dict
import requests
from loguru import logger

class MedicalRAG:
    def __init__(self):
        self.documents = {}
        self.load_medical_documents()
    
    def load_medical_documents(self):
        """Load all medical reference documents"""
        # Get the directory where this script is located
        script_dir = os.path.dirname(os.path.abspath(__file__))
        topics_dir = os.path.join(script_dir, "data", "topics")
        logger.info("Loading medical reference documents...")
        
        if not os.path.exists(topics_dir):
            logger.warning(f"Topics directory not found: {topics_dir}")
            return
        
        for topic_folder in os.listdir(topics_dir):
            topic_path = os.path.join(topics_dir, topic_folder)
            if os.path.isdir(topic_path):
                self.documents[topic_folder] = []
                
                for file_name in os.listdir(topic_path):
                    if file_name.endswith('.md'):
                        file_path = os.path.join(topic_path, file_name)
                        try:
                            with open(file_path, 'r', encoding='utf-8') as f:
                                content = f.read()
                                self.documents[topic_folder].append({
                                    'filename': file_name,
                                    'content': content
                                })
                        except Exception as e:
                            logger.warning(f"Failed to load {file_path}: {e}")
        
        logger.info(f"Loaded documents for {len(self.documents)} medical topics")
    
    def get_topic_specific_terms(self, topic: str) -> list:
        """Get topic-specific medical terms for better matching"""
        topic_lower = topic.lower()
        
        # Cardiovascular terms
        if any(term in topic_lower for term in ['coronary', 'cardiac', 'heart', 'aortic', 'arrhythmia']):
            return ['coronary', 'cardiac', 'myocardial', 'heart', 'artery', 'ecg', 'ekg', 'catheterization']
        
        # Respiratory terms
        if any(term in topic_lower for term in ['respiratory', 'lung', 'pneumonia', 'asthma', 'ards']):
            return ['respiratory', 'lung', 'breathing', 'oxygen', 'ventilation', 'pulmonary']
        
        # Trauma terms
        if any(term in topic_lower for term in ['trauma', 'injury', 'bleeding', 'fracture']):
            return ['trauma', 'injury', 'bleeding', 'hemorrhage', 'fracture', 'hemothorax']
        
        # GI terms
        if any(term in topic_lower for term in ['abdomen', 'gastric', 'liver', 'bowel']):
            return ['abdomen', 'gastric', 'liver', 'bowel', 'gastrointestinal', 'gi']
        
        # Default medical terms
        return ['medical', 'clinical', 'patient', 'treatment']
    
    def get_relevant_documents(self, statement: str, max_docs: int = 3) -> list:
        """
        Improved keyword-based document retrieval focusing on medical terms
        """
        statement_lower = statement.lower()
        scored_docs = []
        
        # Extract potential medical terms (longer words and specific medical patterns)
        medical_keywords = []
        words = statement_lower.split()
        for word in words:
            # Include medical terms, anatomical terms, conditions
            if (len(word) > 4 and 
                not word in ['with', 'have', 'this', 'that', 'should', 'would', 'could']):
                medical_keywords.append(word)
        
        for topic, docs in self.documents.items():
            for doc in docs:
                content_lower = doc['content'].lower()
                
                # Enhanced weighted scoring with topic-specific intelligence
                score = 0
                
                # Extract numerical values from statement for comparison
                import re
                statement_numbers = re.findall(r'\d+(?:\.\d+)?', statement_lower)
                content_numbers = re.findall(r'\d+(?:\.\d+)?', content_lower)
                
                # Very high weight for exact topic name match
                topic_lower = topic.lower()
                for keyword in medical_keywords:
                    if keyword in topic_lower:
                        score += 20  # Increased weight for topic match
                
                # High weight for topic-specific medical terms
                topic_specific_terms = self.get_topic_specific_terms(topic)
                for term in topic_specific_terms:
                    if term.lower() in statement_lower:
                        score += 12  # High weight for topic-specific terms
                
                # Medium weight for keywords in content
                for keyword in medical_keywords:
                    keyword_count = content_lower.count(keyword)
                    if keyword_count > 0:
                        score += keyword_count * 3
                
                # Bonus for numerical value overlap (important for medical accuracy)
                for num in statement_numbers:
                    if num in content_numbers:
                        score += 10  # Increased weight for numerical matches
                
                # Enhanced medical terminology scoring
                medical_terms = ['diagnosis', 'treatment', 'syndrome', 'disease', 'condition', 
                               'symptoms', 'therapy', 'management', 'acute', 'chronic',
                               'criteria', 'protocol', 'guidelines', 'incidence', 'prevalence',
                               'mortality', 'morbidity', 'risk factors', 'complications']
                for term in medical_terms:
                    if term in statement_lower and term in content_lower:
                        score += 4
                
                # Boost score for specific medical procedures/tests mentioned
                procedures = ['catheterization', 'angiography', 'echocardiogram', 'ct scan',
                            'mri', 'ultrasound', 'biopsy', 'surgery', 'intervention']
                for proc in procedures:
                    if proc in statement_lower and proc in content_lower:
                        score += 6
                
                if score > 0:
                    scored_docs.append({
                        'topic': topic,
                        'filename': doc['filename'],
                        'content': doc['content'],
                        'score': score
                    })
        
        # Sort by relevance score and return top documents
        scored_docs.sort(key=lambda x: x['score'], reverse=True)
        return scored_docs[:max_docs]
    
    def extract_relevant_context(self, doc_content: str, max_chars: int = 1000) -> str:
        """Extract relevant medical content from a document with enhanced medical focus"""
        lines = doc_content.split('\n')
        content_lines = []
        in_content = False
        
        for line in lines:
            line = line.strip()
            
            # Skip metadata headers
            if line.startswith('---') or line.startswith('source:') or line.startswith('scraped_date:'):
                continue
                
            # Skip author info sections
            if 'Author Information' in line or 'Affiliations' in line:
                continue
                
            # Start capturing after main title or introduction
            if line.startswith('# ') or 'Introduction' in line or 'Definition' in line:
                in_content = True
                continue
                
            # Prioritize medical content lines
            if in_content and line and len(line) > 30:
                # Skip author names and affiliation lines
                if not (line.endswith('.') and len(line.split()) < 6):
                    # Boost priority for lines with medical terminology
                    is_medical = any(term in line.lower() for term in [
                        'treatment', 'diagnosis', 'symptoms', 'criteria', 'therapy',
                        'management', 'clinical', 'patient', 'condition', 'disease',
                        'syndrome', 'acute', 'chronic', 'risk', 'mortality', 'morbidity',
                        'incidence', 'prevalence', 'guidelines', 'protocol', 'recommended'
                    ])
                    
                    # Prioritize numerical data and specific criteria
                    has_numbers = any(char.isdigit() for char in line)
                    has_percentages = '%' in line
                    has_ranges = any(term in line for term in ['-', 'to', 'between', 'range'])
                    
                    # Add medical content first, then general content
                    if is_medical or has_numbers or has_percentages or has_ranges:
                        content_lines.insert(0, line)  # High priority content at start
                    else:
                        content_lines.append(line)
                    
                # Stop after getting enough content
                if len('\n'.join(content_lines)) > max_chars:
                    break
        
        # If no structured content found, try to get any meaningful paragraphs
        if not content_lines:
            for line in lines:
                line = line.strip()
                if len(line) > 50 and not line.startswith('#') and not line.startswith('---'):
                    if 'university' not in line.lower() and 'author' not in line.lower():
                        content_lines.append(line)
                        if len('\n'.join(content_lines)) > max_chars:
                            break
        
        context = '\n'.join(content_lines)
        if len(context) > max_chars:
            # Try to cut at sentence boundaries
            sentences = context.split('. ')
            truncated = ""
            for sentence in sentences:
                if len(truncated + sentence) < max_chars:
                    truncated += sentence + ". "
                else:
                    break
            context = truncated.strip()
        
        return context

# Global RAG instance
medical_rag = MedicalRAG()

def get_rag_context(statement: str) -> str:
    """Get relevant medical context for a statement with enhanced accuracy focus"""
    try:
        relevant_docs = medical_rag.get_relevant_documents(statement, max_docs=3)
        
        if not relevant_docs:
            return ""
        
        context_parts = []
        statement_lower = statement.lower()
        
        # Extract key numbers and terms from statement for verification
        import re
        statement_numbers = re.findall(r'\d+(?:\.\d+)?(?:%|mg|ml|mmHg|cases|years?|minutes?|hours?)?', statement)
        
        for doc in relevant_docs:
            topic = doc['topic']
            content = doc['content']
            
            # Enhanced context extraction focusing on verification
            context = medical_rag.extract_relevant_context(content, max_chars=600)
            
            # Look for sentences that contain numbers or contradictory information
            sentences = re.split(r'[.!?]+', context)
            verification_sentences = []
            
            for sentence in sentences:
                sentence = sentence.strip()
                if len(sentence) < 20:
                    continue
                    
                sentence_lower = sentence.lower()
                
                # Prioritize sentences with numerical data
                has_numbers = any(num.replace('%', '').replace('mg', '') in sentence for num in statement_numbers)
                
                # Look for guideline/criteria statements
                has_criteria = any(word in sentence_lower for word in 
                                 ['criteria', 'should be', 'recommended', 'standard', 'guideline'])
                
                # Look for contradictory language
                has_contradiction = any(word in sentence_lower for word in 
                                      ['however', 'but', 'not', 'avoid', 'contraindicated'])
                
                if has_numbers or has_criteria or has_contradiction:
                    verification_sentences.append(sentence)
            
            # Use verification sentences if found, otherwise use general context
            if verification_sentences:
                enhanced_context = ". ".join(verification_sentences[:3])
                context_parts.append(f"**{topic}**:\n{enhanced_context}")
            elif context:
                context_parts.append(f"**{topic}**:\n{context}")
        
        return "\n\n".join(context_parts)
    
    except Exception as e:
        logger.warning(f"RAG context retrieval failed: {e}")
        return ""
