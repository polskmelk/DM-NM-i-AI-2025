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
        topics_dir = "data/topics"
        logger.info("Loading medical reference documents...")
        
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
    
    def get_relevant_documents(self, statement: str, max_docs: int = 2) -> List[Dict]:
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
                
                # Weighted scoring - give higher weight to medical terms
                score = 0
                
                # High weight for exact topic name match
                topic_lower = topic.lower()
                for keyword in medical_keywords:
                    if keyword in topic_lower:
                        score += 10
                
                # Medium weight for keywords in content
                for keyword in medical_keywords:
                    score += content_lower.count(keyword) * 2
                
                # Bonus for medical abbreviations and specific terms
                medical_terms = ['diagnosis', 'treatment', 'syndrome', 'disease', 'condition', 
                               'symptoms', 'therapy', 'management', 'acute', 'chronic']
                for term in medical_terms:
                    if term in statement_lower and term in content_lower:
                        score += 3
                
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
    
    def extract_relevant_context(self, doc_content: str, max_chars: int = 800) -> str:
        """Extract relevant medical content from a document"""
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
                
            # Capture meaningful content lines
            if in_content and line and len(line) > 30:
                # Skip author names and affiliation lines
                if not (line.endswith('.') and len(line.split()) < 6):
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
            context = context[:max_chars] + "..."
        
        return context

# Global RAG instance
medical_rag = MedicalRAG()

def get_rag_context(statement: str) -> str:
    """Get relevant medical context for a statement"""
    try:
        relevant_docs = medical_rag.get_relevant_documents(statement, max_docs=2)
        
        if not relevant_docs:
            return ""
        
        context_parts = []
        for doc in relevant_docs:
            topic = doc['topic']
            context = medical_rag.extract_relevant_context(doc['content'], max_chars=500)
            if context:
                context_parts.append(f"**{topic}**:\n{context}")
        
        return "\n\n".join(context_parts)
    
    except Exception as e:
        logger.warning(f"RAG context retrieval failed: {e}")
        return ""
