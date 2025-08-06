"""
Advanced RAG Enhancement for Medical Statement Classification
"""

import os
import json
from typing import List, Dict, Tuple
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from loguru import logger
import re

class AdvancedMedicalRAG:
    """
    Enhanced RAG system with semantic search, numerical awareness, and multi-level retrieval
    """
    
    def __init__(self):
        self.model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        self.medical_documents = {}
        self.document_embeddings = None
        self.faiss_index = None
        self.numerical_patterns = {}
        self.load_enhanced_documents()
        
    def load_enhanced_documents(self):
        """Load and process medical documents with enhanced indexing"""
        script_dir = os.path.dirname(os.path.abspath(__file__))
        topics_dir = os.path.join(script_dir, 'data', 'topics')
        
        documents = []
        doc_metadata = []
        
        if os.path.exists(topics_dir):
            for topic_folder in os.listdir(topics_dir):
                topic_path = os.path.join(topics_dir, topic_folder)
                if os.path.isdir(topic_path):
                    # Process all text files in topic folder
                    for filename in os.listdir(topic_path):
                        if filename.endswith('.txt'):
                            file_path = os.path.join(topic_path, filename)
                            try:
                                with open(file_path, 'r', encoding='utf-8') as f:
                                    content = f.read()
                                    
                                # Split into chunks for better retrieval
                                chunks = self._split_into_semantic_chunks(content)
                                
                                for i, chunk in enumerate(chunks):
                                    documents.append(chunk)
                                    doc_metadata.append({
                                        'topic': topic_folder,
                                        'filename': filename,
                                        'chunk_id': i,
                                        'numerical_data': self._extract_numerical_patterns(chunk)
                                    })
                                    
                            except Exception as e:
                                logger.warning(f"Could not read {file_path}: {e}")
        
        # Create embeddings and FAISS index
        if documents:
            logger.info(f"Creating embeddings for {len(documents)} document chunks")
            embeddings = self.model.encode(documents)
            
            # Create FAISS index for fast similarity search
            dimension = embeddings.shape[1]
            self.faiss_index = faiss.IndexFlatIP(dimension)  # Inner product for similarity
            
            # Normalize embeddings for cosine similarity
            faiss.normalize_L2(embeddings)
            self.faiss_index.add(embeddings.astype('float32'))
            
            self.medical_documents = {
                'documents': documents,
                'metadata': doc_metadata,
                'embeddings': embeddings
            }
            
            logger.info(f"Enhanced RAG system loaded with {len(documents)} chunks")
    
    def _split_into_semantic_chunks(self, text: str, max_chunk_size: int = 500) -> List[str]:
        """Split text into semantically meaningful chunks"""
        # Split by sentences first
        sentences = re.split(r'[.!?]+', text)
        
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
                
            # Add sentence if it fits in current chunk
            if len(current_chunk) + len(sentence) < max_chunk_size:
                current_chunk += sentence + ". "
            else:
                # Start new chunk
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence + ". "
        
        # Add final chunk
        if current_chunk:
            chunks.append(current_chunk.strip())
            
        return chunks
    
    def _extract_numerical_patterns(self, text: str) -> Dict:
        """Extract numerical patterns and medical values from text"""
        patterns = {
            'percentages': re.findall(r'\d+\.?\d*%', text),
            'ranges': re.findall(r'\d+\.?\d*[-–]\d+\.?\d*', text),
            'dosages': re.findall(r'\d+\.?\d*\s*(?:mg|g|ml|l|units?|iu)\b', text, re.IGNORECASE),
            'time_periods': re.findall(r'\d+\.?\d*\s*(?:hours?|days?|weeks?|months?|years?)\b', text, re.IGNORECASE),
            'measurements': re.findall(r'\d+\.?\d*\s*(?:cm|mm|kg|lb|bpm|mmhg)\b', text, re.IGNORECASE)
        }
        return patterns
    
    def get_enhanced_context(self, statement: str, top_k: int = 5) -> str:
        """
        Get enhanced context using multiple retrieval strategies
        """
        if not self.faiss_index:
            return ""
        
        contexts = []
        
        # 1. Semantic similarity search
        semantic_context = self._semantic_search(statement, top_k)
        if semantic_context:
            contexts.append(f"SEMANTIC CONTEXT:\n{semantic_context}")
        
        # 2. Numerical pattern matching
        numerical_context = self._numerical_pattern_search(statement)
        if numerical_context:
            contexts.append(f"NUMERICAL CONTEXT:\n{numerical_context}")
        
        # 3. Keyword-based search
        keyword_context = self._keyword_search(statement)
        if keyword_context:
            contexts.append(f"KEYWORD CONTEXT:\n{keyword_context}")
        
        return "\n\n".join(contexts) if contexts else ""
    
    def _semantic_search(self, query: str, top_k: int = 5) -> str:
        """Semantic similarity search using embeddings"""
        try:
            # Encode query
            query_embedding = self.model.encode([query])
            faiss.normalize_L2(query_embedding)
            
            # Search in FAISS index
            scores, indices = self.faiss_index.search(query_embedding.astype('float32'), top_k)
            
            relevant_docs = []
            for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
                if score > 0.3:  # Similarity threshold
                    doc = self.medical_documents['documents'][idx]
                    metadata = self.medical_documents['metadata'][idx]
                    relevant_docs.append(f"[{metadata['topic']}] {doc}")
            
            return "\n".join(relevant_docs[:3])  # Top 3 most relevant
            
        except Exception as e:
            logger.error(f"Semantic search failed: {e}")
            return ""
    
    def _numerical_pattern_search(self, statement: str) -> str:
        """Search for documents with similar numerical patterns"""
        statement_numbers = self._extract_numerical_patterns(statement)
        
        relevant_docs = []
        documents = self.medical_documents.get('documents', [])
        metadata = self.medical_documents.get('metadata', [])
        
        for i, doc_meta in enumerate(metadata):
            doc_numbers = doc_meta.get('numerical_data', {})
            
            # Check for numerical overlaps
            overlap_score = 0
            for pattern_type in statement_numbers:
                if pattern_type in doc_numbers:
                    stmt_values = set(statement_numbers[pattern_type])
                    doc_values = set(doc_numbers[pattern_type])
                    if stmt_values.intersection(doc_values):
                        overlap_score += 1
            
            if overlap_score > 0:
                relevant_docs.append((overlap_score, documents[i], doc_meta['topic']))
        
        # Sort by overlap score and return top matches
        relevant_docs.sort(key=lambda x: x[0], reverse=True)
        
        result = []
        for score, doc, topic in relevant_docs[:2]:
            result.append(f"[{topic}] {doc}")
        
        return "\n".join(result)
    
    def _keyword_search(self, statement: str) -> str:
        """Enhanced keyword search with medical terminology focus"""
        medical_keywords = self._extract_medical_keywords(statement)
        
        if not medical_keywords:
            return ""
        
        relevant_docs = []
        documents = self.medical_documents.get('documents', [])
        metadata = self.medical_documents.get('metadata', [])
        
        for i, doc in enumerate(documents):
            doc_lower = doc.lower()
            keyword_matches = sum(1 for kw in medical_keywords if kw in doc_lower)
            
            if keyword_matches >= 2:  # At least 2 keyword matches
                topic = metadata[i]['topic']
                relevant_docs.append((keyword_matches, doc, topic))
        
        # Sort by keyword matches
        relevant_docs.sort(key=lambda x: x[0], reverse=True)
        
        result = []
        for matches, doc, topic in relevant_docs[:2]:
            result.append(f"[{topic}] {doc}")
        
        return "\n".join(result)
    
    def _extract_medical_keywords(self, statement: str) -> List[str]:
        """Extract medical keywords and terminology"""
        statement_lower = statement.lower()
        
        # Common medical terms and their variations
        medical_terms = [
            'acute', 'chronic', 'syndrome', 'disease', 'disorder', 'treatment', 'therapy',
            'diagnosis', 'patient', 'clinical', 'medical', 'hospital', 'emergency',
            'blood', 'pressure', 'heart', 'cardiac', 'pulmonary', 'respiratory',
            'kidney', 'liver', 'brain', 'neurological', 'infection', 'antibiotic',
            'surgery', 'surgical', 'procedure', 'intervention', 'medication', 'drug'
        ]
        
        # Extract words from statement
        words = re.findall(r'\b\w+\b', statement_lower)
        
        # Find medical keywords
        keywords = []
        for word in words:
            if len(word) > 3 and (word in medical_terms or word.endswith(('itis', 'osis', 'emia', 'uria'))):
                keywords.append(word)
        
        return keywords

# Integration function for existing RAG system
def get_enhanced_rag_context(statement: str) -> str:
    """
    Enhanced RAG context retrieval function
    """
    try:
        rag_system = AdvancedMedicalRAG()
        return rag_system.get_enhanced_context(statement)
    except Exception as e:
        logger.error(f"Enhanced RAG failed: {e}")
        # Fallback to basic RAG
        from rag import get_rag_context
        return get_rag_context(statement)
