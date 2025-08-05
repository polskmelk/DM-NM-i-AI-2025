#!/usr/bin/env python3
"""
Debug RAG retrieval to see what context is being provided
"""
from rag import get_rag_context
import json

# Test statements from our test set
test_statements = [
    "Cancer patients with pulmonary embolism have the highest VTE recurrence risk with pancreatic cancer, hematological malignancies, lung cancer, gastric cancer, and brain cancer carrying the greatest thrombotic risk, necessitating extended anticoagulation with LMWH or direct oral anticoagulants preferred over vitamin K antagonists.",
    "Right-sided heart catheterization diagnostic criteria for pulmonary hypertension at high altitude requires a mean pulmonary artery pressure greater than 25 mmHg or systolic PAP greater than 40 mmHg.",
    "Neonatal testicular torsion typically occurs as extravaginal torsion because the tunica vaginalis has not adhered to the gubernaculum, allowing both the tunica vaginalis and spermatic cord to twist together."
]

# Load topic mapping to see what topic 114 is
with open('data/topics.json', 'r') as f:
    topics = json.load(f)

# Find topic 114
topic_114 = None
for topic_name, topic_id in topics.items():
    if topic_id == 114:
        topic_114 = topic_name
        break

print(f"🔍 Topic 114 is: {topic_114}")
print("=" * 80)

for i, statement in enumerate(test_statements, 1):
    print(f"\n📝 Test Statement {i}:")
    print(f"Statement: {statement[:100]}...")
    
    print(f"\n🔍 RAG Context Retrieved:")
    context = get_rag_context(statement)
    if context:
        print(context[:300] + "..." if len(context) > 300 else context)
    else:
        print("❌ No context retrieved!")
    print("-" * 50)
