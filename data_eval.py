import json
from nltk.translate.bleu_score import sentence_bleu
from rouge_score import rouge_scorer
from sklearn.metrics import f1_score
from llm_rag import car_rag_pipeline  # Import the chatbot logic from llm_rag.py

# Load the JSON file containing car chunks
with open('cartrade_cars_chunked.json', 'r') as file:
    data = json.load(file)

car_chunks = [chunk for chunk in data if chunk.get('metadata')]  # Extract valid car chunks

# Generate questions and answers for each chunk
def generate_questions(chunk):
    car_name = chunk['metadata'].get('car_name', 'Unknown Car')
    price = chunk['metadata'].get('price', 'Unknown Price')
    fuel_type = chunk['metadata'].get('fuel_type', 'Unknown Fuel Type')
    
    # Generate two questions based on attributes
    questions = [
        f"What is the price of {car_name}?",
        f"What is the fuel type of {car_name}?"
    ]
    answers = [
        price,
        fuel_type
    ]
    return questions, answers

# Evaluate metrics (BLEU, ROUGE, F1)
def evaluate_metrics(ground_truth, generated):
    # BLEU Score
    bleu_score = sentence_bleu([ground_truth.split()], generated.split())
    
    # ROUGE Score
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
    rouge_scores = scorer.score(ground_truth, generated)
    
    # F1 Score (token-based)
    ground_truth_tokens = ground_truth.split()
    generated_tokens = generated.split()
    
    common_tokens = set(ground_truth_tokens) & set(generated_tokens)
    precision = len(common_tokens) / len(generated_tokens) if generated_tokens else 0
    recall = len(common_tokens) / len(ground_truth_tokens) if ground_truth_tokens else 0
    
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return bleu_score, rouge_scores['rouge1'].fmeasure, f1

# Process all chunks and evaluate chatbot responses
results = []
chunk_counter = 0

for i, chunk in enumerate(car_chunks):
    questions, answers = generate_questions(chunk)
    
    for question, ground_truth in zip(questions, answers):
        # Get response from chatbot logic imported from llm_rag.py
        chatbot_response_text = car_rag_pipeline(question)
        
        # Evaluate metrics
        bleu, rouge, f1 = evaluate_metrics(ground_truth, chatbot_response_text)
        
        results.append({
            "question": question,
            "ground_truth": ground_truth,
            "chatbot_response": chatbot_response_text,
            "bleu_score": bleu,
            "rouge_score": rouge,
            "f1_score": f1
        })
    
    chunk_counter += 1
    
    # Save results to JSON file after every 10 chunks
    if chunk_counter % 10 == 0 or i == len(car_chunks) - 1:  # Save after every 10 chunks or at the end
        with open('evaluation_results.json', 'w') as file:
            json.dump(results, file, indent=4)
        print(f"Saved progress after processing {chunk_counter} chunks.")

print("Evaluation completed! Results saved to evaluation_results.json")
