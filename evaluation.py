import json
import random
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics import precision_recall_fscore_support
from rouge import Rouge
from nltk.translate.bleu_score import sentence_bleu
import nltk
from llm_rag import car_rag_pipeline
import re
import time

# Download necessary NLTK data
nltk.download('punkt')

def load_car_data(json_path):
    """Load and parse the car data JSON file"""
    with open(json_path, 'r', encoding='utf-8') as f:
        car_data = json.load(f)
    return car_data

def generate_question_templates():
    """Generate diverse question templates for car listings"""
    return [
        "Tell me about {car_name} in {city}",
        "What's the price of {car_name}?",
        "Are there any {fuel_type} {car_name} available?",
        "Show me {car_name} cars from {year}",
        "Compare {car_name} with other cars in the same price range",
        "What are the features of {car_name}?",
        "Is {car_name} a good buy at {price}?",
        "Tell me about {fuel_type} cars in {city}",
        "What {car_name} models are available under {price_threshold}?",
        "Show me {car_name} with low mileage",
        "What's the condition of {car_name} in {city}?",
        "Are there any {car_name} with automatic transmission?",
        "Tell me about {year} model {car_name}",
        "What's the best {car_name} available in {city}?",
        "Show me {car_name} with good fuel efficiency"
    ]

def generate_ground_truth_answers(car_data, question):
    """Generate ground truth answers based on the car data and question"""
    # Extract key entities from the question
    car_name_match = re.search(r'(?:about|of|any|me|the)\s+([A-Za-z\s]+)(?:\s+in|\s+from|\s+with|\s+cars|\?|$)', question)
    car_name = car_name_match.group(1).strip() if car_name_match else ""
    
    city_match = re.search(r'in\s+([A-Za-z]+)(?:\s+with|\?|$)', question)
    city = city_match.group(1) if city_match else ""
    
    fuel_match = re.search(r'(Petrol|Diesel|CNG|Electric|Hybrid)', question, re.IGNORECASE)
    fuel_type = fuel_match.group(1) if fuel_match else ""
    
    year_match = re.search(r'(20\d{2})', question)
    year = year_match.group(1) if year_match else ""
    
    # Filter relevant car data
    relevant_cars = []
    for car in car_data:
        metadata = car.get("metadata", {})
        # Check if metadata is None and provide an empty dict as default
        if metadata is None:
            metadata = {}
            
        car_name_in_data = metadata.get("car_name", "").lower() if metadata.get("car_name") else ""
        city_in_data = metadata.get("city", "").lower() if metadata.get("city") else ""
        fuel_type_in_data = metadata.get("fuel_type", "").lower() if metadata.get("fuel_type") else ""
        year_in_data = metadata.get("manufacturing_year", "") if metadata.get("manufacturing_year") else ""
        
        if (not car_name or car_name.lower() in car_name_in_data) and \
           (not city or city.lower() in city_in_data) and \
           (not fuel_type or fuel_type.lower() in fuel_type_in_data) and \
           (not year or year in year_in_data):
            relevant_cars.append({
                "car_name": metadata.get("car_name", ""),
                "price": metadata.get("price", ""),
                "city": metadata.get("city", ""),
                "fuel_type": metadata.get("fuel_type", ""),
                "manufacturing_year": metadata.get("manufacturing_year", ""),
                "url": metadata.get("url", ""),
                "content": car.get("text", "")
            })

    
    # Generate answer based on available data
    if not relevant_cars:
        return "I couldn't find relevant information about this in my car database. Try a different query or check back later as our database is regularly updated."
    
    # Create a structured answer similar to llm_rag.py output format
    answer = f"Based on your query about {car_name if car_name else 'cars'}"
    if city:
        answer += f" in {city}"
    if fuel_type:
        answer += f" with {fuel_type} fuel type"
    if year:
        answer += f" from {year}"
    
    answer += f", I found {len(relevant_cars)} matching cars.\n\n"
    
    # Add details for up to 3 cars
    for i, car in enumerate(relevant_cars[:3]):
        answer += f"[CAR {i+1}] {car.get('car_name', 'Name not available')}\n"
        answer += f"Price: {car.get('price', 'Price not available')}\n"
        answer += f"Location: {car.get('city', 'Location not available')}\n"
        answer += f"Fuel Type: {car.get('fuel_type', 'Fuel type not available')}\n"
        answer += f"Year: {car.get('manufacturing_year', 'Year not available')}\n"
        answer += f"Listing URL: {car.get('url', 'Not available')}\n"
        
        # Extract key details from content
        content = car.get('content', '')
        details = re.sub(r'CAR:.*\nPRICE:.*\nDETAILS:', 'Details:', content)
        details = details.split('URL:')[0] if 'URL:' in details else details
        answer += f"Details: {details.strip()[:150]}...\n\n"
    
    return answer

def generate_evaluation_dataset(car_data, num_questions=1000):
    """Generate a dataset of questions and ground truth answers"""
    templates = generate_question_templates()
    evaluation_data = []
    
    # Extract unique values for substitution from metadata
    car_names = []
    cities = []
    fuel_types = []
    years = []
    
    for car in car_data:
        metadata = car.get("metadata", {})
        if metadata.get("car_name"):
            # Extract base car model name (e.g., "Kia Seltos" from "2020 Kia Seltos HTX 1.5 Diesel")
            car_model = re.sub(r'^\d{4}\s+', '', metadata.get("car_name", ""))
            car_model = re.sub(r'\s+[A-Z0-9.]+\s+\d+\.\d+.*$', '', car_model)
            car_names.append(car_model)
        if metadata.get("city"):
            cities.append(metadata.get("city"))
        if metadata.get("fuel_type"):
            fuel_types.append(metadata.get("fuel_type"))
        if metadata.get("manufacturing_year"):
            years.append(metadata.get("manufacturing_year"))
    
    # Get unique values
    car_names = list(set(car_names))
    cities = list(set(cities))
    fuel_types = list(set(fuel_types))
    years = list(set(years))
    
    # Check if lists are empty and provide default values
    if not car_names:
        car_names = ["Kia Seltos", "Toyota Fortuner", "Honda City", "Maruti Swift", "Hyundai Creta"]
    if not cities:
        cities = ["Delhi", "Mumbai", "Bangalore", "Chennai", "Hyderabad"]
    if not fuel_types:
        fuel_types = ["Petrol", "Diesel", "CNG", "Electric", "Hybrid"]
    if not years:
        years = ["2020", "2021", "2022", "2023", "2024"]
    
    # Generate price thresholds
    price_thresholds = ["₹ 5 Lakh", "₹ 10 Lakh", "₹ 15 Lakh", "₹ 20 Lakh", "₹ 30 Lakh", "₹ 50 Lakh"]
    
    pbar = tqdm(total=num_questions, desc="Generating evaluation dataset")
    while len(evaluation_data) < num_questions:
        template = random.choice(templates)
        
        # Fill template with random values
        question = template
        if "{car_name}" in template:
            question = question.replace("{car_name}", random.choice(car_names))
        if "{city}" in template:
            question = question.replace("{city}", random.choice(cities))
        if "{fuel_type}" in template:
            question = question.replace("{fuel_type}", random.choice(fuel_types))
        if "{year}" in template:
            question = question.replace("{year}", random.choice(years))
        if "{price_threshold}" in template:
            question = question.replace("{price_threshold}", random.choice(price_thresholds))
        if "{price}" in template:
            question = question.replace("{price}", random.choice(price_thresholds))
        
        # Generate ground truth answer
        ground_truth = generate_ground_truth_answers(car_data, question)
        
        evaluation_data.append({
            "question": question,
            "ground_truth": ground_truth
        })
        
        pbar.update(1)
    
    pbar.close()
    return evaluation_data

def evaluate_chatbot(evaluation_data, batch_size=50):
    """Evaluate the chatbot against ground truth answers"""
    results = []
    rouge = Rouge()
    
    # Process in batches to avoid rate limiting
    for i in tqdm(range(0, len(evaluation_data), batch_size), desc="Evaluating chatbot"):
        batch = evaluation_data[i:i+batch_size]
        
        for item in batch:
            question = item["question"]
            ground_truth = item["ground_truth"]
            
            # Get chatbot response
            try:
                chatbot_response = car_rag_pipeline(question)
                
                # Calculate ROUGE scores
                try:
                    rouge_scores = rouge.get_scores(chatbot_response, ground_truth)[0]
                except:
                    # Handle cases where ROUGE fails (e.g., empty responses)
                    rouge_scores = {
                        "rouge-1": {"f": 0, "p": 0, "r": 0},
                        "rouge-2": {"f": 0, "p": 0, "r": 0},
                        "rouge-l": {"f": 0, "p": 0, "r": 0}
                    }
                
                # Calculate BLEU score
                try:
                    reference = [ground_truth.split()]
                    candidate = chatbot_response.split()
                    bleu_score = sentence_bleu(reference, candidate)
                except:
                    bleu_score = 0
                
                # Check for key information presence
                key_info_score = calculate_key_info_score(chatbot_response, ground_truth)
                
                results.append({
                    "question": question,
                    "ground_truth": ground_truth,
                    "chatbot_response": chatbot_response,
                    "rouge_1_f": rouge_scores["rouge-1"]["f"],
                    "rouge_2_f": rouge_scores["rouge-2"]["f"],
                    "rouge_l_f": rouge_scores["rouge-l"]["f"],
                    "bleu": bleu_score,
                    "key_info_score": key_info_score
                })
                
            except Exception as e:
                print(f"Error evaluating question: {question}")
                print(f"Error: {str(e)}")
        
        # Add a small delay to avoid rate limiting
        time.sleep(2)
    
    return results

def calculate_key_info_score(response, ground_truth):
    """Calculate a score based on presence of key information"""
    key_patterns = [
        r'\[CAR \d+\]\s+([A-Za-z0-9\s]+)',  # Car name
        r'Price:\s+([₹\d\.\s]+(?:Lakh|Crore)?)',  # Price
        r'Location:\s+([A-Za-z]+)',  # City
        r'Fuel Type:\s+([A-Za-z]+)',  # Fuel type
        r'Year:\s+(20\d{2})'  # Year
    ]
    
    score = 0
    max_score = len(key_patterns)
    
    for pattern in key_patterns:
        gt_matches = re.findall(pattern, ground_truth)
        response_matches = re.findall(pattern, response)
        
        if gt_matches and response_matches:
            # Check if at least one match from ground truth appears in response
            for gt_match in gt_matches:
                if any(gt_match.lower() in resp_match.lower() for resp_match in response_matches):
                    score += 1
                    break
    
    return score / max_score if max_score > 0 else 0

def analyze_results(results):
    """Analyze evaluation results and generate a report"""
    df = pd.DataFrame(results)
    
    # Calculate overall metrics
    avg_rouge_1 = df['rouge_1_f'].mean()
    avg_rouge_2 = df['rouge_2_f'].mean()
    avg_rouge_l = df['rouge_l_f'].mean()
    avg_bleu = df['bleu'].mean()
    avg_key_info = df['key_info_score'].mean()
    
    # Calculate a combined score
    df['combined_score'] = (df['rouge_l_f'] + df['bleu'] + df['key_info_score']) / 3
    avg_combined = df['combined_score'].mean()
    
    # Find best and worst performing questions
    best_questions = df.nlargest(5, 'combined_score')
    worst_questions = df.nsmallest(5, 'combined_score')
    
    # Generate report
    report = {
        "overall_metrics": {
            "rouge_1_f": avg_rouge_1,
            "rouge_2_f": avg_rouge_2,
            "rouge_l_f": avg_rouge_l,
            "bleu": avg_bleu,
            "key_info_score": avg_key_info,
            "combined_score": avg_combined
        },
        "best_performing_questions": best_questions.to_dict('records'),
        "worst_performing_questions": worst_questions.to_dict('records')
    }
    
    return report, df

def main():
    # Load car data
    car_data = load_car_data("cartrade_cars_chunked.json")
    
    # Generate evaluation dataset
    print("Generating evaluation dataset...")
    evaluation_data = generate_evaluation_dataset(car_data, num_questions=100)  # Start with 100 for testing
    
    # Save evaluation dataset
    with open("car_evaluation_dataset.json", "w", encoding="utf-8") as f:
        json.dump(evaluation_data, f, indent=2, ensure_ascii=False)
    
    # Evaluate chatbot
    print("Evaluating chatbot...")
    results = evaluate_chatbot(evaluation_data)
    
    # Analyze results
    print("Analyzing results...")
    report, results_df = analyze_results(results)
    
    # Save results
    with open("chatbot_evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    
    results_df.to_csv("chatbot_evaluation_detailed.csv", index=False)
    
    # Print summary
    print("\n=== Evaluation Summary ===")
    print(f"Total questions evaluated: {len(results)}")
    print(f"Average ROUGE-L F1: {report['overall_metrics']['rouge_l_f']:.4f}")
    print(f"Average BLEU: {report['overall_metrics']['bleu']:.4f}")
    print(f"Average Key Info Score: {report['overall_metrics']['key_info_score']:.4f}")
    print(f"Combined Score: {report['overall_metrics']['combined_score']:.4f}")
    
    print("\n=== Best Performing Questions ===")
    for i, q in enumerate(report['best_performing_questions'][:3]):
        print(f"{i+1}. {q['question']}")
    
    print("\n=== Worst Performing Questions ===")
    for i, q in enumerate(report['worst_performing_questions'][:3]):
        print(f"{i+1}. {q['question']}")

if __name__ == "__main__":
    main()
