import unittest
from unittest.mock import patch, MagicMock
import numpy as np
from chromadb.utils import embedding_functions

class TestEmbeddings(unittest.TestCase):
    
    def test_embedding_generation(self):
        # Initialize the embedding function
        sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        
        # Test with a sample text
        sample_text = "This is a test sentence for embedding generation"
        embedding = sentence_transformer_ef([sample_text])
        
        # Verify embedding dimensions (all-MiniLM-L6-v2 produces 384-dimensional vectors)
        self.assertEqual(len(embedding[0]), 384)
        
        # Verify embedding is not all zeros or all ones (basic sanity check)
        self.assertFalse(np.all(np.array(embedding[0]) == 0))
        self.assertFalse(np.all(np.array(embedding[0]) == 1))
import unittest
import os
import tempfile
import json
import chromadb
from chromadb.utils import embedding_functions
from embedding_store import clean_metadata

class TestChromaDBStorage(unittest.TestCase):
    
    def setUp(self):
        # Create a temporary directory for test database
        self.test_db_path = tempfile.mkdtemp()
        
        # Create a small test dataset
        self.test_chunks = [
            {
                "chunk_id": "test_id_1",
                "text": "This is a Toyota Fortuner in Delhi",
                "chunk_index": 0,
                "metadata": {
                    "car_name": "Toyota Fortuner",
                    "price": "₹ 32.8 Lakh",
                    "city": "Delhi",
                    "fuel_type": "Diesel",
                    "manufacturing_year": "2020",
                    "url": "https://example.com/car1"
                }
            }
        ]
        
        # Initialize test ChromaDB
        self.sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        self.client = chromadb.PersistentClient(path=self.test_db_path)
        self.collection = self.client.get_or_create_collection(
            name="test_collection",
            embedding_function=self.sentence_transformer_ef
        )
    
    def test_clean_metadata(self):
        # Test the clean_metadata function
        test_metadata = {"key1": "value1", "key2": None, "key3": 123}
        cleaned = clean_metadata(test_metadata)
        
        self.assertEqual(cleaned["key1"], "value1")
        self.assertEqual(cleaned["key2"], "Unknown")  # None should be converted to "Unknown"
        self.assertEqual(cleaned["key3"], "123")      # Numbers should be converted to strings
    
    def test_embedding_storage(self):
        # Add a chunk to the collection
        chunk = self.test_chunks[0]
        metadata = clean_metadata(chunk["metadata"])
        metadata["chunk_index"] = chunk["chunk_index"]
        
        self.collection.add(
            ids=[chunk["chunk_id"]],
            documents=[chunk["text"]],
            metadatas=[metadata]
        )
        
        # Verify the chunk was added
        self.assertEqual(self.collection.count(), 1)
        
        # Test retrieval
        results = self.collection.query(
            query_texts=["Toyota car in Delhi"],
            n_results=1
        )
        
        # Verify results
        self.assertEqual(len(results["documents"][0]), 1)
        self.assertEqual(results["metadatas"][0][0]["car_name"], "Toyota Fortuner")
    
    def tearDown(self):
        # Clean up the test database
        import shutil
        shutil.rmtree(self.test_db_path)
import unittest
from unittest.mock import patch, MagicMock
from llm_rag import clean_price, format_context_for_llm, generate_answer_with_llm

class TestLLMIntegration(unittest.TestCase):
    
    def test_clean_price(self):
        # Test various price formats
        self.assertEqual(clean_price("₹ 32.8 Lakh"), "₹32.8 Lakh (₹3,280,000.00)")
        self.assertEqual(clean_price("₹ 1.2 Crore"), "₹1.2 Crore (₹12,000,000.00)")
        self.assertEqual(clean_price("₹ 50000"), "₹50,000.00")
        
        # Test edge cases
        self.assertIsNone(clean_price(None))
        self.assertEqual(clean_price("Invalid price"), "Invalid price")
    
    def test_format_context_for_llm(self):
        # Test with sample contexts
        contexts = [
            {
                "content": "This Toyota Fortuner is in excellent condition.",
                "car_name": "Toyota Fortuner",
                "price": "₹ 32.8 Lakh",
                "city": "Delhi",
                "fuel_type": "Diesel",
                "manufacturing_year": "2020",
                "url": "https://example.com/car1",
                "similarity": 0.92
            }
        ]
        
        formatted = format_context_for_llm(contexts)
        
        # Check that all required information is included
        self.assertIn("Toyota Fortuner", formatted)
        self.assertIn("₹32.8 Lakh", formatted)
        self.assertIn("Delhi", formatted)
        self.assertIn("Diesel", formatted)
        self.assertIn("2020", formatted)
        
        # Test with empty contexts
        empty_formatted = format_context_for_llm([])
        self.assertEqual(empty_formatted, "No relevant car information found.")
    
    @patch('openai.OpenAI')
    def test_generate_answer_with_llm(self, mock_openai):
        # Configure mock
        mock_client = MagicMock()
        mock_completion = MagicMock()
        mock_completion.choices[0].message.content = "This is a test response about cars."
        mock_client.chat.completions.create.return_value = mock_completion
        
        # Call function
        answer = generate_answer_with_llm(mock_client, "Show me Toyota cars", "Context about Toyota cars")
        
        # Assertions
        self.assertEqual(answer, "This is a test response about cars.")
        mock_client.chat.completions.create.assert_called_once()
        
        # Test error handling
        mock_client.chat.completions.create.side_effect = Exception("API Error")
        error_answer = generate_answer_with_llm(mock_client, "Query", "Context")
        self.assertIn("Error generating response", error_answer)
import unittest
from streamlit.testing.v1 import AppTest

class TestStreamlitApp(unittest.TestCase):
    
    def test_streamlit_app_loads(self):
        # Initialize the app test
        at = AppTest.from_file("streamlit.py")
        
        # Run the app
        at.run()
        
        # Verify no exceptions occurred during startup
        self.assertIsNone(at.exception)
        
        # Check that the title is present
        self.assertEqual(at.title.value, "Car RAG System")
        
        # Check that the text input is present
        self.assertIsNotNone(at.text_input)
    
    @patch('streamlit.py.car_rag_pipeline')
    def test_streamlit_query_submission(self, mock_car_rag):
        # Configure mock
        mock_car_rag.return_value = "This is a test response about Toyota cars."
        
        # Initialize the app test
        at = AppTest.from_file("streamlit.py")
        at.run()
        
        # Enter a query
        at.text_input[0].input("Show me Toyota cars").run()
        
        # Click the submit button
        at.button[0].click().run()
        
        # Verify the response is displayed
        self.assertEqual(at.write[0].value, "This is a test response about Toyota cars.")
import unittest
from unittest.mock import patch, MagicMock
from llm_rag import car_rag_pipeline, initialize_clients, retrieve_context, parse_query_for_filters

class TestRAGPipeline(unittest.TestCase):
    
    @patch('llm_rag.initialize_clients')
    @patch('llm_rag.retrieve_context')
    @patch('llm_rag.format_context_for_llm')
    @patch('llm_rag.generate_answer_with_llm')
    def test_car_rag_pipeline(self, mock_generate, mock_format, mock_retrieve, mock_init):
        # Configure mocks
        mock_collection = MagicMock()
        mock_llm_client = MagicMock()
        mock_init.return_value = (mock_collection, mock_llm_client)
        
        test_contexts = [
            {
                "content": "This Toyota Fortuner is in excellent condition.",
                "car_name": "Toyota Fortuner",
                "price": "₹ 32.8 Lakh",
                "city": "Delhi",
                "fuel_type": "Diesel",
                "manufacturing_year": "2020",
                "url": "https://example.com/car1",
                "similarity": 0.92
            }
        ]
        
        mock_retrieve.return_value = test_contexts
        mock_format.return_value = "Formatted context"
        mock_generate.return_value = "Final answer about Toyota cars"
        
        # Call pipeline
        result = car_rag_pipeline("Show me Toyota cars")
        
        # Assertions
        self.assertEqual(result, "Final answer about Toyota cars")
        mock_init.assert_called_once()
        mock_retrieve.assert_called_once()
        mock_format.assert_called_once_with(test_contexts)
        mock_generate.assert_called_once()
        
        # Test with no contexts found
        mock_retrieve.return_value = []
        no_context_result = car_rag_pipeline("Invalid query")
        self.assertIn("I couldn't find relevant information", no_context_result)
    
    def test_parse_query_for_filters(self):
        # Test brand detection
        query1 = "Show me Toyota cars in Delhi"
        filters1 = parse_query_for_filters(query1)
        self.assertIn("$and", filters1)
        self.assertEqual(len(filters1["$and"]), 2)  # Should detect Toyota and Delhi
        
        # Test fuel type detection
        query2 = "I want to buy a diesel car"
        filters2 = parse_query_for_filters(query2)
        self.assertEqual(filters2, {"fuel_type": "Diesel"})
        
        # Test year detection
        query3 = "Cars manufactured in 2022"
        filters3 = parse_query_for_filters(query3)
        self.assertEqual(filters3, {"manufacturing_year": "2022"})
        
        # Test with no detectable filters
        query4 = "Show me good cars"
        filters4 = parse_query_for_filters(query4)
        self.assertIsNone(filters4)
import unittest
from unittest.mock import patch, MagicMock
import json
import tempfile
import os
from eval_testing_03 import generate_questions, extract_relevant_info, evaluate_metrics

class TestEvaluationFramework(unittest.TestCase):
    
    def setUp(self):
        # Create a sample chunk for testing
        self.test_chunk = {
            "metadata": {
                "car_name": "Toyota Fortuner",
                "price": "₹ 32.8 Lakh",
                "fuel_type": "Diesel",
                "city": "Delhi",
                "manufacturing_year": "2020"
            },
            "text": "This Toyota Fortuner is in excellent condition. Kms Driven: 45,000 Kms"
        }
    
    def test_generate_questions(self):
        # Test question generation
        questions, answers = generate_questions(self.test_chunk)
        
        # Verify we get the expected number of questions
        self.assertEqual(len(questions), 2)
        self.assertEqual(len(answers), 2)
        
        # Check that questions contain the car name
        self.assertTrue(any("Toyota Fortuner" in q for q in questions))
        
        # Check that answers contain expected information
        self.assertTrue(any("₹ 32.8 Lakh" in a for a in answers))
        self.assertTrue(any("Diesel" in a for a in answers))
    
    def test_extract_relevant_info(self):
        # Test information extraction
        question = "What is the price of Toyota Fortuner?"
        response = "The Toyota Fortuner is priced at ₹ 32.8 Lakh in Delhi."
        
        extracted = extract_relevant_info(question, response)
        
        # For the current implementation, it should return the full response
        self.assertEqual(extracted, response)
    
    @patch('bert_score.score')
    @patch('nltk.translate.meteor_score.meteor_score')
    def test_evaluate_metrics(self, mock_meteor, mock_bert_score):
        # Configure mocks
        import torch
        mock_bert_score.return_value = (
            torch.tensor([0.8]), 
            torch.tensor([0.85]), 
            torch.tensor([0.82])
        )
        mock_meteor.return_value = 0.75
        
        # Test metrics calculation
        ground_truth = "The Toyota Fortuner is priced at ₹ 32.8 Lakh in Delhi."
        generated = "Toyota Fortuner costs ₹ 32.8 Lakh and is available in Delhi."
        
        bert, meteor, rouge, f1 = evaluate_metrics(ground_truth, generated)
        
        # Verify metrics are calculated
        self.assertEqual(bert, 0.82)  # F1 from BERT score
        self.assertEqual(meteor, 0.75)
        self.assertIsInstance(rouge, float)
        self.assertIsInstance(f1, float)
