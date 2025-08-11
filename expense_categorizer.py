#!/usr/bin/env python3
"""
Expense Categorizer - Automatically categorize transactions using semantic similarity
"""

import argparse
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import sys
import os

# Predefined categories with descriptions for better semantic matching
CATEGORIES = {
    'Food': 'restaurant dining takeout meal fast food coffee cafe',
    'Groceries': 'grocery store supermarket food shopping market produce',
    'Transport': 'gas fuel taxi uber bus train subway parking car',
    'Rent': 'rent housing apartment mortgage lease property',
    'Utilities': 'electricity water gas internet phone bill utility',
    'Entertainment': 'movie cinema concert music streaming games sports',
    'Health': 'doctor hospital pharmacy medical dentist healthcare',
    'Shopping': 'clothes clothing retail store online shopping purchase',
    'Salary': 'salary paycheck income wage payment deposit',
    'Refund': 'refund return reimbursement cashback credit',
    'Others': 'miscellaneous other unknown various general'
}

# Confidence threshold for category assignment
CONFIDENCE_THRESHOLD = 0.45

def load_model():
    """Load the sentence transformer model for embeddings"""
    print("Loading embedding model (first run may take time)...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    return model

def embed_texts(model, texts):
    """Generate embeddings for a list of texts"""
    return model.encode(texts)

def categorize_transaction(description, model, category_embeddings):
    """
    Categorize a single transaction description
    Returns: (category, confidence_score)
    """
    # Generate embedding for the transaction description
    desc_embedding = model.encode([description])
    
    # Calculate cosine similarity with all category embeddings
    similarities = cosine_similarity(desc_embedding, category_embeddings)[0]
    
    # Find the best match
    best_idx = np.argmax(similarities)
    best_category = list(CATEGORIES.keys())[best_idx]
    confidence = float(similarities[best_idx])
    
    # Apply confidence threshold
    if confidence < CONFIDENCE_THRESHOLD:
        return 'Others', confidence
    
    return best_category, confidence

def read_csv(filepath):
    """Read transactions from CSV file"""
    try:
        df = pd.read_csv(filepath)
        if 'description' not in df.columns:
            raise ValueError("CSV must contain 'description' column")
        return df
    except Exception as e:
        print(f"Error reading CSV: {e}")
        sys.exit(1)

def write_csv(df, filepath):
    """Write categorized transactions to CSV file"""
    try:
        df.to_csv(filepath, index=False)
        print(f"Results saved to: {filepath}")
    except Exception as e:
        print(f"Error writing CSV: {e}")
        sys.exit(1)

def print_summary(df):
    """Print categorization summary"""
    total = len(df)
    print(f"\n--- Summary ---")
    print(f"Total transactions processed: {total}")
    
    if total > 0:
        category_counts = df['category'].value_counts()
        print("Top categories:")
        for cat, count in category_counts.head(5).items():
            percentage = (count / total) * 100
            print(f"  {cat}: {count} ({percentage:.1f}%)")
        
        avg_confidence = df['confidence'].mean()
        print(f"Average confidence: {avg_confidence:.3f}")

def interactive_mode(model, category_embeddings):
    """Interactive mode for categorizing individual transactions"""
    print("\n--- Interactive Mode ---")
    print("Enter transaction descriptions (empty line to quit):")
    
    results = []
    while True:
        try:
            description = input("> ").strip()
            if not description:
                break
            
            category, confidence = categorize_transaction(description, model, category_embeddings)
            print(f"Category: {category} (confidence: {confidence:.3f})")
            results.append({
                'description': description,
                'category': category,
                'confidence': confidence
            })
        except KeyboardInterrupt:
            break
    
    if results:
        df = pd.DataFrame(results)
        print_summary(df)

def batch_mode(input_file, output_file, model, category_embeddings):
    """Batch mode for processing CSV file"""
    print(f"Processing file: {input_file}")
    
    # Read input CSV
    df = read_csv(input_file)
    
    # Categorize each transaction
    categories = []
    confidences = []
    
    for description in df['description']:
        category, confidence = categorize_transaction(description, model, category_embeddings)
        categories.append(category)
        confidences.append(confidence)
    
    # Add results to dataframe
    df['category'] = categories
    df['confidence'] = confidences
    
    # Save results
    write_csv(df, output_file)
    print_summary(df)

def main():
    parser = argparse.ArgumentParser(
        description='Categorize expenses using semantic similarity',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive mode
  python expense_categorizer.py --interactive
  
  # Batch process CSV file
  python expense_categorizer.py --csv transactions.csv --out categorized.csv
        """
    )
    
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--interactive', action='store_true',
                      help='Run in interactive mode')
    group.add_argument('--csv', type=str,
                      help='Input CSV file path')
    
    parser.add_argument('--out', type=str,
                       help='Output CSV file path (required with --csv)')
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.csv and not args.out:
        parser.error("--out is required when using --csv")
    
    # Load model and prepare category embeddings
    model = load_model()
    category_descriptions = list(CATEGORIES.values())
    category_embeddings = embed_texts(model, category_descriptions)
    
    # Run appropriate mode
    if args.interactive:
        interactive_mode(model, category_embeddings)
    else:
        batch_mode(args.csv, args.out, model, category_embeddings)

if __name__ == "__main__":
    main()