# Expense Categorizer

Automatically categorize expense transactions using semantic similarity with the `all-MiniLM-L6-v2` embedding model.

## Features

- **Two modes**: Interactive (type descriptions) and batch CSV processing
- **11 predefined categories**: Food, Groceries, Transport, Rent, Utilities, Entertainment, Health, Shopping, Salary, Refund, Others
- **Confidence scoring**: Uses cosine similarity with 0.45 threshold
- **CPU-friendly**: Uses lightweight sentence transformer model
- **Summary statistics**: Shows categorization results and confidence scores

## Quick Setup (Windows PowerShell)

```powershell
# Create and navigate to project folder
mkdir expense-categorizer
cd expense-categorizer

# Create virtual environment
python -m venv venv

# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Install dependencies (requires internet for first run)
pip install -r requirements.txt
```

## Usage

### Interactive Mode
```powershell
python expense_categorizer.py --interactive
```

### Batch CSV Mode
```powershell
python expense_categorizer.py --csv sample_transactions.csv --out categorized.csv
```

## CSV Format

Input CSV must contain a `description` column. Additional columns are preserved in output.

Example:
```csv
date,description,amount
2024-01-15,Starbucks coffee,4.50
2024-01-16,Grocery store shopping,67.82
```

Output adds `category` and `confidence` columns:
```csv
date,description,amount,category,confidence
2024-01-15,Starbucks coffee,4.50,Food,0.789
2024-01-16,Grocery store shopping,67.82,Groceries,0.892
```

## Categories

- **Food**: Restaurant, dining, takeout
- **Groceries**: Supermarket, food shopping  
- **Transport**: Gas, taxi, public transport
- **Rent**: Housing, mortgage, lease
- **Utilities**: Bills, electricity, internet
- **Entertainment**: Movies, games, streaming
- **Health**: Medical, pharmacy, healthcare
- **Shopping**: Retail, clothing, purchases
- **Salary**: Income, wages, paycheck
- **Refund**: Returns, cashback, reimbursement
- **Others**: Low confidence or unmatched items

## Notes

- First run requires internet connection to download the embedding model
- Model files are cached locally after first download
- Confidence threshold of 0.45 assigns low-confidence items to "Others"
- Uses CPU-only processing for broad compatibility