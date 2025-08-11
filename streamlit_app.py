import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from io import StringIO
import time

# Import your existing functions from expense_categorizer.py
from expense_categorizer import (
    CATEGORIES, 
    CONFIDENCE_THRESHOLD, 
    load_model, 
    embed_texts,
    categorize_transaction
)

# Page config
st.set_page_config(
    page_title="💰 Expense Categorizer",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for beautiful styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        border-left: 4px solid #667eea;
    }
    
    .category-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.875rem;
        font-weight: 500;
        margin: 0.25rem;
        color: white;
    }
    
    .success-box {
        background: linear-gradient(90deg, #00d4aa 0%, #00a85a 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    
    .confidence-high { background-color: #28a745; }
    .confidence-medium { background-color: #ffc107; color: black; }
    .confidence-low { background-color: #dc3545; }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'model' not in st.session_state:
    st.session_state.model = None
    st.session_state.category_embeddings = None
    st.session_state.model_loaded = False

@st.cache_resource
def load_model_cached():
    """Load model with caching for better performance"""
    with st.spinner("Loading AI model... (first time may take a while)"):
        model = load_model()
        category_descriptions = list(CATEGORIES.values())
        category_embeddings = embed_texts(model, category_descriptions)
    return model, category_embeddings

def get_confidence_class(confidence):
    """Get CSS class based on confidence level"""
    if confidence > 0.7:
        return "confidence-high"
    elif confidence > 0.45:
        return "confidence-medium"
    else:
        return "confidence-low"

def main():
    # Header
    st.markdown('<h1 class="main-header">💰 AI Expense Categorizer</h1>', unsafe_allow_html=True)
    st.markdown("**Automatically categorize your expenses using AI semantic analysis**")
    
    # Sidebar
    with st.sidebar:
        st.header("🔧 Control Panel")
        
        # Model loading
        if not st.session_state.model_loaded:
            if st.button("🚀 Load AI Model", type="primary", use_container_width=True):
                st.session_state.model, st.session_state.category_embeddings = load_model_cached()
                st.session_state.model_loaded = True
                st.success("✅ Model loaded successfully!")
                st.rerun()
        else:
            st.success("✅ AI Model Ready")
            
            # Show model info
            st.info("**Model**: all-MiniLM-L6-v2\n**Categories**: 11\n**Threshold**: 45%")
        
        st.divider()
        
        # Categories info
        st.subheader("📋 Available Categories")
        categories = list(CATEGORIES.keys())
        category_colors = px.colors.qualitative.Set3
        
        for i, cat in enumerate(categories):
            color = category_colors[i % len(category_colors)]
            st.markdown(f'<span class="category-badge" style="background-color: {color};">{cat}</span>', unsafe_allow_html=True)

    # Check if model is loaded
    if not st.session_state.model_loaded:
        st.info("👈 Please load the AI model from the sidebar to get started")
        
        # Show demo info while waiting
        st.subheader("🎯 What this tool does:")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            **🔍 Smart Categorization**
            - Uses AI to understand transaction descriptions
            - Matches to 11 predefined categories
            - Provides confidence scores
            """)
        
        with col2:
            st.markdown("""
            **📊 Batch Processing**
            - Upload CSV files with transactions
            - Process hundreds of transactions at once
            - Download categorized results
            """)
            
        with col3:
            st.markdown("""
            **📈 Analytics**
            - Visual spending breakdown
            - Confidence score analysis
            - Category distribution charts
            """)
        
        return

    # Main content tabs
    tab1, tab2, tab3 = st.tabs(["🔍 Single Transaction", "📊 CSV Batch Processing", "📈 Analytics"])
    
    with tab1:
        st.header("Categorize Single Transaction")
        
        # Input section
        col1, col2 = st.columns([3, 1])
        
        with col1:
            description = st.text_input(
                "Enter transaction description:",
                placeholder="e.g., Starbucks coffee downtown, Walmart grocery shopping, Uber ride",
                help="Type any expense description to get AI categorization"
            )
        
        with col2:
            st.write("") # Spacer
            st.write("") # Spacer
            categorize_btn = st.button("🎯 Categorize", type="primary", use_container_width=True)
        
        # Quick examples
        st.write("**Quick examples:**")
        example_cols = st.columns(4)
        examples = [
            "Starbucks coffee",
            "Walmart groceries", 
            "Gas station BP",
            "Netflix subscription"
        ]
        
        for i, example in enumerate(examples):
            if example_cols[i].button(f"📝 {example}", key=f"ex_{i}"):
                st.session_state.example_selected = example
                description = example
        
        if 'example_selected' in st.session_state:
            description = st.session_state.example_selected
            del st.session_state.example_selected
        
        if (categorize_btn or description) and description:
            with st.spinner("🤖 AI is analyzing your transaction..."):
                category, confidence = categorize_transaction(
                    description, st.session_state.model, st.session_state.category_embeddings
                )
            
            # Results section
            st.markdown("---")
            st.subheader("📊 Results")
            
            # Main results
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("🏷️ Category", category)
            
            with col2:
                st.metric("📈 Confidence", f"{confidence:.1%}")
            
            with col3:
                status = "High" if confidence > 0.7 else "Medium" if confidence > 0.45 else "Low"
                st.metric("🎯 Accuracy", status)
            
            # Confidence visualization
            fig = go.Figure(go.Indicator(
                mode = "gauge+number+delta",
                value = confidence * 100,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Confidence Score (%)"},
                delta = {'reference': 70, 'increasing': {'color': "green"}, 'decreasing': {'color': "red"}},
                gauge = {
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 45], 'color': "lightgray"},
                        {'range': [45, 70], 'color': "yellow"},
                        {'range': [70, 100], 'color': "lightgreen"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': CONFIDENCE_THRESHOLD * 100
                    }
                }
            ))
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
            
            # Explanation
            conf_class = get_confidence_class(confidence)
            if confidence > 0.7:
                st.success(f"🎉 **High confidence match!** The AI is very sure this is a **{category}** transaction.")
            elif confidence > 0.45:
                st.warning(f"⚠️ **Medium confidence.** The AI thinks this is likely a **{category}** transaction, but isn't completely certain.")
            else:
                st.error(f"❌ **Low confidence.** The AI couldn't confidently categorize this transaction, so it was marked as **Others**.")
    
    with tab2:
        st.header("Batch Process CSV File")
        
        # Instructions
        with st.expander("📋 CSV Format Instructions", expanded=False):
            st.markdown("""
            **Your CSV file must contain:**
            - A column named `description` with transaction descriptions
            - Other columns (date, amount, etc.) are optional and will be preserved
            
            **Example CSV format:**
            ```
            date,description,amount
            2024-01-15,Starbucks coffee,-4.50
            2024-01-16,Walmart groceries,-67.82
            2024-01-17,Gas station,-45.00
            ```
            """)
        
        # File upload
        uploaded_file = st.file_uploader(
            "📁 Choose your CSV file",
            type=['csv'],
            help="Select a CSV file containing transaction descriptions"
        )
        
        if uploaded_file is not None:
            try:
                # Read CSV
                df = pd.read_csv(uploaded_file)
                
                # Validate CSV
                if 'description' not in df.columns:
                    st.error("❌ Error: CSV must contain a 'description' column!")
                    st.stop()
                
                st.success(f"✅ Successfully loaded **{len(df)}** transactions from **{uploaded_file.name}**")
                
                # Show preview
                with st.expander("👀 Data Preview (first 5 rows)", expanded=True):
                    st.dataframe(df.head(), use_container_width=True)
                
                # Process button
                col1, col2, col3 = st.columns([1, 2, 1])
                with col2:
                    if st.button("🚀 Process All Transactions", type="primary", use_container_width=True):
                        # Process with progress bar
                        progress_text = st.empty()
                        progress_bar = st.progress(0)
                        
                        results = []
                        total_transactions = len(df)
                        
                        for i, description in enumerate(df['description']):
                            progress_text.text(f"Processing transaction {i+1} of {total_transactions}: {description[:50]}...")
                            
                            category, confidence = categorize_transaction(
                                description, st.session_state.model, st.session_state.category_embeddings
                            )
                            results.append((category, confidence))
                            
                            progress_bar.progress((i + 1) / total_transactions)
                            time.sleep(0.1)  # Small delay for visual effect
                        
                        # Add results to dataframe
                        df['category'] = [r[0] for r in results]
                        df['confidence'] = [r[1] for r in results]
                        
                        # Clear progress indicators
                        progress_text.empty()
                        progress_bar.empty()
                        
                        # Success message
                        st.markdown('<div class="success-box">🎉 <strong>Processing Complete!</strong> All transactions have been categorized.</div>', unsafe_allow_html=True)
                        
                        # Summary metrics
                        st.subheader("📊 Summary Statistics")
                        col1, col2, col3, col4 = st.columns(4)
                        
                        with col1:
                            st.metric("Total Transactions", len(df))
                        with col2:
                            avg_confidence = df['confidence'].mean()
                            st.metric("Average Confidence", f"{avg_confidence:.1%}")
                        with col3:
                            high_conf_count = (df['confidence'] > 0.7).sum()
                            st.metric("High Confidence", f"{high_conf_count} ({high_conf_count/len(df)*100:.1f}%)")
                        with col4:
                            low_conf_count = (df['confidence'] < 0.45).sum()
                            st.metric("Low Confidence", f"{low_conf_count} ({low_conf_count/len(df)*100:.1f}%)")
                        
                        # Category breakdown
                        st.subheader("📈 Category Breakdown")
                        category_counts = df['category'].value_counts()
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            # Pie chart
                            fig_pie = px.pie(
                                values=category_counts.values,
                                names=category_counts.index,
                                title="Distribution by Category",
                                color_discrete_sequence=px.colors.qualitative.Set3
                            )
                            st.plotly_chart(fig_pie, use_container_width=True)
                        
                        with col2:
                            # Bar chart
                            fig_bar = px.bar(
                                x=category_counts.index,
                                y=category_counts.values,
                                title="Transaction Count by Category",
                                color=category_counts.values,
                                color_continuous_scale="viridis"
                            )
                            fig_bar.update_layout(xaxis_tickangle=-45)
                            st.plotly_chart(fig_bar, use_container_width=True)
                        
                        # Results table
                        st.subheader("📋 Detailed Results")
                        
                        # Add confidence color coding
                        def highlight_confidence(val):
                            if val > 0.7:
                                return 'background-color: #d4edda; color: #155724'
                            elif val > 0.45:
                                return 'background-color: #fff3cd; color: #856404'
                            else:
                                return 'background-color: #f8d7da; color: #721c24'
                        
                        styled_df = df.style.applymap(highlight_confidence, subset=['confidence'])
                        st.dataframe(styled_df, use_container_width=True)
                        
                        # Download button
                        csv_download = df.to_csv(index=False)
                        st.download_button(
                            label="💾 Download Categorized Results",
                            data=csv_download,
                            file_name=f"categorized_{uploaded_file.name}",
                            mime="text/csv",
                            use_container_width=True
                        )
                        
            except Exception as e:
                st.error(f"❌ Error reading CSV file: {str(e)}")
                st.info("Please make sure your CSV file is properly formatted and contains a 'description' column.")
    
    with tab3:
        st.header("Analytics Dashboard")
        
        # Demo data section
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.info("📊 Load sample data to see analytics in action, or process your own CSV in the previous tab.")
        
        with col2:
            if st.button("📊 Load Sample Data", type="primary"):
                # Create sample data
                sample_data = {
                    'date': ['2024-01-15', '2024-01-16', '2024-01-17', '2024-01-18', '2024-01-19', '2024-01-20', '2024-01-22', '2024-01-25'],
                    'description': [
                        'Starbucks coffee downtown',
                        'Whole Foods grocery shopping', 
                        'Uber ride to airport',
                        'Monthly rent payment',
                        'Netflix monthly subscription',
                        'CVS pharmacy prescription',
                        'Amazon online shopping',
                        'Company salary deposit'
                    ],
                    'amount': [4.50, 67.82, 23.45, 1200.00, 15.99, 12.30, 89.99, -3200.00]
                }
                
                df_sample = pd.DataFrame(sample_data)
                
                # Process sample data
                with st.spinner("Processing sample data..."):
                    results = []
                    for desc in df_sample['description']:
                        cat, conf = categorize_transaction(
                            desc, st.session_state.model, st.session_state.category_embeddings
                        )
                        results.append((cat, conf))
                
                df_sample['category'] = [r[0] for r in results]
                df_sample['confidence'] = [r[1] for r in results]
                df_sample['amount'] = df_sample['amount'].abs()  # Make positive for charts
                
                st.success("✅ Sample data processed!")
                
                # Analytics charts
                col1, col2 = st.columns(2)
                
                with col1:
                    # Category spending pie chart
                    fig_pie = px.pie(
                        df_sample, 
                        values='amount', 
                        names='category',
                        title="Spending Distribution by Category",
                        color_discrete_sequence=px.colors.qualitative.Set3,
                        hole=0.4
                    )
                    fig_pie.update_traces(textposition='inside', textinfo='percent+label')
                    st.plotly_chart(fig_pie, use_container_width=True)
                
                with col2:
                    # Confidence score distribution
                    fig_hist = px.histogram(
                        df_sample, 
                        x='confidence',
                        title="Confidence Score Distribution",
                        nbins=5,
                        color_discrete_sequence=['#667eea']
                    )
                    fig_hist.update_layout(
                        xaxis_title="Confidence Score",
                        yaxis_title="Number of Transactions"
                    )
                    st.plotly_chart(fig_hist, use_container_width=True)
                
                # Detailed breakdown
                st.subheader("💰 Spending by Category")
                category_spending = df_sample.groupby('category').agg({
                    'amount': ['sum', 'count', 'mean'],
                    'confidence': 'mean'
                }).round(2)
                category_spending.columns = ['Total Amount', 'Count', 'Avg Amount', 'Avg Confidence']
                st.dataframe(category_spending, use_container_width=True)
                
                # Timeline view
                st.subheader("📅 Transaction Timeline")
                df_sample['date'] = pd.to_datetime(df_sample['date'])
                fig_timeline = px.scatter(
                    df_sample,
                    x='date',
                    y='amount',
                    color='category',
                    size='confidence',
                    hover_data=['description'],
                    title="Transactions Over Time"
                )
                st.plotly_chart(fig_timeline, use_container_width=True)

if __name__ == "__main__":
    main()