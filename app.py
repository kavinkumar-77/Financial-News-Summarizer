import streamlit as st
from summarizer import FinancialSummarizer

# 1. Page Configuration
st.set_page_config(
    page_title="Financial News Summarizer", 
    page_icon="", 
    layout="wide"
)

# 2. Initialize the AI Engine
@st.cache_resource(show_spinner="Loading NLP Pipelines into Memory...")
def load_engine():
    return FinancialSummarizer()

engine = load_engine()

# 3. Premium Header Section
st.markdown("""
    <h1 style='text-align: center; color: #3b82f6;'> Financial News Summarizer</h1>
    <p style='text-align: center; font-size: 1.2rem; color: #cbd5e1;'>
        Advanced NLP Pipeline: Extractive & Abstractive Summarization
    </p>
    <hr>
""", unsafe_allow_html=True)

# 4. Main Layout using Columns
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("📥 Input Document & Settings")
    
    # NEW: Flexibility to choose the NLP method
    method = st.radio(
        "Select Summarization Method:", 
        ["Extractive (Bloomberg Style - Sentence Ranking)", "Abstractive (Deep Learning Rewriting)"]
    )
    
    # NEW: Dynamic slider that only appears if Extractive is chosen
    num_sentences = 3
    if "Extractive" in method:
        num_sentences = st.slider("Select number of key sentences to extract:", min_value=1, max_value=10, value=3)

    input_text = st.text_area(
        "Paste the financial article, earnings report, or contract snippet below:", 
        height=250, 
        placeholder="Enter text here..."
    )
    
    analyze_button = st.button("Generate Executive Summary", type="primary", use_container_width=True)

with col2:
    st.subheader("📤 AI Analysis")
    
    if analyze_button:
        if input_text.strip():
            with st.spinner('Running NLP pipeline...'):
                try:
                    # Logic to route the text to the correct AI engine
                    if "Extractive" in method:
                        summary = engine.extractive_summary(input_text, num_sentences=num_sentences)
                        st.info(summary, icon="✅")
                        st.caption("Method Used: TF-IDF & PageRank (Semantic Similarity)")
                    else:
                        summary = engine.abstractive_summary(input_text)
                        st.info(summary, icon="✅")
                        st.caption("Method Used: BART-Large-CNN Transformer")
                    
                    st.divider()
                    st.markdown("### 📊 Document Metrics")
                    
                    metric_col1, metric_col2, metric_col3 = st.columns(3)
                    original_words = len(input_text.split())
                    summary_words = len(summary.split())
                    reduction = 100 - (summary_words / original_words * 100) if original_words > 0 else 0
                    
                    metric_col1.metric("Original Words", original_words)
                    metric_col2.metric("Summary Words", summary_words)
                    metric_col3.metric("Reduction", f"{reduction:.1f}%")
                    
                except Exception as e:
                    st.error(f"Inference Error: {e}")
        else:
            st.warning("⚠️ Please provide text for analysis.")
    else:
        st.markdown(
            "<div style='padding: 2rem; border: 1px dashed #475569; border-radius: 10px; text-align: center; color: #94a3b8;'>"
            "Awaiting document input..."
            "</div>", 
            unsafe_allow_html=True
        )