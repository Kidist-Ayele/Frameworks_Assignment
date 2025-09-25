import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re
from wordcloud import WordCloud
import numpy as np

# Page configuration
st.set_page_config(page_title="CORD-19 Data Explorer", layout="wide")

# Load data with caching
@st.cache_data
def load_data():
    df = pd.read_csv("metadata.csv")
    df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
    df['year'] = df['publish_time'].dt.year
    return df

df = load_data()

# Title and description
st.title("🔬 CORD-19 Data Explorer")
st.markdown("**Interactive analysis of COVID-19 research papers**")
st.markdown("---")

# Sidebar for controls
st.sidebar.header("📊 Controls")

# Year range slider
min_year, max_year = int(df['year'].min()), int(df['year'].max())
year_range = st.sidebar.slider("Select year range", min_year, max_year, (2020, 2021))

# Filter data
filtered = df[(df['year'] >= year_range[0]) & (df['year'] <= year_range[1])]

# Key metrics
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Papers", f"{len(filtered):,}")
with col2:
    st.metric("Years Covered", f"{year_range[1] - year_range[0] + 1}")
with col3:
    st.metric("Unique Journals", f"{filtered['journal'].nunique():,}")
with col4:
    st.metric("Papers with Abstracts", f"{filtered['abstract'].notna().sum():,}")

st.markdown("---")

# Main content in tabs
tab1, tab2, tab3, tab4 = st.tabs(["📈 Trends", "📚 Journals", "📝 Text Analysis", "📋 Data Sample"])

with tab1:
    st.header("Publication Trends")
    
    # Publications over time
    year_counts = filtered['year'].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(year_counts.index, year_counts.values, marker='o', linewidth=2, markersize=8)
    ax.set_title("Publications per Year", fontsize=16, fontweight='bold')
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of Papers")
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)

with tab2:
    st.header("Top Publishing Journals")
    
    # Top journals
    top_journals = filtered['journal'].value_counts().head(10)
    fig, ax = plt.subplots(figsize=(10, 8))
    top_journals.plot(kind='barh', ax=ax, color='skyblue')
    ax.set_title("Top 10 Journals by Publication Count", fontsize=16, fontweight='bold')
    ax.set_xlabel("Number of Papers")
    st.pyplot(fig)

with tab3:
    st.header("Text Analysis")
    
    # Word frequency analysis
    st.subheader("Most Common Words in Titles")
    titles = filtered['title'].dropna().str.lower()
    words = []
    for title in titles:
        words.extend(re.findall(r'\b\w+\b', title))
    
    # Remove common stop words
    stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'from', 'up', 'about', 'into', 'through', 'during', 'before', 'after', 'above', 'below', 'between', 'among', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them'}
    words = [word for word in words if word not in stop_words and len(word) > 2]
    
    word_counts = Counter(words)
    top_words = word_counts.most_common(20)
    
    # Display word frequency
    words_df = pd.DataFrame(top_words, columns=['Word', 'Count'])
    st.dataframe(words_df, use_container_width=True)
    
    # Word cloud
    st.subheader("Word Cloud of Paper Titles")
    if words:
        wordcloud = WordCloud(width=800, height=400, background_color='white').generate(' '.join(words))
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        ax.set_title("Word Cloud - Most Frequent Terms", fontsize=16, fontweight='bold')
        st.pyplot(fig)

with tab4:
    st.header("Data Sample")
    
    # Show sample data
    st.subheader(f"Sample of {len(filtered)} papers")
    sample_data = filtered[['title', 'authors', 'journal', 'publish_time']].head(20)
    st.dataframe(sample_data, use_container_width=True)
    
    # Search functionality
    st.subheader("Search Papers")
    search_term = st.text_input("Search in titles:", "")
    if search_term:
        search_results = filtered[filtered['title'].str.contains(search_term, case=False, na=False)]
        st.write(f"Found {len(search_results)} papers containing '{search_term}'")
        if len(search_results) > 0:
            st.dataframe(search_results[['title', 'authors', 'journal', 'publish_time']].head(10))

# Footer
st.markdown("---")
st.markdown("**Dataset**: CORD-19 Research Challenge | **Author**: Kidist Ayele")
