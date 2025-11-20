import streamlit as st
import pandas as pd
import sqlite3
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


conn = sqlite3.connect('amazon.db')
df = pd.read_sql_query("SELECT * FROM products", conn)
df['text']= df['product_title']+''+df['discounted_price'].astype(str)
df['short_name'] = df['product_title'].apply(lambda x: x[:30] + '...' if len(x) > 30 else x)

tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
tfidf_matrix = tfidf.fit_transform(df['text'])

nn= NearestNeighbors(n_neighbors=6, metric='cosine')
nn.fit(tfidf_matrix)

def recommend_products(product_name):
    x = df[df['product_title'].str.lower() == product_name.lower()]
    if x.empty:
        return pd.DataFrame()
    idx = x.index[0]
    distances, indices = nn.kneighbors(tfidf_matrix[idx])
    return df.iloc[indices[0][1:]] 

st.title("SQL+ AI Product Recommender")
product_choice = st.selectbox("Select a product:", df['product_title'].tolist())

if st.button("Recommend"):
    rec = recommend_products(product_choice)
    if rec.empty:
        st.write("Product not found.")
    else:
        cols = st.columns(3)
        for i, (_, row) in enumerate(rec.iterrows()):
            with cols[i % 3]:
                st.image(row['product_image_url'], use_container_width=True)
                st.write(row['short_name'])
                st.write(f"Price: ${row['discounted_price']}")
