import streamlit as st

st.set_page_config(
    page_title="Neural Network Platform",
    layout="wide"
)

st.title("Neural Network Educational Platform")

st.write("""
Welcome 👋

Use the sidebar to navigate between:

- Train → build and train models
- Results → evaluate performance
- Experiments → compare models
- Theory → understand concepts
""")

st.success("App is running correctly ✅")
