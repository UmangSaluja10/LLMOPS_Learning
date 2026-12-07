
import os
import streamlit as st
from google import genai
from dotenv import load_dotenv
from rag import create_vector_store, get_context
from pathlib import Path

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL")

st.set_page_config(page_title="LLMOPS", page_icon=":robot_face:", layout="centered")

if not GEMINI_API_KEY or not GEMINI_MODEL:
    st.error("Please set the GEMINI_API_KEY and GEMINI_MODEL environment variables.")
    st.stop()

st.title("AI Support Copilot")
st.caption("Your AI-Powered customer support assistant")

client = genai.Client(api_key=GEMINI_API_KEY)

prompt_path = Path("prompts/support_prompt.txt")
prompt_template = prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else ""

@st.cache_resource
def load_vector_store():
    return create_vector_store()

question = st.text_area("Ask a question about your product or service:", height=150)

if st.button("Generate Answer"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Generating answer..."):
            try:
                context,sources = get_context(load_vector_store(), question)
                prompt = prompt_template.format(context=context, question=question)
                response = client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=prompt
                )
                answer = response.text

                st.success("Answer generated successfully!")
                st.text_area("Answer:", value=answer, height=150)
                st.write("Sources:")
                for source in sources:
                    st.write(f"- {source}")

            except Exception as e:
                st.error(f"An error occurred: {e}")
