from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from llm import llm 
from loader import texts
from langchain_classic.retrievers.history_aware_retriever import create_history_aware
from langchain_classic.chains import create_history_aware_retriever
from prompts import contextualize_q_prompt

embeddings=OllamaEmbeddings(model='nomic-embed-text:latest')
vector_store=FAISS.from_documents(texts,embedding=embeddings)
retriever=vector_store.as_retriever()
history_aware_retriever=create_history_aware_retriever(llm,retriever,contextualize_q_prompt)