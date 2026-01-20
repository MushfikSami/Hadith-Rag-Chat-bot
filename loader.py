from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_core.text_splitter import RecursiveCharacterTextSplitter

loader=PyPDFDirectoryLoader('/home/vpatest/MASTER LLM/Hadith_rag/bukhari/bukhari')
docs=loader.load()

text_splitter=RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=50)
texts=text_splitter.split_documents(docs)