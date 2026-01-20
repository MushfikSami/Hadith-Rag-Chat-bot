from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from llm import llm 
from langchain_core.output_parsers import StrOutputParser
from chain import create_retrieval_chain,RunnableWithMessageHistory
from store import history_aware_retriever
from langchain_community.chat_histories import ChatMessageHistory
from langchain_core.chat_histories.base import BaseChatMessageHistory

question_ans_chain=create_stuff_documents_chain(llm|StrOutputParser(),qa_prompt)
rag_chain=create_retrieval_chain(history_aware_retriever,question_ans_chain)

def get_session_history(session:str)->BaseChatMessageHistory:
    return ChatMessageHistory()

convo_rag_chain=RunnableWithMessageHistory(rag_chain,get_session_history,
                                           input_messages_key="input",
                                           history_messages_key='chat_history',
                                           output_messages_key='answer')