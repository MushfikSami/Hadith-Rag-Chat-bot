from chains import convo_rag_chain

import uuid
session_id=str(uuid.uuid4())
user_prompt=input("Enter your query ")
response=convo_rag_chain.invoke({"input":user_prompt},
                                config={
                                    'configurable':{'session_id':session_id}
                                })

print(response['answer'])