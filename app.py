from fastapi import FastAPI
from pydantic import BaseModel,Field,ConfigDict
from benchmark import Retriever,configure,answer

class Question(BaseModel):
    model_config=ConfigDict(extra='forbid')
    question:str=Field(min_length=3,max_length=2000)

retriever=Retriever();method,threshold=configure(retriever)
app=FastAPI(title='GroundedQA Bench')
@app.get('/health')
def health():return {'ready':True,'mode':'extractive quotation','retriever':method}
@app.post('/ask')
def ask(q:Question):return answer(retriever,q.question,method,threshold)
