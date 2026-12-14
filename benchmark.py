"""Small authored retrieval benchmark; no external LLM or transformer claims."""
from pathlib import Path
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

CORPUS=[
 ('cache-ttl','Cache expiry','A cache time to live (TTL) bounds how long a value remains reusable. Expiry does not update another database or guarantee immediate consistency. Cache invalidation removes or replaces stale entries.'),
 ('cache-scope','Scoped cache keys','Include the user identifier and tenant namespace in a private cache key. A shared key without scope can leak one account response to another. Cache keys are not a substitute for authorization.'),
 ('db-atomic','Atomic transactions','A local database transaction commits all related writes or rolls them back together. A transaction does not automatically include external HTTP calls or Redis updates.'),
 ('db-index','Database indexing','A B-tree index can speed selective equality and range reads. Index maintenance adds storage and write overhead. Use measured query plans and representative data before claiming a speedup.'),
 ('outbox','Transactional outbox','Write the business change and its event row in the same local transaction. A separate relay publishes committed outbox rows. Consumers must still handle repeated delivery and crashes safely.'),
 ('kafka-order','Partition ordering','Kafka preserves record order within a partition. An aggregate identifier can be a stable partition key. No global ordering across every partition or topic is implied.'),
 ('passwords','Password storage','Use a salted adaptive password hash such as Argon2 or bcrypt. Reversible encryption serves a different purpose. A fast unsalted digest alone is unsuitable for human passwords.'),
 ('jwt','Signed tokens','A signed JWT protects claim integrity. Its payload is ordinarily readable, not encrypted. Validate the configured algorithm, expiration, token purpose and applicable issuer and audience.'),
 ('authz','Resource authorization','Authentication identifies the caller; authorization decides whether that caller may act on a specific resource. A valid object identifier does not prove ownership.'),
 ('forecast','Forecast availability','A forecasting feature must be available at the forecast origin. Realized weather at a future target time leaks information unless an archived forecast issued earlier is used.'),
 ('timesplit','Chronological validation','Choose forecasting parameters on a development period before a held-out future period. Do not repeatedly tune on the final test. Calendar-time lags need a regular clock when rows are missing.'),
 ('calibration','Classifier calibration','Calibration compares predicted confidence with observed frequencies. Use separate data for calibration and threshold selection. An abstention threshold reduces coverage and does not guarantee out-of-domain detection.'),
 ('drift','Input drift','Input drift is a change in feature distribution. It does not by itself prove prediction accuracy has declined or that the target relationship changed. Performance assessment requires suitable labels.'),
 ('rag','Retrieval grounding','A retrieval system selects evidence before answering. Recall at k measures whether relevant evidence appears among the first k results. A valid citation identifier does not prove the claim is supported.'),
 ('pdf','PDF extraction','Text extraction reads selectable PDF content. Scanned page images require optical character recognition first. Preserve filename and page metadata to show the evidence source.'),
 ('worker','Browser workers','A web worker runs tasks away from the main user-interface thread. A compatible WebGPU environment can enable local model inference. Workers alone do not create GPU support.'),
]

# Authored educational cases, not independently annotated or production-representative.
# Document corpus is shared; development/test QUESTIONS are disjoint. No claim of
# generalization to unseen documents is made.
QA=[
 ('dev','What does cache TTL control?','cache-ttl'),
 ('dev','Why must a private cache key contain a user and tenant?','cache-scope'),
 ('dev','Can a database transaction roll back an external HTTP operation?','db-atomic'),
 ('dev','Does Kafka have global order across all topics?','kafka-order'),
 ('dev','Is a JWT payload encrypted by its signature?','jwt'),
 ('dev','Can a web worker create WebGPU support?','worker'),
 ('dev','When is weather information valid for a forecast feature?','forecast'),
 ('dev','What is needed before extracting words from scanned PDF images?','pdf'),
 ('dev','What is the exact price of gold next Friday?',None),
 ('dev','Which airline ticket should I buy tomorrow?',None),
 ('dev','How do I bake a chocolate cake?',None),
 ('dev','What is the capital of Argentina?',None),
 ('test','What must event consumers handle after an outbox relay publishes?','outbox'),
 ('test','What are the storage and write tradeoffs of a B-tree index?','db-index'),
 ('test','How should passwords be protected instead of using a fast unsalted digest?','passwords'),
 ('test','Does a valid resource identifier establish caller ownership?','authz'),
 ('test','Which period should remain untouched when tuning forecasting parameters?','timesplit'),
 ('test','How does classifier abstention affect coverage?','calibration'),
 ('test','Does input feature drift prove model accuracy has declined?','drift'),
 ('test','Does a valid citation identifier prove claim support?','rag'),
 ('test','What hourly salary does this company pay?',None),
 ('test','What dosage should a child take for fever?',None),
 ('test','What is the winning lottery number?',None),
 ('test','What is the weather in Tokyo right now?',None),
]

class Retriever:
    def __init__(self):
        self.vectorizer=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,stop_words='english')
        self.sparse=self.vectorizer.fit_transform([title+' '+text for _,title,text in CORPUS])
        self.svd=TruncatedSVD(n_components=8,random_state=42)
        self.dense=normalize(self.svd.fit_transform(self.sparse))
    def scores(self,question,method):
        q=self.vectorizer.transform([question]);lex=(q@self.sparse.T).toarray()[0]
        latent=normalize(self.svd.transform(q))@self.dense.T
        return lex if method=='lexical' else latent[0] if method=='lsa' else .7*lex+.3*latent[0]
    def retrieve(self,question,method='lexical',k=3):
        scores=self.scores(question,method);order=np.argsort(-scores,kind='stable')[:k]
        return [{'id':CORPUS[i][0],'title':CORPUS[i][1],'quote':CORPUS[i][2],'score':float(scores[i])} for i in order]

def evaluate(retriever,split,method,threshold):
    cases=[q for q in QA if q[0]==split];ranks=[];correct_answerability=0;false_accept=0;unknown=0
    for _,question,gold in cases:
        hits=retriever.retrieve(question,method,k=len(CORPUS));accepted=hits[0]['score']>=threshold
        correct_answerability+=int(accepted==(gold is not None))
        if gold is not None:ranks.append(next(i+1 for i,h in enumerate(hits) if h['id']==gold))
        else:unknown+=1;false_accept+=int(accepted)
    return {'questions':len(cases),'answerable_questions':len(ranks),'recall_at_1':float(np.mean(np.asarray(ranks)<=1)),
            'recall_at_3':float(np.mean(np.asarray(ranks)<=3)),'mrr':float(np.mean(1/np.asarray(ranks))),
            'answerability_accuracy':correct_answerability/len(cases),'unanswerable_false_accept_rate':false_accept/unknown}

def configure(retriever):
    options=[]
    for method in ['lexical','lsa','hybrid']:
        for threshold in np.linspace(.05,.5,10):
            s=evaluate(retriever,'dev',method,float(threshold))
            options.append((s['answerability_accuracy']+s['recall_at_3'],method,float(threshold)))
    # Stable order breaks ties; no test questions participate in configuration.
    _,method,threshold=max(options,key=lambda x:x[0])
    return method,threshold

def answer(retriever,question,method,threshold):
    hits=retriever.retrieve(question,method)
    if hits[0]['score']<threshold:return {'abstained':True,'answer':'No sufficiently matching evidence in this corpus.','sources':[]}
    # Return an exact evidence quotation, not an invented generative answer.
    return {'abstained':False,'answer':hits[0]['quote'],'sources':[hits[0]]}

def run():
    r=Retriever();method,threshold=configure(r)
    result={'corpus_kind':'16 original authored educational passages','qa_kind':'12 development and 12 held-out authored questions',
        'selected_method':method,'selected_threshold':threshold,
        'development':{m:evaluate(r,'dev',m,threshold) for m in ['lexical','lsa','hybrid']},
        'test':{m:evaluate(r,'test',m,threshold) for m in ['lexical','lsa','hybrid']},
        'note':'Threshold chosen with selected method on development only; other method threshold results are not independently optimized.'}
    out=Path(__file__).parent/'reports';out.mkdir(exist_ok=True)
    (out/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (out/'EVALUATION.md').write_text(f"""# GroundedQA evaluation

Selected method: {method}; threshold {threshold:.2f}, using development questions only.
Held-out selected-method recall@3: {result['test'][method]['recall_at_3']:.1%}.

The corpus and questions are small, authored educational fixtures, not a public leaderboard or independent human annotation study. The split tests new questions against a shared corpus; it does not establish unseen-document transfer. LSA is a conventional low-rank TF-IDF projection, not a pretrained transformer or a claimed semantic-embedding service.

Answers are exact retrieved quotations with source IDs. Quotation provenance is enforced, but relevant-answer coverage and support for arbitrary claims are not guaranteed. No external LLM inference, hallucination-rate certification or claim-support classifier is implemented. Absent-answer results on four held-out cases are too small to establish robust out-of-domain rejection. Prompt-injection text is treated as a query string and cannot invoke tools or execute instructions.
""",encoding='utf-8');print(json.dumps(result,indent=2))

if __name__=='__main__':run()
