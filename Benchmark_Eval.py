# file này được lấy ra từ notebook
### CHANGE THIS CELL AND IMPLEMENT "get_model_score" FOR YOUR MODEL ###

from transformers import AutoModel

model = AutoModel.from_pretrained("reasonir/ReasonIR-8B", torch_dtype="auto", trust_remote_code=True)
model = model.to("cuda")
model.eval()

def get_model_score(query, document):
    query_instruction = ""
    doc_instruction = ""
    query_emb = model.encode(query, instruction=query_instruction)
    doc_emb = model.encode(document, instruction=doc_instruction)
    sim = query_emb @ doc_emb.T
    return sim

import pandas as pd

df_foil = pd.read_json("hf://datasets/mohsenfayyaz/ColDeR/test/foil.jsonl", lines=True)
df_foil.head(1)

from tqdm.auto import tqdm
import numpy as np
from scipy import stats

rdf = []
for row in tqdm(df_foil.to_dict(orient="records")):
    query = row["query"]
    sim_1 = get_model_score(query, row["document_1"])
    sim_2 = get_model_score(query, row["document_2"])
    rdf.append({"query": query, "document_1": row["document_1"], "document_2": row["document_2"], "score_1": sim_1, "score_2": sim_2})
    
rdf = pd.DataFrame(rdf)

def standard_ttest_ppf(n, confidence_level=0.95):
    return stats.t.ppf(q=1-confidence_level, df=n-1, loc=0, scale=1)

df = rdf.copy()
col1, col2 = "score_2", "score_1"
ttest = stats.ttest_rel(df[col1], df[col2])
result = {
    "col1": col1,
    "col2": col2,
    "ttest_stats": ttest[0],
    "ttest_pvalue": ttest[1],
    "ttest_ci_low_stats": ttest.confidence_interval(confidence_level=0.95)[0],
    "ttest_ci_high_stats": ttest.confidence_interval(confidence_level=0.95)[1],
    "ttest_ci_low": np.abs(standard_ttest_ppf(len(df))),
    "ttest_ci_high": np.abs(standard_ttest_ppf(len(df))),
    "standard_ttest_ppf": standard_ttest_ppf(len(df)),
    "acc": (df[col1] > df[col2]).mean(),
    "acc%": (df[col1] > df[col2]).mean() * 100,
}

print(result)
print("ACCURACY:", f"{result['acc%']}%")
rdf