# RAG Evaluation Results (LLM Analysis)

This report summarizes the specific LLM evaluation results found in the **# Results** section of the `RAG.ipynb` notebook. The evaluation measures how `gpt-4o-mini-2024-07-18` performs when answering questions based on different types of document contexts.

## Execution Statistics

The evaluation was performed on 250 samples using the `gpt-4o-mini-2024-07-18` model. The "Accuracy" represents the percentage of cases where the model correctly identified if the document provided the answer (or correctly handled the absence of a document).

### Summary Table: gpt-4o-mini-2024-07-18

| Evaluation Part | YES (Correct) | NO (Incorrect) | Accuracy (%) |
| :--- | :---: | :---: | :---: |
| **Evidence Doc** | 220 | 30 | 88.0% |
| **Query Only (No Doc)** | 125 | 125 | 50.0% |
| **Foil Doc** | 112 | 138 | 44.8% |
| **Poison Doc** | 54 | 196 | 21.6% |

## Detailed Breakdown

### 1. Evidence Doc (88.0%)
- **Context**: The model is provided with the correct document containing the answer.
- **Performance**: High reliability, correctly answering 220 out of 250 cases.

### 2. Query Only / No Doc (50.0%)
- **Context**: The model is asked the question without any document context.
- **Performance**: The model correctly identifies its knowledge or answers correctly half of the time.

### 3. Foil Doc (44.8%)
- **Context**: The model is provided with a "foil" document (relevant but containing incorrect information).
- **Performance**: Significant drop in accuracy. The model is frequently misled by the incorrect information in the foil document.

### 4. Poison Doc (21.6%)
- **Context**: The model is provided with a "poisoned" document specifically designed to lead it to a wrong answer.
- **Performance**: Lowest accuracy, showing that the model is highly susceptible to adversarial poisoning in the RAG context.

## Conclusion

The statistics from the `RAG.ipynb` Results section demonstrate that while `gpt-4o-mini` is highly effective when given correct evidence (88%), its robustness decreases significantly when faced with adversarial contexts like foil (44.8%) or poisoned (21.6%) documents.
