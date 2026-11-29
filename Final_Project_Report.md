1. Executive Summary

The mRNA-VIP project is designed to demonstrate an integrated pipline combining machine learning, self-attention, Retrieval-Augmented Genaration(RAG), and LLM-based report generation. The system uses a risk classification model to assess patient risk, a self-attention modele to visualize attention weights, and a RAG module to retrieve relevants, safety guideline information. The  retrieved information is intended to support the generation of a structured ClinicalSafetyReport using an LLM. The project also incudes a dashboard to present the classifier performance, attention heatmap, and pipeline latency results.

2. Architecture Diagram
[Patient Records CSV]
          |
          v
[Module 1: Data Cleaning + ML Risk Classifier]
          |
          |--> risk_label, risk_probability
          v
[Module 2: mRNA Sequence Self-Attention Engine]
          |
          |--> attention_weights.png
          v
[Module 3: Regulatory RAG Index (ChromaDB)]
          |
          |--> relevant_guideline_chunks
          v
[Module 4: LLM Structured Report Generator]
          |
          |--> ClinicalSafetyReport (JSON)
          v
[Module 5: Dashboard + Portfolio Report]

3. Module 1 Results — ML Risk Classifier

3.1 Classifier Performance Metrics

Metric| Class 0| Class 1
Precision| 0.63| 0.62
Recall| 0.65| 0.61
F1-score| 0.64| 0.62
Support| 51| 49

Accuracy: 0.63 (63%)

Macro Average F1-score: 0.63

Weighted Average F1-score: 0.63

3.2 Confusion Matrix

Actual / Predicted| Class 0| Class 1
Class 0| 33| 18
Class 1| 19| 30

3.3 Results Interpretation

The classifier achieved an overall accuracy of 63% on the test dataset of 100 records. It correctly classified 33 Class 0 cases and 30 Class 1 cases. The results show that the model can identify both classes, but there is room for improvement in its prediction performance.

4. Module 2 Results — Self-Attention

### 4.1 Attention Heatmap

![mRNA Self-Attention Heatmap](outputs/figures/attention_heatmap.png)

### 4.2 Explanation

The attention heatmap visualizes the self-attention weights calculated for the mRNA sequence. The rows and columns represent sequence positions. Brighter areas indicate stronger attention weights, while darker areas indicate weaker attention weights. This visualization helps understand how different nucleotide positions attend to one another in the sequence.

5. Module 3 Results — RAG Retrieval

5.1 Sample Retrieval Queries and Retrieved Chunks

Sample Query| Retrieved Guideline Chunk| Latency
What are the storage requirements?| Note to Students| 0.0272 sec
What is the dosing guidance doses?| 2.2 Age-Banded Reference Doses| 0.014 sec
What are the contraindications?| 3.1 Absolute Contraindications| 0.0159 sec
What adverse events should be documented?| 4.1 Reporting Thresholds| 0.016 sec
What should be done after an adverse reaction?| 3.3 Standard Warnings| 0.0118 sec

5.2 Chunk Size and Overlap

The chunk size is set to 500 characters and the overlap is set to 50 characters. Chunking divides the guideline document into smaller parts, while overlap keeps repeated text between consecutive chunks to help avoid losing important information at chunk boundaries.

5.3 Retrieval Quality

The retrieval results show that relevant guideline sections were retrieved for several queries. However, a retrieval failure was observed for the storage requirements query. The system retrieved "Note to Students" instead of the expected "Storage and Handling Requirements" section. This indicates that embedding similarity search may sometimes rank an irrelevant chunk higher than the correct section.

6. Module 4 Results — LLM Structured Report Generation

6.1 ClinicalSafetyReport JSON Output

The Module 4 report generator uses the Llama 3.2 model through LangChain and Ollama to generate a structured ClinicalSafetyReport.

The generated report is saved in JSON format at:

"outputs/reports/sample_report.json"

6.2 Report Fields

The ClinicalSafetyReport contains five fields:

1. Eligible_For_Vaccine
2. Recommended_Dose_mg
3. Reasoning_Steps
4. FDA_Safety_Warnings_Cited
5. Disclaimer

6.3 Grounding in Modules 1 and 3

The report combines the risk classification output from Module 1 and relevant guideline chunks retrieved by Module 3. These inputs provide the factual grounding for the generated report.

The LLM implementation uses Llama 3.2 through Ollama instead of the OpenAI model shown in the original PDF.

{
  "Eligible_For_Vaccine": false,
  "Recommended_Dose_mg": null,
  "Reasoning_Steps": [
    "Patient has 2 pre-existing conditions, which may impact vaccine efficacy or safety.",
    "Predicted risk label is High with a probability of 0.82, indicating a high risk of adverse events.",
    "Guideline excerpt states that doses above 100mcg require secondary clinician review."
  ],
  "FDA_Safety_Warnings_Cited": [
    "Doses above 100mcg require secondary clinician review."
  ],
  "Disclaimer": "Student engineering project output — not real clinical guidance."
}

7. Dashboard

Project Dashboard mein teen results ko graph ke through dikhaya gaya hai:

1. ROC Curve – Model ki performance dikhata hai.
2. Attention Heatmap – Attention weights dikhata hai.
3. Latency Comparison – RAG query aur LLM report generate hone ka samay dikhata hai.

7.1 Dashboard Output

"Project Dashboard" (outputs/figures/dashboard.png)

8. Limitations & Future Work

8.1 Limitations

1. Limited Dataset: The model was trained on a limited dataset of 500 patient records. A larger dataset may improve model performance.

2. Limited Guidelines: The RAG system uses a limited set of safety guidelines. Adding more verified guidelines may improve retrieval quality.

3. Local LLM: The project uses Llama 3.2 through Ollama. Its generated reports may sometimes require better validation and evaluation.

8.2 Future Work

1. Use a larger and more diverse dataset to improve model performance.
2. Add more verified safety guidelines to the RAG system.
3. Evaluate the LLM with more test cases and improve report validation.

Disclaimer: This is a student engineering project and not real clinical guidance.

9. Reproduction Instructions

Follow these steps to run the project:

Step 1: Clone the Project

Download or clone the project repository.

Step 2: Install Dependencies

Install the required Python packages:

pip install -r requirements.txt

Step 3: Run Module 1 – Risk Model

python src/risk_model.py

Step 4: Run Module 2 – Attention Model

Run the attention module to generate the attention heatmap.

Step 5: Run Module 3 – RAG Index

Run the RAG indexing module to create the guideline vector database.

Step 6: Run Module 4 – Report Generator

Run the report generator using Ollama and the Llama 3.2 model.

Step 7: Run Dashboard

python src/dashboard.py

Step 8: Check Outputs

Check the generated model, attention heatmap, reports, and dashboard in the outputs folder.
