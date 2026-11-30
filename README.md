mRNA-VIP Project

1. Project Introduction

mRNA-VIP is a student engineering project designed to demonstrate patient risk prediction, sequence attention analysis, guideline retrieval using RAG, and structured clinical safety report generation.

2. Project Modules

- Module 1: Patient Risk Prediction using Machine Learning.
- Module 2: mRNA Sequence Attention Analysis.
- Module 3: Safety Guideline Retrieval using RAG and ChromaDB.
- Module 4: Structured Clinical Safety Report Generation using Llama 3.2 and Ollama.

3. Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- PyTorch
- Matplotlib and Seaborn
- LangChain
- ChromaDB
- Pydantic
- Ollama (Llama 3.2)

4. Installation

Install the required dependencies:

pip install -r requirements.txt

Install Ollama and download the Llama 3.2 model:

ollama pull llama3.2

5. Run the Project

Run the modules in the following order:

python src/risk_model.py
python src/attention.py
python src/rag_index.py
python src/report_generator.py

Run the dashboard:

python run_dashboard.py

6. Dataset

The project uses a 500-patient dataset for patient risk prediction.
This project uses a 500-patient synthetic dataset created for educational and testing purposes. The dataset is stored locally in the data/ folder and is not uploaded to GitHub.


7. Output Files

Generated outputs include:

- Trained risk prediction model
- Attention heatmap
- RAG vector database
- Sample clinical safety report in JSON and Markdown
- Project dashboard

8. Disclaimer

This is a student engineering project and its output is not real clinical guidance.
