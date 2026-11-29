# RAG Retrieval Results
What are the storagge requirements?
Top Result: Note to Students | Latency: 0.0272sec

What is the dosing guidance doses
Top Result: 2.2 age-Banded reference doses | Latency: 0.014 sec

What are the contraindications?
Top results: 3.1 Absolute Contraindications | Latency: 0.0159 sec

What adverse events should be documented
top result: 4.1 Reporting Thresholds | Latency: 0.016 sec

What should be done after an adverse reaction?
Top results: 3.3 Standard Warnings | latency: 0.0118 sec

## Chunk Size and Overlap Explanation

Chunk size is set to 500 characters and overlap is set to 50 characters.
Chunk size divides the guideline document into smaller parts so that relevant information can be retrieved easily.
Overlap keeps some repeated text between consecutive chunks. It helps avoid losing important information at chunk boundaries.

## Retrieval Failure Case

Question: What are the storage requirements?
Retrieved Result: Note to Students
Expected Result: Storage and Handling Requirements
Possible Reason: The embedding similarity search may have ranked an irrelevant chunk higher than the correct storage section.