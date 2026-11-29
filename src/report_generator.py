import time
import json
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from schemas import ClinicalSafetyReport

SYSTEM_PROMPT = '''You are a clinical safety reporting assistant for a student
engineering project. You must ONLY use the risk score and guideline excerpts
provided below. Never invent clinical facts. Never recommend a dose outside
the bounds stated in the guideline excerpts. If information is insufficient,
default to NOT eligible and explain why. Always include the disclaimer field.'''


def generate_report(risk_label: str, risk_probability: float,
                    guideline_chunks: list[str], patient_summary: str) -> ClinicalSafetyReport:

    parser = PydanticOutputParser(pydantic_object=ClinicalSafetyReport)

    prompt = ChatPromptTemplate.from_messages([
        ('system', SYSTEM_PROMPT + '\n{format_instructions}'),
        ('user',
         'Patient summary: {patient_summary}\n'
         'Predicted risk label: {risk_label} (probability {risk_probability:.2f})\n'
         'Relevant guideline excerpts:\n{guidelines}\n\n'
         'Generate the structured clinical safety report now.'),
    ])

    llm = ChatOllama(model='llama3.2', temperature=0)
    chain = prompt | llm | parser
    start_time = time.perf_counter()
    result = chain.invoke({
        'patient_summary': patient_summary,
        'risk_label': risk_label,
        'risk_probability': risk_probability,
        'guidelines': '\n---\n'.join(guideline_chunks),
        'format_instructions': parser.get_format_instructions(),
    })
    llm_latency = time.perf_counter() - start_time
    with open("outputs/report_latency.json", "w") as f:
        json.dump({"llm_report_generation": llm_latency}, f, indent=2)
    return result


if __name__ == '__main__':
    report = generate_report(
        risk_label='High',
        risk_probability=0.82,
        guideline_chunks=['Doses above 100mcg require secondary clinician review...'],
        patient_summary='58-year-old, 2 pre-existing conditions, candidate dose 120mcg',
    )
    with open('outputs/reports/sample_report.json', 'w') as f:
        json.dump(report.model_dump(), f, indent=2)
        print(report.model_dump_json(indent=2))

    with open('outputs/reports/sample_report.md', 'w', encoding='utf-8') as f:
        f.write("# Clinical Safety Report\n\n")
        f.write(report.model_dump_json(indent=2))