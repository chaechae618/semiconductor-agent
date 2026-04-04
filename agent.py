import os
from dotenv import load_dotenv
from skills.skill1_anomaly_detect import load_secom_data, detect_anomaly
from skills.skill2_rag_search import parse_paper_with_document_parse, extract_domain_knowledge, search_similar_case
from skills.skill3_llm_analyze import analyze_with_llm
from skills.skill4_report import generate_report

load_dotenv()

def run_agent():
    print("=" * 50)
    print("반도체 공정 이상 감지 Agent 시작")
    print("=" * 50)

    # Skill 1: 이상 감지
    print("\n[Skill 1] 센서 데이터 로드 및 이상 감지 중...")
    df, labels = load_secom_data()
    anomaly_indices, df = detect_anomaly(df)

    # Skill 2-1: Document Parse로 논문 파싱
    print("\n[Skill 2-1] IEEE 논문 Document Parse 파싱 중...")
    paper_text = parse_paper_with_document_parse("data/paper1_anomaly.pdf")
    domain_knowledge = extract_domain_knowledge(paper_text)

    # Skill 2-2: 유사 케이스 RAG 검색
    print("\n[Skill 2-2] 유사 과거 케이스 검색 중...")
    anomaly_description = f"다수 센서 이상 감지, 총 {len(anomaly_indices)}개 샘플"
    similar_case, domain_knowledge = search_similar_case(anomaly_description, domain_knowledge)

    # Skill 3: LLM 분석
    print("\n[Skill 3] Solar LLM 원인 분석 중...")
    llm_analysis = analyze_with_llm(anomaly_indices, similar_case, domain_knowledge)

    # Skill 4: 리포트 생성
    print("\n[Skill 4] 리포트 생성 중...")
    generate_report(anomaly_indices, similar_case, llm_analysis)

    print("\n Agent 실행 완료!")

if __name__ == "__main__":
    run_agent()