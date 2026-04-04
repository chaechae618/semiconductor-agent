import os
import requests
import numpy as np
from dotenv import load_dotenv

load_dotenv()
UPSTAGE_API_KEY = os.getenv("UPSTAGE_API_KEY")

CASE_DB = [
    {
        "id": 1,
        "description": "챔버 온도 드리프트 발생, 센서 3번 이상",
        "yield_drop": "94% → 78%",
        "action": "즉시 챔버 클리닝 및 온도 캘리브레이션 실시"
    },
    {
        "id": 2,
        "description": "가스 유량 불안정, 압력 센서 이상",
        "yield_drop": "91% → 83%",
        "action": "가스 라인 점검 및 MFC 교체"
    },
    {
        "id": 3,
        "description": "다수 센서 동시 이상, 장비 전반 불안정",
        "yield_drop": "89% → 61%",
        "action": "장비 전면 PM 실시 및 Lot 보류"
    }
]

def parse_paper_with_document_parse(pdf_path):
    """Upstage Document Parse로 IEEE 논문 파싱"""
    print(f"  [Document Parse] {pdf_path} 파싱 중...")
    
    with open(pdf_path, "rb") as f:
        response = requests.post(
            "https://api.upstage.ai/v1/document-ai/document-parse",
            headers={"Authorization": f"Bearer {UPSTAGE_API_KEY}"},
            files={"document": f},
            data={"model": "document-parse", "output_formats": '["text"]'}
        )
    
    if response.status_code != 200:
        print(f"  [Document Parse] 오류: {response.text}")
        return ""
    
    result = response.json()
    text = result.get("content", {}).get("text", "")
    print(f"  [Document Parse] 파싱 완료 - {len(text)}자 추출")
    return text

def extract_domain_knowledge(paper_text):
    """파싱된 논문에서 핵심 도메인 지식 추출"""
    # 논문 텍스트를 청크로 나눠서 핵심 내용만 추출
    # 앞부분 3000자 (abstract + intro) 가 핵심
    domain_knowledge = paper_text[:3000] if len(paper_text) > 3000 else paper_text
    return domain_knowledge

def get_embedding(text):
    response = requests.post(
        "https://api.upstage.ai/v1/solar/embeddings",
        headers={"Authorization": f"Bearer {UPSTAGE_API_KEY}"},
        json={"input": text[:2000], "model": "embedding-query"}
    )
    return response.json()["data"][0]["embedding"]

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def search_similar_case(anomaly_description, domain_knowledge=""):
    query_embedding = get_embedding(anomaly_description)
    
    best_score = -1
    best_case = None
    
    for case in CASE_DB:
        case_embedding = get_embedding(case["description"])
        score = cosine_similarity(query_embedding, case_embedding)
        if score > best_score:
            best_score = score
            best_case = case
    
    print(f"  유사 케이스 발견 (유사도: {best_score:.3f})")
    print(f"  과거 사례: {best_case['description']}")
    print(f"  수율 변화: {best_case['yield_drop']}")
    
    return best_case, domain_knowledge

if __name__ == "__main__":
    paper_text = parse_paper_with_document_parse("data/paper1_anomaly.pdf")
    domain_knowledge = extract_domain_knowledge(paper_text)
    print("\n[추출된 도메인 지식 앞부분]")
    print(domain_knowledge[:500])