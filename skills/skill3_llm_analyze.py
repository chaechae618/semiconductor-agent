import os
import requests
from dotenv import load_dotenv

load_dotenv()
UPSTAGE_API_KEY = os.getenv("UPSTAGE_API_KEY")

def analyze_with_llm(anomaly_indices, similar_case, domain_knowledge=""):
    prompt = f"""
당신은 반도체 공정 전문 AI 엔지니어입니다.

[IEEE 논문 기반 도메인 지식]
{domain_knowledge[:1000] if domain_knowledge else "논문 정보 없음"}

[이상 감지 정보]
- 이상 감지된 샘플 인덱스: {list(anomaly_indices[:5])}
- 이상 감지 총 개수: {len(anomaly_indices)}개

[과거 유사 케이스]
- 사례 설명: {similar_case['description']}
- 수율 변화: {similar_case['yield_drop']}
- 당시 조치: {similar_case['action']}

위 정보를 바탕으로 다음을 분석해주세요:
1. 예상 원인 (한 줄 요약)
2. 수율 위험도 (High / Medium / Low)
3. 즉시 권장 액션 3가지
4. 추가 모니터링 포인트
"""

    response = requests.post(
        "https://api.upstage.ai/v1/solar/chat/completions",
        headers={"Authorization": f"Bearer {UPSTAGE_API_KEY}"},
        json={
            "model": "solar-pro",
            "messages": [{"role": "user", "content": prompt}]
        }
    )
    
    result = response.json()["choices"][0]["message"]["content"]
    print("\n=== Solar LLM 분석 결과 ===")
    print(result)
    return result

if __name__ == "__main__":
    print("skill3 로드 완료")