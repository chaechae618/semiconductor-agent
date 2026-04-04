from datetime import datetime

def generate_report(anomaly_indices, similar_case, llm_analysis):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    report = f"""
========================================
  반도체 공정 이상 감지 리포트
  생성 시각: {now}
========================================

[이상 감지 요약]
- 감지된 이상 샘플 수: {len(anomaly_indices)}개
- 대표 이상 인덱스: {list(anomaly_indices[:5])}

[유사 과거 케이스]
- 사례: {similar_case['description']}
- 수율 변화: {similar_case['yield_drop']}
- 과거 조치: {similar_case['action']}

[AI 분석 결과]
{llm_analysis}

========================================
  본 리포트는 Upstage Solar LLM이 생성했습니다.
========================================
"""
    
    filename = f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(report)
    
    print(f"리포트 저장 완료: {filename}")
    return report

if __name__ == "__main__":
    print("skill4 : 리포트 생성 모듈 로드 완료")