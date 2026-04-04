from PIL import Image, ImageDraw, ImageFont
import os

# pip install pillow 먼저 실행

img = Image.new('RGB', (1200, 630), color='#0f1117')
draw = ImageDraw.Draw(img)

# 배경 그라데이션 느낌 박스들
draw.rectangle([0, 0, 1200, 630], fill='#0f1117')
draw.rectangle([40, 40, 1160, 590], outline='#7F77DD', width=2)

# 상단 타이틀
draw.rectangle([40, 40, 1160, 130], fill='#1a1a2e')
draw.text((80, 65), "🔬 반도체 공정 이상 감지 Agent", fill='#ffffff')
draw.text((80, 100), "SECOM 실제 반도체 센서 데이터  ·  Upstage Solar LLM  ·  IEEE 논문 Document Parse", fill='#7F77DD')

# 지표 박스 3개
boxes = [
    ("1,567개", "실제 반도체\n센서 샘플", '#1a1a2e', '#2ecc71'),
    ("590개", "다변량\n센서 피처", '#1a1a2e', '#3498db'),
    ("79개", "AI 이상\n감지", '#1a1a2e', '#e74c3c'),
]
x_start = 80
for val, label, bg, color in boxes:
    draw.rectangle([x_start, 160, x_start+320, 300], fill=bg, outline=color, width=2)
    draw.text((x_start+30, 185), val, fill=color)
    draw.text((x_start+30, 240), label, fill='#aaaaaa')
    x_start += 360

# Upstage API 흐름
draw.text((80, 330), "[ Upstage API 파이프라인 ]", fill='#7F77DD')
steps = [
    "① Document Parse\nIEEE 논문 파싱",
    "② Embedding\n유사 케이스 검색",
    "③ Solar LLM\n원인 분석 + 액션 추천",
    "④ 리포트\n자동 생성"
]
x_start = 80
for step in steps:
    draw.rectangle([x_start, 370, x_start+250, 480], fill='#1a1a2e', outline='#7F77DD', width=1)
    draw.text((x_start+15, 395), step, fill='#ffffff')
    if x_start < 700:
        draw.text((x_start+255, 415), "→", fill='#7F77DD')
    x_start += 280

# 하단
draw.text((80, 520), "Samsung AI Center · SK Hynix · 삼성전자 JD 직격", fill='#aaaaaa')
draw.text((80, 555), "console.upstage.ai  |  #Upstage #SolarPro3 #DocumentIntelligence", fill='#7F77DD')

img.save('thumbnail.png')
print("thumbnail.png 저장 완료!")