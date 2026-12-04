# Fridge Recipe AI Server (Port 8001)

## 1. 환경 설정 (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

## 2. API 키 설정
cp .env.example .env
# .env 파일 내부에 실제 GEMINI_API_KEY 입력

## 3. 서버 실행
python -m uvicorn app.main:app --host 127.0.0.1 --port 8001 --reload