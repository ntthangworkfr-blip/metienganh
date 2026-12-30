import os
import re
import json
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai
from youtube_transcript_api import YouTubeTranscriptApi
import trafilatura

app = FastAPI(title="metienganh AI Backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


class LessonRequest(BaseModel):
    url: Optional[str] = ""
    text: Optional[str] = ""
    level: str = "A1"
    program: str = "THPT"


def extract_youtube_id(url: str) -> Optional[str]:
    match = re.search(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{11})", url)
    return match.group(1) if match else None


def fetch_source_text(url: str, raw_text: str) -> str:
    if raw_text and len(raw_text.strip()) >= 20:
        return raw_text.strip()[:8000]

    if url:
        yt_id = extract_youtube_id(url)
        if yt_id:
            try:
                transcript = YouTubeTranscriptApi.get_transcript(
                    yt_id, languages=["en", "en-US", "en-GB"]
                )
                return " ".join([item["text"] for item in transcript])[:8000]
            except Exception:
                pass

        try:
            downloaded = trafilatura.fetch_url(url)
            if downloaded:
                extracted = trafilatura.extract(downloaded)
                if extracted:
                    return extracted[:8000]
        except Exception:
            pass

    return raw_text.strip() or f"Source URL: {url}"


@app.get("/")
def health_check():
    return {
        "status": "ok",
        "service": "metienganh AI Backend",
        "gemini_configured": bool(GEMINI_API_KEY),
    }


@app.post("/api/create-lesson")
async def create_lesson(req: LessonRequest):
    if not client:
        raise HTTPException(
            status_code=500,
            detail="Chưa cấu hình biến môi trường GEMINI_API_KEY trên máy chủ.",
        )

    source_content = fetch_source_text(req.url or "", req.text or "")

    prompt = f"""
Bạn là chuyên gia biên soạn bài học tiếng Anh cho học sinh/sinh viên Việt Nam.
Dựa vào NỘI DUNG GỐC dưới đây, hãy tạo trọn bộ bài học chuẩn cấp độ {req.level} (chương trình {req.program}) để đổ đầy cả 8 mục: Học qua gõ câu, Từ vựng, Ngữ pháp, Từ điển, Phát âm, Đọc & dịch, Video luyện tập (nghe điền từ), Ôn tập & Quiz.

NỘI DUNG GỐC:
{source_content}

YÊU CẦU: Chỉ trả về DUY NHẤT 1 đối tượng JSON hợp lệ (không bọc markdown ```json), đúng cấu trúc sau:
{{
  "title": "Tiêu đề bài học tiếng Việt ngắn gọn",
  "level": "{req.level}",
  "program": "{req.program}",
  "description": "Mô tả ngắn 1 câu về bài học (không chèn đường dẫn URL)",
  "typingSentences": [
    {{"en": "Câu tiếng Anh ngắn gọn từ bài.", "vi": "Nghĩa tiếng Việt.", "hint": "2-3 từ đầu..."}}
  ],
  "flashcards": [
    {{"word": "Word", "ipa": "/.../", "pos": "noun", "meaning": "Nghĩa tiếng Việt", "example": "Ví dụ tiếng Anh."}}
  ],
  "grammar": [
    {{"title": "Tên cấu trúc", "formula": "S + V + ...", "explanation": "Giải thích ngắn.", "examples": ["Ví dụ 1", "Ví dụ 2"]}}
  ],
  "listening": {{
    "fullText": "Đoạn văn ngắn 2-3 câu để nghe.",
    "blankText": "Đoạn văn có chỗ trống _______ để điền.",
    "missingWord": "tu_can_dien"
  }},
  "speaking": ["Câu 1", "Câu 2", "Câu 3"],
  "reading": {{"en": "Đoạn đọc tiếng Anh.", "vi": "Bản dịch tiếng Việt."}},
  "writing": {{"prompt": "Đề bài viết 2-3 câu bằng tiếng Việt."}},
  "quiz": [
    {{"question": "Câu hỏi?", "options": ["A", "B", "C", "D"], "correctIndex": 0, "explanation": "Giải thích."}}
  ]
}}
"""
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        raw = response.text.strip()
        raw = re.sub(r"^```json\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
        lesson_data = json.loads(raw)
        return {"lesson": lesson_data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi AI tạo bài học: {str(e)}")