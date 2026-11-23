import glob
import json
import logging
import os
import threading
import time
import uuid
from typing import Dict, List, Optional, Union
from urllib.parse import urlsplit

import httpx
import uvicorn
from elevenlabs.client import ElevenLabs
from fastapi import (
    Cookie,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
)
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from pydub import AudioSegment
from starlette.background import BackgroundTask
from werkzeug.utils import secure_filename

from agents.agent_decision import forget_conversation, process_query, process_query_streaming
from config import Config
from conversation_store import conversation_store
from i18n import (
    LOCALE_COOKIE,
    SUPPORTED_LOCALES,
    normalize_locale,
    resolve_locale,
    validation_text,
)
from monitoring import get_metrics, get_recent_calls

logging.basicConfig(format='%(asctime)s - %(levelname)s - %(message)s')

# Load configuration
config = Config()


class RequestSizeLimitMiddleware:
    """Reject oversized request bodies while they are still being received."""

    def __init__(self, app, limits, rate_limited_paths):
        self.app = app
        self.limits = limits
        self.rate_limited_paths = rate_limited_paths

    async def __call__(self, scope, receive, send):
        path = scope.get("path")
        if scope["type"] == "http" and path in self.rate_limited_paths:
            try:
                enforce_rate_limit(Request(scope))
            except HTTPException as exc:
                await JSONResponse(
                    status_code=exc.status_code,
                    content={"detail": exc.detail},
                    headers=exc.headers,
                )(scope, receive, send)
                return

        limit = self.limits.get(path) if scope["type"] == "http" else None
        if limit is None:
            await self.app(scope, receive, send)
            return

        content_length = dict(scope["headers"]).get(b"content-length", b"")
        if content_length.isdigit() and int(content_length) > limit:
            await JSONResponse(status_code=413, content={"detail": "Request body is too large."})(scope, receive, send)
            return

        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise HTTPException(status_code=413, detail="Request body is too large.")
            return message

        try:
            await self.app(scope, limited_receive, send)
        except HTTPException as exc:
            if exc.status_code != 413:
                raise
            await JSONResponse(status_code=413, content={"detail": exc.detail})(scope, receive, send)


# Initialize FastAPI app
app = FastAPI(title="Multi-Agent Medical Chatbot", version="2.0")
app.add_middleware(
    RequestSizeLimitMiddleware,
    limits={
        "/chat": config.api.max_speech_text_length * 12 + 1024,
        "/upload": config.api.max_image_upload_size * 1024 * 1024 + 64 * 1024,
        "/transcribe": config.api.max_audio_upload_size * 1024 * 1024 + 64 * 1024,
        "/generate-speech": config.api.max_speech_text_length * 12 + 1024,
    },
    rate_limited_paths={"/chat", "/chat-stream", "/upload", "/transcribe", "/generate-speech"},
)

# Set up directories
UPLOAD_FOLDER = "uploads/backend"
FRONTEND_UPLOAD_FOLDER = "uploads/frontend"
SPEECH_DIR = "uploads/speech"

# Create directories if they don't exist
for directory in [UPLOAD_FOLDER, FRONTEND_UPLOAD_FOLDER, SPEECH_DIR]:
    os.makedirs(directory, exist_ok=True)

# Mount static files directory
app.mount("/data", StaticFiles(directory="data"), name="data")
app.mount("/static", StaticFiles(directory="static"), name="static")

# Set up templates
templates = Jinja2Templates(directory="templates")

# Initialize ElevenLabs client
client = ElevenLabs(
    api_key=config.speech.eleven_labs_api_key,
    timeout=30,
)

# Define allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
UPLOAD_CHUNK_SIZE = 1024 * 1024
rate_limit_state = {}
rate_limit_lock = threading.Lock()
# ponytail: per-process limiter; use shared storage when running multiple workers.

def allowed_file(filename):
    """Check if file has an allowed extension"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def enforce_rate_limit(request: Request) -> None:
    """Limit expensive public endpoints to configured requests per IP window."""
    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    window = config.api.rate_limit_window_seconds
    with rate_limit_lock:
        for expired_ip in [
            ip
            for ip, (window_start, _) in rate_limit_state.items()
            if now - window_start >= window
        ]:
            rate_limit_state.pop(expired_ip)
        window_start, request_count = rate_limit_state.get(client_ip, (now, 0))
        if request_count >= config.api.rate_limit:
            retry_after = max(1, int(window - (now - window_start)))
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Try again later.",
                headers={"Retry-After": str(retry_after)},
            )
        rate_limit_state[client_ip] = (window_start, request_count + 1)


async def save_upload_with_limit(upload: UploadFile, path: str, max_bytes: int) -> int:
    """Stream an upload to disk and reject it without buffering the whole body."""
    content_length = upload.headers.get("content-length")
    if content_length and content_length.isdigit() and int(content_length) > max_bytes:
        raise HTTPException(status_code=413, detail="Uploaded file is too large.")

    size = 0
    with open(path, "wb") as output:
        while chunk := await upload.read(UPLOAD_CHUNK_SIZE):
            size += len(chunk)
            if size > max_bytes:
                raise HTTPException(status_code=413, detail="Uploaded file is too large.")
            output.write(chunk)
    return size


def remove_file(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass

def ensure_model_credentials():
    """Reject missing or placeholder model credentials before calling the provider.
    在调用模型提供程序之前检查模型 API 凭证是否配置正确，避免缺失值或占位符值，否则抛出 HTTPException 503 错误。
    """
    api_key = os.getenv("openai_api_key", "").strip()
    if not api_key or api_key == "replace-with-your-proxy-key":
        raise HTTPException(
            status_code=503,
            detail="Model API credentials are not configured. Set openai_api_key in .env and recreate the container.",
        )

def raise_model_error(error):
    """Convert provider authentication failures into an actionable API response."""
    error_message = str(error)
    if "401" in error_message or "unauthorized" in error_message.lower():
        raise HTTPException(
            status_code=502,
            detail="The model provider rejected openai_api_key. Update .env with a valid key and recreate the container.",
        ) from error
    raise HTTPException(status_code=500, detail=error_message) from error

def cleanup_old_audio():
    """Deletes temporary speech files in the uploads/speech folder every 5 minutes."""
    while True:
        try:
            cutoff = time.time() - 300
            files = glob.glob(f"{SPEECH_DIR}/*.mp3") + glob.glob(f"{SPEECH_DIR}/*.webm")
            for file in files:
                if os.path.getmtime(file) <= cutoff:
                    remove_file(file)
            print("Cleaned up old speech files.")
        except Exception as e:
            print(f"Error during cleanup: {e}")
        time.sleep(300)  # Runs every 5 minutes

# Start background cleanup thread
cleanup_thread = threading.Thread(target=cleanup_old_audio, daemon=True)
cleanup_thread.start()

class QueryRequest(BaseModel):
    query: str
    conversation_history: List = []

class ConversationTitleRequest(BaseModel):
    title: str

class SpeechRequest(BaseModel):
    text: str
    voice_id: str = "EXAMPLE_VOICE_ID"  # Default voice ID

class LocaleRequest(BaseModel):
    locale: str

class LLMSettingsRequest(BaseModel):
    chat_model: Optional[str] = None
    openai_api_key: Optional[str] = None
    openai_base_url: Optional[str] = None
    embedding_model: Optional[str] = None
    embedding_api_key: Optional[str] = None
    embedding_base_url: Optional[str] = None
    settings_password: Optional[str] = None  # 用于验证身份


# Human validation is a follow-up to a completed diagnosis. Keep the original
# result server-side so validation cannot accidentally become a new chat query.
VALIDATION_TTL_SECONDS = 30 * 60
pending_validations: Dict[str, Dict[str, Union[str, float]]] = {}
pending_validations_lock = threading.Lock()


def extract_diagnosis(response_text: str) -> str:
    """Remove the validation instructions while preserving the diagnosis itself."""
    validation_marker = "**Human Validation Required:**"
    return response_text.split(validation_marker, 1)[0].rstrip()


def remember_pending_validation(session_id: str, response_data: Dict, response_text: str) -> Optional[str]:
    """Store a diagnosis waiting for human validation and return its task ID."""
    if "HUMAN_VALIDATION" not in (response_data.get("agent_name") or ""):
        return None

    validation_id = str(uuid.uuid4())
    with pending_validations_lock:
        now = time.time()
        expired_ids = [
            task_id
            for task_id, task in pending_validations.items()
            if task["expires_at"] <= now
        ]
        for task_id in expired_ids:
            pending_validations.pop(task_id, None)
        pending_validations[validation_id] = {
            "session_id": session_id,
            "response": extract_diagnosis(response_text),
            "expires_at": now + VALIDATION_TTL_SECONDS,
        }
    return validation_id


def consume_pending_validation(session_id: str, validation_id: str) -> str:
    """Return and remove a validation task, enforcing its session ownership."""
    with pending_validations_lock:
        validation = pending_validations.get(validation_id)
        if validation is None:
            raise HTTPException(
                status_code=404,
                detail="The validation task was not found or has already been completed.",
            )
        if validation["expires_at"] <= time.time():
            pending_validations.pop(validation_id, None)
            raise HTTPException(status_code=404, detail="The validation task has expired.")
        if validation["session_id"] != session_id:
            raise HTTPException(
                status_code=403,
                detail="This validation task does not belong to the current session.",
            )
        pending_validations.pop(validation_id)
    return validation["response"]


def set_session_cookie(response: Response, session_id: str) -> None:
    response.set_cookie(
        key="session_id",
        value=session_id,
        httponly=True,
        secure=True,
        samesite="lax",
        max_age=365 * 24 * 60 * 60,
    )


def delete_session_cookie(response: Response) -> None:
    response.delete_cookie(
        key="session_id",
        httponly=True,
        secure=True,
        samesite="lax",
    )


def set_history_cookie(response: Response, owner: str) -> None:
    response.set_cookie(
        key="history_id", value=owner, httponly=True, secure=True,
        samesite="lax", max_age=365 * 24 * 60 * 60,
    )


def request_locale(request: Request, locale_cookie: Optional[str] = None) -> str:
    """Resolve the response language: explicit choice, then browser, then English."""
    return resolve_locale(locale_cookie, request.headers.get("accept-language"))


def set_locale_cookie(response: Response, locale: str) -> None:
    """Remember an explicit language choice. Readable by JS so the UI can render it."""
    response.set_cookie(
        key=LOCALE_COOKIE,
        value=locale,
        httponly=False,
        secure=True,
        samesite="lax",
        max_age=365 * 24 * 60 * 60,
    )


@app.get("/", response_class=HTMLResponse)
async def index(request: Request, locale: Optional[str] = Cookie(None), history_id: Optional[str] = Cookie(None)):
    """Serve the page without discarding the active conversation."""
    resolved = request_locale(request, locale)
    response = templates.TemplateResponse(
        "index.html",
        {"request": request, "locale": resolved},
    )
    set_history_cookie(response, history_id or str(uuid.uuid4()))
    # Pin the resolved locale so the UI and the backend agree from the first turn.
    set_locale_cookie(response, resolved)
    return response


@app.post("/locale")
def set_locale(payload: LocaleRequest, response: Response):
    """Record an explicit language choice for later requests."""
    locale = normalize_locale(payload.locale)
    if not locale:
        raise HTTPException(
            status_code=400,
            detail=f"locale must be one of: {', '.join(SUPPORTED_LOCALES)}.",
        )
    set_locale_cookie(response, locale)
    return {"status": "success", "locale": locale}


@app.post("/conversation/clear", status_code=204)
def clear_conversation(response: Response):
    """Start a fresh conversation on the next query."""
    delete_session_cookie(response)


@app.get("/conversations")
def list_conversations(response: Response, history_id: Optional[str] = Cookie(None), session_id: Optional[str] = Cookie(None)):
    response.headers["Cache-Control"] = "no-store"
    return {"conversations": conversation_store.list(history_id) if history_id else [], "active_id": session_id}


@app.post("/conversations/{conversation_id}/open")
def open_conversation(conversation_id: str, response: Response, history_id: Optional[str] = Cookie(None)):
    if not history_id or not conversation_store.owns(history_id, conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    set_session_cookie(response, conversation_id)
    response.headers["Cache-Control"] = "no-store"
    return {"id": conversation_id, "messages": conversation_store.messages(conversation_id)}


@app.post("/conversations", status_code=201)
def create_conversation(response: Response, history_id: Optional[str] = Cookie(None)):
    owner = history_id or str(uuid.uuid4())
    conversation_id = conversation_store.create(owner)
    set_history_cookie(response, owner)
    set_session_cookie(response, conversation_id)
    response.headers["Cache-Control"] = "no-store"
    return {"id": conversation_id}


@app.patch("/conversations/{conversation_id}")
def rename_conversation(conversation_id: str, payload: ConversationTitleRequest, response: Response,
                        history_id: Optional[str] = Cookie(None)):
    title = payload.title.strip()
    if not title or len(title) > 80 or any(ord(char) < 32 for char in title):
        raise HTTPException(status_code=400, detail="Title must contain 1 to 80 characters without control characters.")
    if not history_id or not conversation_store.rename(history_id, conversation_id, title):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    response.headers["Cache-Control"] = "no-store"
    return {"id": conversation_id, "title": title}


@app.get("/conversations/{conversation_id}/export")
def export_conversation(conversation_id: str, history_id: Optional[str] = Cookie(None)):
    data = conversation_store.export(history_id, conversation_id) if history_id else None
    if data is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return Response(
        content=json.dumps(data, ensure_ascii=False, indent=2), media_type="application/json",
        headers={"Cache-Control": "no-store", "Content-Disposition": 'attachment; filename="conversation.json"'},
    )


@app.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: str, response: Response,
                        history_id: Optional[str] = Cookie(None), session_id: Optional[str] = Cookie(None)):
    if not history_id or not conversation_store.delete(history_id, conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    forget_conversation(conversation_id)
    with pending_validations_lock:
        for validation_id, validation in list(pending_validations.items()):
            if validation["session_id"] == conversation_id:
                pending_validations.pop(validation_id, None)
    if session_id == conversation_id:
        delete_session_cookie(response)


@app.get("/health")
def health_check():
    """Health check endpoint for Docker health checks"""
    api_key = os.getenv("openai_api_key", "").strip()
    model_configured = bool(api_key and api_key != "replace-with-your-proxy-key")
    return {"status": "healthy", "model_configured": model_configured}

@app.get("/metrics")
def metrics_endpoint():
    """Get agent performance metrics."""
    metrics = get_metrics()
    recent = get_recent_calls(limit=10)

    # Calculate overall stats
    total_calls = sum(m["call_count"] for m in metrics.values())
    total_failures = sum(m["failure_count"] for m in metrics.values())
    overall_failure_rate = total_failures / total_calls if total_calls > 0 else 0

    return {
        "summary": {
            "total_calls": total_calls,
            "total_failures": total_failures,
            "overall_failure_rate": round(overall_failure_rate, 4),
        },
        "by_agent": metrics,
        "recent_calls": recent,
    }

@app.post("/chat")
def chat(
    request: QueryRequest,
    http_request: Request,
    response: Response,
    session_id: Optional[str] = Cookie(None),
    locale: Optional[str] = Cookie(None),
    history_id: Optional[str] = Cookie(None),
):
    """Process user text query through the multi-agent system."""
    if len(request.query) > config.api.max_speech_text_length:
        raise HTTPException(status_code=413, detail="Query is too long.")

    resolved_locale = request_locale(http_request, locale)

    try:
        # 检查模型 API 凭证
        ensure_model_credentials()
        owner = history_id or str(uuid.uuid4())
        session_id = conversation_store.start_turn(owner, session_id, request.query)
        set_history_cookie(response, owner)
        set_session_cookie(response, session_id)
        # response_data['messages'] 是按时间顺序保存的完整对话消息列表
        # 进行查询处理
        response_data = process_query(
            request.query,
            session_id=session_id,
            locale=resolved_locale,
        )
        response_text = response_data['messages'][-1].content
        conversation_store.add_reply(session_id, response_text, response_data["agent_name"])
        
        # 构建返回结果
        result = {
            "status": "success",
            "response": response_text,
            "agent": response_data["agent_name"],
            "locale": resolved_locale,
        }

        validation_id = remember_pending_validation(session_id, response_data, response_text)
        if validation_id:
            result["validation_id"] = validation_id

        return result
    except HTTPException:
        raise
    except Exception as e:
        raise_model_error(e)

@app.get("/chat-stream")
async def chat_stream(
    query: str,
    session_id: Optional[str] = Cookie(None),
    locale: Optional[str] = Cookie(None),
    http_request: Request = None,
    history_id: Optional[str] = Cookie(None),
):
    """SSE endpoint for streaming chat responses."""
    if len(query) > config.api.max_speech_text_length:
        raise HTTPException(status_code=413, detail="Query is too long.")

    owner = history_id or str(uuid.uuid4())
    session_id = conversation_store.start_turn(owner, session_id, query)

    resolved_locale = request_locale(http_request, locale)

    async def event_stream():
        try:
            ensure_model_credentials()

            async for event in process_query_streaming(
                query,
                session_id=session_id,
                locale=resolved_locale,
            ):
                if event.get("type") == "response":
                    conversation_store.add_reply(session_id, event["content"], event.get("agent", "System"))
                # 每想出一个token，就会生成一个 event，加上yield（一道一道端），就会实时返回
                # json.dumps(event) 把 Python 里的字典格式，翻译成全世界网络通用的 JSON 文本格式。
                yield f"data: {json.dumps(event)}\n\n"

            yield f"data: {json.dumps({'type': 'done'})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    response = StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )
    set_history_cookie(response, owner)
    set_session_cookie(response, session_id)
    return response

@app.post("/upload")
async def upload_image(
    http_request: Request,
    response: Response,
    image: UploadFile = File(...),
    text: str = Form(""),
    session_id: Optional[str] = Cookie(None),
    locale: Optional[str] = Cookie(None),
    history_id: Optional[str] = Cookie(None),
):
    """Process medical image uploads with optional text input."""
    if len(text) > config.api.max_speech_text_length:
        raise HTTPException(status_code=413, detail="Text is too long.")

    # Validate file type
    if not allowed_file(image.filename):
        return JSONResponse(
            status_code=400, 
            content={
                "status": "error",
                "agent": "System",
                "response": "Unsupported file type. Allowed formats: PNG, JPG, JPEG"
            }
        )
    
    ensure_model_credentials()

    resolved_locale = request_locale(http_request, locale)

    # Save file securely
    request_id = str(uuid.uuid4())
    filename = secure_filename(f"{request_id}_{image.filename}")
    file_path = os.path.join(UPLOAD_FOLDER, filename)
    try:
        await save_upload_with_limit(
            image,
            file_path,
            config.api.max_image_upload_size * 1024 * 1024,
        )
        owner = history_id or str(uuid.uuid4())
        image_note = "[已上传医学图片]" if resolved_locale == "zh" else "[Medical image uploaded]"
        session_id = conversation_store.start_turn(owner, session_id, f"{text}\n{image_note}".strip())
        set_history_cookie(response, owner)
        set_session_cookie(response, session_id)
        query = {"text": text, "image": file_path}
        response_data = process_query(
            query,
            session_id=session_id,
            locale=resolved_locale,
        )
        response_text = response_data['messages'][-1].content
        conversation_store.add_reply(session_id, response_text, response_data["agent_name"])

        result = {
            "status": "success",
            "response": response_text,
            "agent": response_data["agent_name"],
            "locale": resolved_locale,
        }

        validation_id = remember_pending_validation(session_id, response_data, response_text)
        if validation_id:
            result["validation_id"] = validation_id
        
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise_model_error(e)
    finally:
        remove_file(file_path)

@app.post("/validate")
def validate_medical_output(
    http_request: Request,
    response: Response,
    validation_result: str = Form(...),
    validation_id: str = Form(...),
    comments: Optional[str] = Form(None),
    session_id: Optional[str] = Cookie(None),
    locale: Optional[str] = Cookie(None),
):
    """Handle human validation for medical AI outputs."""
    # A validation task must be created by /chat or /upload first.
    if not session_id:
        raise HTTPException(status_code=400, detail="No active session is available for this validation task.")

    normalized_result = validation_result.strip().lower()
    if normalized_result not in {"yes", "no"}:
        raise HTTPException(status_code=400, detail="validation_result must be either 'yes' or 'no'.")

    resolved_locale = request_locale(http_request, locale)

    try:
        # Set session cookie
        set_session_cookie(response, session_id)

        original_response = consume_pending_validation(session_id, validation_id)

        if normalized_result == 'yes':
            return {
                "status": "validated",
                "message": validation_text("confirmed", resolved_locale),
                "response": original_response,
                "locale": resolved_locale,
            }
        else:
            doctor_comments = (
                comments.strip()
                if comments and comments.strip()
                else validation_text("no_comments", resolved_locale)
            )
            return {
                "status": "rejected",
                "message": validation_text(
                    "rejected", resolved_locale, comments=doctor_comments
                ),
                "locale": resolved_locale,
            }
    except HTTPException:
        raise
    except Exception as e:
        raise_model_error(e)

@app.post("/transcribe")
async def transcribe_audio(
    audio: UploadFile = File(...),
):
    """Endpoint to transcribe speech using ElevenLabs API"""
    if not audio.filename:
        return JSONResponse(
            status_code=400,
            content={"error": "No audio file selected"}
        )
    
    temp_audio = f"./{SPEECH_DIR}/speech_{uuid.uuid4()}.webm"
    mp3_path = f"./{SPEECH_DIR}/speech_{uuid.uuid4()}.mp3"
    try:
        file_size = await save_upload_with_limit(
            audio,
            temp_audio,
            config.api.max_audio_upload_size * 1024 * 1024,
        )
        if file_size == 0:
            return JSONResponse(status_code=400, content={"error": "Received empty audio file"})

        try:
            audio = AudioSegment.from_file(temp_audio)
            audio.export(mp3_path, format="mp3")

            with open(mp3_path, "rb") as mp3_file:
                audio_data = mp3_file.read()

            transcription = client.speech_to_text.convert(
                file=audio_data,
                model_id="scribe_v1",
                tag_audio_events=True,
                language_code="eng",
                diarize=True,
            )
            
            if transcription.text:
                return {"transcript": transcription.text}
            else:
                return JSONResponse(
                    status_code=500,
                    content={"error": f"API error: {transcription}", "details": transcription.text}
                )

        except Exception as e:
            print(f"Error processing audio: {str(e)}")
            return JSONResponse(
                status_code=500,
                content={"error": f"Error processing audio: {str(e)}"}
            )
                
    except HTTPException:
        raise
    except Exception as e:
        print(f"Transcription error: {str(e)}")
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )
    finally:
        for path in (temp_audio, mp3_path):
            remove_file(path)

@app.post("/generate-speech")
async def generate_speech(
    request: SpeechRequest,
):
    """Endpoint to generate speech using ElevenLabs API"""
    temp_audio_path = None
    try:
        text = request.text
        selected_voice_id = request.voice_id
        
        if not text:
            return JSONResponse(
                status_code=400,
                content={"error": "Text is required"}
            )
        if len(text) > config.api.max_speech_text_length:
            return JSONResponse(
                status_code=413,
                content={"error": f"Text exceeds {config.api.max_speech_text_length} characters"},
            )
        
        # Define API request to ElevenLabs
        elevenlabs_url = f"https://api.elevenlabs.io/v1/text-to-speech/{selected_voice_id}/stream"
        headers = {
            "Accept": "audio/mpeg",
            "Content-Type": "application/json",
            "xi-api-key": config.speech.eleven_labs_api_key
        }
        payload = {
            "text": text,
            "model_id": "eleven_monolingual_v1",
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.5
            }
        }

        temp_audio_path = f"./{SPEECH_DIR}/{uuid.uuid4()}.mp3"
        audio_size = 0
        async with httpx.AsyncClient(timeout=30) as http_client:
            async with http_client.stream(
                "POST",
                elevenlabs_url,
                headers=headers,
                json=payload,
            ) as response:
                if response.status_code != 200:
                    return JSONResponse(
                        status_code=500,
                        content={"error": f"Failed to generate speech, status: {response.status_code}"},
                    )

                with open(temp_audio_path, "wb") as output:
                    async for chunk in response.aiter_bytes():
                        audio_size += len(chunk)
                        if audio_size > config.api.max_audio_upload_size * 1024 * 1024:
                            raise HTTPException(status_code=502, detail="Generated audio is too large.")
                        output.write(chunk)

        # Return the generated audio file
        return FileResponse(
            path=temp_audio_path,
            media_type="audio/mpeg",
            filename="generated_speech.mp3",
            background=BackgroundTask(remove_file, temp_audio_path),
        )

    except HTTPException:
        if temp_audio_path:
            remove_file(temp_audio_path)
        raise
    except Exception as e:
        if temp_audio_path:
            remove_file(temp_audio_path)
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )

# Add exception handler for request entity too large
@app.exception_handler(413)
async def request_entity_too_large(request, exc):
    return JSONResponse(
        status_code=413,
        content={
            "status": "error",
            "agent": "System",
            "response": getattr(exc, "detail", "Uploaded file is too large."),
        }
    )

@app.get("/api/settings")
def get_settings(settings_password: Optional[str] = None):
    """Get current LLM settings (masked API keys for security)."""
    from config import get_runtime_config

    # 可选的密码保护
    required_password = os.getenv("SETTINGS_PASSWORD")
    if required_password and settings_password != required_password:
        raise HTTPException(status_code=403, detail="Invalid settings password")

    return {
        "chat_model": get_runtime_config("chat_model", "[特价Pro]gpt-5.6-luna"),
        "openai_base_url": get_runtime_config("openai_base_url", "https://hk.chenmoai.cn/v1"),
        "openai_api_key_masked": "***" + (get_runtime_config("openai_api_key") or "")[-4:],
        "embedding_model": get_runtime_config("embedding_model", "qwen3.7-text-embedding"),
        "embedding_base_url": get_runtime_config("embedding_base_url", get_runtime_config("openai_base_url", "https://hk.chenmoai.cn/v1")),
        "embedding_api_key_masked": "***" + (get_runtime_config("embedding_api_key") or get_runtime_config("openai_api_key") or "")[-4:],
    }

@app.post("/api/settings")
def update_settings(settings: LLMSettingsRequest):
    """Update LLM settings at runtime. Requires SETTINGS_PASSWORD if configured."""
    from config import set_runtime_config

    # 可选的密码保护
    required_password = os.getenv("SETTINGS_PASSWORD")
    if required_password and settings.settings_password != required_password:
        raise HTTPException(status_code=403, detail="Invalid settings password")

    # 只更新非空字段
    if settings.chat_model:
        print(f"[Settings] Updating chat_model to: {settings.chat_model}")
        set_runtime_config("chat_model", settings.chat_model)
    if settings.openai_api_key:
        print("[Settings] Updating openai_api_key")
        set_runtime_config("openai_api_key", settings.openai_api_key)
    if settings.openai_base_url:
        print(f"[Settings] Updating openai_base_url to: {settings.openai_base_url}")
        set_runtime_config("openai_base_url", settings.openai_base_url)
    if settings.embedding_model:
        print(f"[Settings] Updating embedding_model to: {settings.embedding_model}")
        set_runtime_config("embedding_model", settings.embedding_model)
    if settings.embedding_api_key:
        print("[Settings] Updating embedding_api_key")
        set_runtime_config("embedding_api_key", settings.embedding_api_key)
    if settings.embedding_base_url:
        print(f"[Settings] Updating embedding_base_url to: {settings.embedding_base_url}")
        set_runtime_config("embedding_base_url", settings.embedding_base_url)

    return {"status": "updated", "message": "Settings updated successfully. Changes will apply to new requests."}

@app.post("/api/settings/reset")
def reset_settings(settings_password: Optional[str] = None):
    """Clear all runtime overrides, reverting to .env values."""
    from config import clear_runtime_overrides

    required_password = os.getenv("SETTINGS_PASSWORD")
    if required_password and settings_password != required_password:
        raise HTTPException(status_code=403, detail="Invalid settings password")

    clear_runtime_overrides()
    print("[Settings] All runtime overrides cleared, using .env values")
    return {"status": "reset", "message": "All settings reset to .env defaults."}

@app.get("/api/models")
def list_models(base_url: Optional[str] = None, api_key: Optional[str] = None, settings_password: Optional[str] = None):
    """Fetch available models from the OpenAI-compatible API."""
    import requests

    from config import get_runtime_config

    required_password = os.getenv("SETTINGS_PASSWORD")
    if required_password and settings_password != required_password:
        raise HTTPException(status_code=403, detail="Invalid settings password")

    # Use provided values or fall back to current config
    # Preserve provider-specific prefixes such as Ark's /api/v3.
    url = (base_url or get_runtime_config("openai_base_url", "https://hk.chenmoai.cn/v1")).rstrip("/")
    if not urlsplit(url).path:
        url += "/v1"
    key = api_key or get_runtime_config("openai_api_key")

    if not key:
        raise HTTPException(status_code=400, detail="API key not configured")

    try:
        response = requests.get(
            f"{url}/models",
            headers={"Authorization": f"Bearer {key}"},
            timeout=10
        )
        response.raise_for_status()
        data = response.json()

        # Extract model IDs from the response
        models = []
        if "data" in data and isinstance(data["data"], list):
            models = [m.get("id") for m in data["data"] if m.get("id")]

        return {"status": "success", "models": models}
    except requests.exceptions.RequestException as e:
        print(f"[Models] Failed to fetch models: {e}")
        raise HTTPException(status_code=502, detail=f"Failed to fetch models: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(app, host=config.api.host, port=config.api.port, reload=True)
