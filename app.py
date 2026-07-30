import os
import uuid
from typing import Dict, Union, Optional, List
import glob
import threading
import time

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request, Response, Cookie
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from starlette.background import BackgroundTask

import uvicorn
import httpx
from werkzeug.utils import secure_filename
from pydub import AudioSegment
from elevenlabs.client import ElevenLabs

from config import Config
from agents.agent_decision import process_query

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
    rate_limited_paths={"/chat", "/upload", "/transcribe", "/generate-speech"},
)

# Set up directories
UPLOAD_FOLDER = "uploads/backend"
FRONTEND_UPLOAD_FOLDER = "uploads/frontend"
SKIN_LESION_OUTPUT = config.medical_cv.skin_lesion_segmentation_output_dir
SPEECH_DIR = "uploads/speech"

# Create directories if they don't exist
for directory in [UPLOAD_FOLDER, FRONTEND_UPLOAD_FOLDER, SKIN_LESION_OUTPUT, SPEECH_DIR]:
    os.makedirs(directory, exist_ok=True)

# Mount static files directory
app.mount("/data", StaticFiles(directory="data"), name="data")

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

class SpeechRequest(BaseModel):
    text: str
    voice_id: str = "EXAMPLE_VOICE_ID"  # Default voice ID


# Human validation is a follow-up to a completed diagnosis. Keep the original
# result server-side so validation cannot accidentally become a new chat query.
VALIDATION_TTL_SECONDS = 30 * 60
pending_validations: Dict[str, Dict[str, Union[str, float]]] = {}
pending_validations_lock = threading.Lock()
pending_result_images: Dict[str, Dict[str, Union[str, float]]] = {}
pending_result_images_lock = threading.Lock()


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
    )


def delete_session_cookie(response: Response) -> None:
    response.delete_cookie(
        key="session_id",
        httponly=True,
        secure=True,
        samesite="lax",
    )


def remember_result_image(session_id: str, response_data: Dict) -> Optional[str]:
    """Register a generated image for session-scoped retrieval."""
    result_path = response_data.get("result_image")
    if not result_path:
        return None

    output_dir = os.path.abspath(SKIN_LESION_OUTPUT)
    result_path = os.path.abspath(result_path)
    if os.path.dirname(result_path) != output_dir or not os.path.isfile(result_path):
        return None

    result_id = str(uuid.uuid4())
    with pending_result_images_lock:
        now = time.time()
        expired = [
            image_id
            for image_id, image in pending_result_images.items()
            if image["expires_at"] <= now
        ]
        for image_id in expired:
            expired_image = pending_result_images.pop(image_id)
            try:
                os.remove(expired_image["path"])
            except FileNotFoundError:
                pass
        pending_result_images[result_id] = {
            "session_id": session_id,
            "path": result_path,
            "expires_at": now + VALIDATION_TTL_SECONDS,
        }
    return f"/result-images/{result_id}"


@app.get("/result-images/{result_id}")
def get_result_image(result_id: str, session_id: Optional[str] = Cookie(None)):
    """Return a medical result image only to the session that generated it."""
    with pending_result_images_lock:
        result = pending_result_images.get(result_id)
        if result is None or result["expires_at"] <= time.time():
            if result is not None:
                pending_result_images.pop(result_id, None)
                try:
                    os.remove(result["path"])
                except FileNotFoundError:
                    pass
            raise HTTPException(status_code=404, detail="Result image not found or expired.")
        if not session_id or result["session_id"] != session_id:
            raise HTTPException(status_code=403, detail="This result image belongs to another session.")
        result_path = result["path"]

    if not os.path.isfile(result_path):
        raise HTTPException(status_code=404, detail="Result image not found or expired.")
    return FileResponse(
        result_path,
        media_type="image/png",
        headers={"Cache-Control": "private, no-store"},
    )

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Serve the main HTML page with a fresh conversation."""
    response = templates.TemplateResponse("index.html", {"request": request})
    delete_session_cookie(response)
    return response


@app.post("/conversation/clear", status_code=204)
def clear_conversation(response: Response):
    """Start a fresh conversation on the next query."""
    delete_session_cookie(response)

@app.get("/health")
def health_check():
    """Health check endpoint for Docker health checks"""
    api_key = os.getenv("openai_api_key", "").strip()
    model_configured = bool(api_key and api_key != "replace-with-your-proxy-key")
    return {"status": "healthy", "model_configured": model_configured}

@app.post("/chat")
def chat(
    request: QueryRequest, 
    response: Response, 
    session_id: Optional[str] = Cookie(None),
):
    """Process user text query through the multi-agent system."""
    if len(request.query) > config.api.max_speech_text_length:
        raise HTTPException(status_code=413, detail="Query is too long.")

    # Generate session ID for cookie if it doesn't exist
    if not session_id:
        session_id = str(uuid.uuid4())
    
    try:
        # 检查模型 API 凭证
        ensure_model_credentials()
        # response_data['messages'] 是按时间顺序保存的完整对话消息列表
        # 进行查询处理
        response_data = process_query(request.query, session_id=session_id)
        response_text = response_data['messages'][-1].content
        
        # Set session cookie
        set_session_cookie(response, session_id)

        # 构建返回结果
        result = {
            "status": "success",
            "response": response_text, 
            "agent": response_data["agent_name"]
        }

        validation_id = remember_pending_validation(session_id, response_data, response_text)
        if validation_id:
            result["validation_id"] = validation_id
        
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise_model_error(e)

@app.post("/upload")
async def upload_image(
    response: Response,
    image: UploadFile = File(...), 
    text: str = Form(""),
    session_id: Optional[str] = Cookie(None),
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
    
    # Generate session ID for cookie if it doesn't exist
    if not session_id:
        session_id = str(uuid.uuid4())

    ensure_model_credentials()
    
    # Save file securely
    request_id = str(uuid.uuid4())
    filename = secure_filename(f"{request_id}_{image.filename}")
    file_path = os.path.join(UPLOAD_FOLDER, filename)
    segmentation_path = os.path.join(SKIN_LESION_OUTPUT, f"{request_id}_segmentation.png")
    image_url = None
    try:
        await save_upload_with_limit(
            image,
            file_path,
            config.api.max_image_upload_size * 1024 * 1024,
        )
        query = {"text": text, "image": file_path, "segmentation_output": segmentation_path}
        response_data = process_query(query, session_id=session_id)
        response_text = response_data['messages'][-1].content

        # Set session cookie
        set_session_cookie(response, session_id)

        # Check if the agent is skin lesion segmentation and find the image path
        result = {
            "status": "success",
            "response": response_text, 
            "agent": response_data["agent_name"]
        }

        validation_id = remember_pending_validation(session_id, response_data, response_text)
        if validation_id:
            result["validation_id"] = validation_id
        
        if image_url := remember_result_image(session_id, response_data):
            result["result_image"] = image_url
        
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise_model_error(e)
    finally:
        remove_file(file_path)
        if not image_url:
            remove_file(segmentation_path)

@app.post("/validate")
def validate_medical_output(
    response: Response,
    validation_result: str = Form(...), 
    validation_id: str = Form(...),
    comments: Optional[str] = Form(None),
    session_id: Optional[str] = Cookie(None)
):
    """Handle human validation for medical AI outputs."""
    # A validation task must be created by /chat or /upload first.
    if not session_id:
        raise HTTPException(status_code=400, detail="No active session is available for this validation task.")

    normalized_result = validation_result.strip().lower()
    if normalized_result not in {"yes", "no"}:
        raise HTTPException(status_code=400, detail="validation_result must be either 'yes' or 'no'.")

    try:
        # Set session cookie
        set_session_cookie(response, session_id)

        original_response = consume_pending_validation(session_id, validation_id)

        if normalized_result == 'yes':
            return {
                "status": "validated",
                "message": "**Output confirmed by human validator:**",
                "response": original_response
            }
        else:
            doctor_comments = comments.strip() if comments and comments.strip() else "医生未提供具体意见。"
            return {
                "status": "rejected",
                "message": (
                    "**医生驳回了 AI 的意见。**\n\n"
                    f"以下是来自医生的意见：\n\n{doctor_comments}\n\n"
                    "如您仍有不适、症状持续或病情加重，建议尽快前往医院，"
                    "由专业医生结合实际情况进一步评估。请勿仅依据 AI 结果自行诊断或调整治疗方案。"
                )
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

if __name__ == "__main__":
    uvicorn.run(app, host=config.api.host, port=config.api.port)
