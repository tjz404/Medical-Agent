import os
import uuid
import tempfile
from typing import Dict, Union, Optional, List
import glob
import threading
import time
from io import BytesIO

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends, Request, Response, Cookie
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

import uvicorn
import requests
from werkzeug.utils import secure_filename
from pydub import AudioSegment
from elevenlabs.client import ElevenLabs

from config import Config
from agents.agent_decision import process_query

# Load configuration
config = Config()

# Initialize FastAPI app
app = FastAPI(title="Multi-Agent Medical Chatbot", version="2.0")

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
)

# Define allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    """Check if file has an allowed extension"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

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
    """Deletes all .mp3 files in the uploads/speech folder every 5 minutes."""
    while True:
        try:
            files = glob.glob(f"{SPEECH_DIR}/*.mp3")
            for file in files:
                os.remove(file)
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
    session_id: Optional[str] = Cookie(None)
):
    """Process user text query through the multi-agent system."""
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
    session_id: Optional[str] = Cookie(None)
):
    """Process medical image uploads with optional text input."""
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
    
    # Check file size before saving
    file_content = await image.read()
    if len(file_content) > config.api.max_image_upload_size * 1024 * 1024:  # Convert MB to bytes
        return JSONResponse(
            status_code=413, 
            content={
                "status": "error",
                "agent": "System",
                "response": f"File too large. Maximum size allowed: {config.api.max_image_upload_size}MB"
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
    with open(file_path, "wb") as f:
        f.write(file_content)
    
    try:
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
        
        # Remove temporary file after sending
        try:
            os.remove(file_path)
        except Exception as e:
            print(f"Failed to remove temporary file: {str(e)}")
        
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise_model_error(e)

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
            return {
                "status": "rejected",
                "comments": comments,
                "message": "**Output requires further review:**",
                "response": original_response
            }
    except HTTPException:
        raise
    except Exception as e:
        raise_model_error(e)

@app.post("/transcribe")
async def transcribe_audio(audio: UploadFile = File(...)):
    """Endpoint to transcribe speech using ElevenLabs API"""
    if not audio.filename:
        return JSONResponse(
            status_code=400,
            content={"error": "No audio file selected"}
        )
    
    try:
        # Save the audio file temporarily
        os.makedirs(SPEECH_DIR, exist_ok=True)
        temp_audio = f"./{SPEECH_DIR}/speech_{uuid.uuid4()}.webm"
        
        # Read and save the file
        audio_content = await audio.read()
        with open(temp_audio, "wb") as f:
            f.write(audio_content)
        
        # Debug: Print file size to check if it's empty
        file_size = os.path.getsize(temp_audio)
        print(f"Received audio file size: {file_size} bytes")
        
        if file_size == 0:
            return JSONResponse(
                status_code=400,
                content={"error": "Received empty audio file"}
            )
        
        # Convert to MP3
        mp3_path = f"./{SPEECH_DIR}/speech_{uuid.uuid4()}.mp3"
        
        try:
            # Use pydub with format detection
            audio = AudioSegment.from_file(temp_audio)
            audio.export(mp3_path, format="mp3")
            
            # Debug: Print MP3 file size
            mp3_size = os.path.getsize(mp3_path)
            print(f"Converted MP3 file size: {mp3_size} bytes")

            with open(mp3_path, "rb") as mp3_file:
                audio_data = mp3_file.read()
            print(f"Converted audio file into byte array successfully!")

            transcription = client.speech_to_text.convert(
                file=audio_data,
                model_id="scribe_v1",
                tag_audio_events=True,
                language_code="eng",
                diarize=True,
            )
            
            # Clean up temp files
            try:
                os.remove(temp_audio)
                os.remove(mp3_path)
                print(f"Deleted temp files: {temp_audio}, {mp3_path}")
            except Exception as e:
                print(f"Could not delete file: {e}")
            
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
                
    except Exception as e:
        print(f"Transcription error: {str(e)}")
        return JSONResponse(
            status_code=500,
            content={"error": str(e)}
        )

@app.post("/generate-speech")
async def generate_speech(request: SpeechRequest):
    """Endpoint to generate speech using ElevenLabs API"""
    try:
        text = request.text
        selected_voice_id = request.voice_id
        
        if not text:
            return JSONResponse(
                status_code=400,
                content={"error": "Text is required"}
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

        # Send request to ElevenLabs API
        response = requests.post(elevenlabs_url, headers=headers, json=payload)

        if response.status_code != 200:
            return JSONResponse(
                status_code=500,
                content={"error": f"Failed to generate speech, status: {response.status_code}", "details": response.text}
            )
        
        # Save the audio file temporarily
        os.makedirs(SPEECH_DIR, exist_ok=True)
        temp_audio_path = f"./{SPEECH_DIR}/{uuid.uuid4()}.mp3"
        with open(temp_audio_path, "wb") as f:
            f.write(response.content)

        # Return the generated audio file
        return FileResponse(
            path=temp_audio_path,
            media_type="audio/mpeg",
            filename="generated_speech.mp3"
        )

    except Exception as e:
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
            "response": f"File too large. Maximum size allowed: {config.api.max_image_upload_size}MB"
        }
    )

if __name__ == "__main__":
    uvicorn.run(app, host=config.api.host, port=config.api.port)
