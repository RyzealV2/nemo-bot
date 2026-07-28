from typing import Annotated
import requests, os
from fastapi import FastAPI, Form, Request, WebSocket
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()
templates = Jinja2Templates(directory="Templates")
chat_responses = []

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")

client = AsyncOpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=NVIDIA_API_KEY
)

context = [{"role": "system",
            "content": "Your job is to be as helpful as possible, and always keep answers as short and to the point as possible."}]


@app.get("/", response_class=HTMLResponse)
async def chat_page(request: Request):
    return templates.TemplateResponse("home.html", {"request": request, "chat_responses": chat_responses})


@app.websocket("/ws")
async def chat(websocket: WebSocket):
    await websocket.accept()
    while True:
        user = await websocket.receive_text()
        context.append({"role": "user", "content": user})
        chat_responses.append(user)

        ai_response = ""
        try:
            completion = await client.chat.completions.create(
                model="nvidia/nemotron-3-ultra-550b-a55b",
                messages=context,
                temperature=0.6,
                stream=True
            )
            async for chunk in completion:
                delta = chunk.choices[0].delta.content
                if delta:
                    ai_response += delta
                    await websocket.send_text(delta)

            chat_responses.append(ai_response)
            context.append({"role": "assistant", "content": ai_response})

        except Exception as e:
            await websocket.send_text(f"Error: {str(e)}")
            break


@app.post("/", response_class=HTMLResponse)
async def chat_post(request: Request, user: Annotated[str, Form()]):
    context.append({"role": "user", "content": user})
    chat_responses.append(user)
    completion = await client.chat.completions.create(
        model="nvidia/nemotron-3-ultra-550b-a55b",
        messages=context,
        temperature=0.5,
    )

    reply = completion.choices[0].message.content
    context.append({"role": "assistant", "content": reply})
    chat_responses.append(reply)

    return templates.TemplateResponse("home.html", {"request": request, "chat_responses": chat_responses})


@app.get("/image", response_class=HTMLResponse)
async def image_page(request: Request):
    return templates.TemplateResponse("image.html", {"request": request})


@app.post("/image", response_class=HTMLResponse)
async def create_image(request: Request, user: Annotated[str, Form()]):
    invoke_url = "https://ai.api.nvidia.com/v1/genai/black-forest-labs/flux.2-klein-4b"
    headers = {
        "Authorization": f"Bearer {NVIDIA_API_KEY}",
        "Accept": "application/json",
    }
    payload = {"prompt": user, "width": 512, "height": 512, "seed": 0, "steps": 4, "samples": 1}

    response = requests.post(invoke_url, headers=headers, json=payload)
    response.raise_for_status()

    b64_data = response.json()["artifacts"][0]["base64"]
    image_data_uri = f"data:image/png;base64,{b64_data}"

    return templates.TemplateResponse("image.html", {"request": request, "image_url": image_data_uri})
