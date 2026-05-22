import chainlit as cl
from google import genai

client = genai.Client(api_key="AIzaSyA46XeJpq56YQ_xrf2SnDK_hXNUR_Zh0LQ")

@cl.on_chat_start
async def start():
    await cl.Message(
        content="Benvenuto nel chatbot del naslab!"
    ).send()

    chat = client.chats.create(
        model="gemini-2.5-flash",
        config={"system_instruction": "Sei un assistente accademico esperto e preciso."}
    )
    cl.user_session.set("chat_session", chat)


@cl.on_message
async def main(message: cl.Message):
    chat = cl.user_session.get("chat_session")

    msg = cl.Message(content="")
    await msg.send()

    response_stream = chat.send_message_stream(message.content)

    for chunk in response_stream:
        if chunk.text:
            await msg.stream_token(chunk.text)

    await msg.update()