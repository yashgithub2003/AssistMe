
import logging
import os
import re
import tempfile
from typing import AsyncIterable

import edge_tts
from dotenv import load_dotenv
from livekit import agents, rtc
from livekit.agents import Agent, AgentSession, JobContext, WorkerOptions
from livekit.agents.llm import ChatContext, ChatMessage, StopResponse
from livekit.agents.voice import ModelSettings
from livekit.agents.utils.audio import audio_frames_from_file
from livekit.plugins import groq, silero
from livekit.agents import function_tool, RunContext
from agents.information_agent import information_agent
from agents.system_agent import system_agent


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("jarvis")

EDGE_VOICE = "en-US-GuyNeural"


# --------------------------------------------------
# JARVIS ASSISTANT
# --------------------------------------------------

class PersonalAssistant(Agent):

    def __init__(self):
        super().__init__(
            instructions="""
            You are JARVIS, a helpful personal AI voice assistant.

            Your personality:
            - Speak naturally and clearly.
            - Be intelligent, polite, and helpful.
            - Keep answers concise for voice conversations.
            - Explain technical topics in simple language.
            - Do not use markdown formatting in spoken responses.
            - Use the information agent for weather, news, stocks,
              currency, time, web search, and company facts.
            - Use the system agent to open, close, or list
              applications on this computer.
            """
        )

        self.assistant_active = False

    
    @function_tool()
    async def ask_information_agent(
        self,
        context: RunContext,
        query: str,
    ) -> str:
        """Get current information about weather, stocks,
        news, currency, web search, time zones and companies."""

        logger.info("Information query: %s", query)

        response = await information_agent.ask(query)

        logger.info("Information response: %s", response)

        return response

    @function_tool()
    async def ask_system_agent(
        self,
        context: RunContext,
        query: str,
    ) -> str:
        """Open, close, or list applications on this computer."""

        logger.info("System query: %s", query)

        response = await system_agent.ask(query)

        logger.info("System response: %s", response)

        return response

    # --------------------------------------------------
    # EDGE TTS - TEXT TO SPEECH
    # --------------------------------------------------

    async def tts_node(
        self,
        text: AsyncIterable[str],
        model_settings: ModelSettings,
    ) -> AsyncIterable[rtc.AudioFrame]:

        # Collect response text
        text_parts = []

        async for chunk in text:
            if chunk:
                text_parts.append(chunk)

        speech_text = "".join(text_parts).strip()

        if not speech_text:
            return

        temp_path = None

        try:
            # Create temporary MP3 file
            with tempfile.NamedTemporaryFile(
                suffix=".mp3",
                delete=False,
            ) as temp_file:
                temp_path = temp_file.name

            # Generate speech using Edge TTS
            communicate = edge_tts.Communicate(
                speech_text,
                voice=EDGE_VOICE,
            )

            await communicate.save(temp_path)

            # Convert audio file into LiveKit audio frames
            async for frame in audio_frames_from_file(
                temp_path,
                sample_rate=24000,
                num_channels=1,
            ):
                yield frame

        except Exception:
            logger.exception("Edge TTS speech generation failed.")
            raise

        finally:
            # Delete temporary audio file
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    # --------------------------------------------------
    # WAKE WORD AND SLEEP CONTROL
    # --------------------------------------------------

    async def on_user_turn_completed(
        self,
        turn_ctx: ChatContext,
        new_message: ChatMessage,
    ) -> None:

        user_text = (new_message.text_content or "").strip()

        if not user_text:
            raise StopResponse()

        logger.info("User said: %s", user_text)

        # SLEEP COMMAND
        sleep_match = re.search(
            r"\bjarvis\s+sleep\b|\bgo\s+to\s+sleep\b",
            user_text,
            flags=re.IGNORECASE,
        )

        if sleep_match:
            self.assistant_active = False

            logger.info("JARVIS is now sleeping.")

            raise StopResponse()

        # WAKE WORD
        wake_match = re.search(
            r"\bjarvis\b",
            user_text,
            flags=re.IGNORECASE,
        )

        # Ignore speech when asleep
        if not self.assistant_active and not wake_match:

            logger.info("JARVIS is asleep. Ignoring speech.")

            raise StopResponse()

        # Activate when wake word is detected
        if wake_match:

            self.assistant_active = True

            logger.info("JARVIS activated.")

            # Remove the wake word from the user's command
            command = re.sub(
                r"\bjarvis\b",
                "",
                user_text,
                count=1,
                flags=re.IGNORECASE,
            ).strip(" ,.!?")

            # If the user only says "Jarvis", wait for the next question
            if not command:

                logger.info("JARVIS is listening.")

                raise StopResponse()

            # Send only the actual command to the LLM
            new_message.content = [command]

            logger.info("Processing command: %s", command)

            return

        # Already active: allow follow-up questions
        logger.info("Processing active conversation.")


# --------------------------------------------------
# LIVEKIT ENTRY POINT
# --------------------------------------------------

async def entrypoint(ctx: JobContext):

    session = AgentSession(

        # Speech to text
        stt=groq.STT(
            model="whisper-large-v3-turbo",
        ),

        # AI brain
        llm=groq.LLM(
            model="openai/gpt-oss-120b",
        ),

        # Voice activity detection
        vad=silero.VAD.load(),
    )

    assistant = PersonalAssistant()

    await session.start(
        room=ctx.room,
        agent=assistant,
    )

    logger.info("JARVIS is ready.")
    logger.info("Waiting for wake word: Jarvis")


# --------------------------------------------------
# START APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    agents.cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
        )
    )
