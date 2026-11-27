
import asyncio
import logging
import os
import re
from typing import AsyncIterable

import numpy as np
from dotenv import load_dotenv
from kokoro import KPipeline

from livekit import agents, rtc
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    WorkerOptions,
    RunContext,
    function_tool,
)
from livekit.agents.llm import ChatContext, ChatMessage, StopResponse
from livekit.agents.voice import ModelSettings
from livekit.plugins import groq, silero

from agents.information_agent import information_agent
from agents.system_agent import system_agent


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("jarvis")

KOKORO_LANGUAGE = "a"       # American English
KOKORO_VOICE = "am_michael"
KOKORO_SAMPLE_RATE = 24000

# Number of audio samples in each output frame.
# 960 samples at 24 kHz = 40 milliseconds.
FRAME_SAMPLES = 960


# --------------------------------------------------
# JARVIS ASSISTANT
# --------------------------------------------------

class PersonalAssistant(Agent):

    def __init__(self):
        super().__init__(
            instructions="""
You are JARVIS, a helpful personal AI voice assistant.

PERSONALITY:
- Speak naturally and clearly.
- Be intelligent, polite and helpful.
- Keep answers concise for voice conversations.
- Explain technical topics simply.
- Do not use markdown formatting in spoken responses.

TOOL USAGE:
- Use ask_information_agent for weather, news, stocks,
  currency, time zones, web searches and company facts.
- Use ask_system_agent for opening, closing and listing
  applications on this computer.

IMPORTANT:
- The information and system tools speak their results directly.
- When a tool is called, do not generate an additional response
  after the tool has completed.
- Do not unnecessarily repeat tool results.
"""
        )

        self.assistant_active = False

        # Load Kokoro only once when the assistant starts.
        logger.info("Loading Kokoro TTS model...")

        self.kokoro = KPipeline(lang_code=KOKORO_LANGUAGE)

        # Preload the voice.
        self.kokoro_voice = self.kokoro.load_voice(KOKORO_VOICE)

        # Prevent simultaneous inference calls against the same pipeline.
        self.kokoro_lock = asyncio.Lock()

        logger.info("Kokoro TTS is ready.")

    # --------------------------------------------------
    # KOKORO SYNTHESIS
    # --------------------------------------------------

    def _synthesize_sync(self, text: str) -> list[np.ndarray]:
        """
        Run Kokoro inference synchronously.

        This function is called through asyncio.to_thread()
        so model inference does not block the LiveKit event loop.
        """

        audio_chunks = []

        generator = self.kokoro(
            text,
            voice=self.kokoro_voice,
            speed=1.0,
        )

        for _graphemes, _phonemes, audio in generator:

            if audio is None:
                continue

            # Kokoro normally returns a torch tensor.
            if hasattr(audio, "detach"):
                audio = audio.detach().cpu().numpy()

            audio = np.asarray(audio, dtype=np.float32).reshape(-1)

            if audio.size:
                audio_chunks.append(audio)

        return audio_chunks

    async def kokoro_audio(
        self,
        text: str,
    ) -> AsyncIterable[rtc.AudioFrame]:
        """
        Generate Kokoro audio and convert it into LiveKit frames.

        Output format:
        - 24,000 Hz
        - Mono
        - 16-bit PCM
        """

        text = str(text).strip()

        if not text:
            return

        # Keep access to the model sequential.
        async with self.kokoro_lock:
            audio_chunks = await asyncio.to_thread(
                self._synthesize_sync,
                text,
            )

        for audio in audio_chunks:

            # Convert float audio into signed 16-bit PCM.
            audio = np.clip(audio, -1.0, 1.0)

            pcm = (audio * 32767).astype(np.int16)

            # Divide audio into smaller frames.
            for start in range(0, len(pcm), FRAME_SAMPLES):

                frame_pcm = pcm[start:start + FRAME_SAMPLES]

                if len(frame_pcm) == 0:
                    continue

                frame = rtc.AudioFrame(
                    data=frame_pcm.tobytes(),
                    sample_rate=KOKORO_SAMPLE_RATE,
                    num_channels=1,
                    samples_per_channel=len(frame_pcm),
                )

                yield frame

    # --------------------------------------------------
    # DIRECT SPEECH
    # --------------------------------------------------

    def speak_directly(self, session, text: str):
        """
        Schedule speech directly through LiveKit.

        Does not call the main LLM to generate another response.
        Does not wait for the SpeechHandle inside the tool.
        """

        text = str(text).strip()

        if not text:
            return

        session.say(
            text=text,
            audio=self.kokoro_audio(text),
            allow_interruptions=True,
            add_to_chat_ctx=True,
        )

    # --------------------------------------------------
    # INFORMATION AGENT TOOL
    # --------------------------------------------------

    @function_tool()
    async def ask_information_agent(
        self,
        context: RunContext,
        query: str,
    ) -> None:
        """
        Get information about weather, news, stocks,
        currency, web search, time zones and companies.

        The result is spoken directly using Kokoro.
        """

        logger.info("Information query: %s", query)

        try:
            response = await information_agent.ask(query)

            logger.info("Information response received.")

            if response:
                self.speak_directly(
                    context.session,
                    str(response),
                )
            else:
                self.speak_directly(
                    context.session,
                    "I could not find any useful information.",
                )

        except Exception:
            logger.exception("Information agent failed.")

            self.speak_directly(
                context.session,
                "Sorry, I could not retrieve that information right now.",
            )

        # Returning None prevents an additional main LLM response.
        return None

    # --------------------------------------------------
    # SYSTEM AGENT TOOL
    # --------------------------------------------------

    @function_tool()
    async def ask_system_agent(
        self,
        context: RunContext,
        query: str,
    ) -> None:
        """
        Open, close or list applications on this computer.

        The result is spoken directly using Kokoro.
        """

        logger.info("System query: %s", query)

        try:
            response = await system_agent.ask(query)

            logger.info("System response received.")

            if response:
                self.speak_directly(
                    context.session,
                    str(response),
                )
            else:
                self.speak_directly(
                    context.session,
                    "The system task has completed.",
                )

        except Exception:
            logger.exception("System agent failed.")

            self.speak_directly(
                context.session,
                "Sorry, I could not complete that system task.",
            )

        # Returning None prevents an additional main LLM response.
        return None

    # --------------------------------------------------
    # KOKORO TTS FOR NORMAL LLM RESPONSES
    # --------------------------------------------------

    async def tts_node(
        self,
        text: AsyncIterable[str],
        model_settings: ModelSettings,
    ) -> AsyncIterable[rtc.AudioFrame]:
        """
        Convert normal LLM responses into Kokoro speech.

        This version collects the complete LLM response first,
        then generates and streams its audio frames.
        """

        text_parts = []

        async for chunk in text:
            if chunk:
                text_parts.append(chunk)

        speech_text = "".join(text_parts).strip()

        if not speech_text:
            return

        logger.info("Generating Kokoro speech for LLM response.")

        async for frame in self.kokoro_audio(speech_text):
            yield frame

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

        # Ignore speech when asleep.
        if not self.assistant_active and not wake_match:

            logger.info("JARVIS is asleep. Ignoring speech.")

            raise StopResponse()

        # Activate when wake word is detected.
        if wake_match:

            self.assistant_active = True

            logger.info("JARVIS activated.")

            # Remove the wake word.
            command = re.sub(
                r"\bjarvis\b",
                "",
                user_text,
                count=1,
                flags=re.IGNORECASE,
            ).strip(" ,.!?")

            # If user only says Jarvis, wait for next command.
            if not command:

                logger.info("JARVIS is listening.")

                raise StopResponse()

            # Send only the actual command to the LLM.
            new_message.content = [command]

            logger.info("Processing command: %s", command)

            return

        # Already active: process follow-up questions.
        logger.info("Processing active conversation.")


# --------------------------------------------------
# LIVEKIT ENTRY POINT
# --------------------------------------------------

async def entrypoint(ctx: JobContext):

    session = AgentSession(

        # Speech to text.
        stt=groq.STT(
            model="whisper-large-v3-turbo",
        ),

        # Main AI brain.
        llm=groq.LLM(
            model="openai/gpt-oss-120b",
        ),

        # Voice activity detection.
        vad=silero.VAD.load(),
    )

    assistant = PersonalAssistant()

    await session.start(
        room=ctx.room,
        agent=assistant,
    )

    logger.info("JARVIS is ready.")
    logger.info("Kokoro TTS is active.")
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
