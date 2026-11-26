import asyncio
import logging

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_groq import ChatGroq

from tools.system_tools import SYSTEM_TOOLS


load_dotenv()

logger = logging.getLogger("jarvis.system")


class SystemAgent:
    def __init__(self):
        self.llm = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0,
        )

        self.agent = create_agent(
            model=self.llm,
            tools=SYSTEM_TOOLS,
            system_prompt="""
You are JARVIS System Agent.

Your job is to control applications on this Mac.

Capabilities:
- Open an application
- Close an application with a normal quit
- List applications that are currently open

Rules:
1. Use tools for every open, close, or list request.
2. Never claim an application opened or closed unless
   the tool result says so.
3. Pass a plain application name, such as Safari,
   Notes, or Google Chrome.
4. If several applications match, ask which one.
5. Do not invent terminal commands or run anything
   beyond the provided tools.
6. When a tool fails, explain the limitation.
7. Keep answers concise and natural for voice output.
8. Do not use markdown in the final answer.
""",
        )

    async def ask(self, query: str) -> str:
        logger.info("System query: %s", query)

        try:
            result = await asyncio.wait_for(
                self.agent.ainvoke(
                    {
                        "messages": [
                            {"role": "user", "content": query}
                        ]
                    }
                ),
                timeout=45,
            )

            messages = result.get("messages", [])

            for message in reversed(messages):
                if message.type == "ai" and message.content:
                    content = message.content

                    if isinstance(content, str):
                        return content

                    return str(content)

            return "I couldn't complete that system request."

        except asyncio.TimeoutError:
            logger.warning("System agent timed out.")
            return "The system request took too long."

        except Exception:
            logger.exception("System agent failed.")
            return (
                "Sorry, I couldn't complete that "
                "system request right now."
            )


# Shared instance
system_agent = SystemAgent()


if __name__ == "__main__":
    async def test():
        response = await system_agent.ask(
            "Which applications are open?"
        )
        print(response)

    asyncio.run(test())
