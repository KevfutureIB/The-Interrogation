"""Generate a new case with Claude and save it to cases/.

    python -m scripts.gen_case "a lighthouse keeper on a stormy island" lighthouse
"""

import asyncio
import sys

import anthropic

from app.cases import generate_case, save_case


async def main(theme: str, case_id: str):
    case = await generate_case(anthropic.AsyncAnthropic(), theme, case_id, model="claude-opus-5-5")
    print("saved", save_case(case))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2]))
