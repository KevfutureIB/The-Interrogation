"""Play The Interrogation by typing, through the same WebSocket protocol Twilio uses.

    python -m sim.text_client ws://localhost:8080/relay

Type a line to speak. Type 9, 0 or * alone to press that key. Ctrl-D quits.
"""

import asyncio
import json
import sys
import uuid

import websockets


async def main(url: str, case: str = "blackwood"):
    async with websockets.connect(url) as ws:
        await ws.send(json.dumps({"type": "setup", "callSid": "SIM" + uuid.uuid4().hex[:8], "from": "+15550000000",
                                  "to": "+15551111111", "customParameters": {"case": case}}))

        turn_done = asyncio.Event()

        async def reader():
            async for raw in ws:
                msg = json.loads(raw)
                if msg["type"] == "text":
                    print(msg["token"], end="\n" if msg["last"] else "", flush=True)
                    if msg["last"]:
                        turn_done.set()
                elif msg["type"] == "config":
                    print(f"\n[{msg['language'].get('voice')}] ", end="", flush=True)
                elif msg["type"] == "end":
                    print("\n[call ended]", json.loads(msg["handoffData"])["epilogue"])
                    return

        task = asyncio.create_task(reader())
        loop = asyncio.get_running_loop()
        while not task.done():
            # Wait for the suspect to finish talking before reading the next line.
            try:
                await asyncio.wait_for(turn_done.wait(), timeout=60)
            except asyncio.TimeoutError:
                pass
            turn_done.clear()
            if task.done():
                break
            line = await loop.run_in_executor(None, sys.stdin.readline)
            if not line:
                break
            line = line.strip()
            if line in {"9", "0", "*"}:
                await ws.send(json.dumps({"type": "dtmf", "digit": line}))
            elif line:
                await ws.send(json.dumps({"type": "prompt", "voicePrompt": line, "lang": "en-US", "last": True}))
        try:
            await asyncio.wait_for(turn_done.wait(), timeout=15)  # let the last reply finish
        except asyncio.TimeoutError:
            pass
        task.cancel()


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
