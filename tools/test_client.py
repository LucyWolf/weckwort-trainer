#!/usr/bin/env python3
"""Spielt WAVs ueber Wyoming an den Weckwort-Dienst, wie HA es tut.

Im Container:  docker cp tools/test_client.py <name>:/tmp/ && docker exec <name> python /tmp/test_client.py /data"""
import asyncio, sys, wave, glob
from wyoming.client import AsyncTcpClient
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.info import Describe, Info
from wyoming.wake import Detection, NotDetected


async def run(path):
    async with AsyncTcpClient("127.0.0.1", 10400) as c:
        with wave.open(path) as w:
            rate, width, ch = w.getframerate(), w.getsampwidth(), w.getnchannels()
            data = w.readframes(w.getnframes())
        silence = b"\0" * (rate * width)  # 1 s Stille danach
        await c.write_event(AudioStart(rate=rate, width=width, channels=ch).event())
        step = 1024 * width
        for i in range(0, len(data + silence), step):
            await c.write_event(AudioChunk(rate=rate, width=width, channels=ch,
                                           audio=(data + silence)[i:i + step]).event())
        await c.write_event(AudioStop().event())
        while True:
            ev = await asyncio.wait_for(c.read_event(), 10)
            if Detection.is_type(ev.type):
                return True
            if NotDetected.is_type(ev.type):
                return False


async def main():
    async with AsyncTcpClient("127.0.0.1", 10400) as c:
        await c.write_event(Describe().event())
        info = Info.from_event(await c.read_event())
        print("Dienst meldet:", [m.name for p in info.wake for m in p.models])
    # Datenordner des Containers: personen/<id>/positive und negative
    groups = {"Weckwort " + p.split("/")[-2]: p + "/*.wav"
              for p in sorted(glob.glob(sys.argv[1] + "/personen/*/positive"))}
    groups["anderes"] = sys.argv[1] + "/negative/*.wav"
    for label, pattern in groups.items():
        files = sorted(glob.glob(pattern))
        hits = 0
        for f in files:
            hits += await run(f)
        print("%s: %d/%d erkannt" % (label, hits, len(files)))


asyncio.run(main())
