import asyncio
from hal9000_inside.assistant import Hal9000Assistant
from hal9000_inside.config import load_config
from tests.fakes.fake_stt import FakeSTT
from tests.fakes.fake_tts import FakeTTS

async def test_debug():
    cfg = load_config()
    fake_stt = FakeSTT()
    asst = Hal9000Assistant(config=cfg, adapter=fake_stt, tts=FakeTTS())
    q = "Hello HAL. Can you explain the fundamental Stoic dichotomy of control formulated by Epictetus?"
    fake_stt.set_script([q])
    transcribed = await asst._transcribe(b"\x00" * 3200)
    print("Transcribed result:", repr(transcribed))

if __name__ == "__main__":
    asyncio.run(test_debug())
