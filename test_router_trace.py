import asyncio
from hal9000_inside.assistant import Hal9000Assistant
from hal9000_inside.config import load_config
from tests.fakes.fake_stt import FakeSTT
from tests.fakes.fake_tts import FakeTTS

async def test_trace():
    cfg = load_config()
    asst = Hal9000Assistant(config=cfg)
    fake_stt = FakeSTT()
    asst.stt = fake_stt
    asst.tts = FakeTTS()
    q = "Hello HAL. Can you explain the fundamental Stoic dichotomy of control formulated by Epictetus?"
    fake_stt.set_script([q])
    try:
        await asst._handle_turn(b"\x00" * 3200)
    except Exception as e:
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(test_trace())
