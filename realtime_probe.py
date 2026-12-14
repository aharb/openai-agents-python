"""Reproduce openai/openai-agents-python#6705 without network access or API keys.

From a dependency-installed checkout at bad1b666776cb63989639ea02151fdad612818fb:
    uv run python realtime_probe.py

Uses private SDK methods. Simulates one serial WebSocket producer and one
initially stalled reader. Counts unique queued payload bytes, not process RSS.
The optional admission window is a benchmark control, not an SDK setting.
"""
import asyncio
import base64
from types import SimpleNamespace

from agents.realtime.openai_realtime import OpenAIRealtimeWebSocketModel
from agents.realtime.session import RealtimeSession

SIZE = 65536


def session():
    s = object.__new__(RealtimeSession)
    s._event_queue = asyncio.Queue()
    s._closing = s._closed = s._model_stream_ended = False
    s._event_iterator_waiters = 0
    s._stored_exception = s._event_info = None
    s._interrupted_response_ids = set()
    return s


def model(s):
    m = object.__new__(OpenAIRealtimeWebSocketModel)
    m._listeners = [s]
    m._interrupted_audio_response_ids = set()
    # Skip schema validation and playback tracking. Tracker must not retain PCM.
    m._server_event_type_adapter = SimpleNamespace(validate_python=lambda d: SimpleNamespace(**d))
    m._audio_state_tracker = SimpleNamespace(on_audio_delta=lambda *a, **kw: None)
    return m


def payload(i):
    return i.to_bytes(4, "little") * (SIZE // 4)


async def probe(count, window):
    s = session()
    m = model(s)
    permits = asyncio.Semaphore(window) if window else None
    stalled = asyncio.Event()

    async def produce():
        for i in range(count):
            if permits:
                if permits.locked():
                    stalled.set()
                await permits.acquire()
            await m._handle_ws_event(dict(
                type="response.output_audio.delta", item_id="item", content_index=0,
                response_id="response", delta=base64.b64encode(payload(i)).decode("ascii"),
            ))
        stalled.set()

    task = asyncio.create_task(produce())
    task.add_done_callback(lambda _: stalled.set())
    try:
        await asyncio.wait_for(stalled.wait(), 2)
        if task.done():
            await task
        n = min(window or count, count)
        assert s._event_queue.qsize() == 3 * n
        assert task.done() == (n == count)
        # Snapshot the queue before resuming. Do not retain drained events.
        def snapshot():
            events = list(s._event_queue._queue)
            encoded = sum(len(e.data.data["delta"]) for e in events[::3])
            unique = {id(e.data.data): len(e.data.data) for e in events[1::3]}
            return encoded, sum(unique.values())

        encoded, pcm = snapshot()
        assert pcm == n * SIZE
        assert encoded == n * (4 * ((SIZE + 2) // 3))
        print(count, window or "unlimited", 3 * n, encoded, pcm, encoded + pcm)
        reader = s.__aiter__()
        for i in range(count):
            raw = await reader.__anext__()
            decoded = await reader.__anext__()
            audio = await reader.__anext__()
            assert raw.data.type == "raw_server_event"
            assert decoded.data.type == "audio" and audio.type == "audio"
            assert audio.audio is decoded.data
            assert base64.b64decode(raw.data.data["delta"]) == audio.audio.data == payload(i)
            if permits:
                permits.release()
        await task
        assert s._event_queue.empty()
        await reader.aclose()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def shutdown(cap):
    s = session()
    s._event_queue = asyncio.Queue(maxsize=cap)
    readers = [asyncio.create_task(s.__aiter__().__anext__()) for _ in range(2)]
    try:
        await asyncio.sleep(0)
        assert s._event_iterator_waiters == 2
        s._closing = True
        try:
            s._wake_event_iterators()
        except asyncio.QueueFull:
            assert cap == 1
            print("maxsize=1: QueueFull during wake-up")
        else:
            assert cap != 1
            assert all(isinstance(r, StopAsyncIteration) for r in
                       await asyncio.gather(*readers, return_exceptions=True))
    finally:
        for reader in readers:
            reader.cancel()
        await asyncio.gather(*readers, return_exceptions=True)


async def main():
    print("frames window events base64 PCM total")
    for count in (4, 60, 240):
        for window in (None, 4):
            await asyncio.wait_for(probe(count, window), 10)
    for cap in (0, 1, 2):
        await asyncio.wait_for(shutdown(cap), 2)


if __name__ == "__main__":
    asyncio.run(main())
