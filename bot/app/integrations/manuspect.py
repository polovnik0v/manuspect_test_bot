from __future__ import annotations
import aiohttp
import logging

log = logging.getLogger("manuspect")

BASE_URL = "https://manuspect.ru/api/client/v1"

async def get_element(element_id: int = 1) -> dict:
    url = f"{BASE_URL}/element/{element_id}"
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(url, timeout=10) as resp:
                text = await resp.text()
                if resp.status != 200:
                    log.error("Manuspect API error %s: %s", resp.status, text)
                    return {"error": f"status {resp.status}", "body": text}
                return {"status": resp.status, "body": text}
    except Exception as e:
        log.exception("Manuspect API request failed")
        return {"error": str(e)}
