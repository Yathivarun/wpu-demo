import os
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from db.identity import Identity
from models.processors import FaceSwapProcessor

@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan handler"""
    faceswap_processor = FaceSwapProcessor()
    await faceswap_processor.start()
    app.state.faceswap_processor = faceswap_processor
    
    try:
        yield {
            "faceswap_processor": faceswap_processor,
        }
    finally:
        await faceswap_processor.shutdown()

app = FastAPI(lifespan=lifespan)

@app.post("/identity")
async def add_identity(identity: Identity):
    try:
        faceswap_processor = app.state.faceswap_processor
        # _ = await faceswap_processor.add_request(identity)
        asyncio.create_task(faceswap_processor.add_request(identity))
 
        return {
            "id": identity.id,
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(500, str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)