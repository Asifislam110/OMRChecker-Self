import os
import uvicorn
workers = int(os.getenv("OMR_WORKERS", "1"))
if not 1 <= workers <= 4:
    raise RuntimeError("OMR_WORKERS must be 1..4")
if __name__ == "__main__":
    uvicorn.run("gateway:app", host="0.0.0.0",port=8000, workers=workers,
                access_log=False, proxy_headers=False, server_header=False,
                timeout_graceful_shutdown=300, timeout_keep_alive=5,
                limit_concurrency=12, log_level="warning")
