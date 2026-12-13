import uvicorn
from fastapi import FastAPI
from lifespan import lifespan
from routing import router

app = FastAPI(lifespan=lifespan, title="ECG classificator", docs_url="/swagger")
app.include_router(router)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
