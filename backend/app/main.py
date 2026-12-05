from fastapi import FastAPI


app = FastAPI(title="ChatWpdf")

# health check
@app.get("/health")
def health_check():
    return {"message" : "all good"}