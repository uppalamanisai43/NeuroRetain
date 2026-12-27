"""Read-only local API for recorded runs. Start with uvicorn neuroretain.api:app."""
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse

from . import store
from .serving import MAX_UPLOAD, export_run, predict


def create_app(root=None):
    catalog = Path(root if root is not None else os.getenv("NEURORETAIN_RUNS", "runs"))
    app = FastAPI(title="NeuroRetain AI", version="0.1.0")

    def find(name):
        try:
            path = store.run_path(catalog, name)
        except ValueError as e:
            raise HTTPException(404, "Invalid experiment") from e
        if not (path / "config.json").is_file():
            raise HTTPException(404, "Unknown experiment")
        return path

    @app.get("/experiments")
    def experiments():
        return store.experiments(catalog)

    @app.get("/experiments/{name}")
    def experiment(name: str):
        path = find(name)
        meta = path / "metadata.json"
        return {"id": name, "config": store.read(path / "config.json"),
                "metadata": store.read(meta) if meta.exists() else None}

    @app.get("/metrics/{name}")
    def metrics(name: str):
        find(name)
        return store.metrics(catalog, name)

    @app.get("/comparisons")
    def comparisons(ids: list[str] = Query(..., min_length=1, max_length=100)):
        rows = []
        for name in dict.fromkeys(ids):
            cfg = experiment(name)["config"]
            series = metrics(name)
            if series:
                last = series[-1]
                rows.append(dict(id=name, config=cfg, completed=len(series),
                                 **{k: last[k] for k in ("accuracy", "forgetting", "bwt",
                                      "macro_f1", "total_bytes", "latency_ms")},
                                 train_seconds=sum(h["train_seconds"] for h in series)))
        return rows

    @app.get("/models")
    def models():
        return [dict(id=row["id"], dataset=row["config"]["dataset"],
                     model=row["config"]["model"], algorithm=row["config"]["algorithm"],
                     tasks_completed=row["completed"])
                for row in experiments()
                if (store.run_path(catalog, row["id"]) / "checkpoint.pt").is_file()]

    @app.get("/checkpoints/{name}")
    def checkpoints(name: str):
        path = find(name)
        return [{"file": p.name, "bytes": p.stat().st_size} for p in sorted(path.glob("*.pt"))
                if p.is_file() and not p.is_symlink()]

    @app.get("/checkpoints/{name}/{filename}")
    def download(name: str, filename: str):
        if filename not in {row["file"] for row in checkpoints(name)}:
            raise HTTPException(404, "Unknown checkpoint")
        return FileResponse(find(name) / filename, filename=filename, media_type="application/octet-stream")

    @app.post("/predictions/{name}")
    def prediction(name: str, file: UploadFile, top_k: int = Query(5, ge=1, le=200)):
        path = find(name)
        if not (path / "checkpoint.pt").is_file():
            raise HTTPException(409, "No trained checkpoint yet")
        data = file.file.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "Upload exceeds 8 MiB")
        try:
            return predict(path, data, top_k)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    @app.get("/exports/{name}")
    def export(name: str):
        return Response(export_run(find(name)), media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="{name}.zip"'})

    return app


app = create_app()
