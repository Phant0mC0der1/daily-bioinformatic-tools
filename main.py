"""FastAPI service exposing the sequence tools in this repository."""
import re

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import gc_content_analyzer
import orf_finder
import primer_checker

app = FastAPI(title="Bioinformatic Tools API")

DNA = re.compile(r"^[ACGTNacgtn]+$")


def clean_dna(seq: str) -> str:
    seq = "".join(seq.split()).upper()
    if not seq or not DNA.match(seq):
        raise HTTPException(422, "sequence must be non-empty DNA (A,C,G,T,N)")
    return seq


class GCRequest(BaseModel):
    sequence: str
    window: int = Field(100, ge=1)
    step: int = Field(50, ge=1)


class ORFRequest(BaseModel):
    sequence: str
    min_length: int = Field(75, ge=6)


class PrimerRequest(BaseModel):
    sequence: str
    name: str = "primer"


@app.get("/")
def root():
    return {"service": "Bioinformatic Tools API", "docs": "/docs",
            "endpoints": ["/health", "/gc-content", "/orfs", "/primer-check"]}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/gc-content")
def gc_content(req: GCRequest):
    seq = clean_dna(req.sequence)
    pos, gc = gc_content_analyzer.sliding_gc_content(seq, req.window, req.step)
    overall = 100.0 * (seq.count("G") + seq.count("C")) / len(seq)
    return {"length": len(seq), "overall_gc_percent": round(overall, 2),
            "positions": pos, "gc_percent": [round(g, 2) for g in gc]}


@app.post("/orfs")
def orfs(req: ORFRequest):
    seq = clean_dna(req.sequence)
    found = orf_finder.find_all_orfs(seq, req.min_length)
    return {"count": len(found), "orfs": found}


@app.post("/primer-check")
def primer(req: PrimerRequest):
    seq = clean_dna(req.sequence)
    return primer_checker.check_primer(req.name, seq)
