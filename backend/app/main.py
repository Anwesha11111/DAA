from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import os
import re
from typing import List
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .processing.ingest import extract_text_from_file
from .processing.clean import clean_text
from .processing.chunk import chunk_text
from .services.embedding import get_embedding
from .index.store import (
    init_db,
    save_document,
    load_all_documents,
    save_chunk,
    load_all_chunks,
    delete_all,
    count_chunks_by_filename,
)

app = FastAPI(title="Document Search Engine Backend")

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory graph cache (rebuilt from DB on startup and after changes) ───────
GRAPH_NODES: list = []
GRAPH_EDGES: list = []


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5


# ── Startup: init DB and reload persisted data into graph cache ────────────────
@app.on_event("startup")
async def startup_event():
    init_db()
    _reload_graph()


# ── Graph helpers ──────────────────────────────────────────────────────────────

def _reload_graph():
    """Load chunks from DB and rebuild the in-memory graph cache."""
    chunks_store = load_all_chunks()
    _rebuild_graph(chunks_store)


def _rebuild_graph(chunks_store: dict):
    global GRAPH_NODES, GRAPH_EDGES
    GRAPH_NODES = []
    GRAPH_EDGES = []

    chunk_ids = list(chunks_store.keys())
    if not chunk_ids:
        return

    # Nodes
    for cid, chunk in chunks_store.items():
        GRAPH_NODES.append({
            "id": cid,
            "label": f"{chunk['filename']} [P{chunk['index']}]",
            "text": chunk["text"],
            "filename": chunk["filename"],
        })

    # Sequential (adjacent) edges within same document
    by_file: dict = {}
    for cid, chunk in chunks_store.items():
        fname = chunk["filename"]
        by_file.setdefault(fname, []).append((chunk["index"], cid))

    for fname, lst in by_file.items():
        lst.sort()
        for i in range(len(lst) - 1):
            src = lst[i][1]
            tgt = lst[i + 1][1]
            GRAPH_EDGES.append({
                "id": f"edge_seq_{src}_{tgt}",
                "source": src,
                "target": tgt,
                "weight": 1.0,
                "type": "sequential",
            })

    # Semantic similarity edges (top-2 per node, threshold 0.55)
    if len(chunk_ids) > 1:
        embeddings = np.vstack([chunks_store[cid]["embedding"] for cid in chunk_ids])
        sim_matrix = cosine_similarity(embeddings)
        threshold = 0.55

        for i, cid_i in enumerate(chunk_ids):
            sims = [
                (sim_matrix[i, j], cid_j)
                for j, cid_j in enumerate(chunk_ids)
                if i != j
            ]
            sims.sort(reverse=True, key=lambda x: x[0])

            count = 0
            for score, cid_j in sims:
                if score >= threshold and count < 2:
                    eid = f"edge_sem_{min(cid_i, cid_j)}_{max(cid_i, cid_j)}"
                    if not any(e["id"] == eid for e in GRAPH_EDGES):
                        GRAPH_EDGES.append({
                            "id": eid,
                            "source": cid_i,
                            "target": cid_j,
                            "weight": float(score),
                            "type": "semantic",
                        })
                        count += 1


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    content = await file.read()
    try:
        raw_text = extract_text_from_file(file.filename, content)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    # Persist document
    save_document(file.filename, raw_text)

    # Chunk + embed + persist
    cleaned = clean_text(raw_text)
    chunks = chunk_text(cleaned)

    for idx, text in enumerate(chunks):
        chunk_id = f"{file.filename}_chunk_{idx}"
        embedding = get_embedding(text)
        save_chunk(chunk_id, file.filename, idx, text, embedding)

    # Rebuild graph from full DB state
    _reload_graph()

    return {
        "filename": file.filename,
        "status": "uploaded",
        "chunks_created": len(chunks),
    }


@app.get("/documents")
async def list_documents():
    docs_store = load_all_documents()
    chunk_counts = count_chunks_by_filename()
    docs = []
    for fname, text in docs_store.items():
        docs.append({
            "filename": fname,
            "chunks": chunk_counts.get(fname, 0),
            "size": len(text),
        })
    return docs


@app.post("/clear")
async def clear_database():
    delete_all()
    global GRAPH_NODES, GRAPH_EDGES
    GRAPH_NODES = []
    GRAPH_EDGES = []
    return {"status": "cleared"}


@app.post("/search")
async def semantic_search(req: SearchRequest):
    chunks_store = load_all_chunks()

    if not chunks_store:
        return {
            "answer": "No documents uploaded yet. Please upload documents first.",
            "start_node": None,
            "bfs_steps": [],
            "nodes": [],
            "edges": [],
        }

    query_emb = get_embedding(req.query)

    chunk_ids = list(chunks_store.keys())
    embeddings = np.vstack([chunks_store[cid]["embedding"] for cid in chunk_ids])
    sims = np.dot(embeddings, query_emb) / (
        np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query_emb) + 1e-10
    )

    best_idx = int(np.argmax(sims))
    start_node = chunk_ids[best_idx]

    # BFS on graph starting from best matching chunk
    adj: dict = {n["id"]: [] for n in GRAPH_NODES}
    for e in GRAPH_EDGES:
        adj[e["source"]].append(e["target"])
        adj[e["target"]].append(e["source"])

    visited: list = []
    queue = [start_node]
    bfs_steps = []

    while queue and len(visited) < req.top_k:
        curr = queue.pop(0)
        if curr in visited:
            continue
        visited.append(curr)

        for neighbor in adj.get(curr, []):
            if neighbor not in visited and neighbor not in queue:
                queue.append(neighbor)

        bfs_steps.append({
            "current": curr,
            "queue": list(queue),
            "visited": list(visited),
        })

    # Extractive answer from visited chunks
    all_sentences = []
    for cid in visited:
        text = chunks_store[cid]["text"]
        sentences = re.split(r"(?<=[.!?])\s+", text)
        for s in sentences:
            s_clean = s.strip()
            if len(s_clean) > 15:
                all_sentences.append((s_clean, cid))

    if not all_sentences:
        answer = "No relevant sentences found."
    else:
        query_terms = set(re.findall(r"\w+", req.query.lower()))
        stopwords = {
            "what", "is", "the", "a", "an", "and", "or", "in", "of", "to",
            "for", "with", "on", "at", "by", "how", "why", "who", "where",
            "can", "you", "show", "me", "built", "ai", "doc", "tell", "about",
        }
        query_keywords = query_terms - stopwords or query_terms

        scored_sentences = []
        for sentence, cid in all_sentences:
            s_terms = set(re.findall(r"\w+", sentence.lower()))
            keyword_score = len(s_terms & query_keywords) / (len(query_keywords) + 1e-5)
            s_emb = get_embedding(sentence)
            cos_sim = float(np.dot(s_emb, query_emb))
            scored_sentences.append((keyword_score * 0.4 + cos_sim * 0.6, sentence, cid))

        scored_sentences.sort(reverse=True, key=lambda x: x[0])

        seen: set = set()
        top_sentences = []
        for score, sentence, cid in scored_sentences:
            norm_s = re.sub(r"\W+", "", sentence.lower())
            if norm_s not in seen:
                seen.add(norm_s)
                top_sentences.append((sentence, cid))
                if len(top_sentences) >= 3:
                    break

        if not top_sentences:
            answer = "No highly relevant sentences found in the retrieved document chunks."
        else:
            parts = [
                f"Based on the knowledge graph traversal (starting at node `{start_node}` "
                f"and traversing connected nodes via BFS), here is the retrieved answer:\n"
            ]
            for sentence, cid in top_sentences:
                info = chunks_store[cid]
                parts.append(
                    f'• "{sentence.capitalize()}" '
                    f'*(Source: `{info["filename"]}`, Chunk {info["index"]})*'
                )
            answer = "\n".join(parts)

    return {
        "answer": answer,
        "start_node": start_node,
        "bfs_steps": bfs_steps,
        "nodes": GRAPH_NODES,
        "edges": GRAPH_EDGES,
    }


@app.get("/graph")
async def get_graph():
    return {"nodes": GRAPH_NODES, "edges": GRAPH_EDGES}


@app.get("/bfs")
async def bfs_traversal(start_node: str = None):
    if not GRAPH_NODES:
        raise HTTPException(status_code=404, detail="Graph not initialized")
    start = start_node or GRAPH_NODES[0]["id"]
    visited: set = set()
    queue = [start]
    steps = []
    adjacency: dict = {n["id"]: [] for n in GRAPH_NODES}
    for e in GRAPH_EDGES:
        adjacency[e["source"]].append(e["target"])
        adjacency[e["target"]].append(e["source"])
    while queue:
        node = queue.pop(0)
        if node in visited:
            continue
        visited.add(node)
        steps.append({"visit": node})
        for neigh in adjacency.get(node, []):
            if neigh not in visited:
                queue.append(neigh)
    return {"steps": steps}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
