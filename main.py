from fastapi import FastAPI, BackgroundTasks
from db.dbUtil import getConnection
import os
import tempfile
from git import Repo
from psycopg2.extras import execute_values
from sentence_transformers import SentenceTransformer, CrossEncoder
import shutil
from pydantic import BaseModel
import requests


model = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")


ALLOWED_EXTENSIONS = {
        ".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".kt",
        ".cpp", ".c", ".h", ".cs", ".rb", ".go", ".rs", ".php",
        ".html", ".css", ".sql", ".md",
    }
SKIP_DIRS = {
        ".git", "node_modules", "target", "build", "dist", "out",
        "venv", ".venv", "__pycache__", ".idea", ".vscode",
        "coverage", ".next", "vendor",".github",
    }
SKIP_SUFFIXES = (".min.js", ".min.css")
CHUNK_SIZE=50
OVERLAP=10
MAX_DISTANCE = 0.6       # distance <= this: answer
HIGH_DISTANCE = 0.75     # distance > this: "I don't know"
MIN_RERANK_SCORE = 0.0   # in between: answer only if the reranker score is >= this
RRF_K=60
KEYWORD_WEIGHT=1.0

TEST_FOLDERS = ["test", "tests", "__tests__", "spec"]

TEST_FILE_ENDINGS = [
    ".spec.ts", ".spec.tsx", ".spec.js", ".spec.jsx",   # JavaScript / TypeScript
    ".test.ts", ".test.tsx", ".test.js", ".test.jsx",
    "_test.go",                                         # Go
    "_test.py",                                         # Python
    "_spec.rb",                                         # Ruby
    "Test.java", "Tests.java", "IT.java",               # Java
    "Test.kt", "Tests.kt",                              # Kotlin
    "Tests.cs",                                         # C#
    "Test.php",                                         # PHP
]

TEST_WORDS = ["test", "tests", "testing", "tested", "spec", "specs",
              "mock", "mocks", "coverage", "jest", "vitest", "pytest", "junit"]

RERANK_CANDIDATES = 20

app = FastAPI()


class AskRequest(BaseModel):
    question: str



@app.post("/index/{repo_id}", status_code=202)
def start_index(repo_id:str, background_tasks: BackgroundTasks):
    background_tasks.add_task(index_repo, repo_id)
    return {"status": "accepted", "repo_id": repo_id}


@app.post("/repo/{repo_id}/ask")
def ask_question(repo_id: str, request: AskRequest):
    # snippets = search_chunk(repo_id, request)

    snippets, top_distance = hybrid_search(repo_id, request)
    
    # Same gate as evals.py measures. Saying "I don't know" here also saves a Claude call.
    if not should_answer(request.question, snippets, top_distance):
        return {
            "question":request.question,
            "answer":"I don't know. No relevant code found in this repo.",
            "snippets":[]
        }
    
    answer = generate_answer(request.question, snippets)
    return {"question": request.question, "answer": answer, "snippets": snippets}


def should_answer(question: str, snippets: list[dict], top_distance: float) -> bool:
    """Decide if the snippets are good enough to answer, or we say "I don't know"."""
    if not snippets or top_distance > HIGH_DISTANCE:
        return False
    if top_distance <= MAX_DISTANCE:
        return True

    # Between MAX_DISTANCE and HIGH_DISTANCE: give the reranker a second look.
    # It only rescues answers, it never blocks one the distance gate allows.
    pairs = [(question, s["file_path"] + "\n" + s["code"]) for s in snippets]
    return max(reranker.predict(pairs)) >= MIN_RERANK_SCORE



def hybrid_search(repo_id: str, request: AskRequest, top_k: int = 5):
    include_test = want_test(request.question)
    vector_hits = search_chunk(repo_id, request,top_files=20, include_tests=include_test)
    keyword_rows = key_search(repo_id, request.question, limit=50, include_tests=include_test)

    scores = {}
    best_chunk ={}

    for rank, s in enumerate(vector_hits, start=1):
            p = s["file_path"]
            scores[p] = scores.get(p, 0) + 1 / (RRF_K + rank)
            best_chunk.setdefault(p, s)

    seen = set()
    rank = 0
    for chunk_id, p, text, start, end, score in keyword_rows:
        if p in seen:
            continue
        seen.add(p)
        rank += 1
        scores[p] = scores.get(p, 0) + KEYWORD_WEIGHT / (RRF_K + rank)
        best_chunk.setdefault(p, {"file_path": p, "start_line": start,
                                  "end_line": end, "code": text, "distance": None})


    # Keep the RRF order. Re-sorting by the reranker made results worse on all
    # three eval repos (ms-marco is not trained on code), so it is not used here.
    ranked = sorted(scores, key=scores.get, reverse=True)[:RERANK_CANDIDATES]
    candidates = [best_chunk[p] for p in ranked]

    top_distance = vector_hits[0]["distance"] if vector_hits else 1.0

    return candidates[:top_k], top_distance


def search_chunk(repo_id: str, request: AskRequest, top_files: int = 5, include_tests:bool = False):
    vector = model.encode(request.question).tolist()
    test_filter = ""
    if not include_tests:
        test_filter = " AND NOT f.is_test"

    conn = getConnection()   
    try:
        with conn, conn.cursor() as cursor:
            cursor.execute("SELECT f.file_path, c.start_line, c.end_line, " \
            " c.chunk_text, e.embedding <=> %s::vector as distance FROM rag.embedding e JOIN rag.chunks c " \
            " ON  e.chunk_id = c.chunk_id JOIN rag.files f ON f.file_id = c.file_id " \
            " WHERE f.repo_id = %s " +test_filter + " order by distance limit 100", (vector, repo_id))
            rows = cursor.fetchall()
    finally:
        conn.close()

    # Keep only the best chunk per file, so one file can't fill all 5 slots.
    snippets = []
    seen = set()
    for p, s, e, text, d in rows:
        if p in seen:
            continue
        seen.add(p)
        snippets.append({"file_path": p,
                         "start_line": s,
                         "end_line": e,
                         "code": text,
                         "distance": d})
        if len(snippets) == top_files:
            break
    return snippets



def key_search(repo_id,question, limit=20, include_tests = False):
    # Steps:
    # 1. plainto_tsquery: split question into words -> 'bash' & 'sandbox'
    # 2. replace & with |: any word can match -> 'bash' | 'sandbox'
    # 3. @@: keep chunks that contain at least one word (uses GIN index)
    # 4. ts_rank: score chunks, more matching words = higher score
    # 5. JOIN files: get file_path for each chunk conn = getConnection()
    test_filter = ""
    if not include_tests:
        test_filter = "AND NOT f.is_test"
    
    conn = getConnection()
    try:
        with conn, conn.cursor() as cursor:
            cursor.execute("""
                SELECT c.chunk_id, f.file_path, c.chunk_text,
                       c.start_line, c.end_line,
                       ts_rank(c.text_search, q) AS score
                FROM rag.chunks c
                JOIN rag.files f ON f.file_id = c.file_id,
                     to_tsquery('simple', replace(plainto_tsquery('english', %s)::text, '&', '|')) q
                WHERE f.repo_id = %s"""+  test_filter  + """
                  AND c.text_search @@ q
                ORDER BY score DESC
                LIMIT %s
            """, (question, repo_id, limit))
            return cursor.fetchall()
    finally:
        conn.close()

def generate_answer(question, snippets):
    context = "\n\n".join(
               f"[{i}] {s['file_path']} (lines {s['start_line']}-{s['end_line']})\n{s['code']}"
               for i, s in enumerate(snippets, start=1)
    )

    token = os.getenv("ANTHROPIC_API_KEY")
    response = requests.post( "https://api.anthropic.com/v1/messages",
                  headers={
                        "Content-Type": "application/json",
                        "x-api-key": token,
                        "anthropic-version": "2026-10-21",
                    },
                   json={
                       "model": "claude-haiku-5-5",
                        "max_tokens": 2048,
                        "system":
                            "You explain codebases. Answer only from the code snippets given. "
                            "Cite the snippets you used like [1] or [2]. "
                            "If the snippets don't contain the answer, say you don't know. "
                            "Match the length to the question: a few sentences for simple "
                            "questions, more detail with steps for complex ones. "
                            "Don't pad the answer.",
                        "messages": [
                            {"role": "user", "content": f"Code snippets:\n\n{context}\n\nQuestion: {question}"}
                        ],
                   },timeout=60)
    response.raise_for_status()

    data = response.json()
    answer = "".join(b["text"] for b in data["content"] if b["type"] == "text")
    if data.get("stop_reason") == "max_tokens":
        answer += "\n\n[Answer was cut off. Ask a narrower question for the rest.]"
    return answer
    

def index_repo(repo_id: str):
    print(f"Indexing repository {repo_id}...")
    conn = getConnection()
    temp_dir = None
    
    try:
         ## tX1
        with conn, conn.cursor() as cursor:
            cursor.execute("UPDATE rag.repo SET status = 'INDEXING' WHERE repo_id = %s RETURNING git_url", (repo_id,))
            # conn.commit() ## not required
            row = cursor.fetchone()
            if row is None:
                print(f"Repository {repo_id} has no git_url. Skipping indexing.")
                return
            else:
                git_url = row[0]
            
            print(f"Repository {repo_id} git_url: {git_url}")
            temp_dir = tempfile.mkdtemp()
            print(f"Cloning repository {repo_id} into temporary directory...")
            Repo.clone_from(git_url, temp_dir, depth=1)
            print(f"Repository {repo_id} cloned into successfully")
            paths = find_file_path(temp_dir)

            ## tX2
        with conn, conn.cursor() as cursor:
            file_rows = save_files(cursor, repo_id, paths)
            print(f"Saved {len(paths)} files for repo {repo_id}")
            chunk_rows = save_chunks(cursor, temp_dir, file_rows)
            total = save_embeddings(cursor, chunk_rows)
            print(f"Saved {len(file_rows)} files and {total} chunks")

            cursor.execute(
                "UPDATE rag.repo SET status = 'DONE' WHERE repo_id = %s",
                (repo_id,),
            )
        print(f"Saved {len(file_rows)} files, {len(chunk_rows)} chunks "
              f"and {total} embeddings")

    except Exception as e:
        print(f"Indexing failed for {repo_id}: {e}")
        with conn, conn.cursor() as cursor:
            cursor.execute(
                "UPDATE rag.repo SET status = 'FAILED' WHERE repo_id = %s",
                (repo_id,),
            )
    finally:
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)
        conn.close()   

def save_embeddings(cursor,chunk_row):
    chunk_ids = [row[0] for row in chunk_row]
    text = [row[1] for row in chunk_row]
    vectors = model.encode(text, batch_size=64, show_progress_bar=True)

    execute_values(
        cursor,
        "INSERT INTO rag.embedding (chunk_id, embedding) VALUES %s",
        [(cid, vec.tolist()) for cid, vec in zip(chunk_ids, vectors)],
        template="(%s, %s::vector)",
        page_size=500,
    )
    return len(chunk_ids)



def save_chunks(cursor, temp_dir, file_rows):
    chunk_rows=[]
    for file_id, file_path in file_rows:
        full_path = os.path.join(temp_dir, file_path)
        for index, (text, start, end) in enumerate(chunk_file(full_path)):
            chunk_rows.append((file_id, text, index, start, end))

    rows = execute_values(
                cursor,
                "INSERT INTO rag.chunks (file_id, chunk_text, chunk_index, start_line, end_line) VALUES %s " \
                " RETURNING chunk_id, chunk_text",
                chunk_rows,
                page_size=500,
                fetch=True
            )
    return rows

def chunk_file(full_path):
    with open(full_path, encoding="utf-8", errors="ignore") as f:
        content = f.read()

    # A NUL byte means binary or broken text; Postgres can't store it.
    if "\x00" in content:
        print(f"Skipping file with NUL bytes: {full_path}")
        return []

    lines = content.splitlines(keepends=True)
    chunks = []
    step = CHUNK_SIZE - OVERLAP
    for start in range(0, len(lines), step):
        end = min(start + CHUNK_SIZE, len(lines))
        text = "".join(lines[start:end]).strip()
        if text:
            chunks.append((text, start + 1, end))
        if end == len(lines):
            break
    return chunks


def find_file_path(temp_dir):
    paths = []
    for root, dirs, files in os.walk(temp_dir):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for file in files:
            ext = os.path.splitext(file)[1]
            if ext in ALLOWED_EXTENSIONS and not file.endswith(SKIP_SUFFIXES):
                rel_path = os.path.relpath(os.path.join(root, file), temp_dir)
                paths.append((rel_path, ext.lstrip("."), is_test_file(rel_path)))
    return paths


def save_files(cursor, repo_id, paths):
    return execute_values(
            cursor,
            "INSERT INTO rag.files (repo_id, file_path, extension, is_test) VALUES %s RETURNING file_id, file_path",
            [(repo_id, path,ext,is_test) for path, ext,is_test in paths],
            fetch=True
        )



def is_test_file(path):
    path = path.replace("\\", "/")
    folders = path.split("/")[:-1]
    file_name = path.split("/")[-1]
        
    for folder in folders:
        if folder.lower() in TEST_FOLDERS:
            return True

    if file_name.startswith("test_") and file_name.endswith(".py"):
        return True

    for ending in TEST_FILE_ENDINGS:
        if file_name.endswith(ending):
            return True

    return False


def want_test(questions) -> bool:
    words = questions.lower().split()
    for word in words:
        word = word.strip("?.,!:;\"'()")
        if word in TEST_WORDS:
            return True
    return False