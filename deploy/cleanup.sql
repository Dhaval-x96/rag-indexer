-- Daily reset of the public demo: deletes every repo except the demo repo,
-- together with its files, chunks and embeddings.
-- Repos that went INDEXING in the last 2 hours are skipped so a running index job is not cut off.
-- Older INDEXING rows are stuck (indexer crashed or restarted) and are deleted.
-- The foreign keys have no ON DELETE CASCADE, so the order below matters.
-- Run in one transaction (cleanup.sh passes --single-transaction).

CREATE TEMP TABLE doomed ON COMMIT DROP AS
SELECT repo_id
FROM rag.repo
WHERE NOT (status = 'INDEXING' AND created_at > now() - interval '2 hours')
  AND git_url NOT IN ('https://github.com/pallets/itsdangerous',
                      'https://github.com/pallets/itsdangerous.git');

DELETE FROM rag.embedding
WHERE chunk_id IN (SELECT c.chunk_id
                   FROM rag.chunks c
                   JOIN rag.files f ON f.file_id = c.file_id
                   WHERE f.repo_id IN (SELECT repo_id FROM doomed));

DELETE FROM rag.chunks
WHERE file_id IN (SELECT file_id FROM rag.files
                  WHERE repo_id IN (SELECT repo_id FROM doomed));

DELETE FROM rag.files
WHERE repo_id IN (SELECT repo_id FROM doomed);

DELETE FROM rag.repo
WHERE repo_id IN (SELECT repo_id FROM doomed);

SELECT count(*) FROM doomed;
