-- Схема приложения. Назначение хранилищ (разделено явно, см. README):
--   PostgreSQL (app)  — диалоги, сообщения, запросы, память-факты, предложения, журнал инструментов;
--   Qdrant            — только векторы: фрагменты базы знаний (коллекция knowledge) и памяти (memory);
--   PostgreSQL (domain) — предметные данные HTTP-сервиса: организации, статусы, обращения.
CREATE TABLE IF NOT EXISTS dialogs(
  dialog_id UUID PRIMARY KEY,
  ns TEXT NOT NULL,
  user_id TEXT NOT NULL,
  tenant_id TEXT NOT NULL,
  title TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now());

CREATE TABLE IF NOT EXISTS messages(
  id BIGSERIAL PRIMARY KEY,
  dialog_id UUID NOT NULL REFERENCES dialogs(dialog_id) ON DELETE CASCADE,
  ns TEXT NOT NULL,
  role TEXT NOT NULL CHECK (role IN ('user','assistant','system')),
  content TEXT NOT NULL,
  -- complete попадает в историю модели; partial/cancelled/error — нет (незавершённый
  -- ответ не превращается в завершённую реплику истории)
  state TEXT NOT NULL DEFAULT 'complete' CHECK (state IN ('complete','partial','cancelled','error')),
  meta JSONB,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now());
CREATE INDEX IF NOT EXISTS messages_dialog_idx ON messages(dialog_id, id);

CREATE TABLE IF NOT EXISTS requests(
  request_id UUID PRIMARY KEY,
  dialog_id UUID NOT NULL REFERENCES dialogs(dialog_id) ON DELETE CASCADE,
  ns TEXT NOT NULL,
  user_id TEXT NOT NULL,
  idempotency_key TEXT NOT NULL,
  state TEXT NOT NULL CHECK (state IN ('running','done','cancelled','error','limit')),
  config_version TEXT,
  error TEXT,
  response_text TEXT,
  llm_calls INT NOT NULL DEFAULT 0,
  tool_calls INT NOT NULL DEFAULT 0,
  retries INT NOT NULL DEFAULT 0,
  tokens_in INT NOT NULL DEFAULT 0,
  tokens_out INT NOT NULL DEFAULT 0,
  ttft_ms INT,
  total_ms INT,
  content_hash TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  finished_at TIMESTAMPTZ,
  UNIQUE(ns, user_id, dialog_id, idempotency_key));

CREATE TABLE IF NOT EXISTS facts(
  fact_id UUID PRIMARY KEY,
  ns TEXT NOT NULL,
  owner_user_id TEXT NOT NULL,
  tenant_id TEXT NOT NULL,
  key TEXT NOT NULL,
  content TEXT NOT NULL,
  version INT NOT NULL DEFAULT 1,
  deleted_at TIMESTAMPTZ,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE(ns, owner_user_id, key));

CREATE TABLE IF NOT EXISTS proposals(
  proposal_id UUID PRIMARY KEY,
  dialog_id UUID NOT NULL REFERENCES dialogs(dialog_id) ON DELETE CASCADE,
  ns TEXT NOT NULL,
  user_id TEXT NOT NULL,
  service_id TEXT,
  subject TEXT NOT NULL,
  body TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending'
    CHECK (status IN ('pending','confirmed','fulfilled','superseded','rejected')),
  ticket_id TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  confirmed_at TIMESTAMPTZ);

CREATE TABLE IF NOT EXISTS tool_log(
  id BIGSERIAL PRIMARY KEY,
  request_id UUID,
  ns TEXT NOT NULL,
  dialog_id UUID,
  seq INT NOT NULL,
  tool TEXT NOT NULL,
  args JSONB,
  ok BOOLEAN NOT NULL,
  result_summary TEXT,
  result JSONB,
  flagged BOOLEAN NOT NULL DEFAULT false,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now());

CREATE TABLE IF NOT EXISTS rag_index(
  ns TEXT PRIMARY KEY,
  corpus_version TEXT NOT NULL,
  points INT NOT NULL,
  indexed_at TIMESTAMPTZ NOT NULL DEFAULT now());

CREATE TABLE IF NOT EXISTS config_state(
  id INT PRIMARY KEY DEFAULT 1 CHECK (id = 1),
  active_config TEXT NOT NULL,
  updated_at TIMESTAMPTZ NOT NULL DEFAULT now());
INSERT INTO config_state(id, active_config) VALUES (1, 'baseline')
  ON CONFLICT (id) DO NOTHING;
