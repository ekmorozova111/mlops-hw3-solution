-- База для Langfuse (пользователь clickhouse создаётся из CLICKHOUSE_USER).
CREATE DATABASE IF NOT EXISTS langfuse;
GRANT ALL ON *.* TO 'clickhouse';
