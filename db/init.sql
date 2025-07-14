CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS identity (
    identity_id TEXT PRIMARY KEY,
    facial_presentation TEXT CHECK (facial_presentation IN ('perceived_feminine', 'perceived_masculine')),
    front_embedding VECTOR(512),
    left_embedding VECTOR(512),
    right_embedding VECTOR(512)
);