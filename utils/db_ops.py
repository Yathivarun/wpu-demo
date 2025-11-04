import psycopg2
import numpy as np
from pgvector.psycopg2 import register_vector

conn = psycopg2.connect(
    host="localhost",
    port=5432,
    dbname="face_db",
    user="face_swapper",
    password="basil@123"
)
register_vector(conn)

def insert_identity(identity_id, presentation, fv_emb, lv_emb, rv_emb):
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO identity (identity_id, facial_presentation, front_embedding, left_embedding, right_embedding)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (identity_id) DO UPDATE
        SET facial_presentation = EXCLUDED.facial_presentation,
            front_embedding = EXCLUDED.front_embedding,
            left_embedding = EXCLUDED.left_embedding,
            right_embedding = EXCLUDED.right_embedding;
    """, (identity_id, presentation, fv_emb, lv_emb, rv_emb))
    conn.commit()
    cur.close()

def identity_exists(identity_id):
    cur = conn.cursor()
    cur.execute("SELECT facial_presentation FROM identity WHERE identity_id = %s", (identity_id,))
    row = cur.fetchone()
    cur.close()
    return row[0] if row else None

def match_embedding(face_embedding):
    cur = conn.cursor()
    cur.execute("""
        SELECT identity_id, 1 - (front_embedding <#> %s::vector) AS similarity
        FROM identity
        ORDER BY similarity DESC
        LIMIT 1
    """, (face_embedding.tolist(),))
    result = cur.fetchone()
    print(f"Similarity: {result[1]}")
    if not result or result[1] < 200:
        return None
    identity_id = result[0]
    cur.close()
    return identity_id