import psycopg2

try:
    conn = psycopg2.connect(
        host="localhost",
        port=5432,
        dbname="face_db",
        user="face_swapper",
        password="basil@123"
    )
    print("Successfully connected to PostgreSQL!")
    conn.close()
except Exception as e:
    print(f"Connection failed: {str(e)}")