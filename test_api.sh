#!/bin/bash
echo "--- Step 1: Testing Ingestion ---"
curl -X POST "http://127.0.0.1:8080/ingest" -F "files=@N-ERGY_ Take Home Interview (1).pdf"

echo -e "\n\n--- Step 2: Testing Query ---"
curl -X POST "http://127.0.0.1:8080/query" \
     -H "Content-Type: application/json" \
     -d '{"query": "What are the technical expectations of this assignment?"}'
