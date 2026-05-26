import boto3
import json
import os
import PyPDF2
import io
from dotenv import load_dotenv

load_dotenv()

S3_BUCKET       = os.getenv("S3_BUCKET")
OPENSEARCH_HOST = os.getenv("OPENSEARCH_HOST")
INDEX_NAME      = "product-manuals"
REGION          = os.getenv("AWS_REGION", "us-east-1")

bedrock   = boto3.client("bedrock-runtime", region_name=REGION)
s3_client = boto3.client("s3", region_name=REGION)

def parse_document(raw_bytes, file_key):
    if file_key.endswith(".pdf"):
        reader = PyPDF2.PdfReader(io.BytesIO(raw_bytes))
        return " ".join(page.extract_text() for page in reader.pages)
    else:
        return raw_bytes.decode("utf-8")


def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []
    start  = 0
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        start = start + chunk_size - overlap
    return chunks


def get_embedding(text):
    try:
        response = bedrock.invoke_model(
            modelId="amazon.titan-embed-text-v1",
            body=json.dumps({"inputText": text}),
            contentType="application/json",
            accept="application/json"
        )
        return json.loads(response["body"].read())["embedding"]
    except Exception as e:
        print(f"Embedding failed: {e}")
        raise

def store_chunk(chunk, embedding, doc_id, i):
    import requests
    doc = {
        "text":      chunk,
        "embedding": embedding
    }
    response = requests.put(
        f"{OPENSEARCH_HOST}/{INDEX_NAME}/_doc/{doc_id}_{i}",
        json=doc,
        headers={"Content-Type": "application/json"}
    )
    if response.status_code not in [200, 201]:
        print(f"Failed to store chunk {i}: {response.status_code}")


def retrieve(question, top_k=3):
    import requests
    try:
        body = {
            "size": top_k,
            "query": {
                "knn": {
                    "embedding": {
                        "vector": get_embedding(question),
                        "k": top_k
                    }
                }
            }
        }
        response = requests.post(
            f"{OPENSEARCH_HOST}/{INDEX_NAME}/_search",
            json=body,
            headers={"Content-Type": "application/json"}
        )
        hits   = response.json()["hits"]["hits"]
        chunks = [hit["_source"]["text"] for hit in hits]
        return chunks
    except Exception as e:
        print(f"Retrieval failed: {e}")
        raise

def generate_answer(question, chunks):
    try:
        context = "\n\n".join(chunks)
        prompt  = f"""Answer ONLY from the context below.
If the answer is not found, say 'I don't have that information.'

CONTEXT:
{context}

QUESTION: {question}
ANSWER:"""

        response = bedrock.invoke_model(
            modelId="amazon.titan-text-lite-v1",
            body=json.dumps({
                "inputText": prompt,
                "textGenerationConfig": {"maxTokenCount": 512}
            }),
            contentType="application/json",
            accept="application/json"
        )
        result = json.loads(response["body"].read())
        return result["results"][0]["outputText"]
    except Exception as e:
        print(f"Generation failed: {e}")
        raise


def lambda_handler(event, context):

    if "Records" in event:
        s3_key    = event["Records"][0]["s3"]["object"]["key"]
        s3_bucket = event["Records"][0]["s3"]["bucket"]["name"]

        raw_bytes = s3_client.get_object(
            Bucket=s3_bucket, Key=s3_key
        )["Body"].read()

        text   = parse_document(raw_bytes, s3_key)
        chunks = chunk_text(text)

        for i, chunk in enumerate(chunks):
            embedding = get_embedding(chunk)
            store_chunk(chunk, embedding, s3_key, i)

        return {"statusCode": 200, "body": "Ingested successfully"}


    if "question" in event:
        question = event["question"]
        chunks   = retrieve(question)
        answer   = generate_answer(question, chunks)
        return {"statusCode": 200, "body": answer}
