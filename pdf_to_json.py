from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import json

# 1. Load PDF
loader = PyPDFLoader("data.pdf")
pages = loader.load()

# 2. Split into smaller chunks (optional but recommended)
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,
    chunk_overlap=200,
    separators=["\n\n", "\n", ".", " "]
)

documents = text_splitter.split_documents(pages)

# 3. Convert LangChain Documents to JSON-serializable format
json_docs = []
for i, doc in enumerate(documents):
    json_docs.append({
        "id": i + 1,
        "content": doc.page_content,
        "metadata": doc.metadata
    })

# 4. Save JSON file
with open("output.json", "w", encoding="utf-8") as f:
    json.dump(json_docs, f, indent=4, ensure_ascii=False)

print("JSON file created successfully!")