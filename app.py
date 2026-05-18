import warnings
warnings.filterwarnings("ignore")

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import ollama

load_dotenv()

# Load PDF
loader = PyPDFLoader("data/sample.pdf")
documents = loader.load()

# Split text
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
texts = text_splitter.split_documents(documents)

# Free embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Create vector store
vectorstore = Chroma.from_documents(
    documents=texts,
    embedding=embeddings
)

retriever = vectorstore.as_retriever()

print("PDF Chatbot Ready!")
print("Type 'exit' to quit\n")

while True:
    query = input("Ask Question: ")

    if query.lower() == "exit":
        break

    # Retrieve relevant PDF chunks
    docs = retriever.get_relevant_documents(query)
    context = "\n\n".join([doc.page_content for doc in docs])

    # Prompt for Ollama
    prompt = f"""
Use the following PDF content to answer the question.

PDF Content:
{context}

Question:
{query}

Answer:
"""

    # Ask local Ollama model
    response = ollama.chat(
        model="llama3.2",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    print("\nAnswer:")
    print(response["message"]["content"])
    print()