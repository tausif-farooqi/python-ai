# Run from the root of the project
# python -m rag.langchain_doc_qna
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains import RetrievalQA
from langchain_community.document_loaders import CSVLoader
from langchain_community.vectorstores import DocArrayInMemorySearch
from IPython.display import display, Markdown
from langchain_community.document_loaders import TextLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import utils.api_keys as keys
import os
import time

def main():
    os.environ["GOOGLE_API_KEY"] = keys.read_gemini_api_key();

    # Load documents from a text file
    loader = TextLoader('./resources/story.txt')
    raw_documents = loader.load()

    # Split the document into chunks
    print("Splitting text...")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )

    docs = text_splitter.split_documents(raw_documents)
    print(f"Split into {len(docs)} chunks.")

    #documents = loader.load()

    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

    batch_size = 5
    db = DocArrayInMemorySearch.from_documents(
        docs[:batch_size], 
        embeddings
    )

# Add the rest of the documents in small batches with a SLEEP
    for i in range(batch_size, len(docs), batch_size):
        batch = docs[i : i + batch_size]
        print(f"Processing batch {i} to {i+batch_size}...")
        
        db.add_documents(batch)
        
        # Wait 2 seconds between batches to respect free tier limits
        time.sleep(60)    

    # from langchain_classic.indexes import VectorstoreIndexCreator
    # index = VectorstoreIndexCreator(
    #     vectorstore_cls=DocArrayInMemorySearch,
    #     embedding=embeddings
    # ).from_loaders([loader])

    llm = ChatGoogleGenerativeAI(temperature=0, model="gemini-1.5-flash")
    # Create a retriever from the vector store
    retriever = db.as_retriever()
    index = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever)

    question = "What is the main topic of the document?"
    response = index.query(question, llm=llm)
    display(Markdown(f"**Question:** {question}"))
    display(Markdown(f"**Answer:** {response}"))

if __name__ == "__main__":    main()