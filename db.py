from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from chromadb.utils.embedding_functions import GoogleGenerativeAiEmbeddingFunction
from langchain_google_genai import GoogleGenerativeAIEmbeddings


from dotenv import load_dotenv
import os
load_dotenv()

def load_pdf(pdf_link):
    loader = PyPDFLoader(pdf_link)
    pages = loader.load() # devolve um Document, envelopando a string
    pages =  [page.page_content for page in pages] # tiro a string de dentro do document

    # text_splitter = RecursiveCharacterTextSplitter(
    #     separators=[
    #         "\n\n",
    #         "\n",
    #         # Separate by chapter and subchapter divisions, such as 3.1, 3.1.2, etc.
    #         "\n[0-9]+\\.[0-9]+[^\\.]",
    #         "\n[0-9]+\\.[0-9]+\\.[0-9]+",
    #         "Vocabulary",
    #         "Examples",

    #         "\\.",
    #         "。",
    #         "!",
    #         "\\?",
    #         ";",
    #         "\\s+",
    #         "",
    #     ],
    #     chunk_size=1000,
    #     chunk_overlap=200,
    #     length_function=len,
    #     is_separator_regex=True,
    # )
    text_splitter = RecursiveCharacterTextSplitter(
        separators=[
            "\n\n",
            "\n",
            ".",
            '"'
            "!",
            "?",
            ";",
            " ",
            "",
        ],
        chunk_size=400,
        chunk_overlap=50,
        length_function=len,
    )

    chunks = text_splitter.split_text("\n".join(pages))

    # delete tomorrow folder if it exists
    #import shutil
    #shutil.rmtree("./tomorrow", ignore_errors=True)

    docs = [Document(page_content=chunk) for chunk in chunks]
    gemini_embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    db = Chroma.from_documents(documents=docs, 
                            #embedding=OpenAIEmbeddings(model="text-embedding-3-large"), 
                            embedding=gemini_embeddings,
                            persist_directory="./tomorrow")


# Tae Kim's Guide to Japanese Grammar
#load_pdf("https://www.guidetojapanese.org/grammar_guide.pdf")

# Genki
#load_pdf("https://ia801305.us.archive.org/33/items/Genki/Genki%20-%20Elementary%20Japanese%20I_text.pdf")

# Load the novel books for Konosuba
load_pdf("https://dn790007.ca.archive.org/0/items/KonoSubarashiiSekaiNiShukufukuWoVolume9/Kono%20Subarashii%20Sekai%20ni%20Shukufuku%20wo!%20Volume%201.pdf")
load_pdf("https://dn790007.ca.archive.org/0/items/KonoSubarashiiSekaiNiShukufukuWoVolume9/Kono%20Subarashii%20Sekai%20ni%20Shukufuku%20wo!%20Volume%202.pdf")
load_pdf("https://dn790007.ca.archive.org/0/items/KonoSubarashiiSekaiNiShukufukuWoVolume9/Kono%20Subarashii%20Sekai%20ni%20Shukufuku%20wo!%20Volume%203.pdf")
load_pdf("https://dn790007.ca.archive.org/0/items/KonoSubarashiiSekaiNiShukufukuWoVolume9/Kono%20Subarashii%20Sekai%20ni%20Shukufuku%20wo!%20Volume%204.pdf")
load_pdf("https://dn790007.ca.archive.org/0/items/KonoSubarashiiSekaiNiShukufukuWoVolume9/Kono%20Subarashii%20Sekai%20ni%20Shukufuku%20wo!%20Volume%205.pdf")
load_pdf("https://dn790007.ca.archive.org/0/items/KonoSubarashiiSekaiNiShukufukuWoVolume9/Kono%20Subarashii%20Sekai%20ni%20Shukufuku%20wo!%20Volume%206.pdf")
load_pdf("https://dn790007.ca.archive.org/0/items/KonoSubarashiiSekaiNiShukufukuWoVolume9/Kono%20Subarashii%20Sekai%20ni%20Shukufuku%20wo!%20Volume%207.pdf")
load_pdf("https://dn790007.ca.archive.org/0/items/KonoSubarashiiSekaiNiShukufukuWoVolume9/Kono%20Subarashii%20Sekai%20ni%20Shukufuku%20wo!%20Volume%208.pdf")
load_pdf("https://dn790007.ca.archive.org/0/items/KonoSubarashiiSekaiNiShukufukuWoVolume9/Kono%20Subarashii%20Sekai%20ni%20Shukufuku%20wo!%20Volume%209.pdf")
load_pdf("https://dn790007.ca.archive.org/0/items/KonoSubarashiiSekaiNiShukufukuWoVolume9/Kono%20Subarashii%20Sekai%20ni%20Shukufuku%20wo!%20Volume%2010.pdf")
load_pdf("https://dn790007.ca.archive.org/0/items/KonoSubarashiiSekaiNiShukufukuWoVolume9/Kono%20Subarashii%20Sekai%20ni%20Shukufuku%20wo!%20Volume%2011.pdf")
load_pdf("https://dn790007.ca.archive.org/0/items/KonoSubarashiiSekaiNiShukufukuWoVolume9/Kono%20Subarashii%20Sekai%20ni%20Shukufuku%20wo!%20Volume%2012.pdf")
load_pdf("https://dn790007.ca.archive.org/0/items/KonoSubarashiiSekaiNiShukufukuWoVolume9/Kono%20Subarashii%20Sekai%20ni%20Shukufuku%20wo!%20Volume%2013.pdf")
load_pdf("https://dn790007.ca.archive.org/0/items/KonoSubarashiiSekaiNiShukufukuWoVolume9/Kono%20Subarashii%20Sekai%20ni%20Shukufuku%20wo!%20Volume%2014.pdf")

# query = "How do I use the particle に?"
# docs = db.similarity_search(query)
# for doc in docs[:10]:
#     print(doc.page_content)
#     print("\n\n")

