from langchain_ollama import OllamaEmbeddings
from langchain_community.document_loaders import Docx2txtLoader,PyMuPDFLoader,TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

#创建词嵌入模型
embeddings=OllamaEmbeddings(model='bge-m3:latest',base_url='http://localhost:11434')

#导入文档
loader=Docx2txtLoader("旅游.docx")
docs=loader.load()

#切分文档
text_split=RecursiveCharacterTextSplitter(chunk_size=300,chunk_overlap=50)
doc=text_split.split_documents(docs)

#将词向量存入向量库中
db=FAISS.from_documents(doc,embeddings)
db.save_local("faiss/lvyou")