from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.load_local(
    "loan_faiss",
    embeddings,
    allow_dangerous_deserialization=True
)

def retrieve_answer(query):

    docs = db.similarity_search(
        query,
        k=1
    )

    if not docs:
        return "No matching policy found."

    context = docs[0].page_content

    # Remove unwanted next section headers
    context = context.split("[BUSINESS_LOAN]")[0]
    context = context.split("[CREDIT_RISK]")[0]

    if "HOME_LOAN" in context:
        return (
            "🏡 Home Loan Policy\n\n"
            + context.replace("[HOME_LOAN]", "")
        )

    elif "PERSONAL_LOAN" in context:
        return (
            "🏦 Personal Loan Policy\n\n"
            + context.replace("[PERSONAL_LOAN]", "")
        )

    elif "BUSINESS_LOAN" in context:
        return (
            "💼 Business Loan Policy\n\n"
            + context.replace("[BUSINESS_LOAN]", "")
        )

    elif "CREDIT_RISK" in context:
        return (
            "📊 Credit Risk Policy\n\n"
            + context.replace("[CREDIT_RISK]", "")
        )

    return context
